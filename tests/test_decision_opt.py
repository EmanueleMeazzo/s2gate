"""Offline unit & integration tests for decision-model optimization features."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import decision_payload
from rich.console import Console
from typer.testing import CliRunner

from s2gate.backends.decision import AttemptScore, DecisionClient, PairwiseComparison, ProgressScore
from s2gate.calibrate import calibrate_records, load_calibration_records, render_calibration
from s2gate.cli import app
from s2gate.config import OrchestratorConfig
from s2gate.diff_context import (
    build_context_from_git,
    build_context_from_sources,
    build_full_file_context_from_sources,
    build_post_patch_context_from_sources,
    extract_context_by_file,
    merge_dual_context,
    split_diff_by_file,
)
from s2gate.guard import System1AbortError, System1Guard
from s2gate.monitor import MonitorState, render_monitor
from s2gate.orchestrator import AgentAttempt, SystemOrchestrator, compute_risk
from s2gate.runner import run_worktree_task

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def _pairwise_payload(
    *,
    choice: str = "first",
    first: float = 0.75,
    second: float = 0.15,
    both_bad: float = 0.05,
    both_good: float = 0.05,
    input_tokens: int = 300,
) -> dict:
    return {
        "model": "decision-1",
        "answers": {
            "winner": {
                "type": "choice",
                "choice": choice,
                "confidence": 0.7,
                "probabilities": {
                    "first": first,
                    "second": second,
                    "both_bad": both_bad,
                    "both_good": both_good,
                },
            }
        },
        "usage": {"input_tokens": input_tokens, "output_tokens": 1},
    }


def _progress_payload(
    *,
    progress: float = 3.0,
    will_fail: float = 0.2,
    input_tokens: int = 200,
) -> dict:
    return {
        "model": "jev-latest",
        "answers": {
            "progress": {"type": "score", "score": progress, "probabilities": {}},
            "will_fail": {"type": "noul", "noul": will_fail},
        },
        "usage": {"input_tokens": input_tokens, "output_tokens": 2},
    }


def test_split_diff_extract_context_and_merge_dual_context() -> None:
    assert split_diff_by_file("   \n") == []

    multi_git_diff = (
        "diff --git a/src/a.py b/src/a.py\n"
        "--- a/src/a.py\n"
        "+++ b/src/a.py\n"
        "@@ -1,3 +1,3 @@\n"
        " def f():\n"
        "-    return 1\n"
        "+    return 2\n"
        "diff --git a/src/b.py b/src/b.py\n"
        "--- a/src/b.py\n"
        "+++ b/src/b.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-x = 10\n"
        "+x = 20\n"
    )
    chunks = split_diff_by_file(multi_git_diff)
    assert [path for path, _ in chunks] == ["src/a.py", "src/b.py"]
    assert "return 2" in chunks[0][1]
    assert "x = 20" in chunks[1][1]

    # Plain headerless unified diff that also has a deleted '-- comment' line inside a hunk
    plain_diff = (
        "--- a/first.sql\n"
        "+++ b/first.sql\n"
        "@@ -1,2 +1,1 @@\n"
        "--- old sql comment\n"
        " SELECT 1;\n"
        "--- a/second.sql\n"
        "+++ b/second.sql\n"
        "@@ -1,1 +1,1 @@\n"
        "-SELECT 2;\n"
        "+SELECT 3;\n"
    )
    plain_chunks = split_diff_by_file(plain_diff)
    assert [path for path, _ in plain_chunks] == ["first.sql", "second.sql"]

    sources = {
        "src/a.py": "\n".join(f"line_a_{i}" for i in range(1, 20)),
        "src/b.py": "\n".join(f"line_b_{i}" for i in range(1, 20)),
    }
    ctx = build_context_from_sources(
        multi_git_diff, lambda p: sources.get(p), context_lines=2, max_context_chars=20_000
    )
    by_file = extract_context_by_file(ctx)
    assert set(by_file) == {"src/a.py", "src/b.py"}
    assert "line_a_1" in by_file["src/a.py"]
    assert "line_b_1" in by_file["src/b.py"]
    assert extract_context_by_file("plain untagged text") == {}

    ctx_a = "### src/a.py (lines 1-5)\nshared\n\n### src/only_a.py (lines 1-4)\n" + ("a" * 300)
    ctx_b = "### src/a.py (lines 1-5)\nshared\n\n### src/only_b.py (lines 1-4)\n" + ("b" * 300)
    merged = merge_dual_context(ctx_a, ctx_b, max_chars=700)
    assert merged.count("### src/a.py") == 1
    assert "### src/only_b.py" in merged
    assert len(merged) <= 700


def test_attempt_score_properties_and_score_attempt_by_file(decision_server) -> None:
    s = AttemptScore(p_fails=0.2, p_system2=0.3, score=3.0)
    assert s.score5_risk == pytest.approx(0.25)
    assert s.blend_risk == pytest.approx(0.225)
    clamped = AttemptScore(p_fails=0.5, p_system2=0.5, score=9.0)
    assert clamped.score5_risk == 0.0

    multi_diff = (
        "diff --git a/one.py b/one.py\n--- a/one.py\n+++ b/one.py\n@@ -1 +1 @@\n-a\n+b\n"
        "diff --git a/two.py b/two.py\n--- a/two.py\n+++ b/two.py\n@@ -1 +1 @@\n-c\n+d\n"
    )
    ctx = "### one.py (lines 1-1)\n1: a\n\n### two.py (lines 1-1)\n1: c"

    # Two per-file responses for aggregate="max" and two more for aggregate="mean"
    decision_server.reply(
        decision_payload(p_fails=0.15, p_system2=0.20, score=3.5, input_tokens=100),
        decision_payload(p_fails=0.75, p_system2=0.80, score=1.0, input_tokens=150),
        decision_payload(p_fails=0.20, p_system2=0.20, score=4.0, input_tokens=100),
        decision_payload(p_fails=0.60, p_system2=0.80, score=2.0, input_tokens=200),
    )

    client = DecisionClient(provider="vllm_systemone", base_url="http://localhost:8012/v1")
    res_max = asyncio.run(client.score_attempt_by_file("fix both", multi_diff, ctx, aggregate="max"))
    assert res_max.p_fails == pytest.approx(0.75)
    assert res_max.score == pytest.approx(1.0)
    assert res_max.usage["input_tokens"] == 250
    assert res_max.raw_answers["worst_file"] == "two.py"
    assert len(res_max.raw_answers["per_file"]) == 2
    assert "### two.py" not in json.loads(decision_server.requests[0].content)["state"]
    assert "### two.py" in json.loads(decision_server.requests[1].content)["state"]

    res_mean = asyncio.run(
        client.score_attempt_by_file("fix both", multi_diff, ctx, aggregate="mean")
    )
    assert res_mean.p_fails == pytest.approx(0.40)
    assert res_mean.score == pytest.approx(3.0)
    assert res_mean.usage["input_tokens"] == 300


def test_compare_attempts_swap_debiasing_and_openai_wire(decision_server) -> None:
    # Case 1: consistent A better across A/B and B/A swap
    decision_server.reply(
        _pairwise_payload(choice="first", first=0.85, second=0.05, both_bad=0.05, both_good=0.05),
        _pairwise_payload(choice="second", first=0.05, second=0.85, both_bad=0.05, both_good=0.05),
    )
    client = DecisionClient(provider="vllm_systemone", base_url="http://localhost:8012/v1")
    comp_a = asyncio.run(client.compare_attempts("goal", "diff A", "diff B"))
    assert isinstance(comp_a, PairwiseComparison)
    assert comp_a.preferred == "A"
    assert comp_a.swap_consistent is True
    assert comp_a.p_a_better == pytest.approx(0.85)
    assert comp_a.usage["input_tokens"] == 600

    # Case 2: pure first-position bias collapses cleanly to "tie" with swap_consistent=False
    decision_server.reply(
        _pairwise_payload(choice="first", first=0.90, second=0.10, both_bad=0.0, both_good=0.0),
        _pairwise_payload(choice="first", first=0.90, second=0.10, both_bad=0.0, both_good=0.0),
    )
    comp_tie = asyncio.run(client.compare_attempts("goal", "diff A", "diff B"))
    assert comp_tie.preferred == "tie"
    assert comp_tie.swap_consistent is False
    assert comp_tie.p_a_better == pytest.approx(0.50)
    assert comp_tie.p_b_better == pytest.approx(0.50)

    # Case 3: OpenAI wire conversion supports compare_attempts & neither escalation
    decision_server.reply(
        {
            "model": "gpt-6-luna",
            "answers": [
                {
                    "type": "choice",
                    "name": "winner",
                    "choice": "both_bad",
                    "confidence": 0.9,
                    "probabilities": [
                        {"value": "first", "probability": 0.1},
                        {"value": "second", "probability": 0.1},
                        {"value": "both_bad", "probability": 0.75},
                        {"value": "both_good", "probability": 0.05},
                    ],
                }
            ],
            "usage": {"input_tokens": 111, "output_tokens": 1},
        },
        {
            "model": "gpt-6-luna",
            "answers": [
                {
                    "type": "choice",
                    "name": "winner",
                    "choice": "both_bad",
                    "confidence": 0.85,
                    "probabilities": [
                        {"value": "first", "probability": 0.15},
                        {"value": "second", "probability": 0.15},
                        {"value": "both_bad", "probability": 0.65},
                        {"value": "both_good", "probability": 0.05},
                    ],
                }
            ],
            "usage": {"input_tokens": 222, "output_tokens": 1},
        },
    )
    oa_client = DecisionClient(provider="openai", api_key="sk-test")
    comp_bad = asyncio.run(oa_client.compare_attempts("goal", "diff A", "diff B"))
    assert comp_bad.preferred == "neither"
    assert comp_bad.p_both_bad == pytest.approx(0.70)
    assert comp_bad.usage["input_tokens"] == 333


def test_score_progress_and_guard_semantic_abort(decision_server) -> None:
    decision_server.reply(
        _progress_payload(progress=3.2, will_fail=0.15, input_tokens=200),
        _progress_payload(progress=0.8, will_fail=0.85, input_tokens=250),
    )
    client = DecisionClient(provider="typesafe", api_key="jev-test")
    guard = System1Guard()

    ok = asyncio.run(guard.check_progress(client, goal="fix bug", snapshot="step 10 good"))
    assert isinstance(ok, ProgressScore)
    assert ok.progress_risk == pytest.approx(0.20)
    assert guard.aborted is False
    assert guard.progress_input_tokens == 200

    with pytest.raises(System1AbortError) as exc_info:
        asyncio.run(guard.check_progress(client, goal="fix bug", snapshot="step 10 stuck"))
    assert exc_info.value.decided_by == "semantic_abort"
    assert guard.aborted is True
    assert guard.progress_input_tokens == 450
    aborted_att = guard.to_aborted_attempt()
    assert aborted_att.exit_status == "Aborted:semantic_abort"


def test_compute_risk_and_orchestrator_split_and_semantic_abort_billing(decision_server) -> None:
    assert compute_risk(0.4, 3.0, risk_mode="p_fails") == pytest.approx(0.4)
    assert compute_risk(0.4, 3.0, risk_mode="score5") == pytest.approx(0.25)
    assert compute_risk(0.4, 3.0, risk_mode="blend") == pytest.approx(0.325)
    assert compute_risk(0.4, 2.0, risk_mode="hybrid", tokens_out=8000) == pytest.approx(
        0.75 * 0.45 + 0.25 * 1.0
    )

    # split_large_diffs triggers per-file when over max_diff_chars and >1 file
    decision_server.reply(
        decision_payload(p_fails=0.1, score=3.8, input_tokens=120),
        decision_payload(p_fails=0.9, score=0.4, input_tokens=180),
    )
    client = DecisionClient(
        provider="vllm_systemone", base_url="http://localhost:8012/v1", max_diff_chars=80
    )
    gate = SystemOrchestrator(
        client, escalate_threshold=0.50, risk_mode="score5", split_large_diffs=True
    )
    big_diff = (
        "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-1\n+2\n"
        "diff --git a/y.py b/y.py\n--- a/y.py\n+++ b/y.py\n@@ -1 +1 @@\n-3\n+4\n"
    )
    verdict = asyncio.run(
        gate.judge("fix x and y", AgentAttempt(diff=big_diff, tokens_out=400))
    )
    assert len(decision_server.requests) == 2
    assert verdict.should_escalate is True
    assert verdict.risk == pytest.approx(0.9)
    handoff = verdict.handoff_summary()
    assert "risk=0.90" in handoff
    assert "Per-file riskiest hunks" in handoff
    assert "y.py" in handoff

    # Live semantic abort via guard bills guard.progress_input_tokens in orchestrator
    decision_server.reply(_progress_payload(progress=0.4, will_fail=0.90, input_tokens=500_000))
    jev_client = DecisionClient(provider="typesafe", api_key="jev-test")
    events: list[dict] = []
    sem_gate = SystemOrchestrator(
        jev_client, decision_usd_per_mtok_input=0.10, on_event=events.append
    )

    async def s1_aborts(guard: System1Guard) -> AgentAttempt:
        await guard.check_progress(jev_client, goal="g", snapshot="stuck")
        return AgentAttempt(diff="unreachable")

    async def s2(_v) -> AgentAttempt:
        return AgentAttempt(diff="s2 fix", usd=0.50)

    out = asyncio.run(sem_gate.run_task(goal="g", run_system1=s1_aborts, run_system2=s2))
    assert out.selected_system == "system2"
    assert out.post_eval.decided_by == "semantic_abort"
    assert out.decision_usd == pytest.approx(0.05)


def test_orchestrator_three_zone_retry_pairwise_select_and_escalate(decision_server) -> None:
    client = DecisionClient(provider="vllm_systemone", base_url="http://localhost:8012/v1")

    # Zone 2 uncertain S1 (risk=0.40 in [0.25, 0.60)) -> retry succeeds (risk=0.10) -> pairwise selects B
    decision_server.reply(
        decision_payload(p_fails=0.40, score=2.4, input_tokens=100),  # initial judge
        decision_payload(p_fails=0.10, score=3.6, input_tokens=100),  # retry judge
        _pairwise_payload(choice="second", first=0.1, second=0.8, both_bad=0.05, both_good=0.05),
        _pairwise_payload(choice="first", first=0.8, second=0.1, both_bad=0.05, both_good=0.05),
    )
    events_keep: list[dict] = []
    gate = SystemOrchestrator(
        client,
        escalate_threshold=0.60,
        retry_threshold=0.25,
        pairwise_escalate_threshold=0.35,
        decision_usd_per_mtok_input=1.0,
        on_event=events_keep.append,
    )

    async def s1_first() -> AgentAttempt:
        return AgentAttempt(diff="diff initial", seconds=2.0, tokens_out=500)

    async def s1_retry(v) -> AgentAttempt:
        assert v.decided_by == "decision_model"
        return AgentAttempt(diff="diff better", seconds=3.0, tokens_out=400)

    s2_called = False

    async def s2_never(_v) -> AgentAttempt:
        nonlocal s2_called
        s2_called = True
        return AgentAttempt(diff="s2", usd=1.0)

    out = asyncio.run(
        gate.run_task(
            goal="fix bug",
            run_system1=s1_first,
            run_system2=s2_never,
            run_system1_retry=s1_retry,
        )
    )
    assert s2_called is False
    assert out.selected_system == "system1"
    assert out.final_diff == "diff better"
    assert out.system1.diff == "diff initial"
    assert out.system1_retry is not None and out.system1_retry.diff == "diff better"
    assert out.pairwise is not None and out.pairwise.preferred == "B"
    assert out.post_eval.decided_by == "pairwise_select"
    assert out.system1_seconds == pytest.approx(5.0)
    assert out.decision_usd == pytest.approx((100 + 100 + 600) / 1_000_000.0)

    # Monitor handles orchestrator_s1_retry & orchestrator_pairwise events cleanly
    state = MonitorState()
    for ev in events_keep:
        state.apply_event(ev)
    assert state.retries_run == 1
    assert state.pairwise_runs == 1
    rendered = Console(record=True, width=100)
    rendered.print(render_monitor(state))
    assert "Retries: 1 (pairwise: 1)" in rendered.export_text()

    # Now both patches look bad pairwise (p_both_bad=0.50 >= 0.35) -> pairwise_escalate to S2!
    decision_server.reply(
        decision_payload(p_fails=0.35, score=2.6, input_tokens=100),
        decision_payload(p_fails=0.30, score=2.8, input_tokens=100),
        _pairwise_payload(choice="both_bad", first=0.1, second=0.1, both_bad=0.50, both_good=0.30),
        _pairwise_payload(choice="both_bad", first=0.1, second=0.1, both_bad=0.50, both_good=0.30),
    )

    async def s2_runs(v) -> AgentAttempt:
        assert v.decided_by == "pairwise_escalate"
        return AgentAttempt(diff="cloud fix", usd=0.40)

    out_esc = asyncio.run(
        gate.run_task(
            goal="fix bug",
            run_system1=s1_first,
            run_system2=s2_runs,
            run_system1_retry=s1_retry,
        )
    )
    assert out_esc.selected_system == "system2"
    assert out_esc.escalated is True
    assert out_esc.final_diff == "cloud fix"


def test_orchestrator_retry_on_failure_rescues_unfinished_attempt(decision_server) -> None:
    decision_server.reply(decision_payload(p_fails=0.12, score=3.7, input_tokens=100))
    client = DecisionClient(provider="vllm_systemone", base_url="http://localhost:8012/v1")
    gate = SystemOrchestrator(client, escalate_threshold=0.50, retry_on_failure=True)

    async def s1_unfinished() -> AgentAttempt:
        return AgentAttempt(diff="", completed=False, exit_status="LimitsExceeded")

    async def s1_rescue(_v) -> AgentAttempt:
        return AgentAttempt(diff="rescued patch", completed=True, tokens_out=300)

    async def s2_should_not_run(_v) -> AgentAttempt:
        raise AssertionError("System 2 should not run when retry rescues S1")

    out = asyncio.run(
        gate.run_task(
            goal="rescue",
            run_system1=s1_unfinished,
            run_system2=s2_should_not_run,
            run_system1_retry=s1_rescue,
        )
    )
    assert out.selected_system == "system1"
    assert out.final_diff == "rescued patch"
    assert out.escalated is False


def test_calibrate_risk_modes_and_cli_flags(tmp_path: Path, decision_server) -> None:
    # Calibrate auto compares p_fails vs score5/blend/hybrid cleanly on synthetic records
    records = [
        # Fail item: p_fails is low (0.15) but score5 spots failure (0.4 -> risk 0.90)
        {
            "task": "fail1",
            "completed": True,
            "p_fails": 0.15,
            "score": 0.4,
            "tokens_out": 1000,
            "s1_seconds": 30.0,
            "s2_seconds": 60.0,
            "s1_resolved": False,
            "s2_resolved": True,
            "s2_usd": 1.0,
        },
        # Pass item: noisy high p_fails (0.90) & tokens invert blend/hybrid, while score5 (0.20) clears
        {
            "task": "pass1",
            "completed": True,
            "p_fails": 0.90,
            "score": 3.2,
            "tokens_out": 8000,
            "s1_seconds": 10.0,
            "s2_seconds": 50.0,
            "s1_resolved": True,
            "s2_resolved": True,
            "s2_usd": 1.0,
        },
    ]
    cal = calibrate_records(records, target_recall=1.0, risk_mode="auto")
    assert cal["selected_risk_mode"] == "score5"
    assert cal["recommended_threshold"]["cloud_usd"] == 1.0
    modes = {row["risk_mode"]: row for row in cal["risk_mode_comparison"]}
    assert set(modes) == {"p_fails", "score5", "blend", "hybrid"}
    assert modes["p_fails"]["cloud_usd"] == 2.0  # must escalate both to solve fail1

    # Render table coverage
    con = Console(record=True, width=100)
    render_calibration(cal, con)
    assert "Risk Mode Comparison" in con.export_text()

    # Real saved report CLI calibration with --risk-mode auto chooses score5 on inkling-pro136
    pro_rep = ROOT / "evals" / "results" / "orchestrator-inkling-pro136.json"
    pro_rescore = ROOT / "evals" / "results" / "rescore-pro-d3.json"
    kind, loaded = load_calibration_records(pro_rep, rescore_path=pro_rescore)
    assert kind == "report"
    assert len(loaded) == 136
    assert any(row.get("score") is not None for row in loaded)
    res = runner.invoke(
        app,
        ["calibrate", str(pro_rep), "--rescore", str(pro_rescore), "--risk-mode", "auto", "--json"],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["selected_risk_mode"] == "score5"
    assert data["recommended_threshold"]["saved_pct"] > 30.0

    # Config defaults stay backward compatible
    assert OrchestratorConfig().risk_mode == "p_fails"

    # CLI judge with --risk-mode score5
    patch_file = tmp_path / "p.diff"
    patch_file.write_text("diff --git a/f.py b/f.py\n--- a/f.py\n+++ b/f.py\n@@ -1 +1 @@\n-1\n+2\n")
    decision_server.reply(decision_payload(p_fails=0.8, score=3.8))
    judge_res = runner.invoke(
        app,
        [
            "judge",
            "--goal",
            "fix",
            "--diff",
            str(patch_file),
            "--provider",
            "vllm_systemone",
            "--risk-mode",
            "score5",
            "--threshold",
            "0.5",
            "--json",
        ],
    )
    assert judge_res.exit_code == 0, judge_res.output
    verdict_json = json.loads(judge_res.stdout)
    assert verdict_json["risk"] == pytest.approx(0.05)
    assert verdict_json["should_escalate"] is False


def test_post_patch_full_file_context_builders_and_git_modes(tmp_path: Path) -> None:
    orig = "\n".join(["def f(x):", "    return x + 1", "", "def g():", "    return 0"]) + "\n"
    diff = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,2 +1,3 @@\n"
        " def f(x):\n"
        "-    return x + 1\n"
        "+    y = x + 2\n"
        "+    return y\n"
        "diff --git a/new_mod.py b/new_mod.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/new_mod.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+def added():\n"
        "+    return 42\n"
    )
    post = build_post_patch_context_from_sources(
        diff,
        lambda p: orig if p == "app.py" else None,
        context_lines=1,
        max_context_chars=20_000,
    )
    assert "### app.py (post-patch lines" in post
    assert "y = x + 2" in post
    assert "return x + 1" not in post
    assert "### new_mod.py (post-patch lines 1-2)" in post
    assert "def added():" in post

    clipped = build_post_patch_context_from_sources(
        diff,
        lambda p: (
            ("\n".join(f"def line_{i}(): return {i}" for i in range(1, 25)) + "\n")
            if p == "app.py"
            else None
        ),
        context_lines=10,
        max_context_chars=160,
    )
    assert "[context truncated]" in clipped

    full = build_full_file_context_from_sources(
        diff,
        lambda p: {"app.py": orig, "bin.dat": "\x00\x01"}.get(p),
        max_file_chars=10_000,
        max_context_chars=20_000,
    )
    assert "### app.py (full file, 5 lines)" in full
    assert "bin.dat" not in full
    assert build_full_file_context_from_sources(diff, lambda _p: orig, max_context_chars=0) == ""

    # Git checkout integration for pre_patch, post_patch, full_file, and max_context_chars=0
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    (repo / "app.py").write_text(orig, encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    single_diff = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def f(x):\n"
        "-    return x + 1\n"
        "+    return x + 99\n"
    )
    assert build_context_from_git(single_diff, repo, max_context_chars=0) == ""
    pre_git = build_context_from_git(single_diff, repo, mode="pre_patch")
    assert "return x + 1" in pre_git
    post_git = build_context_from_git(single_diff, repo, mode="post_patch")
    assert "return x + 99" in post_git
    assert "return x + 1" not in post_git
    full_git = build_context_from_git(single_diff, repo, mode="full_file")
    assert "### app.py (full file, 5 lines)" in full_git


def test_config_budgets_runner_forwarding_and_judge_context_flags(
    tmp_path: Path, decision_server
) -> None:
    cfg = OrchestratorConfig(
        decision_provider="vllm_systemone",
        context_mode="post_patch",
        max_diff_chars=32_000,
        max_context_chars=45_000,
    )
    gate = SystemOrchestrator.from_config(cfg)
    assert isinstance(gate.decision_client, DecisionClient)
    assert gate.decision_client.max_diff_chars == 32_000
    assert gate.decision_client.max_context_chars == 45_000

    # Git repo for judge CLI & run_worktree_task tests
    repo = tmp_path / "work"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    (repo / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "mod.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    # Judge with --context-mode post_patch sends post-patch source, and --max-context-chars 0 sends diff-only
    patch = repo / "p.diff"
    patch.write_text(
        "diff --git a/mod.py b/mod.py\n"
        "--- a/mod.py\n"
        "+++ b/mod.py\n"
        "@@ -1 +1 @@\n"
        "-VALUE = 1\n"
        "+VALUE = 7\n",
        encoding="utf-8",
    )
    decision_server.reply(
        decision_payload(p_fails=0.1, score=3.9),
        decision_payload(p_fails=0.1, score=3.9),
    )
    res_post = runner.invoke(
        app,
        [
            "judge",
            "--goal",
            "update value",
            "--repo",
            str(repo),
            "--diff",
            str(patch),
            "--provider",
            "vllm_systemone",
            "--context-mode",
            "post_patch",
            "--max-context-chars",
            "45000",
        ],
    )
    assert res_post.exit_code == 0, res_post.output
    sent_post_state = decision_server.bodies[0]["state"]
    assert "### mod.py (post-patch lines" in sent_post_state
    assert "VALUE = 7" in sent_post_state

    res_diff_only = runner.invoke(
        app,
        [
            "judge",
            "--goal",
            "update value",
            "--repo",
            str(repo),
            "--diff",
            str(patch),
            "--provider",
            "vllm_systemone",
            "--max-context-chars",
            "0",
        ],
    )
    assert res_diff_only.exit_code == 0, res_diff_only.output
    sent_diff_only_state = decision_server.bodies[1]["state"]
    assert "## Source Context" not in sent_diff_only_state

    # Verify run_worktree_task forwards risk_mode="score5" and context_mode="post_patch"
    py = sys.executable
    s1_script = repo / "_s1.py"
    s1_script.write_text(
        "from pathlib import Path\nPath('mod.py').write_text('VALUE = 99\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    s2_script = repo / "_s2.py"
    s2_script.write_text(
        "from pathlib import Path\nPath('mod.py').write_text('VALUE = 100\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "_s1.py", "_s2.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "scripts"], cwd=repo, check=True, capture_output=True)

    # p_fails=0.90 (above threshold) vs score=3.8 (score5_risk=0.05, below 0.50): score5 keeps S1
    decision_server.reply(decision_payload(p_fails=0.90, score=3.8))
    client = DecisionClient(
        provider="vllm_systemone",
        base_url="http://localhost:8012/v1",
        max_context_chars=45_000,
    )
    orch = SystemOrchestrator(
        client,
        escalate_threshold=0.50,
        risk_mode="score5",
    )
    out = asyncio.run(
        run_worktree_task(
            orchestrator=orch,
            goal="update value to 99",
            repo_dir=repo,
            s1_cmd=f'"{py}" "{s1_script}"',
            s2_cmd=f'"{py}" "{s2_script}"',
            context_mode="post_patch",
            max_context_chars=45_000,
        )
    )
    assert out.selected_system == "system1"
    assert out.post_eval.risk == pytest.approx(0.05)
    assert "### mod.py (post-patch lines" in decision_server.bodies[2]["state"]
    assert "VALUE = 99" in decision_server.bodies[2]["state"]
