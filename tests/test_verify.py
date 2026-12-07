"""Offline unit tests for `s2gate.verify` and verifier integration with `SystemOrchestrator`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import FakeDecisionServer, decision_payload

from s2gate import (
    AgentAttempt,
    AttemptVerifier,
    CheckResult,
    CommandVerifier,
    DecisionClient,
    SystemOrchestrator,
    VerificationResult,
)
from s2gate.config import load_config


def _init_git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
    (repo / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "from calc import add\nassert add(2, 3) == 5, 'bad math'\n", encoding="utf-8"
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial buggy"], cwd=repo, check=True, capture_output=True)
    return repo


def _make_patch(repo: Path, filename: str, new_text: str) -> str:
    target = repo / filename
    original = target.read_text(encoding="utf-8")
    target.write_text(new_text, encoding="utf-8")
    diff = subprocess.run(
        ["git", "diff"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout
    target.write_text(original, encoding="utf-8")
    return diff


def test_command_verifier_requires_non_empty_commands() -> None:
    with pytest.raises(ValueError, match="at least one"):
        CommandVerifier([])


async def test_command_verifier_inplace_pass_fail_fast_and_no_fail_fast(tmp_path: Path) -> None:
    marker = tmp_path / "second.txt"
    ok_cmd = [sys.executable, "-c", "print('ok')"]
    fail_cmd = [sys.executable, "-c", "import sys; print('boom', file=sys.stderr); sys.exit(2)"]
    touch_cmd = [
        sys.executable,
        "-c",
        f"from pathlib import Path; Path(r'{marker}').write_text('ran')",
    ]

    v_ok = CommandVerifier([ok_cmd, touch_cmd], cwd=tmp_path)
    assert isinstance(v_ok, AttemptVerifier)
    res_ok = await v_ok.verify_attempt("fix", AgentAttempt(diff="x"))
    assert res_ok.passed is True
    assert len(res_ok.checks) == 2
    assert "2/2 checks passed" in res_ok.summary
    assert marker.read_text(encoding="utf-8") == "ran"

    marker.unlink()
    v_ff = CommandVerifier([fail_cmd, touch_cmd], cwd=tmp_path, fail_fast=True)
    res_ff = await v_ff.verify_attempt("fix", AgentAttempt(diff="x"))
    assert res_ff.passed is False
    assert len(res_ff.checks) == 1
    assert not marker.exists()
    report = res_ff.failure_report()
    assert "exit 2" in report and "boom" in report

    v_all = CommandVerifier([fail_cmd, touch_cmd], cwd=tmp_path, fail_fast=False)
    res_all = await v_all.verify_attempt("fix", AgentAttempt(diff="x"))
    assert res_all.passed is False
    assert len(res_all.checks) == 2
    assert marker.exists()


async def test_command_verifier_timeout_and_output_tail_truncation(tmp_path: Path) -> None:
    slow_cmd = f'"{sys.executable}" -c "import time; time.sleep(5)"'
    v_to = CommandVerifier([slow_cmd], cwd=tmp_path, timeout_seconds=0.2)
    res = await v_to.verify_attempt("fix", AgentAttempt(diff="x"))
    assert res.passed is False
    assert res.checks[0].timed_out is True
    assert "timed out" in res.summary
    assert "TIMEOUT" in res.failure_report()

    noisy_cmd = [sys.executable, "-c", "print('A' * 300)"]
    v_tail = CommandVerifier([noisy_cmd], cwd=tmp_path, max_output_chars=80)
    res_tail = await v_tail.verify_attempt("fix", AgentAttempt(diff="x"))
    assert res_tail.passed is True
    assert res_tail.checks[0].stdout.startswith("[truncated]\n")
    assert len(res_tail.checks[0].stdout) <= 80


async def test_command_verifier_for_git_patch_isolates_and_cleans_worktree(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path)
    good_diff = _make_patch(repo, "calc.py", "def add(a: int, b: int) -> int:\n    return a + b\n")
    bad_diff = _make_patch(repo, "calc.py", "def add(a: int, b: int) -> int:\n    return a * b\n")

    verifier = CommandVerifier.for_git_patch(repo, [[sys.executable, "test_calc.py"]])
    ok = await verifier.verify_attempt("fix add", AgentAttempt(diff=good_diff))
    assert ok.passed is True

    fail = await verifier.verify_attempt("fix add", AgentAttempt(diff=bad_diff))
    assert fail.passed is False
    assert "bad math" in fail.failure_report()

    no_apply = await verifier.verify_attempt(
        "fix add", AgentAttempt(diff="diff --git a/missing.py b/missing.py\n@@ -1 +1 @@\n-foo\n+bar\n")
    )
    assert no_apply.passed is False
    assert "patch did not apply cleanly" in no_apply.error

    empty = await verifier.verify_attempt("fix add", AgentAttempt(diff="  \n"))
    assert empty.passed is False
    assert "empty diff" in empty.error

    wt_list = subprocess.run(
        ["git", "worktree", "list", "--porcelain"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout
    assert wt_list.count("worktree ") == 1


async def test_orchestrator_verification_gate_flows(
    decision_server: FakeDecisionServer, tmp_path: Path
) -> None:
    repo = _init_git_repo(tmp_path)
    good_diff = _make_patch(repo, "calc.py", "def add(a: int, b: int) -> int:\n    return a + b\n")
    bad_diff = _make_patch(repo, "calc.py", "def add(a: int, b: int) -> int:\n    return a * b\n")
    verifier = CommandVerifier.for_git_patch(repo, [[sys.executable, "test_calc.py"]])
    client = DecisionClient(provider="vllm_systemone", base_url="http://127.0.0.1:8012/v1")

    seen_events: list[dict] = []
    # 1. Failing local check escalates immediately with 0 decision calls and carries handoff report.
    gate_continue = SystemOrchestrator(
        client, verifier=verifier, on_checks_pass="continue", on_event=seen_events.append
    )

    async def run_s2(verdict) -> AgentAttempt:
        assert "bad math" in verdict.handoff_summary()
        return AgentAttempt(diff=good_diff, usd=0.4)

    async def s1_bad() -> AgentAttempt:
        return AgentAttempt(diff=bad_diff, steps=3, tokens_out=400)

    async def s1_good() -> AgentAttempt:
        return AgentAttempt(diff=good_diff, steps=3, tokens_out=400)

    out_fail = await gate_continue.run_task(
        goal="Fix add",
        run_system1=s1_bad,
        run_system2=run_s2,
    )
    assert out_fail.selected_system == "system2"
    assert out_fail.post_eval.decided_by == "check_failed"
    assert out_fail.post_eval.verification is not None
    assert out_fail.post_eval.verification.passed is False
    assert decision_server.requests == []
    verify_events = [e for e in seen_events if e["event_type"] == "orchestrator_verify_done"]
    assert len(verify_events) == 1 and verify_events[0]["payload"]["passed"] is False

    # 2. Passing check with on_checks_pass="continue" asks decision model and keeps verification.
    decision_server.reply(decision_payload(p_fails=0.10))
    out_pass_cont = await gate_continue.run_task(
        goal="Fix add",
        run_system1=s1_good,
        run_system2=run_s2,
    )
    assert out_pass_cont.selected_system == "system1"
    assert out_pass_cont.post_eval.decided_by == "decision_model"
    assert out_pass_cont.post_eval.verification is not None
    assert out_pass_cont.post_eval.verification.passed is True
    assert len(decision_server.requests) == 1

    # 3. Passing check with on_checks_pass="accept" skips decision model completely.
    gate_accept = SystemOrchestrator(client, verifier=verifier, on_checks_pass="accept")
    out_accept = await gate_accept.run_task(
        goal="Fix add",
        run_system1=s1_good,
        run_system2=run_s2,
    )
    assert out_accept.selected_system == "system1"
    assert out_accept.post_eval.decided_by == "checks_passed"
    assert len(decision_server.requests) == 1


async def test_orchestrator_custom_verifier_callable(decision_server: FakeDecisionServer) -> None:
    async def bool_verifier(_goal: str, attempt: AgentAttempt) -> bool:
        return "good" in attempt.diff

    async def _good() -> AgentAttempt:
        return AgentAttempt(diff="good")

    async def _any() -> AgentAttempt:
        return AgentAttempt(diff="anything")

    async def _s2_plain(_v) -> AgentAttempt:
        return AgentAttempt(diff="s2")

    async def _s2_fixed(_v) -> AgentAttempt:
        return AgentAttempt(diff="fixed")

    gate = SystemOrchestrator(
        DecisionClient(provider="vllm_systemone"),
        verifier=bool_verifier,
        on_checks_pass="accept",
    )
    ok = await gate.run_task(
        goal="Task",
        run_system1=_good,
        run_system2=_s2_plain,
    )
    assert ok.selected_system == "system1" and ok.post_eval.decided_by == "checks_passed"

    async def rich_verifier(_goal: str, _attempt: AgentAttempt) -> VerificationResult:
        return VerificationResult(
            passed=False,
            checks=[CheckResult(command="ruff", returncode=1, passed=False, stdout="E501")],
            summary="ruff failed",
        )

    gate_rich = SystemOrchestrator(None, verifier=rich_verifier)
    esc = await gate_rich.run_task(
        goal="Task",
        run_system1=_any,
        run_system2=_s2_fixed,
    )
    assert esc.escalated is True and esc.post_eval.decided_by == "check_failed"
    assert "E501" in esc.post_eval.handoff_summary()
    assert decision_server.requests == []


def test_verify_commands_config_respects_trusted_workspaces(tmp_path: Path) -> None:
    global_cfg = tmp_path / "global.toml"
    trusted_repo = tmp_path / "trusted"
    untrusted_repo = tmp_path / "untrusted"
    trusted_repo.mkdir()
    untrusted_repo.mkdir()

    global_cfg.write_text(
        f'trusted_workspaces = ["{trusted_repo.as_posix()}"]\n'
        '[orchestrator]\ndecision_provider = "none"\n',
        encoding="utf-8",
    )
    repo_toml = (
        '[orchestrator]\nverify_commands = ["pytest -q"]\non_checks_pass = "accept"\n'
    )
    (trusted_repo / ".s2gate.toml").write_text(repo_toml, encoding="utf-8")
    (untrusted_repo / ".s2gate.toml").write_text(repo_toml, encoding="utf-8")

    cfg_untrusted = load_config(workspace=untrusted_repo, config_path=global_cfg).orchestrator
    assert cfg_untrusted.verify_commands == []
    assert SystemOrchestrator.from_config(cfg_untrusted, workspace=untrusted_repo).verifier is None

    cfg_trusted = load_config(workspace=trusted_repo, config_path=global_cfg).orchestrator
    assert cfg_trusted.verify_commands == ["pytest -q"]
    gate = SystemOrchestrator.from_config(cfg_trusted, workspace=trusted_repo)
    assert isinstance(gate.verifier, CommandVerifier)
    assert gate.verifier.commands == ["pytest -q"]
    assert gate.on_checks_pass == "accept"
    assert json.loads(gate.verifier.cwd.as_posix().__repr__().replace("'", '"')) == trusted_repo.resolve().as_posix()
