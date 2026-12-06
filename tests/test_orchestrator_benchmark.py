"""Offline unit tests for `evals.benchmark_orchestrator` metrics and model config."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def bo(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from evals import benchmark_orchestrator

    return benchmark_orchestrator


def test_auroc_exact_cases(bo) -> None:
    assert bo.auroc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == pytest.approx(1.0)
    assert bo.auroc([0.1, 0.2, 0.8, 0.9], [True, True, False, False]) == pytest.approx(0.0)
    assert bo.auroc([0.5, 0.5, 0.5], [True, False, False]) == pytest.approx(0.5)
    assert bo.auroc([0.1, 0.9], [True, True]) is None


def test_make_local_model_config(bo, monkeypatch) -> None:
    captured: dict = {}

    class FakeLitellmModel:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    cfg_mod = types.ModuleType("minisweagent.config")
    cfg_mod.builtin_config_dir = Path("/fake")
    cfg_mod.get_config_from_spec = lambda _path: {"model": {"model_name": "orig", "temperature": 0.0}}
    models_mod = types.ModuleType("minisweagent.models.litellm_model")
    models_mod.LitellmModel = FakeLitellmModel

    monkeypatch.setitem(sys.modules, "minisweagent", types.ModuleType("minisweagent"))
    monkeypatch.setitem(sys.modules, "minisweagent.config", cfg_mod)
    monkeypatch.setitem(sys.modules, "minisweagent.models", types.ModuleType("minisweagent.models"))
    monkeypatch.setitem(sys.modules, "minisweagent.models.litellm_model", models_mod)

    base_cfg, _model = bo.make_local_model("http://127.0.0.1:8011/v1/")
    assert "model" in base_cfg
    assert captured["model_name"] == "openai/inkling-2-mini"
    assert captured["cost_tracking"] == "ignore_errors"
    assert captured["model_kwargs"]["api_base"] == "http://127.0.0.1:8011/v1"
    assert captured["model_kwargs"]["extra_body"] == {"reasoning_effort": "low"}


def test_agent_containers_start_without_network_by_default(bo) -> None:
    assert bo.agent_environment(None)["run_args"] == ["--rm", "--network", "none"]

    kept = bo.agent_environment({"run_args": ["--rm", "--memory", "8g"]})
    assert kept["run_args"] == ["--rm", "--memory", "8g", "--network", "none"]
    assert kept["executable"] == "podman"


def test_agent_network_is_left_alone_when_allowed(bo) -> None:
    assert "run_args" not in bo.agent_environment({"run_args": ["--rm"]}, allow_network=True)


def _fake_agent_framework(monkeypatch, seen: dict) -> None:
    """Stand in for mini-swe-agent and record the container settings it is given."""

    class FakeAgent:
        messages: list = []

        def __init__(self, _model, _env, **kwargs) -> None:
            seen["agent"] = kwargs

        def run(self, _task: str) -> dict:
            return {"exit_status": "Submitted", "submission": "diff"}

    def get_sb_environment(cfg: dict, _instance: dict):
        seen["environment"] = cfg["environment"]
        return types.SimpleNamespace(container_id=None)

    def recursive_merge(base: dict, over: dict) -> dict:
        merged = dict(base)
        for key, value in over.items():
            both_dicts = isinstance(value, dict) and isinstance(merged.get(key), dict)
            merged[key] = recursive_merge(merged[key], value) if both_dicts else value
        return merged

    modules = {
        "minisweagent": {},
        "minisweagent.agents": {},
        "minisweagent.agents.default": {"DefaultAgent": FakeAgent},
        "minisweagent.run": {},
        "minisweagent.run.benchmarks": {},
        "minisweagent.run.benchmarks.swebench": {"get_sb_environment": get_sb_environment},
        "minisweagent.utils": {},
        "minisweagent.utils.serialize": {"recursive_merge": recursive_merge},
    }
    for name, members in modules.items():
        module = types.ModuleType(name)
        for attr, value in members.items():
            setattr(module, attr, value)
        monkeypatch.setitem(sys.modules, name, module)


@pytest.mark.parametrize(
    ("allow_network", "expected_run_args"),
    [(False, ["--rm", "--network", "none"]), (True, ["--rm"])],
)
def test_run_agent_hands_the_network_setting_to_the_container(
    bo, monkeypatch, allow_network: bool, expected_run_args: list[str]
) -> None:
    seen: dict = {}
    _fake_agent_framework(monkeypatch, seen)
    base_cfg = {"agent": {}, "environment": {"cwd": "/testbed", "run_args": ["--rm"]}}

    result, _messages, _seconds = bo._run_agent(
        {"instance_id": "repo__repo-1", "problem_statement": "fix it"},
        "docker.io/example/image:latest",
        base_cfg=base_cfg,
        model=object(),
        step_limit=5,
        cost_limit=0.0,
        wall_time_limit=60,
        allow_network=allow_network,
    )

    assert result["exit_status"] == "Submitted"
    assert seen["environment"]["run_args"] == expected_run_args
    assert seen["environment"]["cwd"] == "/testbed"
    assert seen["environment"]["executable"] == "podman"


def _make_item(
    task: str,
    *,
    diff: str = "<15 min fix",
    pre_s2: float,
    diff_score: float,
    s1_exit: str,
    s1_chars: int,
    s1_resolved: bool,
    s1_tok_out: int = 1200,
    s1_sec: float = 20.0,
    post_fails: float,
    post_s2: float,
    post_score: float,
    s2_resolved: bool,
    s2_usd: float = 0.5,
    s2_sec: float = 60.0,
) -> dict:
    return {
        "task": task,
        "difficulty": diff,
        "pre_route": {
            "p_system2": pre_s2,
            "choice": "system2" if pre_s2 >= 0.5 else "system1",
            "confidence": abs(pre_s2 - 0.5) * 2.0,
            "difficulty_score": diff_score,
            "seconds": 0.3,
            "usage": {"input_tokens": 500, "output_tokens": 2},
        },
        "system1": {
            "exit_status": s1_exit,
            "patch_chars": s1_chars,
            "calls": 10,
            "tokens_out": s1_tok_out,
            "seconds": s1_sec,
            "usd": 0.0,
            "resolved": s1_resolved,
        },
        "post_eval": {
            "p_fails": post_fails,
            "p_system2": post_s2,
            "score": post_score,
            "should_escalate": post_fails >= 0.5,
            "seconds": 0.4,
            "usage": {"input_tokens": 1000, "output_tokens": 3},
        },
        "system2": {
            "exit_status": "Submitted",
            "patch_chars": 200,
            "calls": 15,
            "seconds": s2_sec,
            "usd": s2_usd,
            "litellm_usd": s2_usd,
            "resolved": s2_resolved,
        },
    }


def test_summarize_orchestrator_policies_and_controls(bo) -> None:
    items = [
        # t1: Easy, pre=0.1 -> S1 resolves, post accepts
        _make_item(
            "t1",
            pre_s2=0.1,
            diff_score=1.0,
            s1_exit="Submitted",
            s1_chars=100,
            s1_resolved=True,
            post_fails=0.2,
            post_s2=0.2,
            post_score=3.5,
            s2_resolved=True,
            s2_usd=0.4,
        ),
        # t2: Medium, pre=0.4 -> S1 submits wrong patch, post escalates -> S2 resolves
        _make_item(
            "t2",
            diff="15 min - 1 hour",
            pre_s2=0.4,
            diff_score=2.0,
            s1_exit="Submitted",
            s1_chars=120,
            s1_resolved=False,
            post_fails=0.8,
            post_s2=0.75,
            post_score=1.0,
            s2_resolved=True,
            s2_usd=0.6,
        ),
        # t3: Hard, pre=0.9 -> hybrid/pre_route send direct to S2 (skipping S1!), S1 incomplete -> S2 resolves
        _make_item(
            "t3",
            diff="1-4 hours",
            pre_s2=0.9,
            diff_score=4.0,
            s1_exit="LimitsExceeded",
            s1_chars=0,
            s1_resolved=False,
            s1_tok_out=8000,
            s1_sec=100.0,
            post_fails=1.0,
            post_s2=1.0,
            post_score=0.0,
            s2_resolved=True,
            s2_usd=0.8,
        ),
        # t4: S1 resolves ONLY, S2 fails; low p_fails despite high p_system2 -> accepted by p_fails gate
        _make_item(
            "t4",
            pre_s2=0.2,
            diff_score=1.5,
            s1_exit="Submitted",
            s1_chars=90,
            s1_resolved=True,
            s1_tok_out=1500,
            post_fails=0.3,
            post_s2=0.85,
            post_score=3.2,
            s2_resolved=False,
            s2_usd=0.5,
        ),
        # t5: Infrastructure error excluded cleanly
        {"task": "t5", "error": "podman pull failed"},
    ]

    # Give t2 high System 1 token count (>4500) so fluency_only also catches it without Decision API
    items[1]["system1"]["tokens_out"] = 6200
    summary = bo.summarize_orchestrator(items)
    assert summary["tasks"] == 4
    assert summary["errors"] == 1
    assert summary["system1_only"]["resolved"] == 2
    assert summary["system1_only"]["submitted"] == 3
    assert summary["system1_only"]["incomplete"] == 1
    assert summary["system2_only"]["resolved"] == 3
    assert summary["system2_only"]["usd"] == pytest.approx(2.3)
    assert summary["complementarity"] == {
        "both": 1,
        "s1_only": 1,
        "s2_only": 2,
        "neither": 0,
        "union": 4,
    }

    auto_only = summary["policies"]["auto_escalate_only"]
    assert auto_only["resolved"] == 3
    assert auto_only["s2_calls"] == 1
    assert auto_only["s2_usd"] == pytest.approx(0.8)
    assert auto_only["decision_tokens_in"] == 0

    pre = summary["policies"]["pre_route_default"]
    assert pre["resolved"] == 3  # t1(T), t2(F from s1), t3(T direct s2), t4(T)
    assert pre["s2_direct"] == 1
    assert pre["s2_escalated"] == 0
    assert pre["decision_tokens_in"] == 4 * 500

    flu = summary["policies"]["fluency_only"]
    assert flu["resolved"] == 4
    assert flu["s2_calls"] == 2
    assert flu["decision_tokens_in"] == 0
    assert flu["max_system1_output_tokens"] == 4500

    cas = summary["policies"]["cascade_pfails"]
    assert cas["resolved"] == 4
    assert cas["s2_direct"] == 0
    assert cas["s2_escalated"] == 2  # t2 + t3 (t4 accepted because p_fails=0.3 < 0.5)
    assert cas["s2_usd"] == pytest.approx(1.4)
    # Random expected at f=2/4=0.5: 0.5*2 + 0.5*3 = 2.5
    assert cas["random_expected_resolved"] == pytest.approx(2.5)
    assert cas["delta_vs_random"] == pytest.approx(1.5)
    # Random above auto: t3 auto-escalated (resolved=1); among submitted [t1, t2, t4], k-m = 1 random S2 call:
    # r1_sub = 2, r2_sub = 2 -> E = 1 + (2/3)*2 + (1/3)*2 = 3.0
    assert cas["random_above_auto_resolved"] == pytest.approx(3.0)

    fdec = summary["policies"]["fluency_plus_decision"]
    assert fdec["resolved"] == 4
    assert fdec["s2_calls"] == 2  # t2 skipped Decision HTTP via fluency gate!
    assert fdec["decision_tokens_in"] == 2 * 1000  # only t1 and t4 queried DecisionClient

    hyb = summary["policies"]["hybrid_default"]
    assert hyb["resolved"] == 4
    assert hyb["s2_direct"] == 1  # t3 skipped S1 directly!
    assert hyb["s2_escalated"] == 1  # t2
    # Hybrid skips S1 on t3, saving t3's 100s S1 wall time compared to cascade!
    assert hyb["wall_seconds_total"] < cas["wall_seconds_total"]
    assert summary["diagnostics"]["pre_route_p_system2_auroc_s1_fails"] == pytest.approx(1.0)
    assert summary["diagnostics"]["s1_tokens_out_auroc_s1_fails"] == pytest.approx(1.0)


def test_a_cloud_attempt_without_a_patch_counts_as_paid_and_unsolved(bo) -> None:
    """The gate raises on such an attempt; the replay still books its cost and its time."""
    kept = _make_item(
        "kept", pre_s2=0.1, diff_score=1.0, s1_exit="Submitted", s1_chars=80, s1_resolved=True,
        post_fails=0.1, post_s2=0.1, post_score=4.0, s2_resolved=True,
    )
    empty = _make_item(
        "empty", pre_s2=0.1, diff_score=1.0, s1_exit="Submitted", s1_chars=80, s1_resolved=True,
        post_fails=0.9, post_s2=0.9, post_score=1.0, s2_resolved=False, s2_usd=0.7, s2_sec=50.0,
    )
    empty["system2"] |= {"patch_chars": 0, "exit_status": "LimitsExceeded"}

    row = bo.evaluate_policy([kept, empty], policy="cascade", escalate_threshold=0.6)

    assert (row["s1_accepted"], row["s2_escalated"], row["resolved"]) == (1, 1, 1)
    assert row["s2_usd"] == 0.7
    assert row["decision_tokens_in"] == 2000
    assert row["wall_seconds_total"] == pytest.approx(20.0 + 0.4 + 20.0 + 50.0 + 0.4)


def test_standalone_benchmark_helpers(bo) -> None:
    rows = [{"instance_id": f"repo__proj-{i}"} for i in range(6)]
    assert [r["instance_id"] for r in bo.task_order(rows)] == [
        r["instance_id"] for r in bo.task_order(list(reversed(rows)))
    ]
    assert bo.usd_for("claude-opus-5-5", 250_000, 50_000) == pytest.approx(2.0)
    assert bo.mcnemar_exact_p(0, 0) == 1.0
    assert bo.mcnemar_exact_p(8, 0) < 0.01
    msgs = [
        {"role": "assistant", "extra": {"cost": 0.12, "response": {"usage": {"prompt_tokens": 1000, "completion_tokens": 200}}}},
        {"role": "assistant", "extra": {"cost": 0.08, "response": {"usage": {"prompt_tokens": 500, "completion_tokens": 100}}}},
    ]
    assert bo.chat_usage(msgs) == (2, 1500, 300, 0.2)


def test_saved_reports_resummarize_to_the_published_figures(bo) -> None:
    """The committed summaries are what the current code computes from the committed records.

    This guards the published numbers: a change to the gate that alters any saved summary
    (solve counts, cloud spend, token totals, wall time) fails here.
    """
    reports = sorted((ROOT / "evals" / "results").glob("orchestrator-*.json"))
    assert len(reports) == 14  # 6 offline Verified, 6 earlier Verified, and 2 offline SWE-bench Pro
    for path in reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        recomputed = json.loads(json.dumps(bo.summarize_orchestrator(report["items"])))
        assert recomputed == report["summary"], path.name


def _evaluate_one_task(bo, monkeypatch, tmp_path: Path, *, local_run: dict, decision_client) -> dict:
    """Run `evaluate_task` with the agent, the grader and the cloud baseline faked."""

    class FakeSpec:
        image = "swebench/fake:latest"

    utils_mod = types.ModuleType("swebench.harness.utils")
    utils_mod.make_test_spec = lambda _inst: FakeSpec()
    monkeypatch.setitem(sys.modules, "swebench", types.ModuleType("swebench"))
    monkeypatch.setitem(sys.modules, "swebench.harness", types.ModuleType("swebench.harness"))
    monkeypatch.setitem(sys.modules, "swebench.harness.utils", utils_mod)

    monkeypatch.setattr(bo, "ensure_image", lambda _img: None)
    monkeypatch.setattr(bo, "run_agent_local", lambda *_a, **_kw: dict(local_run))
    monkeypatch.setattr(bo, "grade_patch", lambda *_a, **_kw: {"applied": True, "resolved": True})
    monkeypatch.setattr(bo, "extract_pre_patch_context", lambda *_a, **_kw: "1: old")
    monkeypatch.setattr(
        bo,
        "run_agent_system2",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("System 2 should be reused")),
    )

    baseline = {
        "pre_route": {"p_system2": 0.42, "choice": "system1", "confidence": 0.16, "seconds": 0.2, "usage": {}},
        "system2": {"exit_status": "Submitted", "resolved": True, "usd": 0.35, "tokens_in": 5000, "tokens_out": 200},
    }
    row = bo.evaluate_task(
        {"instance_id": "repo__pkg-1", "problem_statement": "Fix bug", "difficulty": "<15 min fix"},
        preexisting_images={"docker.io/swebench/fake:latest"},
        work_root=tmp_path,
        decision_client=decision_client,
        s1_base="http://127.0.0.1:8011/v1",
        s1_key="local",
        s1_model="openai/qwen4-35b-a3b",
        s1_reasoning_effort="low",
        s1_steps=50,
        s1_wall_time=450,
        anth_base="https://foundry.invalid",
        anth_key="",
        s2_steps=50,
        s2_cost_limit=2.0,
        s2_wall_time=600,
        baseline_item=baseline,
    )
    assert row["pre_route"] == baseline["pre_route"]
    assert row["system2"] == baseline["system2"]
    return row


def test_evaluate_task_reuses_baseline_and_scores_a_finished_attempt(bo, monkeypatch, tmp_path: Path) -> None:
    from s2gate.backends.decision import AttemptScore

    calls: list[dict] = []

    class FakeDecisionClient:
        async def route_task(self, *_a, **_kw):
            raise AssertionError("pre_route should be reused")

        async def score_attempt(self, goal, diff, context="", *, steps=0) -> AttemptScore:
            calls.append({"goal": goal, "diff": diff, "context": context, "steps": steps})
            return AttemptScore(
                p_fails=0.18,
                p_system2=0.22,
                score=3.8,
                usage={"input_tokens": 900, "output_tokens": 3},
                seconds=0.4,
            )

    row = _evaluate_one_task(
        bo,
        monkeypatch,
        tmp_path,
        local_run={
            "exit_status": "Submitted",
            "error": "",
            "submission": "diff --git a/a.py b/a.py\n+x=1\n",
            "patch_chars": 30,
            "calls": 4,
            "tokens_in": 1000,
            "tokens_out": 500,
            "usd": 0.0,
            "seconds": 12.5,
        },
        decision_client=FakeDecisionClient(),
    )
    assert calls == [
        {"goal": "Fix bug", "diff": "diff --git a/a.py b/a.py\n+x=1\n", "context": "1: old", "steps": 4}
    ]
    assert row["system1"]["resolved"] is True
    assert row["post_eval"] == {
        "p_fails": 0.18,
        "p_system2": 0.22,
        "score": 3.8,
        "should_escalate": False,
        "reason": "accept System 1 (p_fails=0.18 < 0.50, p_system2=0.22)",
        "auto_escalated": False,
        "seconds": 0.4,
        "usage": {"input_tokens": 900, "output_tokens": 3},
    }


def test_evaluate_task_does_not_score_an_unfinished_attempt(bo, monkeypatch, tmp_path: Path) -> None:
    class NeverAsked:
        async def route_task(self, *_a, **_kw):
            raise AssertionError("pre_route should be reused")

        async def score_attempt(self, *_a, **_kw):
            raise AssertionError("an unfinished attempt is escalated without a decision call")

    row = _evaluate_one_task(
        bo,
        monkeypatch,
        tmp_path,
        local_run={
            "exit_status": "LimitsExceeded",
            "error": "",
            "submission": "",
            "patch_chars": 0,
            "calls": 50,
            "tokens_in": 9000,
            "tokens_out": 7000,
            "usd": 0.0,
            "seconds": 450.0,
        },
        decision_client=NeverAsked(),
    )
    assert row["post_eval"]["auto_escalated"] is True
    assert row["post_eval"]["p_fails"] == 1.0
    assert row["post_eval"]["should_escalate"] is True
    assert row["post_eval"]["usage"] == {"input_tokens": 0, "output_tokens": 0}
    assert "LimitsExceeded" in row["post_eval"]["reason"]


PRO_TASK = "instance_org__repo-0a1b2c-v9f8e7d"


def _pro_task_folder(root: Path, name: str = PRO_TASK, *, with_tests: bool = True) -> Path:
    folder = root / name
    (folder / "tests").mkdir(parents=True)
    (folder / "instruction.md").write_text("A repository is in `/app`. Fix the parser.\n", encoding="utf-8")
    (folder / "task.toml").write_text('[metadata]\ndifficulty = "medium"\n', encoding="utf-8")
    if with_tests:
        (folder / "tests" / "test.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    return folder


def test_pro_tasks_are_read_from_task_folders(bo, tmp_path: Path) -> None:
    folder = _pro_task_folder(tmp_path)
    _pro_task_folder(tmp_path, "instance_org__repo-no-verifier", with_tests=False)
    (tmp_path / "README.md").write_text("not a task", encoding="utf-8")

    rows = bo.load_pro_tasks(tmp_path)
    assert rows == [
        {
            "instance_id": PRO_TASK,
            "problem_statement": "A repository is in `/app`. Fix the parser.\n",
            "difficulty": "medium",
            "pro_task_dir": str(folder.resolve()),
        }
    ]
    assert bo.pro_task_image("s2gate-pro/v2", PRO_TASK) == f"s2gate-pro/v2:{PRO_TASK}"


def test_an_image_name_without_a_registry_is_never_pulled(bo, monkeypatch) -> None:
    """Docker would look a bare name up on Docker Hub, where anyone may own it."""
    pulls: list[str] = []

    def fake_sh(*cmd: str, timeout: int = 0):
        if "pull" in cmd:
            pulls.append(cmd[-1])
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(bo, "_sh", fake_sh)
    with pytest.raises(RuntimeError, match="names no registry"):
        bo.ensure_image(f"s2gate-pro/v2:{PRO_TASK}")
    assert pulls == []

    bo.ensure_image(f"ghcr.io/scaleapi/swe-bench_pro-v2:{PRO_TASK}")
    bo.ensure_image("docker.io/swebench/sweb.eval.x86_64.repo:latest")
    assert pulls == [
        f"ghcr.io/scaleapi/swe-bench_pro-v2:{PRO_TASK}",
        "docker.io/swebench/sweb.eval.x86_64.repo:latest",
    ]


@pytest.mark.parametrize(
    ("verifier_output", "expected"),
    [
        ("tests ran\ns2gate-test-exit=0\ns2gate-reward=1\n", {"applied": True, "resolved": True}),
        ("tests ran\ns2gate-test-exit=1\ns2gate-reward=0\n", {"applied": True, "resolved": False}),
        ("error: patch failed: a.py:3\ns2gate-patch-did-not-apply\n", {"applied": False, "resolved": False}),
        ("bash: /tests/test.sh: No such file\ns2gate-reward=missing\n", {"applied": False, "resolved": None}),
    ],
)
def test_a_pro_patch_is_graded_by_the_tasks_own_verifier_without_network(
    bo, monkeypatch, tmp_path: Path, verifier_output: str, expected: dict
) -> None:
    folder = _pro_task_folder(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    commands: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        commands.append(list(cmd))
        return types.SimpleNamespace(returncode=0, stdout=verifier_output)

    monkeypatch.setattr(bo, "_sh", lambda *_cmd, **_kw: types.SimpleNamespace(returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(bo.subprocess, "run", fake_run)

    graded = bo.grade_pro_patch(folder, "s2gate-pro/v2:x", "diff --git a/a.py b/a.py\n", work, "tag-s1")
    assert {key: graded[key] for key in ("applied", "resolved")} == expected

    (cmd,) = commands
    assert cmd[:2] == ["podman", "run"]
    assert cmd[cmd.index("--network") + 1] == "none"
    assert f"{(folder / 'tests').resolve()}:/tests:ro" in cmd
    assert f"{(work / 'tag-s1.diff').resolve()}:/solution/patch.diff:ro" in cmd
    assert cmd[-4:-1] == ["s2gate-pro/v2:x", "bash", "-c"]
    assert "bash /tests/test.sh" in cmd[-1]
    assert (work / "tag-s1-test-output.txt").read_text(encoding="utf-8") == verifier_output


def test_an_empty_pro_patch_is_not_run_unless_the_image_is_being_checked(
    bo, monkeypatch, tmp_path: Path
) -> None:
    folder = _pro_task_folder(tmp_path)
    commands: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        commands.append(list(cmd))
        return types.SimpleNamespace(returncode=0, stdout="s2gate-reward=0\n")

    monkeypatch.setattr(bo, "_sh", lambda *_cmd, **_kw: types.SimpleNamespace(returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(bo.subprocess, "run", fake_run)

    assert bo.grade_pro_patch(folder, "img:x", "  \n", tmp_path, "t") == {"applied": False, "resolved": False}
    assert commands == []

    unchanged = bo.grade_pro_patch(folder, "img:x", "", tmp_path, "t", require_patch=False)
    assert unchanged == {"applied": False, "resolved": False}
    assert not any(part.endswith(":/solution/patch.diff:ro") for part in commands[0])


def test_run_agent_works_in_the_pro_repository_folder(bo, monkeypatch) -> None:
    seen: dict = {}
    _fake_agent_framework(monkeypatch, seen)
    base_cfg = {
        "agent": {"instance_template": "The code is in /testbed. Work in /testbed.", "step_limit": 250},
        "environment": {"cwd": "/testbed", "run_args": ["--rm"]},
    }

    bo._run_agent(
        {"instance_id": PRO_TASK, "problem_statement": "fix it"},
        f"s2gate-pro/v2:{PRO_TASK}",
        base_cfg=base_cfg,
        model=object(),
        step_limit=5,
        cost_limit=0.0,
        wall_time_limit=60,
        workdir="/app",
    )

    assert seen["environment"]["cwd"] == "/app"
    assert seen["environment"]["run_args"] == ["--rm", "--network", "none"]
    assert seen["agent"]["instance_template"] == "The code is in /app. Work in /app."
    assert seen["agent"]["step_limit"] == 5


def test_evaluate_task_runs_a_pro_task_in_its_image_and_grades_it_with_its_verifier(
    bo, monkeypatch, tmp_path: Path
) -> None:
    from s2gate.backends.decision import AttemptScore

    folder = _pro_task_folder(tmp_path / "tasks")
    (instance,) = bo.load_pro_tasks(tmp_path / "tasks")
    image = f"local-pro/v2:{PRO_TASK}"
    seen: dict = {"graded": []}

    def run_local(_instance, used_image, **kwargs):
        seen["local"] = (used_image, kwargs["workdir"])
        return {
            "exit_status": "Submitted", "error": "", "submission": "diff --git a/a.py b/a.py\n+x=1\n",
            "patch_chars": 30, "calls": 4, "tokens_in": 1000, "tokens_out": 500, "usd": 0.0, "seconds": 12.5,
        }

    def grade_pro(task_dir, used_image, diff, _work, tag, **_kw):
        seen["graded"].append((task_dir, used_image, bool(diff), tag[-3:]))
        return {"applied": True, "resolved": True}

    def context(used_image, _diff, *, tag, workdir):
        seen["context"] = (used_image, workdir)
        return "1: old"

    class Scorer:
        async def score_attempt(self, goal, *_a, **_kw) -> AttemptScore:
            seen["goal"] = goal
            return AttemptScore(p_fails=0.2, p_system2=0.2, score=3.0)

    monkeypatch.setattr(bo, "ensure_image", lambda used_image: seen.setdefault("ensured", used_image))
    monkeypatch.setattr(bo, "run_agent_local", run_local)
    monkeypatch.setattr(bo, "grade_pro_patch", grade_pro)
    monkeypatch.setattr(
        bo, "grade_patch", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("SWE-bench Verified grader"))
    )
    monkeypatch.setattr(bo, "extract_pre_patch_context", context)

    row = bo.evaluate_task(
        instance,
        preexisting_images={image},
        work_root=tmp_path / "out",
        decision_client=Scorer(),
        s1_base="http://127.0.0.1:8011/v1",
        s1_key="local",
        s1_model="openai/qwen4-35b-a3b",
        s1_reasoning_effort="low",
        s1_steps=50,
        s1_wall_time=450,
        anth_base="https://foundry.invalid",
        anth_key="",
        s2_steps=250,
        s2_cost_limit=3.0,
        s2_wall_time=3000,
        baseline_item={"pre_route": {"p_system2": 0.4}, "system2": {"resolved": True, "usd": 1.5}},
        pro_image_repo="local-pro/v2",
    )

    assert seen["ensured"] == image
    assert seen["local"] == (image, "/app")
    assert seen["context"] == (image, "/app")
    assert seen["graded"] == [(folder.resolve(), image, True, "-s1")]
    assert seen["goal"] == "A repository is in `/app`. Fix the parser.\n"
    assert row["task"] == PRO_TASK and row["difficulty"] == "medium"
    assert row["system1"]["resolved"] is True
