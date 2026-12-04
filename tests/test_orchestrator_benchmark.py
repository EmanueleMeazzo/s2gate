"""Offline unit tests for `evals.benchmark_orchestrator` metrics and model config."""

from __future__ import annotations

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


def test_evaluate_task_reuses_baseline_pre_route_and_system2(bo, monkeypatch, tmp_path: Path) -> None:
    from s2gate.backends.decision import AttemptEvaluation

    class FakeSpec:
        image = "swebench/fake:latest"

    utils_mod = types.ModuleType("swebench.harness.utils")
    utils_mod.make_test_spec = lambda _inst: FakeSpec()
    monkeypatch.setitem(sys.modules, "swebench", types.ModuleType("swebench"))
    monkeypatch.setitem(sys.modules, "swebench.harness", types.ModuleType("swebench.harness"))
    monkeypatch.setitem(sys.modules, "swebench.harness.utils", utils_mod)

    monkeypatch.setattr(bo, "ensure_image", lambda _img: None)
    monkeypatch.setattr(
        bo,
        "run_agent_local",
        lambda *_a, **_kw: {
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
    )
    monkeypatch.setattr(bo, "grade_patch", lambda *_a, **_kw: {"applied": True, "resolved": True})
    monkeypatch.setattr(bo, "extract_pre_patch_context", lambda *_a, **_kw: "1: old")
    monkeypatch.setattr(
        bo,
        "run_agent_system2",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("System 2 should be reused")),
    )

    class FakeDecisionClient:
        async def route_task(self, *_a, **_kw):
            raise AssertionError("pre_route should be reused")

        async def evaluate_attempt(self, *_a, **_kw) -> AttemptEvaluation:
            return AttemptEvaluation(
                p_fails=0.18,
                p_system2=0.22,
                score=3.8,
                should_escalate=False,
                reason="accept",
                usage={"input_tokens": 900, "output_tokens": 3},
                seconds=0.4,
            )

    baseline = {
        "pre_route": {"p_system2": 0.42, "choice": "system1", "confidence": 0.16, "seconds": 0.2, "usage": {}},
        "system2": {"exit_status": "Submitted", "resolved": True, "usd": 0.35, "tokens_in": 5000, "tokens_out": 200},
    }
    row = bo.evaluate_task(
        {"instance_id": "repo__pkg-1", "problem_statement": "Fix bug", "difficulty": "<15 min fix"},
        preexisting_images={"docker.io/swebench/fake:latest"},
        work_root=tmp_path,
        decision_client=FakeDecisionClient(),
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
    assert row["system1"]["resolved"] is True
    assert row["post_eval"]["p_fails"] == pytest.approx(0.18)
