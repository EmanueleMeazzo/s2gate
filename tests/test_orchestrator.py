"""Offline tests for `SystemOrchestrator`: the two rules, the threshold, failures and reporting."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from conftest import FakeDecisionServer, decision_payload

from s2gate import (
    AgentAttempt,
    AttemptEvaluation,
    AttemptScore,
    AttemptScorer,
    BackendError,
    DecisionClient,
    EmptyCloudAttemptError,
    SystemOrchestrator,
)
from s2gate.config import OrchestratorConfig, load_config, write_default_config
from s2gate.orchestrator import rule_escalation

DIFF = "diff --git a/x.py b/x.py\n+1\n"


def _gate(**kwargs) -> SystemOrchestrator:
    client = DecisionClient(provider="vllm_systemone", base_url="http://127.0.0.1:8012/v1")
    return SystemOrchestrator(client, **kwargs)


def _local(**kwargs):
    async def run() -> AgentAttempt:
        return AgentAttempt(**{"diff": DIFF, "steps": 5, "tokens_out": 900, "seconds": 12.0, **kwargs})

    return run


class _Cloud:
    """A cloud runner that records the verdicts it was called with."""

    def __init__(self, diff: str = "diff-s2") -> None:
        self.verdicts: list[AttemptEvaluation] = []
        self.diff = diff

    async def __call__(self, verdict: AttemptEvaluation) -> AgentAttempt:
        self.verdicts.append(verdict)
        return AgentAttempt(diff=self.diff, steps=10, tokens_out=400, seconds=20.0, usd=0.6)


async def test_keeps_the_local_patch_below_the_threshold(decision_server: FakeDecisionServer) -> None:
    decision_server.reply(decision_payload(p_fails=0.15))
    cloud = _Cloud()
    out = await _gate(escalate_threshold=0.50).run_task(
        goal="Fix off-by-one", run_system1=_local(), run_system2=cloud
    )

    assert out.selected_system == "system1" and out.escalated is False
    assert out.final_diff == DIFF
    assert out.system1.steps == 5 and out.system2 is None
    assert out.post_eval.decided_by == "decision_model"
    assert out.post_eval.p_fails == pytest.approx(0.15)
    assert cloud.verdicts == []
    assert [e["event_type"] for e in out.events] == ["orchestrator_accept_s1"]


async def test_calls_the_cloud_model_at_or_above_the_threshold(decision_server: FakeDecisionServer) -> None:
    decision_server.reply(decision_payload(p_fails=0.60))
    cloud = _Cloud()
    out = await _gate(escalate_threshold=0.60).run_task(
        goal="Fix race", run_system1=_local(), run_system2=cloud
    )

    assert out.selected_system == "system2" and out.escalated is True
    assert out.final_diff == "diff-s2"
    assert out.system1.diff == DIFF, "the local attempt stays available after an escalation"
    assert out.system2 is not None and out.system2.usd == 0.6
    assert out.system2_usd == 0.6 and out.system1_seconds == 12.0 and out.system2_seconds == 20.0
    assert cloud.verdicts == [out.post_eval]
    assert "p_fails=0.60 >= 0.60" in out.post_eval.reason
    assert [e["event_type"] for e in out.events] == ["orchestrator_escalate"]


async def test_a_high_route_answer_alone_does_not_escalate(decision_server: FakeDecisionServer) -> None:
    decision_server.reply(decision_payload(p_system2=0.88, p_fails=0.25))
    out = await _gate().run_task(goal="Fix parser", run_system1=_local(), run_system2=_Cloud())
    assert out.selected_system == "system1"
    assert out.post_eval.p_system2 == pytest.approx(0.88)


@pytest.mark.parametrize(
    "attempt",
    [
        {"diff": "   \n"},
        {"completed": False, "exit_status": "LimitsExceeded", "steps": 75},
    ],
)
async def test_an_unfinished_attempt_escalates_without_asking_the_decision_model(
    decision_server: FakeDecisionServer, attempt: dict
) -> None:
    out = await _gate().run_task(goal="Fix bug", run_system1=_local(**attempt), run_system2=_Cloud())

    assert decision_server.requests == []
    assert out.escalated is True
    assert out.post_eval.decided_by == "unfinished"
    assert out.post_eval.p_fails == 1.0
    assert "did not finish" in out.post_eval.reason


async def test_your_agents_status_word_does_not_decide_anything(decision_server: FakeDecisionServer) -> None:
    """Only `completed` and an empty patch mark an attempt unfinished, not the status text."""
    decision_server.reply(decision_payload(p_fails=0.10))
    out = await _gate().run_task(
        goal="Fix bug", run_system1=_local(exit_status="finished ok"), run_system2=_Cloud()
    )
    assert out.selected_system == "system1"
    assert len(decision_server.requests) == 1


async def test_output_token_cap_escalates_without_asking_the_decision_model(
    decision_server: FakeDecisionServer,
) -> None:
    gate = _gate(escalate_threshold=0.55, max_system1_output_tokens=4500)
    out = await gate.run_task(goal="Fix query", run_system1=_local(tokens_out=6100), run_system2=_Cloud())

    assert decision_server.requests == []
    assert out.escalated is True
    assert out.post_eval.decided_by == "token_cap"
    assert "6100 output tokens" in out.post_eval.reason and "4500" in out.post_eval.reason


def test_rule_escalation_is_the_one_place_for_both_rules() -> None:
    finished = AgentAttempt(diff=DIFF, tokens_out=6100)
    assert rule_escalation(finished) is None
    assert rule_escalation(finished, max_system1_output_tokens=4500)[0] == "token_cap"
    assert rule_escalation(finished, max_system1_output_tokens=6100) is None
    assert rule_escalation(AgentAttempt(diff=""))[0] == "unfinished"
    # An unfinished attempt is reported as unfinished even when it is also over the cap.
    stopped = AgentAttempt(diff=DIFF, completed=False, tokens_out=9000)
    assert rule_escalation(stopped, max_system1_output_tokens=4500)[0] == "unfinished"


@pytest.mark.parametrize("config_source", ["starter_file", "no_config_file"])
async def test_default_settings_are_the_saving_most_preset(
    decision_server: FakeDecisionServer, tmp_path: Path, config_source: str
) -> None:
    """Calibrated default threshold 0.30 for `vllm_systemone` (`vllm-sr/d3`) and no cap."""
    cfg_path = tmp_path / "config.toml"
    if config_source == "starter_file":
        write_default_config(cfg_path)
    gate = SystemOrchestrator.from_config(load_config(config_path=cfg_path).orchestrator)
    assert gate.escalate_threshold == 0.30 and gate.max_system1_output_tokens == 0

    decision_server.reply(decision_payload(p_fails=0.29), decision_payload(p_fails=0.30))
    long_attempt = _local(tokens_out=6100)
    kept = await gate.run_task(goal="Fix query", run_system1=long_attempt, run_system2=_Cloud())
    sent = await gate.run_task(goal="Fix query", run_system1=long_attempt, run_system2=_Cloud())
    assert kept.selected_system == "system1"
    assert sent.selected_system == "system2"


def test_the_class_default_matches_the_config_default() -> None:
    assert _gate().escalate_threshold == OrchestratorConfig().escalate_threshold == 0.30
    assert (
        SystemOrchestrator(
            DecisionClient(provider="openai", api_key="k")
        ).escalate_threshold
        == 0.50
    )
    assert (
        SystemOrchestrator(
            DecisionClient(provider="typesafe", api_key="k")
        ).escalate_threshold
        == 0.50
    )
    assert (
        SystemOrchestrator(
            DecisionClient(provider="azure_foundry", base_url="https://f.invalid", api_key="k")
        ).escalate_threshold
        == 0.60
    )
    assert (
        SystemOrchestrator(
            DecisionClient(provider="google", api_key="k")
        ).escalate_threshold
        == 0.60
    )
    assert (
        SystemOrchestrator(
            DecisionClient(provider="openai", api_key="k"), escalate_threshold=0.72
        ).escalate_threshold
        == 0.72
    )


def test_from_config_carries_every_setting(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        "[orchestrator]\n"
        'decision_provider = "azure_foundry"\n'
        'decision_base_url = "https://foundry.invalid"\n'
        'decision_model = "decision-1"\n'
        'decision_api_key_env = "MY_DECISION_KEY"\n'
        "escalate_threshold = 0.55\n"
        "max_system1_output_tokens = 4500\n"
        'on_decision_error = "accept"\n'
        "decision_usd_per_mtok_input = 0.042\n"
        "timeout_seconds = 12.0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("S2GATE_CONFIG", str(cfg_path))
    monkeypatch.setenv("MY_DECISION_KEY", "from-env")

    seen: list[dict] = []
    gate = SystemOrchestrator.from_config(on_event=seen.append)

    assert gate.escalate_threshold == 0.55
    assert gate.max_system1_output_tokens == 4500
    assert gate.on_decision_error == "accept"
    assert gate.decision_usd_per_mtok_input == 0.042
    assert gate.on_event is not None
    client = gate.decision_client
    assert (client.provider, client.base_url, client.model) == (
        "azure_foundry",
        "https://foundry.invalid",
        "decision-1",
    )
    assert client.api_key == "from-env"
    assert client.timeout_seconds == 12.0


async def test_decision_model_down_escalates_by_default(
    decision_server: FakeDecisionServer, retry_pauses: list[float]
) -> None:
    decision_server.reply(*[httpx.ConnectError("refused")] * 4)
    cloud = _Cloud()
    out = await _gate().run_task(goal="Fix bug", run_system1=_local(), run_system2=cloud)

    assert out.escalated is True and out.final_diff == "diff-s2"
    assert out.post_eval.decided_by == "decision_error"
    assert "decision model unavailable" in out.post_eval.reason
    assert len(cloud.verdicts) == 1


async def test_decision_model_down_can_keep_the_local_patch(
    decision_server: FakeDecisionServer, retry_pauses: list[float]
) -> None:
    decision_server.reply(httpx.Response(200, json={"answers": {}}))
    out = await _gate(on_decision_error="accept").run_task(
        goal="Fix bug", run_system1=_local(), run_system2=_Cloud()
    )
    assert out.selected_system == "system1" and out.final_diff == DIFF
    assert out.post_eval.decided_by == "decision_error"
    assert out.post_eval.should_escalate is False


async def test_decision_model_down_can_raise(
    decision_server: FakeDecisionServer, retry_pauses: list[float]
) -> None:
    decision_server.reply(httpx.Response(400, text="invalid_request"))
    with pytest.raises(BackendError):
        await _gate(on_decision_error="raise").run_task(
            goal="Fix bug", run_system1=_local(), run_system2=_Cloud()
        )


async def test_decision_cost_is_reported_from_the_configured_price(
    decision_server: FakeDecisionServer,
) -> None:
    decision_server.reply(decision_payload(p_fails=0.2, input_tokens=5_000))
    seen: list[dict] = []
    gate = _gate(decision_usd_per_mtok_input=0.042, on_event=seen.append)
    out = await gate.run_task(goal="Fix bug", run_system1=_local(), run_system2=_Cloud())

    assert out.decision_usd == pytest.approx(5_000 * 0.042 / 1_000_000)
    done = [e for e in seen if e["event_type"] == "orchestrator_task_done"]
    assert done[0]["payload"]["decision_usd"] == out.decision_usd

    decision_server.reply(decision_payload(p_fails=0.2, input_tokens=5_000))
    free = await _gate().run_task(goal="Fix bug", run_system1=_local(), run_system2=_Cloud())
    assert free.decision_usd == 0.0


async def test_the_attempts_context_and_steps_reach_the_decision_model(
    decision_server: FakeDecisionServer,
) -> None:
    decision_server.reply(decision_payload())
    await _gate().run_task(
        goal="Fix parser",
        run_system1=_local(context="### x.py (lines 1-3)\n1: old", steps=9),
        run_system2=_Cloud(),
    )
    state = decision_server.bodies[0]["state"]
    assert "steps=9" in state
    assert state.endswith("## Source Context\n### x.py (lines 1-3)\n1: old")


@pytest.mark.parametrize("cloud_diff", ["", "  \n"])
async def test_a_cloud_attempt_without_a_patch_raises(
    decision_server: FakeDecisionServer, cloud_diff: str
) -> None:
    decision_server.reply(decision_payload(p_fails=0.9, input_tokens=1000))
    seen: list[dict] = []
    gate = _gate(on_event=seen.append, decision_usd_per_mtok_input=0.042)

    with pytest.raises(EmptyCloudAttemptError, match="returned no patch") as caught:
        await gate.run_task(goal="Fix bug", run_system1=_local(), run_system2=_Cloud(diff=cloud_diff))

    error = caught.value
    assert error.system1.diff == DIFF
    assert error.system2.usd == 0.6
    assert error.post_eval.p_fails == pytest.approx(0.9)
    assert error.decision_usd == pytest.approx(0.000042)
    # The monitor still sees the task end, with what the cloud attempt cost.
    done = [e for e in seen if e["event_type"] == "orchestrator_task_done"]
    assert len(done) == 1
    assert done[0]["payload"]["s2_usd"] == 0.6
    assert done[0]["payload"]["error"] == "cloud attempt returned no patch"


def test_a_cloud_attempt_without_a_patch_raises_in_the_sync_form(
    decision_server: FakeDecisionServer,
) -> None:
    decision_server.reply(decision_payload(p_fails=0.9))

    with pytest.raises(EmptyCloudAttemptError):
        _gate().run_task_sync(
            goal="Fix bug",
            run_system1=lambda: AgentAttempt(diff=DIFF),
            run_system2=lambda _verdict: AgentAttempt(diff="", exit_status="LimitsExceeded"),
        )


async def test_runners_may_return_plain_dicts(decision_server: FakeDecisionServer) -> None:
    decision_server.reply(decision_payload(p_fails=0.9))

    async def run_local() -> dict:
        return {"diff": DIFF, "tokens_out": 10}

    async def run_cloud(_verdict) -> dict:
        return {"diff": "diff-s2", "usd": 0.25}

    out = await _gate().run_task(goal="Fix bug", run_system1=run_local, run_system2=run_cloud)
    assert out.final_diff == "diff-s2" and out.system2_usd == 0.25


def test_run_task_sync_takes_plain_functions(decision_server: FakeDecisionServer) -> None:
    decision_server.reply(decision_payload(p_fails=0.9))
    calls: list[str] = []

    def run_local() -> AgentAttempt:
        calls.append("local")
        return AgentAttempt(diff=DIFF)

    def run_cloud(verdict: AttemptEvaluation) -> AgentAttempt:
        calls.append(f"cloud:{verdict.decided_by}")
        return AgentAttempt(diff="diff-s2", usd=0.3)

    out = _gate().run_task_sync(goal="Fix bug", run_system1=run_local, run_system2=run_cloud)
    assert calls == ["local", "cloud:decision_model"]
    assert out.selected_system == "system2" and out.final_diff == "diff-s2"


async def test_rules_only_mode_uses_rules_without_a_decision_model(
    decision_server: FakeDecisionServer, tmp_path: Path
) -> None:
    gate = SystemOrchestrator(max_system1_output_tokens=4500)
    kept = await gate.run_task(goal="Fix bug", run_system1=_local(tokens_out=900), run_system2=_Cloud())
    assert kept.selected_system == "system1"
    assert kept.post_eval.decided_by == "rules_only"
    assert kept.post_eval.p_fails == 0.0

    over_cap = await gate.run_task(goal="Fix bug", run_system1=_local(tokens_out=5000), run_system2=_Cloud())
    assert over_cap.selected_system == "system2" and over_cap.post_eval.decided_by == "token_cap"

    unfinished = await gate.run_task(goal="Fix bug", run_system1=_local(completed=False), run_system2=_Cloud())
    assert unfinished.selected_system == "system2" and unfinished.post_eval.decided_by == "unfinished"

    cfg_path = tmp_path / "rules.toml"
    cfg_path.write_text(
        '[orchestrator]\ndecision_provider = "none"\nmax_system1_output_tokens = 2000\n',
        encoding="utf-8",
    )
    from_cfg = SystemOrchestrator.from_config(load_config(config_path=cfg_path).orchestrator)
    assert from_cfg.decision_client is None
    assert (await from_cfg.run_task(goal="Fix", run_system1=_local(tokens_out=500), run_system2=_Cloud())).post_eval.decided_by == "rules_only"
    assert decision_server.requests == []


async def test_custom_attempt_scorer_protocol_and_callable() -> None:
    class CustomScorer:
        async def score_attempt(self, goal: str, diff: str, context: str = "", *, steps: int = 0) -> AttemptScore:
            assert goal == "Fix bug" and steps == 5 and context == ""
            return AttemptScore(p_fails=0.72, p_system2=0.72, score=1.0)

    scorer = CustomScorer()
    assert isinstance(scorer, AttemptScorer)
    assert isinstance(DecisionClient(provider="vllm_systemone"), AttemptScorer)

    out = await SystemOrchestrator(scorer, escalate_threshold=0.70).run_task(
        goal="Fix bug", run_system1=_local(), run_system2=_Cloud()
    )
    assert out.escalated is True and out.post_eval.decided_by == "decision_model"

    async def float_scorer(_goal: str, attempt: AgentAttempt) -> float:
        return 0.8 if attempt.tokens_out > 1000 else 0.2

    out_low = await SystemOrchestrator(float_scorer, escalate_threshold=0.60).run_task(
        goal="Fix bug", run_system1=_local(tokens_out=500), run_system2=_Cloud()
    )
    assert out_low.selected_system == "system1"

    async def score_obj_scorer(_goal: str, _attempt: AgentAttempt) -> AttemptScore:
        return AttemptScore(p_fails=0.9, p_system2=0.9, score=0.5)

    out_high = await SystemOrchestrator(score_obj_scorer, escalate_threshold=0.60).run_task(
        goal="Fix bug", run_system1=_local(), run_system2=_Cloud()
    )
    assert out_high.escalated is True

    async def nan_scorer(_goal: str, _attempt: AgentAttempt) -> float:
        return float("nan")

    out_err = await SystemOrchestrator(nan_scorer, on_decision_error="accept").run_task(
        goal="Fix bug", run_system1=_local(), run_system2=_Cloud()
    )
    assert out_err.selected_system == "system1" and out_err.post_eval.decided_by == "decision_error"

    with pytest.raises(BackendError, match="non-finite"):
        await SystemOrchestrator(nan_scorer, on_decision_error="raise").run_task(
            goal="Fix bug", run_system1=_local(), run_system2=_Cloud()
        )
