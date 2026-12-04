"""Offline tests for JsonlEventSink, MonitorState, replay loading, Rich rendering, and `s2gate monitor`."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from rich.console import Console
from typer.testing import CliRunner

from s2gate.backends.decision import DecisionClient
from s2gate.cli import app
from s2gate.monitor import (
    JsonlEventSink,
    MonitorState,
    load_replay_events,
    render_monitor,
)
from s2gate.orchestrator import AgentAttempt, SystemOrchestrator


def _decision_payload(*, p_system2: float = 0.25, p_fails: float = 0.20) -> dict:
    return {
        "model": "decision-1",
        "answers": {
            "route": {
                "type": "choice",
                "choice": "system2" if p_system2 >= 0.5 else "system1",
                "confidence": 0.5,
                "probabilities": {"system1": 1.0 - p_system2, "system2": p_system2},
            },
            "difficulty": {"type": "score", "score": 2.0, "probabilities": {}},
            "fails": {"type": "noul", "noul": p_fails},
            "score5": {"type": "score", "score": 3.5, "probabilities": {}},
        },
        "usage": {"input_tokens": 200, "output_tokens": 3},
    }


async def test_jsonl_sink_records_lifecycle_without_mutating_outcome_events(
    monkeypatch, tmp_path: Path
) -> None:
    scripted = [
        _decision_payload(p_system2=0.2, p_fails=0.22),
        _decision_payload(p_system2=0.8, p_fails=0.78),
    ]
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_client(
            transport=httpx.MockTransport(lambda _req: httpx.Response(200, json=scripted.pop(0))),
            **kw,
        ),
    )

    log_path = tmp_path / "logs" / "events.jsonl"
    sink = JsonlEventSink(log_path)
    client = DecisionClient(provider="vllm_systemone", base_url="http://127.0.0.1:8012/v1")
    orch = SystemOrchestrator(client, policy="cascade", escalate_threshold=0.60, on_event=sink)

    async def run_s1() -> AgentAttempt:
        return AgentAttempt(
            diff="diff --git a/a.py b/a.py\n+1\n",
            exit_status="Submitted",
            steps=4,
            tokens_out=900,
            seconds=12.0,
            usd=0.0,
        )

    async def run_s2(_verdict) -> AgentAttempt:
        return AgentAttempt(
            diff="diff --git a/a.py b/a.py\n+2\n",
            exit_status="Submitted",
            steps=6,
            tokens_out=400,
            seconds=20.0,
            usd=0.28,
        )

    out1 = await orch.run_task(goal="Fix pagination", run_system1=run_s1, run_system2=run_s2)
    out2 = await orch.run_task(goal="Fix race", run_system1=run_s1, run_system2=run_s2)

    assert len(out1.events) == 1
    assert out1.events[0]["event_type"] == "orchestrator_accept_s1"
    assert len(out2.events) == 1
    assert out2.events[0]["event_type"] == "orchestrator_escalate"

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    types = [ev["event_type"] for ev in events]
    assert types == [
        "orchestrator_s1_start",
        "orchestrator_gate_start",
        "orchestrator_accept_s1",
        "orchestrator_task_done",
        "orchestrator_s1_start",
        "orchestrator_gate_start",
        "orchestrator_escalate",
        "orchestrator_s2_start",
        "orchestrator_task_done",
    ]

    state = MonitorState(source_label=str(log_path))
    for ev in events:
        state.apply_event(ev)
    assert state.tasks_total == 2
    assert state.s1_kept == 1
    assert state.escalated == 1
    assert state.cloud_usd == 0.28
    assert state.phase == "escalated"


def test_monitor_state_transitions_and_render_phases() -> None:
    state = MonitorState(source_label="runs/live.jsonl", escalate_threshold=0.60)
    phases: list[str] = []
    sequence = [
        {
            "event_type": "orchestrator_s1_start",
            "payload": {"goal": "Fix parser bug", "policy": "cascade", "escalate_threshold": 0.60},
        },
        {
            "event_type": "orchestrator_gate_start",
            "payload": {"goal": "Fix parser bug", "tokens_out": 1200, "exit_status": "Submitted"},
        },
        {
            "event_type": "orchestrator_accept_s1",
            "payload": {"goal": "Fix parser bug", "p_fails": 0.24, "tokens_out": 1200, "reason": "ok"},
        },
        {
            "event_type": "orchestrator_task_done",
            "payload": {
                "goal": "Fix parser bug",
                "selected_system": "system1",
                "escalated": False,
                "p_fails": 0.24,
                "tokens_out": 1200,
                "s2_usd": 0.0,
                "reason": "ok",
            },
        },
        {
            "event_type": "orchestrator_s1_start",
            "payload": {"goal": "Fix deadlock", "policy": "cascade", "escalate_threshold": 0.60},
        },
        {
            "event_type": "orchestrator_s2_start",
            "payload": {"goal": "Fix deadlock", "escalated": True, "p_fails": 0.85, "reason": "high"},
        },
        {
            "event_type": "orchestrator_task_done",
            "payload": {
                "goal": "Fix deadlock",
                "selected_system": "system2",
                "escalated": True,
                "p_fails": 0.85,
                "tokens_out": 3100,
                "s2_usd": 0.41,
                "reason": "high",
            },
        },
    ]

    console = Console(record=True, width=120)
    for ev in sequence:
        state.apply_event(ev)
        phases.append(state.phase)
        console.print(render_monitor(state, utf8=True))

    assert phases == [
        "s1_working",
        "gate_scoring",
        "accepted",
        "accepted",
        "s1_working",
        "s2_working",
        "escalated",
    ]
    out = console.export_text()
    for heading in ("SYSTEM 1", "S2GATE", "SYSTEM 2", "Session Economics", "Live Routing Log"):
        assert heading in out


def test_load_replay_events_on_saved_qwen4_or_synthetic(tmp_path: Path) -> None:
    pooled = Path(__file__).resolve().parents[1] / "evals" / "results" / "orchestrator-qwen4-verified60-pooled.json"
    if pooled.is_file():
        meta, events = load_replay_events(pooled, threshold=0.60, max_tokens=0)
        state = MonitorState(
            source_label=str(pooled),
            mode="REPLAY",
            s1_label=meta["s1_label"],
            s2_label=meta["s2_label"],
            decision_label=meta["decision_label"],
            expected_total=meta["total_tasks"],
        )
        for ev in events:
            state.apply_event(ev)
        assert state.tasks_total == 60
        assert state.s1_kept == 39
        assert state.escalated == 21
        assert state.resolved_count == 51
        assert round(state.cloud_usd + state.decision_usd, 2) == 4.70
        return

    sample = {
        "s1_model": "openai/qwen4-35b-a3b",
        "s2_model": "claude-opus-5-5",
        "decision_model": "decision-1",
        "items": [
            {
                "task": "repo__demo-1",
                "system1": {"exit_status": "Submitted", "patch_chars": 120, "tokens_out": 800, "seconds": 10.0, "resolved": True},
                "post_eval": {"p_fails": 0.25, "p_system2": 0.30, "seconds": 0.4, "usage": {"input_tokens": 2000}},
                "system2": {"usd": 0.20, "seconds": 15.0, "resolved": True},
            },
            {
                "task": "repo__demo-2",
                "system1": {"exit_status": "Submitted", "patch_chars": 90, "tokens_out": 1500, "seconds": 20.0, "resolved": False},
                "post_eval": {"p_fails": 0.80, "p_system2": 0.75, "seconds": 0.5, "usage": {"input_tokens": 2500}},
                "system2": {"usd": 0.30, "seconds": 25.0, "resolved": True},
            },
        ],
    }
    p = tmp_path / "sample.json"
    p.write_text(json.dumps(sample), encoding="utf-8")
    _meta, events = load_replay_events(p, threshold=0.60, max_tokens=0)
    state = MonitorState(mode="REPLAY")
    for ev in events:
        state.apply_event(ev)
    assert state.tasks_total == 2
    assert state.s1_kept == 1
    assert state.escalated == 1
    assert state.resolved_count == 2


def test_cli_monitor_live_once_replay_once_and_errors(tmp_path: Path) -> None:
    runner = CliRunner()

    # Neither argument nor option -> exit code 1
    bad = runner.invoke(app, ["monitor"])
    assert bad.exit_code == 1

    # Live JSONL once
    log_path = tmp_path / "events.jsonl"
    sink = JsonlEventSink(log_path)
    sink(
        {
            "event_type": "orchestrator_task_done",
            "summary": "Accepted System 1",
            "payload": {
                "goal": "Fix off-by-one",
                "policy": "cascade",
                "selected_system": "system1",
                "escalated": False,
                "p_fails": 0.18,
                "tokens_out": 640,
                "s2_usd": 0.0,
                "reason": "below cutoff",
                "escalate_threshold": 0.60,
            },
        }
    )
    res_live = runner.invoke(app, ["monitor", str(log_path), "--once"])
    assert res_live.exit_code == 0, res_live.output
    assert "Fix off-by-one" in res_live.output
    assert "Session Economics" in res_live.output

    # Replay JSON once
    report_path = tmp_path / "report.json"
    report_path.write_text(
        json.dumps(
            {
                "s1_model": "openai/qwen4-35b-a3b",
                "s2_model": "claude-opus-5-5",
                "decision_model": "decision-1",
                "items": [
                    {
                        "task": "sympy__sympy-1",
                        "system1": {"exit_status": "Submitted", "patch_chars": 80, "tokens_out": 500, "seconds": 9.0, "resolved": True},
                        "post_eval": {"p_fails": 0.12, "seconds": 0.4, "usage": {"input_tokens": 1500}},
                        "system2": {"usd": 0.18, "seconds": 12.0, "resolved": True},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    res_replay = runner.invoke(app, ["monitor", "--replay", str(report_path), "--once"])
    assert res_replay.exit_code == 0, res_replay.output
    assert "REPLAY" in res_replay.output
    assert "sympy__sympy-1" in res_replay.output
