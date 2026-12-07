"""Offline tests for JsonlEventSink, MonitorState, replay loading, Rich rendering, and `s2gate monitor`."""

from __future__ import annotations

import json
from pathlib import Path

from conftest import FakeDecisionServer, decision_payload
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


async def test_jsonl_sink_records_lifecycle_without_mutating_outcome_events(
    decision_server: FakeDecisionServer, tmp_path: Path
) -> None:
    decision_server.reply(
        decision_payload(p_system2=0.2, p_fails=0.22),
        decision_payload(p_system2=0.8, p_fails=0.78),
    )

    log_path = tmp_path / "logs" / "events.jsonl"
    sink = JsonlEventSink(log_path)
    client = DecisionClient(provider="vllm_systemone", base_url="http://127.0.0.1:8012/v1")
    orch = SystemOrchestrator(client, escalate_threshold=0.60, on_event=sink)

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


async def test_tasks_that_run_at_the_same_time_are_each_counted_once(
    decision_server: FakeDecisionServer,
) -> None:
    """The cloud attempt of one task is still running when the next task starts."""
    import asyncio

    decision_server.reply(decision_payload(p_fails=0.9), decision_payload(p_fails=0.1))
    events: list[dict] = []
    client = DecisionClient(provider="vllm_systemone", base_url="http://127.0.0.1:8012/v1")
    gate = SystemOrchestrator(client, on_event=events.append)
    second_done = asyncio.Event()

    async def local() -> AgentAttempt:
        return AgentAttempt(diff="diff --git a/a.py b/a.py\n+1\n", tokens_out=0)

    async def slow_cloud(_verdict) -> AgentAttempt:
        await second_done.wait()
        return AgentAttempt(diff="diff --git a/a.py b/a.py\n+2\n", usd=0.4)

    async def second() -> None:
        await gate.run_task(goal="Second", run_system1=local, run_system2=slow_cloud)
        second_done.set()

    first = asyncio.create_task(gate.run_task(goal="First", run_system1=local, run_system2=slow_cloud))
    while not any(ev["event_type"] == "orchestrator_s2_start" for ev in events):
        await asyncio.sleep(0)
    await second()
    outcome = await first

    ids = {ev["task_id"] for ev in events}
    assert len(ids) == 2 and outcome.task_id in ids
    assert all(ev["task_id"] == outcome.task_id for ev in outcome.events)

    state = MonitorState()
    running: list[int] = []
    for ev in events:
        state.apply_event(ev)
        running.append(state.running)
    assert (state.tasks_total, state.escalated, state.s1_kept) == (2, 1, 1)
    assert state.cloud_usd == 0.4
    assert max(running) == 2 and running[-1] == 0
    assert [entry.tokens_out for entry in state.log] == [0, 0]


def test_a_log_without_task_ids_is_still_counted_as_before() -> None:
    """Version 0.5.0 wrote no task ids and no `orchestrator_task_done`."""
    state = MonitorState()
    for goal, event_type in (("A", "orchestrator_accept_s1"), ("B", "orchestrator_escalate")):
        state.apply_event({"event_type": "orchestrator_s1_start", "payload": {"goal": goal}})
        state.apply_event({"event_type": event_type, "payload": {"goal": goal, "p_fails": 0.5}})
    state.flush_pending()

    assert (state.tasks_total, state.s1_kept, state.escalated, state.running) == (2, 1, 1, 0)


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
    pooled = Path(__file__).resolve().parents[1] / "evals" / "results" / "orchestrator-qwen4-offline60-pooled.json"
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
        assert state.tasks_total == 57
        assert state.s1_kept == 33
        assert state.escalated == 24
        assert state.resolved_count == 45
        assert round(state.cloud_usd + state.decision_usd, 2) == 6.20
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


def test_monitor_counts_and_renders_live_abort_and_verify_failures() -> None:
    state = MonitorState(source_label="live.jsonl", escalate_threshold=0.50)
    state.apply_event({"event_type": "orchestrator_s1_start", "payload": {"goal": "Task 1"}})
    state.apply_event(
        {
            "event_type": "orchestrator_s1_abort",
            "payload": {
                "goal": "Task 1",
                "decided_by": "token_cap",
                "tokens_out": 4600,
                "reason": "live-abort: exceeded 4500 tokens",
            },
        }
    )
    assert state.phase == "s2_working" and state.aborted_early == 1
    state.apply_event(
        {
            "event_type": "orchestrator_task_done",
            "payload": {
                "goal": "Task 1",
                "selected_system": "system2",
                "tokens_out": 4600,
                "s2_usd": 0.40,
                "reason": "live-abort: exceeded 4500 tokens",
            },
        }
    )
    state.apply_event({"event_type": "orchestrator_s1_start", "payload": {"goal": "Task 2"}})
    state.apply_event(
        {
            "event_type": "orchestrator_verify_done",
            "payload": {"passed": False, "summary": "check failed: pytest (exit 1)"},
        }
    )
    assert state.check_failures == 1
    assert "pytest" in state.last_reason

    console = Console(record=True, width=120)
    console.print(render_monitor(state, utf8=True))
    rendered = console.export_text()
    assert "Aborted early: 1" in rendered
    assert "Check fails: 1" in rendered
