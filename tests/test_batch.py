"""Offline tests for `s2gate.batch`: concurrency, budget cap, and checkpoint resume."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import FakeDecisionServer, decision_payload

from s2gate import (
    AgentAttempt,
    BatchItemResult,
    BatchTask,
    DecisionClient,
    System1Guard,
    SystemOrchestrator,
)

DIFF = "diff --git a/a.py b/a.py\n+1\n"


async def test_run_batch_concurrent_mixed_outcomes_and_error_isolation(
    decision_server: FakeDecisionServer,
) -> None:
    # Only t1 (low p_fails) and t2 (high p_fails) query DecisionClient.
    decision_server.reply(decision_payload(p_fails=0.10), decision_payload(p_fails=0.80))
    gate = SystemOrchestrator(
        DecisionClient(provider="vllm_systemone"),
        escalate_threshold=0.50,
        max_system1_output_tokens=1000,
        decision_usd_per_mtok_input=10.0,
    )

    async def fail_s1() -> AgentAttempt:
        raise RuntimeError("local model crashed")

    async def abort_s1(guard: System1Guard) -> AgentAttempt:
        guard.record(tokens_out=1500, steps=2)
        return AgentAttempt(diff=DIFF)

    def _const_s1(**kwargs):
        async def _fn() -> AgentAttempt:
            return AgentAttempt(**kwargs)

        return _fn

    def _const_s2(**kwargs):
        async def _fn(_v) -> AgentAttempt:
            return AgentAttempt(**kwargs)

        return _fn

    tasks = [
        BatchTask(
            task_id="t1",
            goal="Keep local",
            run_system1=_const_s1(diff=DIFF, tokens_out=200, seconds=5.0),
            run_system2=_const_s2(diff="s2", usd=0.5),
        ),
        BatchTask(
            task_id="t2",
            goal="Escalate score",
            run_system1=_const_s1(diff=DIFF, tokens_out=200, seconds=6.0),
            run_system2=_const_s2(diff="s2-fixed", usd=0.40, seconds=10.0),
        ),
        BatchTask(
            task_id="t3",
            goal="Abort early",
            run_system1=abort_s1,
            run_system2=_const_s2(diff="s2-rescued", usd=0.30, seconds=8.0),
        ),
        BatchTask(
            task_id="t4",
            goal="Empty S2 error",
            run_system1=_const_s1(diff="", completed=False, tokens_out=100),
            run_system2=_const_s2(diff="", exit_status="LimitsExceeded", usd=0.25),
        ),
        BatchTask(
            task_id="t5",
            goal="Exception isolation",
            run_system1=fail_s1,
            run_system2=_const_s2(diff="s2", usd=0.1),
        ),
    ]

    result = await gate.run_batch(tasks, concurrency=3)
    assert [it.task_id for it in result.items] == ["t1", "t2", "t3", "t4", "t5"]
    assert result.total_tasks == 5
    assert result.completed == 3
    assert result.kept_local == 1
    assert result.escalated == 2
    assert result.aborted_early == 1
    assert result.errors == 2
    assert result.items[3].status == "error" and "returned no patch" in result.items[3].error
    assert result.items[4].status == "error" and "RuntimeError" in result.items[4].error
    assert result.total_system2_usd == pytest.approx(0.70)


async def test_run_batch_max_cloud_usd_stop_and_keep_local(tmp_path: Path) -> None:
    gate = SystemOrchestrator(None, max_system1_output_tokens=100)

    def _task(idx: int, *, with_diff: bool = True) -> BatchTask:
        async def _s1() -> AgentAttempt:
            return AgentAttempt(
                diff=(f"patch-{idx}" if with_diff else ""),
                completed=with_diff,
                tokens_out=500,
                seconds=1.0,
            )

        async def _s2(_v) -> AgentAttempt:
            return AgentAttempt(diff=f"cloud-{idx}", usd=0.30, seconds=2.0)

        return BatchTask(task_id=f"t{idx}", goal=f"Goal {idx}", run_system1=_s1, run_system2=_s2)

    # concurrency=1 makes sequential budget cutoff deterministic.
    stopped = await gate.run_batch(
        [_task(1), _task(2), _task(3)],
        concurrency=1,
        max_cloud_usd=0.50,
        on_budget_exceeded="stop",
    )
    assert [it.status for it in stopped.items] == ["completed", "completed", "budget_stopped"]
    assert stopped.budget_exhausted is True
    assert stopped.budget_stopped == 1
    assert stopped.total_system2_usd == pytest.approx(0.60)

    keep_res = await gate.run_batch(
        [_task(1), _task(2), _task(3, with_diff=True), _task(4, with_diff=False)],
        concurrency=1,
        max_cloud_usd=0.50,
        on_budget_exceeded="keep_local",
        checkpoint_path=tmp_path / "keep.jsonl",
    )
    assert [it.status for it in keep_res.items] == [
        "completed",
        "completed",
        "completed",
        "budget_stopped",
    ]
    t3 = keep_res.items[2].outcome
    assert t3 is not None and t3.selected_system == "system1"
    assert t3.final_diff == "patch-3"
    assert t3.post_eval.decided_by == "budget_exceeded"


async def test_run_batch_checkpoint_resume_ignores_corrupt_tail_and_restores_spend(
    tmp_path: Path,
) -> None:
    ckpt = tmp_path / "batch.jsonl"
    gate = SystemOrchestrator(None, max_system1_output_tokens=100)
    calls: list[str] = []

    def _task(idx: int) -> BatchTask:
        async def _s1() -> AgentAttempt:
            calls.append(f"s1:{idx}")
            return AgentAttempt(diff=f"local-{idx}", tokens_out=500)

        async def _s2(_v) -> AgentAttempt:
            calls.append(f"s2:{idx}")
            return AgentAttempt(diff=f"cloud-{idx}", usd=0.40)

        return BatchTask(task_id=f"task-{idx}", goal=f"Task {idx}", run_system1=_s1, run_system2=_s2)

    first = await gate.run_batch(
        [_task(1), _task(2), _task(3)],
        concurrency=1,
        max_cloud_usd=0.70,
        on_budget_exceeded="stop",
        checkpoint_path=ckpt,
    )
    assert first.completed == 2 and first.budget_stopped == 1
    assert ckpt.is_file()
    lines = ckpt.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert BatchItemResult.model_validate_json(lines[0]).task_id == "task-1"

    # Simulate partial crash line appended to checkpoint; resume with higher budget.
    ckpt.write_text("\n".join(lines) + '\n{"corrupt_partial": \n', encoding="utf-8")
    calls.clear()
    resumed = await gate.run_batch(
        [_task(1), _task(2), _task(3)],
        concurrency=1,
        max_cloud_usd=2.00,
        checkpoint_path=ckpt,
    )
    assert resumed.resumed == 2 and resumed.completed == 3
    assert calls == ["s1:3", "s2:3"]
    assert resumed.total_system2_usd == pytest.approx(1.20)
    assert json.loads(resumed.model_dump_json())["completed"] == 3
