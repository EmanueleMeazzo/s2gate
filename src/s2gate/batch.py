"""Concurrent batch runner with checkpoint/resume and hard cloud budget cap."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from s2gate.orchestrator import (
    AgentAttempt,
    AttemptEvaluation,
    CloudBudgetExceededError,
    EmptyCloudAttemptError,
    OrchestratorOutcome,
    SystemOrchestrator,
)


@dataclass
class BatchTask:
    """Single work item executed by `run_batch`."""

    task_id: str
    goal: str
    run_system1: Callable[..., Awaitable[AgentAttempt | dict[str, Any]]]
    run_system2: Callable[[AttemptEvaluation], Awaitable[AgentAttempt | dict[str, Any]]]


class BatchItemResult(BaseModel):
    """Per-task status and orchestrator outcome produced by `run_batch`."""

    task_id: str
    goal: str
    status: Literal["completed", "error", "budget_stopped"]
    outcome: OrchestratorOutcome | None = None
    error: str = ""
    resumed: bool = False


class BatchResult(BaseModel):
    """Aggregated summary and ordered task outcomes from `run_batch`."""

    items: list[BatchItemResult] = Field(default_factory=list)
    total_tasks: int = 0
    completed: int = 0
    kept_local: int = 0
    escalated: int = 0
    aborted_early: int = 0
    check_failures: int = 0
    errors: int = 0
    budget_stopped: int = 0
    resumed: int = 0
    total_system2_usd: float = 0.0
    total_decision_usd: float = 0.0
    total_usd: float = 0.0
    total_system1_seconds: float = 0.0
    total_system2_seconds: float = 0.0
    budget_exhausted: bool = False


def _load_checkpoint(path: Path) -> dict[str, BatchItemResult]:
    """Read previously completed items from a JSONL checkpoint, ignoring corrupt trailing lines."""
    if not path.is_file():
        return {}
    completed: dict[str, BatchItemResult] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = BatchItemResult.model_validate_json(stripped)
        except ValueError:
            continue
        if rec.status == "completed" and rec.outcome is not None:
            completed[rec.task_id] = rec.model_copy(update={"resumed": True})
    return completed


def _append_checkpoint(path: Path, item: BatchItemResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(item.model_dump_json() + "\n")
        fh.flush()


async def run_batch(
    orchestrator: SystemOrchestrator,
    tasks: Sequence[BatchTask],
    *,
    concurrency: int = 1,
    max_cloud_usd: float = 0.0,
    on_budget_exceeded: Literal["stop", "keep_local"] = "stop",
    checkpoint_path: str | Path | None = None,
    session_id: str = "",
) -> BatchResult:
    """Run `tasks` through `orchestrator` concurrently with budget enforcement and resume."""
    ckpt_file = Path(checkpoint_path).expanduser() if checkpoint_path is not None else None
    resumed_map = _load_checkpoint(ckpt_file) if ckpt_file is not None else {}

    spent_usd = 0.0
    for item in resumed_map.values():
        if item.outcome is not None:
            spent_usd += item.outcome.system2_usd + item.outcome.decision_usd

    budget_exhausted = max_cloud_usd > 0.0 and spent_usd >= max_cloud_usd
    sem = asyncio.Semaphore(max(1, int(concurrency)))
    state_lock = asyncio.Lock()
    ordered_results: list[BatchItemResult | None] = [None] * len(tasks)

    def _allow_escalation() -> bool:
        if max_cloud_usd <= 0.0:
            return True
        return not budget_exhausted and spent_usd < max_cloud_usd

    async def _run_one(index: int, task: BatchTask) -> None:
        nonlocal spent_usd, budget_exhausted
        if task.task_id in resumed_map:
            ordered_results[index] = resumed_map[task.task_id]
            return

        async with sem:
            async with state_lock:
                if max_cloud_usd > 0.0 and spent_usd >= max_cloud_usd:
                    budget_exhausted = True
                if budget_exhausted and on_budget_exceeded == "stop":
                    ordered_results[index] = BatchItemResult(
                        task_id=task.task_id,
                        goal=task.goal,
                        status="budget_stopped",
                        error="max_cloud_usd budget reached",
                    )
                    return

            try:
                outcome = await orchestrator.run_task(
                    goal=task.goal,
                    run_system1=task.run_system1,
                    run_system2=task.run_system2,
                    session_id=session_id,
                    _allow_escalation=_allow_escalation if max_cloud_usd > 0.0 else None,
                )
            except CloudBudgetExceededError as exc:
                async with state_lock:
                    budget_exhausted = True
                    spent_usd += exc.decision_usd
                ordered_results[index] = BatchItemResult(
                    task_id=task.task_id,
                    goal=task.goal,
                    status="budget_stopped",
                    error=str(exc),
                )
                return
            except EmptyCloudAttemptError as exc:
                async with state_lock:
                    spent_usd += exc.system2.usd + exc.decision_usd
                    if max_cloud_usd > 0.0 and spent_usd >= max_cloud_usd:
                        budget_exhausted = True
                ordered_results[index] = BatchItemResult(
                    task_id=task.task_id,
                    goal=task.goal,
                    status="error",
                    error=str(exc),
                )
                return
            except Exception as exc:
                ordered_results[index] = BatchItemResult(
                    task_id=task.task_id,
                    goal=task.goal,
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                )
                return

            if outcome.post_eval.decided_by == "budget_exceeded" and on_budget_exceeded == "stop":
                async with state_lock:
                    budget_exhausted = True
                    spent_usd += outcome.decision_usd
                ordered_results[index] = BatchItemResult(
                    task_id=task.task_id,
                    goal=task.goal,
                    status="budget_stopped",
                    error="max_cloud_usd budget reached before System 2 escalation",
                )
                return

            item = BatchItemResult(
                task_id=task.task_id,
                goal=task.goal,
                status="completed",
                outcome=outcome,
            )
            async with state_lock:
                spent_usd += outcome.system2_usd + outcome.decision_usd
                if max_cloud_usd > 0.0 and spent_usd >= max_cloud_usd:
                    budget_exhausted = True
                if ckpt_file is not None:
                    _append_checkpoint(ckpt_file, item)
            ordered_results[index] = item

    await asyncio.gather(*(_run_one(i, task) for i, task in enumerate(tasks)))

    items = [res for res in ordered_results if res is not None]
    completed_outcomes = [
        it.outcome for it in items if it.status == "completed" and it.outcome is not None
    ]
    total_s2_usd = round(sum(out.system2_usd for out in completed_outcomes), 6)
    total_dec_usd = round(sum(out.decision_usd for out in completed_outcomes), 6)

    return BatchResult(
        items=items,
        total_tasks=len(items),
        completed=len(completed_outcomes),
        kept_local=sum(1 for out in completed_outcomes if out.selected_system == "system1"),
        escalated=sum(1 for out in completed_outcomes if out.escalated),
        aborted_early=sum(
            1 for out in completed_outcomes if out.system1.exit_status.startswith("Aborted:")
        ),
        check_failures=sum(
            1 for out in completed_outcomes if out.post_eval.decided_by == "check_failed"
        ),
        errors=sum(1 for it in items if it.status == "error"),
        budget_stopped=sum(1 for it in items if it.status == "budget_stopped"),
        resumed=sum(1 for it in items if it.resumed),
        total_system2_usd=total_s2_usd,
        total_decision_usd=total_dec_usd,
        total_usd=round(total_s2_usd + total_dec_usd, 6),
        total_system1_seconds=round(sum(out.system1_seconds for out in completed_outcomes), 3),
        total_system2_seconds=round(sum(out.system2_seconds for out in completed_outcomes), 3),
        budget_exhausted=budget_exhausted,
    )
