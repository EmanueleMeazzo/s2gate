"""The gate: try the local model, judge its attempt, call the cloud model only when needed."""

from __future__ import annotations

import asyncio
import math
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from s2gate.backends.decision import AttemptScore, BackendError, DecisionClient
from s2gate.config import OrchestratorConfig, load_config, resolve_decision_endpoint

DecidedBy = Literal["decision_model", "unfinished", "token_cap", "decision_error", "rules_only"]


@runtime_checkable
class AttemptScorer(Protocol):
    """Protocol for any decision scorer used by `SystemOrchestrator`."""

    async def score_attempt(
        self, goal: str, diff: str, context: str = "", *, steps: int = 0
    ) -> AttemptScore: ...


ScorerFn = Callable[[str, "AgentAttempt"], Awaitable[AttemptScore | float]]


class AgentAttempt(BaseModel):
    """What one model's run produced. The functions passed to `run_task` return this."""

    diff: str = ""
    completed: bool = Field(
        default=True,
        description="False when the agent stopped without submitting (step limit, timeout, crash)",
    )
    exit_status: str = Field(default="", description="Free text from your agent, shown in the monitor")
    context: str = Field(
        default="",
        description="Source as it was before the patch, around the changed lines (local attempts)",
    )
    steps: int = 0
    tokens_out: int = 0
    seconds: float = 0.0
    usd: float = 0.0
    error: str = ""
    resolved: bool | None = None


class AttemptEvaluation(BaseModel):
    """The gate's verdict on a local attempt.

    `decided_by` says where the verdict came from. Only "decision_model" carries a real score;
    for the other three `p_fails` is 1.0 when the attempt is escalated and 0.0 when it is kept.
    """

    p_fails: float = Field(ge=0.0, le=1.0)
    p_system2: float = Field(ge=0.0, le=1.0)
    score: float = 0.0
    should_escalate: bool
    reason: str = ""
    decided_by: DecidedBy = "decision_model"
    raw_answers: dict[str, Any] = Field(default_factory=dict)
    usage: dict[str, Any] = Field(default_factory=dict)
    seconds: float = 0.0


class OrchestratorOutcome(BaseModel):
    """What `SystemOrchestrator.run_task` did with one task."""

    task_id: str = Field(default="", description="The id every event of this task carries")
    selected_system: Literal["system1", "system2"]
    escalated: bool = False
    post_eval: AttemptEvaluation
    final_diff: str = ""
    system1: AgentAttempt
    system2: AgentAttempt | None = None
    system1_seconds: float = 0.0
    system2_seconds: float = 0.0
    decision_seconds: float = 0.0
    system1_usd: float = 0.0
    system2_usd: float = 0.0
    decision_usd: float = 0.0
    events: list[dict[str, Any]] = Field(default_factory=list)


class EmptyCloudAttemptError(RuntimeError):
    """The gate sent a task to the cloud model, and the cloud attempt came back without a patch.

    Both attempts and the verdict are kept on the error, so the caller can still see what the
    cloud attempt cost (`system2.usd`) or use the local patch (`system1.diff`).
    """

    def __init__(
        self,
        system1: AgentAttempt,
        system2: AgentAttempt,
        post_eval: AttemptEvaluation,
        *,
        decision_usd: float = 0.0,
    ) -> None:
        status = f" (exit status {system2.exit_status!r})" if system2.exit_status else ""
        super().__init__(f"the cloud attempt returned no patch{status}")
        self.system1 = system1
        self.system2 = system2
        self.post_eval = post_eval
        self.decision_usd = decision_usd


def _coerce_attempt(res: AgentAttempt | dict[str, Any]) -> AgentAttempt:
    if isinstance(res, AgentAttempt):
        return res
    return AgentAttempt.model_validate(res)


def rule_escalation(
    attempt: AgentAttempt, *, max_system1_output_tokens: int = 0
) -> tuple[DecidedBy, str] | None:
    """Return why a local attempt goes to the cloud model without asking the decision model.

    Two rules apply, in this order: the attempt did not finish (no patch, or `completed` is
    false), or it wrote more output tokens than the cap. `None` means neither rule fired and
    the decision model should score the attempt.
    """
    if not attempt.completed or not attempt.diff.strip():
        return (
            "unfinished",
            "auto-escalate: local attempt did not finish "
            f"(completed={attempt.completed}, exit_status={attempt.exit_status!r}, "
            f"patch_chars={len(attempt.diff)})",
        )
    if max_system1_output_tokens > 0 and attempt.tokens_out > max_system1_output_tokens:
        return (
            "token_cap",
            f"auto-escalate: local attempt wrote {attempt.tokens_out} output tokens, "
            f"over the cap of {max_system1_output_tokens}",
        )
    return None


def _unscored(decided_by: DecidedBy, reason: str, *, escalate: bool) -> AttemptEvaluation:
    certain = 1.0 if escalate else 0.0
    return AttemptEvaluation(
        p_fails=certain,
        p_system2=certain,
        score=0.0,
        should_escalate=escalate,
        reason=reason,
        decided_by=decided_by,
        usage={"input_tokens": 0, "output_tokens": 0},
        seconds=0.0,
    )


class SystemOrchestrator:
    """Runs one task through the local model, the decision model and, if needed, the cloud model."""

    def __init__(
        self,
        decision_client: AttemptScorer | ScorerFn | None = None,
        *,
        escalate_threshold: float | None = None,
        max_system1_output_tokens: int = 0,
        on_decision_error: Literal["escalate", "accept", "raise"] = "escalate",
        decision_usd_per_mtok_input: float = 0.0,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if escalate_threshold is None:
            escalate_threshold = (
                decision_client.spec.default_threshold
                if isinstance(decision_client, DecisionClient)
                else 0.60
            )
        self.decision_client = decision_client
        self.escalate_threshold: float = escalate_threshold
        self.max_system1_output_tokens = max_system1_output_tokens
        self.on_decision_error = on_decision_error
        self.decision_usd_per_mtok_input = decision_usd_per_mtok_input
        self.on_event = on_event

    @classmethod
    def from_config(
        cls,
        settings: OrchestratorConfig | None = None,
        *,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> SystemOrchestrator:
        """Build the gate and its decision client from settings.

        With no argument this reads `~/.s2gate/config.toml` (see `load_config`).
        """
        if settings is None:
            settings = load_config().orchestrator
        if settings.decision_provider == "none":
            return cls(
                None,
                escalate_threshold=settings.escalate_threshold,
                max_system1_output_tokens=settings.max_system1_output_tokens,
                on_decision_error=settings.on_decision_error,
                decision_usd_per_mtok_input=settings.decision_usd_per_mtok_input,
                on_event=on_event,
            )
        base_url, api_key = resolve_decision_endpoint(settings)
        client = DecisionClient(
            provider=settings.decision_provider,
            base_url=base_url,
            model=settings.decision_model,
            api_key=api_key,
            timeout_seconds=settings.timeout_seconds,
        )
        return cls(
            client,
            escalate_threshold=settings.escalate_threshold,
            max_system1_output_tokens=settings.max_system1_output_tokens,
            on_decision_error=settings.on_decision_error,
            decision_usd_per_mtok_input=settings.decision_usd_per_mtok_input,
            on_event=on_event,
        )

    def _event(
        self,
        events: list[dict[str, Any]] | None,
        *,
        session_id: str,
        task_id: str,
        event_type: str,
        summary: str,
        payload: dict[str, Any],
    ) -> None:
        """Send an event to `on_event`; decisions (`events` given) are also kept on the outcome.

        `task_id` is the same on every event of one `run_task` call, so a reader can tell the
        events of tasks that run at the same time apart.
        """
        if events is None and self.on_event is None:
            return
        ev = {
            "ts": datetime.now(UTC).isoformat(),
            "session_id": session_id,
            "task_id": task_id,
            "event_type": event_type,
            "summary": summary,
            "payload": payload,
        }
        if events is not None:
            events.append(ev)
        if self.on_event is not None:
            self.on_event(ev)

    async def judge(self, goal: str, attempt: AgentAttempt) -> AttemptEvaluation:
        """Decide whether a local attempt is kept or goes to the cloud model.

        The two rules of `rule_escalation` come first and cost nothing. Otherwise the decision
        model scores the attempt, and it is escalated when the predicted failure probability
        is at or above `escalate_threshold`.
        """
        rule = rule_escalation(attempt, max_system1_output_tokens=self.max_system1_output_tokens)
        if rule is not None:
            decided_by, reason = rule
            return _unscored(decided_by, reason, escalate=True)
        if self.decision_client is None:
            return _unscored(
                "rules_only",
                "accept System 1 (rules-only mode, no decision model)",
                escalate=False,
            )
        try:
            if callable(self.decision_client):
                raw = await self.decision_client(goal, attempt)
                if isinstance(raw, AttemptScore):
                    scored = raw
                else:
                    try:
                        prob = float(raw)
                    except (TypeError, ValueError) as exc:
                        raise BackendError(
                            f"Custom scorer returned unusable value (got {raw!r})"
                        ) from exc
                    if not math.isfinite(prob):
                        raise BackendError(f"Custom scorer returned non-finite value (got {raw!r})")
                    prob = max(0.0, min(1.0, prob))
                    scored = AttemptScore(p_fails=prob, p_system2=prob)
            else:
                scored = await self.decision_client.score_attempt(
                    goal, attempt.diff, attempt.context, steps=attempt.steps
                )
        except BackendError as exc:
            if self.on_decision_error == "raise":
                raise
            escalate = self.on_decision_error == "escalate"
            action = "escalating" if escalate else "keeping the local patch"
            return _unscored(
                "decision_error", f"decision model unavailable, {action}: {exc}", escalate=escalate
            )
        threshold = self.escalate_threshold
        should_escalate = scored.p_fails >= threshold
        reason = (
            f"escalate (p_fails={scored.p_fails:.2f} >= {threshold:.2f}, p_system2={scored.p_system2:.2f})"
            if should_escalate
            else f"accept System 1 (p_fails={scored.p_fails:.2f} < {threshold:.2f}, p_system2={scored.p_system2:.2f})"
        )
        return AttemptEvaluation(
            p_fails=scored.p_fails,
            p_system2=scored.p_system2,
            score=scored.score,
            should_escalate=should_escalate,
            reason=reason,
            decided_by="decision_model",
            raw_answers=scored.raw_answers,
            usage=scored.usage,
            seconds=scored.seconds,
        )

    def _decision_usd(self, verdict: AttemptEvaluation) -> float:
        tokens_in = int(verdict.usage.get("input_tokens") or 0)
        return round(tokens_in * self.decision_usd_per_mtok_input / 1_000_000.0, 6)

    async def run_task(
        self,
        *,
        goal: str,
        run_system1: Callable[[], Awaitable[AgentAttempt | dict[str, Any]]],
        run_system2: Callable[[AttemptEvaluation], Awaitable[AgentAttempt | dict[str, Any]]],
        session_id: str = "",
    ) -> OrchestratorOutcome:
        """Run one task: local attempt, verdict, and the cloud model only if the gate opens.

        `run_system1` runs your agent on the local model. `run_system2` runs it on the cloud
        model and receives the verdict that opened the gate. Errors raised by either function
        are not caught.

        Raises `EmptyCloudAttemptError` when the gate opened and the cloud attempt has no
        patch: there is then nothing to hand back as the result of the escalation.
        """
        events: list[dict[str, Any]] = []
        task_id = uuid.uuid4().hex[:12]
        goal_preview = goal.strip().splitlines()[0][:160] if goal.strip() else ""
        settings = {
            "goal": goal_preview,
            "escalate_threshold": self.escalate_threshold,
            "max_system1_output_tokens": self.max_system1_output_tokens,
        }

        self._event(
            None,
            session_id=session_id,
            task_id=task_id,
            event_type="orchestrator_s1_start",
            summary="Starting System 1 attempt",
            payload=dict(settings),
        )
        s1 = _coerce_attempt(await run_system1())
        s1_facts = {
            "tokens_out": s1.tokens_out,
            "s1_seconds": s1.seconds,
            "exit_status": s1.exit_status,
        }
        self._event(
            None,
            session_id=session_id,
            task_id=task_id,
            event_type="orchestrator_gate_start",
            summary="Scoring System 1 attempt at gate",
            payload={**settings, **s1_facts, "steps": s1.steps},
        )

        verdict = await self.judge(goal, s1)
        decision_usd = self._decision_usd(verdict)
        verdict_facts = {
            "p_fails": verdict.p_fails,
            "p_system2": verdict.p_system2,
            "reason": verdict.reason,
            "decided_by": verdict.decided_by,
        }

        def done_payload(selected: str, s2: AgentAttempt | None) -> dict[str, Any]:
            return {
                **settings,
                **s1_facts,
                **verdict_facts,
                "selected_system": selected,
                "escalated": s2 is not None,
                "s2_seconds": s2.seconds if s2 else 0.0,
                "decision_seconds": round(verdict.seconds, 3),
                "s2_usd": s2.usd if s2 else 0.0,
                "decision_usd": decision_usd,
            }

        def outcome(selected: Literal["system1", "system2"], s2: AgentAttempt | None) -> OrchestratorOutcome:
            return OrchestratorOutcome(
                task_id=task_id,
                selected_system=selected,
                escalated=s2 is not None,
                post_eval=verdict,
                final_diff=s2.diff if s2 else s1.diff,
                system1=s1,
                system2=s2,
                system1_seconds=s1.seconds,
                system2_seconds=s2.seconds if s2 else 0.0,
                decision_seconds=round(verdict.seconds, 3),
                system1_usd=s1.usd,
                system2_usd=s2.usd if s2 else 0.0,
                decision_usd=decision_usd,
                events=events,
            )

        if not verdict.should_escalate:
            summary = f"Accepted System 1 (p_fails={verdict.p_fails:.2f})"
            self._event(
                events,
                session_id=session_id,
                task_id=task_id,
                event_type="orchestrator_accept_s1",
                summary=summary,
                payload={**settings, **s1_facts, **verdict_facts},
            )
            self._event(
                None,
                session_id=session_id,
                task_id=task_id,
                event_type="orchestrator_task_done",
                summary=summary,
                payload=done_payload("system1", None),
            )
            return outcome("system1", None)

        self._event(
            events,
            session_id=session_id,
            task_id=task_id,
            event_type="orchestrator_escalate",
            summary=f"Escalating to System 2: {verdict.reason}",
            payload={**settings, **s1_facts, **verdict_facts},
        )
        self._event(
            None,
            session_id=session_id,
            task_id=task_id,
            event_type="orchestrator_s2_start",
            summary="Escalated — running System 2",
            payload={**settings, **verdict_facts, "escalated": True},
        )
        s2 = _coerce_attempt(await run_system2(verdict))
        if not s2.diff.strip():
            self._event(
                None,
                session_id=session_id,
                task_id=task_id,
                event_type="orchestrator_task_done",
                summary=f"System 2 returned no patch (${s2.usd:.2f})",
                payload={**done_payload("system2", s2), "error": "cloud attempt returned no patch"},
            )
            raise EmptyCloudAttemptError(s1, s2, verdict, decision_usd=decision_usd)
        self._event(
            None,
            session_id=session_id,
            task_id=task_id,
            event_type="orchestrator_task_done",
            summary=f"Completed via System 2 escalation (${s2.usd:.2f})",
            payload=done_payload("system2", s2),
        )
        return outcome("system2", s2)

    def run_task_sync(
        self,
        *,
        goal: str,
        run_system1: Callable[[], AgentAttempt | dict[str, Any]],
        run_system2: Callable[[AttemptEvaluation], AgentAttempt | dict[str, Any]],
        session_id: str = "",
    ) -> OrchestratorOutcome:
        """Blocking form of `run_task` for agent loops that are plain functions.

        Each function runs in a worker thread. Call this from ordinary code, not from inside a
        running event loop.
        """

        async def _system1() -> AgentAttempt | dict[str, Any]:
            return await asyncio.to_thread(run_system1)

        async def _system2(verdict: AttemptEvaluation) -> AgentAttempt | dict[str, Any]:
            return await asyncio.to_thread(run_system2, verdict)

        return asyncio.run(
            self.run_task(
                goal=goal, run_system1=_system1, run_system2=_system2, session_id=session_id
            )
        )
