"""System 1 (fast/local) + Decision Model + System 2 (frontier) orchestrator."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from s2gate.backends.decision import AttemptEvaluation, DecisionClient, DecisionRouteResult


class AgentAttempt(BaseModel):
    """Normalized execution result from a System 1 or System 2 coding run."""

    diff: str = ""
    exit_status: str = "Submitted"
    steps: int = 0
    tokens_out: int = 0
    seconds: float = 0.0
    usd: float = 0.0
    error: str = ""
    resolved: bool | None = None


class OrchestratorOutcome(BaseModel):
    """End-to-end outcome and telemetry from `SystemOrchestrator.run_task`."""

    policy: Literal["pre_route", "cascade", "hybrid"]
    selected_system: Literal["system1", "system2"]
    escalated: bool = False
    pre_route: DecisionRouteResult | None = None
    post_eval: AttemptEvaluation | None = None
    final_diff: str = ""
    system1_seconds: float = 0.0
    system2_seconds: float = 0.0
    decision_seconds: float = 0.0
    system1_usd: float = 0.0
    system2_usd: float = 0.0
    decision_usd: float = 0.0
    events: list[dict[str, Any]] = Field(default_factory=list)


def _coerce_attempt(res: AgentAttempt | dict[str, Any]) -> AgentAttempt:
    if isinstance(res, AgentAttempt):
        return res
    return AgentAttempt.model_validate(res)


class SystemOrchestrator:
    """Orchestrates System 1, DecisionClient, and System 2 under pre_route, cascade, or hybrid."""

    def __init__(
        self,
        decision_client: DecisionClient,
        *,
        policy: Literal["pre_route", "cascade", "hybrid"] = "cascade",
        pre_route_threshold: float = 0.65,
        escalate_threshold: float = 0.50,
        max_system1_output_tokens: int = 0,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.decision_client = decision_client
        self.policy = policy
        self.pre_route_threshold = pre_route_threshold
        self.escalate_threshold = escalate_threshold
        self.max_system1_output_tokens = max_system1_output_tokens
        self.on_event = on_event

    def _build_event(
        self,
        *,
        session_id: str,
        event_type: str,
        summary: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "ts": datetime.now(UTC).isoformat(),
            "session_id": session_id,
            "event_type": event_type,
            "summary": summary,
            "payload": payload,
        }

    def _emit_event(
        self,
        events: list[dict[str, Any]],
        *,
        session_id: str,
        event_type: str,
        summary: str,
        payload: dict[str, Any],
    ) -> None:
        ev = self._build_event(
            session_id=session_id,
            event_type=event_type,
            summary=summary,
            payload=payload,
        )
        events.append(ev)
        if self.on_event is not None:
            self.on_event(ev)

    def _notify_lifecycle(
        self,
        *,
        session_id: str,
        event_type: str,
        summary: str,
        payload: dict[str, Any],
    ) -> None:
        if self.on_event is None:
            return
        ev = self._build_event(
            session_id=session_id,
            event_type=event_type,
            summary=summary,
            payload=payload,
        )
        self.on_event(ev)

    def _task_done_payload(
        self,
        *,
        goal: str,
        selected_system: Literal["system1", "system2"],
        escalated: bool,
        direct_s2: bool,
        p_fails: float | None,
        p_system2: float | None,
        tokens_out: int,
        s1_seconds: float,
        s2_seconds: float,
        decision_seconds: float,
        s2_usd: float,
        reason: str,
        exit_status: str,
    ) -> dict[str, Any]:
        return {
            "goal": goal,
            "policy": self.policy,
            "selected_system": selected_system,
            "escalated": escalated,
            "direct_s2": direct_s2,
            "p_fails": p_fails,
            "p_system2": p_system2,
            "tokens_out": tokens_out,
            "s1_seconds": s1_seconds,
            "s2_seconds": s2_seconds,
            "decision_seconds": round(decision_seconds, 3),
            "s2_usd": s2_usd,
            "decision_usd": 0.0,
            "reason": reason,
            "exit_status": exit_status,
            "escalate_threshold": self.escalate_threshold,
            "max_system1_output_tokens": self.max_system1_output_tokens,
        }

    async def run_task(
        self,
        *,
        goal: str,
        run_system1: Callable[[], Awaitable[AgentAttempt | dict[str, Any]]],
        run_system2: Callable[
            [AttemptEvaluation | DecisionRouteResult | None], Awaitable[AgentAttempt | dict[str, Any]]
        ],
        context: str = "",
        session_id: str = "",
    ) -> OrchestratorOutcome:
        """Execute one task under the configured System 1 / Decision / System 2 policy."""
        pre: DecisionRouteResult | None = None
        post: AttemptEvaluation | None = None
        dec_secs = 0.0
        events: list[dict[str, Any]] = []
        goal_preview = goal.strip().splitlines()[0][:160] if goal.strip() else ""

        if self.policy in {"pre_route", "hybrid"}:
            pre = await self.decision_client.route_task(
                goal, context, threshold=self.pre_route_threshold
            )
            dec_secs += pre.seconds
            direct_s2 = pre.p_system2 >= self.pre_route_threshold
            self._emit_event(
                events,
                session_id=session_id,
                event_type="orchestrator_route",
                summary=f"Pre-route {'system2' if direct_s2 else 'system1'} (p_s2={pre.p_system2:.2f})",
                payload={
                    "policy": self.policy,
                    "p_system2": pre.p_system2,
                    "direct_s2": direct_s2,
                    "goal": goal_preview,
                    "escalate_threshold": self.escalate_threshold,
                    "max_system1_output_tokens": self.max_system1_output_tokens,
                },
            )
            if direct_s2:
                direct_reason = f"pre_route direct to System 2 (p_system2={pre.p_system2:.2f})"
                self._notify_lifecycle(
                    session_id=session_id,
                    event_type="orchestrator_s2_start",
                    summary="Running System 2 directly from pre-route",
                    payload={
                        "goal": goal_preview,
                        "policy": self.policy,
                        "escalated": False,
                        "direct_s2": True,
                        "p_fails": None,
                        "p_system2": pre.p_system2,
                        "reason": direct_reason,
                    },
                )
                s2 = _coerce_attempt(await run_system2(pre))
                self._notify_lifecycle(
                    session_id=session_id,
                    event_type="orchestrator_task_done",
                    summary=f"Completed via System 2 directly (${s2.usd:.2f})",
                    payload=self._task_done_payload(
                        goal=goal_preview,
                        selected_system="system2",
                        escalated=False,
                        direct_s2=True,
                        p_fails=None,
                        p_system2=pre.p_system2,
                        tokens_out=s2.tokens_out,
                        s1_seconds=0.0,
                        s2_seconds=s2.seconds,
                        decision_seconds=dec_secs,
                        s2_usd=s2.usd,
                        reason=direct_reason,
                        exit_status=s2.exit_status,
                    ),
                )
                return OrchestratorOutcome(
                    policy=self.policy,
                    selected_system="system2",
                    escalated=False,
                    pre_route=pre,
                    post_eval=None,
                    final_diff=s2.diff,
                    system1_seconds=0.0,
                    system2_seconds=s2.seconds,
                    decision_seconds=round(dec_secs, 3),
                    system1_usd=0.0,
                    system2_usd=s2.usd,
                    decision_usd=0.0,
                    events=events,
                )

        self._notify_lifecycle(
            session_id=session_id,
            event_type="orchestrator_s1_start",
            summary="Starting System 1 attempt",
            payload={
                "goal": goal_preview,
                "policy": self.policy,
                "escalate_threshold": self.escalate_threshold,
                "max_system1_output_tokens": self.max_system1_output_tokens,
            },
        )
        s1 = _coerce_attempt(await run_system1())
        if self.policy == "pre_route":
            pre_s1_reason = "pre_route kept on System 1"
            self._notify_lifecycle(
                session_id=session_id,
                event_type="orchestrator_task_done",
                summary="Completed on System 1 (pre-route)",
                payload=self._task_done_payload(
                    goal=goal_preview,
                    selected_system="system1",
                    escalated=False,
                    direct_s2=False,
                    p_fails=None,
                    p_system2=pre.p_system2 if pre else None,
                    tokens_out=s1.tokens_out,
                    s1_seconds=s1.seconds,
                    s2_seconds=0.0,
                    decision_seconds=dec_secs,
                    s2_usd=0.0,
                    reason=pre_s1_reason,
                    exit_status=s1.exit_status,
                ),
            )
            return OrchestratorOutcome(
                policy=self.policy,
                selected_system="system1",
                escalated=False,
                pre_route=pre,
                post_eval=None,
                final_diff=s1.diff,
                system1_seconds=s1.seconds,
                system2_seconds=0.0,
                decision_seconds=round(dec_secs, 3),
                system1_usd=s1.usd,
                system2_usd=0.0,
                decision_usd=0.0,
                events=events,
            )

        self._notify_lifecycle(
            session_id=session_id,
            event_type="orchestrator_gate_start",
            summary="Scoring System 1 attempt at gate",
            payload={
                "goal": goal_preview,
                "policy": self.policy,
                "tokens_out": s1.tokens_out,
                "s1_seconds": s1.seconds,
                "exit_status": s1.exit_status,
                "steps": s1.steps,
                "escalate_threshold": self.escalate_threshold,
                "max_system1_output_tokens": self.max_system1_output_tokens,
            },
        )
        if self.max_system1_output_tokens > 0 and s1.tokens_out > self.max_system1_output_tokens:
            post = AttemptEvaluation(
                p_fails=1.0,
                p_system2=1.0,
                score=0.0,
                should_escalate=True,
                reason=(
                    f"auto-escalate: System 1 output tokens ({s1.tokens_out}) "
                    f"exceeded fluency budget ({self.max_system1_output_tokens})"
                ),
                raw_answers={},
                usage={"input_tokens": 0, "output_tokens": 0},
                seconds=0.0,
            )
        else:
            post = await self.decision_client.evaluate_attempt(
                goal,
                s1.diff,
                context,
                exit_status=s1.exit_status,
                steps=s1.steps,
                threshold=self.escalate_threshold,
            )
        dec_secs += post.seconds
        if not post.should_escalate:
            self._emit_event(
                events,
                session_id=session_id,
                event_type="orchestrator_accept_s1",
                summary=f"Accepted System 1 (p_fails={post.p_fails:.2f})",
                payload={
                    "policy": self.policy,
                    "p_fails": post.p_fails,
                    "p_system2": post.p_system2,
                    "goal": goal_preview,
                    "tokens_out": s1.tokens_out,
                    "s1_seconds": s1.seconds,
                    "reason": post.reason,
                    "exit_status": s1.exit_status,
                    "escalate_threshold": self.escalate_threshold,
                    "max_system1_output_tokens": self.max_system1_output_tokens,
                },
            )
            self._notify_lifecycle(
                session_id=session_id,
                event_type="orchestrator_task_done",
                summary=f"Accepted System 1 (p_fails={post.p_fails:.2f})",
                payload=self._task_done_payload(
                    goal=goal_preview,
                    selected_system="system1",
                    escalated=False,
                    direct_s2=False,
                    p_fails=post.p_fails,
                    p_system2=post.p_system2,
                    tokens_out=s1.tokens_out,
                    s1_seconds=s1.seconds,
                    s2_seconds=0.0,
                    decision_seconds=dec_secs,
                    s2_usd=0.0,
                    reason=post.reason,
                    exit_status=s1.exit_status,
                ),
            )
            return OrchestratorOutcome(
                policy=self.policy,
                selected_system="system1",
                escalated=False,
                pre_route=pre,
                post_eval=post,
                final_diff=s1.diff,
                system1_seconds=s1.seconds,
                system2_seconds=0.0,
                decision_seconds=round(dec_secs, 3),
                system1_usd=s1.usd,
                system2_usd=0.0,
                decision_usd=0.0,
                events=events,
            )

        self._emit_event(
            events,
            session_id=session_id,
            event_type="orchestrator_escalate",
            summary=f"Escalating to System 2: {post.reason}",
            payload={
                "policy": self.policy,
                "p_fails": post.p_fails,
                "p_system2": post.p_system2,
                "exit_status": s1.exit_status,
                "goal": goal_preview,
                "tokens_out": s1.tokens_out,
                "s1_seconds": s1.seconds,
                "reason": post.reason,
                "escalate_threshold": self.escalate_threshold,
                "max_system1_output_tokens": self.max_system1_output_tokens,
            },
        )
        self._notify_lifecycle(
            session_id=session_id,
            event_type="orchestrator_s2_start",
            summary="Escalated — running System 2",
            payload={
                "goal": goal_preview,
                "policy": self.policy,
                "escalated": True,
                "direct_s2": False,
                "p_fails": post.p_fails,
                "p_system2": post.p_system2,
                "reason": post.reason,
            },
        )
        s2 = _coerce_attempt(await run_system2(post))
        self._notify_lifecycle(
            session_id=session_id,
            event_type="orchestrator_task_done",
            summary=f"Completed via System 2 escalation (${s2.usd:.2f})",
            payload=self._task_done_payload(
                goal=goal_preview,
                selected_system="system2",
                escalated=True,
                direct_s2=False,
                p_fails=post.p_fails,
                p_system2=post.p_system2,
                tokens_out=s1.tokens_out,
                s1_seconds=s1.seconds,
                s2_seconds=s2.seconds,
                decision_seconds=dec_secs,
                s2_usd=s2.usd,
                reason=post.reason,
                exit_status=s1.exit_status,
            ),
        )
        return OrchestratorOutcome(
            policy=self.policy,
            selected_system="system2",
            escalated=True,
            pre_route=pre,
            post_eval=post,
            final_diff=s2.diff,
            system1_seconds=s1.seconds,
            system2_seconds=s2.seconds,
            decision_seconds=round(dec_secs, 3),
            system1_usd=s1.usd,
            system2_usd=s2.usd,
            decision_usd=0.0,
            events=events,
        )
