"""The gate: try the local model, judge its attempt, call the cloud model only when needed."""

from __future__ import annotations

import asyncio
import inspect
import math
import uuid
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from s2gate.backends.decision import (
    AttemptScore,
    BackendError,
    DecisionClient,
    PairwiseComparison,
)
from s2gate.config import OrchestratorConfig, load_config, resolve_decision_endpoint
from s2gate.diff_context import split_diff_by_file
from s2gate.guard import System1AbortError, System1Guard
from s2gate.verify import AttemptVerifier, CommandVerifier, VerificationResult, VerifierFn

if TYPE_CHECKING:
    from s2gate.batch import BatchResult, BatchTask

RiskMode = Literal["p_fails", "score5", "blend", "hybrid"]

DecidedBy = Literal[
    "decision_model",
    "unfinished",
    "token_cap",
    "time_cap",
    "step_cap",
    "loop_detected",
    "semantic_abort",
    "manual",
    "check_failed",
    "checks_passed",
    "pairwise_select",
    "pairwise_escalate",
    "budget_exceeded",
    "decision_error",
    "rules_only",
]


def compute_risk(
    p_fails: float,
    score: float,
    *,
    risk_mode: RiskMode = "p_fails",
    tokens_out: int = 0,
    telemetry_weight: float = 0.25,
    token_scale: int = 8000,
) -> float:
    """Compute bounded `[0, 1]` escalation risk from decision signals and optional telemetry."""
    pf = max(0.0, min(1.0, float(p_fails)))
    score5_risk = max(0.0, min(1.0, 1.0 - max(0.0, min(4.0, float(score))) / 4.0))
    if risk_mode == "p_fails":
        return pf
    if risk_mode == "score5":
        return score5_risk
    blend = 0.5 * (pf + score5_risk)
    if risk_mode == "blend":
        return blend
    weight = max(0.0, min(1.0, float(telemetry_weight)))
    scale = max(1, int(token_scale))
    tok_norm = min(1.0, max(0, int(tokens_out)) / float(scale))
    return max(0.0, min(1.0, (1.0 - weight) * blend + weight * tok_norm))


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
    risk: float | None = Field(default=None, ge=0.0, le=1.0)
    should_escalate: bool
    reason: str = ""
    decided_by: DecidedBy = "decision_model"
    verification: VerificationResult | None = None
    raw_answers: dict[str, Any] = Field(default_factory=dict)
    usage: dict[str, Any] = Field(default_factory=dict)
    seconds: float = 0.0

    def handoff_summary(self, *, max_chars: int = 4000) -> str:
        """Render escalation diagnostics (reason, score, verification output) for System 2."""
        risk_part = f", risk={self.risk:.2f}" if self.risk is not None else ""
        lines = [
            f"Escalation reason: {self.reason}",
            (
                f"Decided by: {self.decided_by} "
                f"(p_fails={self.p_fails:.2f}, p_system2={self.p_system2:.2f}{risk_part})"
            ),
        ]
        per_file = self.raw_answers.get("per_file") if isinstance(self.raw_answers, dict) else None
        if isinstance(per_file, list) and per_file:
            worst = sorted(
                (item for item in per_file if isinstance(item, dict)),
                key=lambda item: (-float(item.get("p_fails") or 0.0), float(item.get("score") or 0.0)),
            )[:3]
            if worst:
                summary_items = ", ".join(
                    f"{it.get('path', '?')} (p_fails={float(it.get('p_fails') or 0.0):.2f}, "
                    f"score={float(it.get('score') or 0.0):.1f})"
                    for it in worst
                )
                lines.append(f"Per-file riskiest hunks: {summary_items}")
        if self.verification is not None:
            if self.verification.passed:
                lines.append(f"Verification checks passed: {self.verification.summary}")
            else:
                lines.append(
                    "Verification failures:\n"
                    + self.verification.failure_report(max_chars=max(500, max_chars - 200))
                )
        text = "\n".join(lines)
        if len(text) <= max_chars:
            return text
        marker = "\n...[truncated]"
        keep = max(0, max_chars - len(marker))
        return text[:keep] + marker


class OrchestratorOutcome(BaseModel):
    """What `SystemOrchestrator.run_task` did with one task."""

    task_id: str = Field(default="", description="The id every event of this task carries")
    selected_system: Literal["system1", "system2"]
    escalated: bool = False
    post_eval: AttemptEvaluation
    final_diff: str = ""
    system1: AgentAttempt
    system1_retry: AgentAttempt | None = None
    system2: AgentAttempt | None = None
    pairwise: PairwiseComparison | None = None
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


class CloudBudgetExceededError(RuntimeError):
    """Raised when `max_cloud_usd` prevents System 2 escalation and no valid local patch exists."""

    def __init__(
        self,
        system1: AgentAttempt,
        post_eval: AttemptEvaluation,
        *,
        decision_usd: float = 0.0,
    ) -> None:
        super().__init__("cloud budget cap reached before System 2 escalation")
        self.system1 = system1
        self.post_eval = post_eval
        self.decision_usd = decision_usd


def _coerce_attempt(res: AgentAttempt | dict[str, Any]) -> AgentAttempt:
    if isinstance(res, AgentAttempt):
        return res
    return AgentAttempt.model_validate(res)


def _accepts_positional_arg(fn: Callable[..., Any], *preferred_names: str) -> bool:
    """Return True if `fn` expects one positional argument (optionally named in `preferred_names`)."""
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            return param.default is inspect.Parameter.empty or param.name in preferred_names
    return False


def _accepts_guard(fn: Callable[..., Any]) -> bool:
    """Return True if `run_system1` expects a positional `System1Guard` argument."""
    return _accepts_positional_arg(fn, "guard")


def rule_escalation(
    attempt: AgentAttempt,
    *,
    max_system1_output_tokens: int = 0,
    max_system1_seconds: float = 0.0,
    max_system1_steps: int = 0,
) -> tuple[DecidedBy, str] | None:
    """Return why a local attempt goes to the cloud model without asking the decision model.

    Rules apply in this order: the attempt did not finish (no patch, or `completed` is false),
    it wrote more output tokens than the cap, it ran longer than the time cap, or it took more
    steps than the step cap. `None` means no rule fired.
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
    if max_system1_seconds > 0 and attempt.seconds > max_system1_seconds:
        return (
            "time_cap",
            f"auto-escalate: local attempt ran {attempt.seconds:.1f}s, "
            f"over the cap of {max_system1_seconds:.1f}s",
        )
    if max_system1_steps > 0 and attempt.steps > max_system1_steps:
        return (
            "step_cap",
            f"auto-escalate: local attempt took {attempt.steps} steps, "
            f"over the cap of {max_system1_steps}",
        )
    return None


def _unscored(
    decided_by: DecidedBy,
    reason: str,
    *,
    escalate: bool,
    verification: VerificationResult | None = None,
) -> AttemptEvaluation:
    certain = 1.0 if escalate else 0.0
    return AttemptEvaluation(
        p_fails=certain,
        p_system2=certain,
        score=0.0,
        risk=certain,
        should_escalate=escalate,
        reason=reason,
        decided_by=decided_by,
        verification=verification,
        usage={"input_tokens": 0, "output_tokens": 0},
        seconds=0.0,
    )


async def _run_verifier(
    verifier: AttemptVerifier | VerifierFn, goal: str, attempt: AgentAttempt
) -> VerificationResult:
    if isinstance(verifier, AttemptVerifier):
        return await verifier.verify_attempt(goal, attempt)
    raw = await verifier(goal, attempt)
    if isinstance(raw, VerificationResult):
        return raw
    passed = bool(raw)
    return VerificationResult(passed=passed, summary="checks passed" if passed else "checks failed")


class SystemOrchestrator:
    """Runs one task through the local model, the decision model and, if needed, the cloud model."""

    def __init__(
        self,
        decision_client: AttemptScorer | ScorerFn | None = None,
        *,
        escalate_threshold: float | None = None,
        max_system1_output_tokens: int = 0,
        max_system1_seconds: float = 0.0,
        max_system1_steps: int = 0,
        max_repeated_actions: int = 0,
        verifier: AttemptVerifier | VerifierFn | None = None,
        on_checks_pass: Literal["continue", "accept"] = "continue",
        risk_mode: RiskMode = "p_fails",
        hybrid_telemetry_weight: float = 0.25,
        hybrid_token_scale: int = 8000,
        split_large_diffs: bool = False,
        retry_threshold: float | None = None,
        retry_on_failure: bool = False,
        pairwise_escalate_threshold: float = 0.35,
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
        self.max_system1_seconds = max_system1_seconds
        self.max_system1_steps = max_system1_steps
        self.max_repeated_actions = max_repeated_actions
        self.verifier = verifier
        self.on_checks_pass = on_checks_pass
        self.risk_mode: RiskMode = risk_mode
        self.hybrid_telemetry_weight = hybrid_telemetry_weight
        self.hybrid_token_scale = hybrid_token_scale
        self.split_large_diffs = split_large_diffs
        self.retry_threshold = retry_threshold
        self.retry_on_failure = retry_on_failure
        self.pairwise_escalate_threshold = pairwise_escalate_threshold
        self.on_decision_error = on_decision_error
        self.decision_usd_per_mtok_input = decision_usd_per_mtok_input
        self.on_event = on_event

    @classmethod
    def from_config(
        cls,
        settings: OrchestratorConfig | None = None,
        *,
        workspace: Path | None = None,
        verifier: AttemptVerifier | VerifierFn | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> SystemOrchestrator:
        """Build the gate and its decision client from settings.

        With no argument this reads `~/.s2gate/config.toml` (see `load_config`).
        """
        if settings is None:
            settings = load_config(workspace=workspace).orchestrator
        effective_verifier = verifier
        if effective_verifier is None and settings.verify_commands:
            effective_verifier = CommandVerifier(
                settings.verify_commands,
                cwd=workspace,
                timeout_seconds=settings.verify_timeout_seconds,
            )
        client: DecisionClient | None = None
        if settings.decision_provider != "none":
            base_url, api_key = resolve_decision_endpoint(settings)
            client = DecisionClient(
                provider=settings.decision_provider,
                base_url=base_url,
                model=settings.decision_model,
                api_key=api_key,
                timeout_seconds=settings.timeout_seconds,
                max_diff_chars=settings.max_diff_chars,
                max_context_chars=settings.max_context_chars,
            )
        return cls(
            client,
            escalate_threshold=settings.escalate_threshold,
            max_system1_output_tokens=settings.max_system1_output_tokens,
            max_system1_seconds=settings.max_system1_seconds,
            max_system1_steps=settings.max_system1_steps,
            max_repeated_actions=settings.max_repeated_actions,
            verifier=effective_verifier,
            on_checks_pass=settings.on_checks_pass,
            risk_mode=settings.risk_mode,
            hybrid_telemetry_weight=settings.hybrid_telemetry_weight,
            hybrid_token_scale=settings.hybrid_token_scale,
            split_large_diffs=settings.split_large_diffs,
            retry_threshold=settings.retry_threshold,
            retry_on_failure=settings.retry_on_failure,
            pairwise_escalate_threshold=settings.pairwise_escalate_threshold,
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

        Rules of `rule_escalation` apply first at $0. Next, if a `verifier` is configured, local
        checks run: any failure escalates immediately (`check_failed`); passing checks either keep
        the patch (`checks_passed` when `on_checks_pass == "accept"`) or proceed to the decision
        model / rules-only stage.
        """
        rule = rule_escalation(
            attempt,
            max_system1_output_tokens=self.max_system1_output_tokens,
            max_system1_seconds=self.max_system1_seconds,
            max_system1_steps=self.max_system1_steps,
        )
        if rule is not None:
            decided_by, reason = rule
            return _unscored(decided_by, reason, escalate=True)

        verification: VerificationResult | None = None
        if self.verifier is not None:
            verification = await _run_verifier(self.verifier, goal, attempt)
            if not verification.passed:
                detail = verification.summary or verification.error or "verification failed"
                return _unscored(
                    "check_failed",
                    f"auto-escalate: verification failed ({detail})",
                    escalate=True,
                    verification=verification,
                )
            if self.on_checks_pass == "accept":
                detail = verification.summary or "all checks passed"
                return _unscored(
                    "checks_passed",
                    f"accept System 1: verification passed ({detail})",
                    escalate=False,
                    verification=verification,
                )

        if self.decision_client is None:
            return _unscored(
                "rules_only",
                "accept System 1 (rules-only mode, no decision model)",
                escalate=False,
                verification=verification,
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
                max_diff = int(getattr(self.decision_client, "max_diff_chars", 16_000))
                max_ctx = int(getattr(self.decision_client, "max_context_chars", 12_000))
                split_scorer = getattr(self.decision_client, "score_attempt_by_file", None)
                over_budget = len(attempt.diff) > max_diff or len(attempt.context) > max_ctx
                if (
                    self.split_large_diffs
                    and callable(split_scorer)
                    and over_budget
                    and len(split_diff_by_file(attempt.diff)) > 1
                ):
                    scored = await split_scorer(
                        goal, attempt.diff, attempt.context, steps=attempt.steps
                    )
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
                "decision_error",
                f"decision model unavailable, {action}: {exc}",
                escalate=escalate,
                verification=verification,
            )
        threshold = self.escalate_threshold
        risk = compute_risk(
            scored.p_fails,
            scored.score,
            risk_mode=self.risk_mode,
            tokens_out=attempt.tokens_out,
            telemetry_weight=self.hybrid_telemetry_weight,
            token_scale=self.hybrid_token_scale,
        )
        should_escalate = risk >= threshold
        if self.risk_mode == "p_fails":
            reason = (
                f"escalate (p_fails={scored.p_fails:.2f} >= {threshold:.2f}, p_system2={scored.p_system2:.2f})"
                if should_escalate
                else f"accept System 1 (p_fails={scored.p_fails:.2f} < {threshold:.2f}, p_system2={scored.p_system2:.2f})"
            )
        else:
            op = ">=" if should_escalate else "<"
            verb = "escalate" if should_escalate else "accept System 1"
            reason = (
                f"{verb} (risk[{self.risk_mode}]={risk:.2f} {op} {threshold:.2f}, "
                f"p_fails={scored.p_fails:.2f}, score={scored.score:.1f}/4)"
            )
        return AttemptEvaluation(
            p_fails=scored.p_fails,
            p_system2=scored.p_system2,
            score=scored.score,
            risk=risk,
            should_escalate=should_escalate,
            reason=reason,
            decided_by="decision_model",
            verification=verification,
            raw_answers=scored.raw_answers,
            usage=scored.usage,
            seconds=scored.seconds,
        )

    def _decision_usd_for_tokens(self, tokens_in: int) -> float:
        return round(max(0, tokens_in) * self.decision_usd_per_mtok_input / 1_000_000.0, 6)

    def _decision_usd(self, verdict: AttemptEvaluation) -> float:
        tokens_in = int(verdict.usage.get("input_tokens") or 0)
        return self._decision_usd_for_tokens(tokens_in)

    async def run_task(
        self,
        *,
        goal: str,
        run_system1: Callable[..., Awaitable[AgentAttempt | dict[str, Any]]],
        run_system2: Callable[[AttemptEvaluation], Awaitable[AgentAttempt | dict[str, Any]]],
        run_system1_retry: Callable[..., Awaitable[AgentAttempt | dict[str, Any]]] | None = None,
        session_id: str = "",
        _allow_escalation: Callable[[], bool] | None = None,
    ) -> OrchestratorOutcome:
        """Run one task: local attempt, verdict, and the cloud model only if the gate opens.

        `run_system1` runs your agent on the local model (taking zero arguments or a single
        `System1Guard` argument for live mid-run aborts). `run_system2` runs it on the cloud model
        and receives the verdict that opened the gate. Errors raised by either function are not
        caught (other than `System1AbortError` or wall-clock expiration).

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
            "risk_mode": self.risk_mode,
        }

        self._event(
            None,
            session_id=session_id,
            task_id=task_id,
            event_type="orchestrator_s1_start",
            summary="Starting System 1 attempt",
            payload=dict(settings),
        )

        guard = System1Guard(
            max_output_tokens=self.max_system1_output_tokens,
            max_seconds=self.max_system1_seconds,
            max_steps=self.max_system1_steps,
            max_repeated_actions=self.max_repeated_actions,
        )

        async def _invoke_s1() -> AgentAttempt | dict[str, Any]:
            if _accepts_guard(run_system1):
                return await run_system1(guard)
            return await run_system1()

        live_abort: System1AbortError | None = None
        s1_raw: AgentAttempt | dict[str, Any] | None = None
        try:
            if self.max_system1_seconds > 0:
                async with asyncio.timeout(self.max_system1_seconds) as cm:
                    s1_raw = await _invoke_s1()
            else:
                s1_raw = await _invoke_s1()
        except TimeoutError:
            if self.max_system1_seconds <= 0 or not cm.expired():
                raise
            live_abort = guard.abort(
                "time_cap",
                f"elapsed time exceeded cap of {self.max_system1_seconds:.1f}s",
            )
        except System1AbortError as exc:
            live_abort = exc

        if live_abort is not None:
            s1 = guard.to_aborted_attempt(diff=live_abort.partial_diff)
            s1_facts = {
                "tokens_out": s1.tokens_out,
                "s1_seconds": s1.seconds,
                "exit_status": s1.exit_status,
            }
            verdict = _unscored(
                live_abort.decided_by, f"live-abort: {live_abort.reason}", escalate=True
            )
            self._event(
                None,
                session_id=session_id,
                task_id=task_id,
                event_type="orchestrator_s1_abort",
                summary=f"Aborted System 1 early ({live_abort.decided_by}): {live_abort.reason}",
                payload={
                    **settings,
                    **s1_facts,
                    "decided_by": live_abort.decided_by,
                    "reason": live_abort.reason,
                    "steps": s1.steps,
                },
            )
        elif guard.aborted and guard.abort_error is not None:
            live_abort = guard.abort_error
            assert s1_raw is not None
            coerced = _coerce_attempt(s1_raw)
            s1 = coerced.model_copy(
                update={
                    "completed": False,
                    "exit_status": coerced.exit_status or f"Aborted:{live_abort.decided_by}",
                    "tokens_out": max(coerced.tokens_out, guard.tokens_out),
                    "steps": max(coerced.steps, guard.steps),
                    "seconds": coerced.seconds or round(guard.elapsed_seconds, 3),
                }
            )
            s1_facts = {
                "tokens_out": s1.tokens_out,
                "s1_seconds": s1.seconds,
                "exit_status": s1.exit_status,
            }
            verdict = _unscored(
                live_abort.decided_by, f"live-abort: {live_abort.reason}", escalate=True
            )
            self._event(
                None,
                session_id=session_id,
                task_id=task_id,
                event_type="orchestrator_s1_abort",
                summary=f"Aborted System 1 early ({live_abort.decided_by}): {live_abort.reason}",
                payload={
                    **settings,
                    **s1_facts,
                    "decided_by": live_abort.decided_by,
                    "reason": live_abort.reason,
                    "steps": s1.steps,
                },
            )
        else:
            assert s1_raw is not None
            s1 = _coerce_attempt(s1_raw)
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
            if verdict.verification is not None:
                self._event(
                    None,
                    session_id=session_id,
                    task_id=task_id,
                    event_type="orchestrator_verify_done",
                    summary=verdict.verification.summary
                    or ("Verification passed" if verdict.verification.passed else "Verification failed"),
                    payload={
                        **settings,
                        **s1_facts,
                        "passed": verdict.verification.passed,
                        "summary": verdict.verification.summary,
                        "verify_seconds": verdict.verification.seconds,
                        "checks_count": len(verdict.verification.checks),
                    },
                )

        initial_s1 = s1
        selected_s1 = s1
        s1_retry: AgentAttempt | None = None
        pairwise: PairwiseComparison | None = None

        total_dec_in = guard.progress_input_tokens + int(verdict.usage.get("input_tokens") or 0)
        total_dec_sec = sum(c.seconds for c in guard.progress_checks) + float(verdict.seconds)

        # 3-zone uncertain band [retry_threshold, escalate_threshold) or failed S1 retry
        verdict_risk = verdict.risk if verdict.risk is not None else verdict.p_fails
        retry_reason: str | None = None
        if run_system1_retry is not None:
            if self.retry_on_failure and verdict.should_escalate:
                retry_reason = f"retry_on_failure ({verdict.decided_by}: {verdict.reason})"
            elif (
                self.retry_threshold is not None
                and verdict.decided_by == "decision_model"
                and not verdict.should_escalate
                and verdict_risk >= self.retry_threshold
            ):
                retry_reason = (
                    f"uncertain zone (risk={verdict_risk:.2f} in "
                    f"[{self.retry_threshold:.2f}, {self.escalate_threshold:.2f}))"
                )

        if retry_reason is not None and run_system1_retry is not None:
            if _accepts_positional_arg(run_system1_retry, "verdict", "evaluation"):
                retry_raw = await run_system1_retry(verdict)
            else:
                retry_raw = await run_system1_retry()
            s1_retry = _coerce_attempt(retry_raw)
            retry_verdict = await self.judge(goal, s1_retry)
            total_dec_in += int(retry_verdict.usage.get("input_tokens") or 0)
            total_dec_sec += float(retry_verdict.seconds)
            self._event(
                events,
                session_id=session_id,
                task_id=task_id,
                event_type="orchestrator_s1_retry",
                summary=f"Retried System 1 ({retry_reason})",
                payload={
                    **settings,
                    "retry_reason": retry_reason,
                    "tokens_out": s1_retry.tokens_out,
                    "s1_seconds": s1_retry.seconds,
                    "steps": s1_retry.steps,
                    "p_fails": retry_verdict.p_fails,
                    "risk": retry_verdict.risk
                    if retry_verdict.risk is not None
                    else retry_verdict.p_fails,
                },
            )

            has_a = bool(initial_s1.diff.strip())
            has_b = bool(s1_retry.diff.strip())
            if not has_a and not has_b:
                selected_s1 = s1_retry
                verdict = retry_verdict
            elif not has_a and has_b:
                selected_s1 = s1_retry
                verdict = retry_verdict
            elif has_a and not has_b:
                selected_s1 = initial_s1
            else:
                comparer = (
                    getattr(self.decision_client, "compare_attempts", None)
                    if self.decision_client is not None
                    else None
                )
                if callable(comparer):
                    try:
                        pairwise = await comparer(
                            goal,
                            initial_s1.diff,
                            s1_retry.diff,
                            context_a=initial_s1.context,
                            context_b=s1_retry.context,
                            steps_a=initial_s1.steps,
                            steps_b=s1_retry.steps,
                        )
                    except BackendError:
                        if self.on_decision_error == "raise":
                            raise
                        pairwise = None

                if pairwise is not None:
                    total_dec_in += int(pairwise.usage.get("input_tokens") or 0)
                    total_dec_sec += float(pairwise.seconds)
                    self._event(
                        events,
                        session_id=session_id,
                        task_id=task_id,
                        event_type="orchestrator_pairwise",
                        summary=(
                            f"Pairwise preferred {pairwise.preferred} "
                            f"(p_both_bad={pairwise.p_both_bad:.2f})"
                        ),
                        payload={
                            **settings,
                            "preferred": pairwise.preferred,
                            "p_a_better": pairwise.p_a_better,
                            "p_b_better": pairwise.p_b_better,
                            "p_both_bad": pairwise.p_both_bad,
                            "swap_consistent": pairwise.swap_consistent,
                        },
                    )
                    orig_r = verdict.risk if verdict.risk is not None else verdict.p_fails
                    retry_r = (
                        retry_verdict.risk if retry_verdict.risk is not None else retry_verdict.p_fails
                    )
                    if pairwise.preferred == "A":
                        cand_label, selected_s1, cand_verdict = "system1", initial_s1, verdict
                    elif pairwise.preferred == "B":
                        cand_label, selected_s1, cand_verdict = "system1_retry", s1_retry, retry_verdict
                    else:
                        a_bad = (verdict.decided_by == "check_failed", orig_r)
                        b_bad = (retry_verdict.decided_by == "check_failed", retry_r)
                        if b_bad <= a_bad:
                            cand_label, selected_s1, cand_verdict = "system1_retry", s1_retry, retry_verdict
                        else:
                            cand_label, selected_s1, cand_verdict = "system1", initial_s1, verdict

                    pairwise_bad = (
                        pairwise.preferred == "neither"
                        or pairwise.p_both_bad >= self.pairwise_escalate_threshold
                    )
                    final_escalate = pairwise_bad or cand_verdict.should_escalate
                    final_decided_by: DecidedBy = (
                        "pairwise_escalate"
                        if pairwise_bad
                        else (
                            "pairwise_select"
                            if not final_escalate
                            else cand_verdict.decided_by
                        )
                    )
                    verdict = AttemptEvaluation(
                        p_fails=cand_verdict.p_fails,
                        p_system2=cand_verdict.p_system2,
                        score=cand_verdict.score,
                        risk=cand_verdict.risk,
                        should_escalate=final_escalate,
                        reason=(
                            f"pairwise {pairwise.preferred}: p_both_bad={pairwise.p_both_bad:.2f} "
                            f"(candidate={cand_label}; {cand_verdict.reason})"
                        ),
                        decided_by=final_decided_by,
                        verification=cand_verdict.verification,
                        raw_answers={
                            **(cand_verdict.raw_answers or {}),
                            "selected_candidate": cand_label,
                        },
                        usage=cand_verdict.usage,
                        seconds=cand_verdict.seconds,
                    )
                else:
                    orig_r = verdict.risk if verdict.risk is not None else verdict.p_fails
                    retry_r = (
                        retry_verdict.risk if retry_verdict.risk is not None else retry_verdict.p_fails
                    )
                    a_rank = (verdict.decided_by == "check_failed", orig_r)
                    b_rank = (retry_verdict.decided_by == "check_failed", retry_r)
                    if b_rank <= a_rank:
                        selected_s1 = s1_retry
                        verdict = retry_verdict
                    else:
                        selected_s1 = initial_s1

            s1_facts = {
                "tokens_out": selected_s1.tokens_out,
                "s1_seconds": selected_s1.seconds,
                "exit_status": selected_s1.exit_status,
            }

        decision_usd = self._decision_usd_for_tokens(total_dec_in)
        decision_seconds_total = round(total_dec_sec, 3)
        verdict_facts = {
            "p_fails": verdict.p_fails,
            "p_system2": verdict.p_system2,
            "score": round(verdict.score, 4),
            "risk": verdict.risk if verdict.risk is not None else verdict.p_fails,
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
                "decision_seconds": decision_seconds_total,
                "s2_usd": s2.usd if s2 else 0.0,
                "decision_usd": decision_usd,
            }

        def outcome(
            selected: Literal["system1", "system2"], s2: AgentAttempt | None
        ) -> OrchestratorOutcome:
            return OrchestratorOutcome(
                task_id=task_id,
                selected_system=selected,
                escalated=s2 is not None,
                post_eval=verdict,
                final_diff=s2.diff if s2 else selected_s1.diff,
                system1=initial_s1,
                system1_retry=s1_retry,
                system2=s2,
                pairwise=pairwise,
                system1_seconds=initial_s1.seconds + (s1_retry.seconds if s1_retry else 0.0),
                system2_seconds=s2.seconds if s2 else 0.0,
                decision_seconds=decision_seconds_total,
                system1_usd=initial_s1.usd + (s1_retry.usd if s1_retry else 0.0),
                system2_usd=s2.usd if s2 else 0.0,
                decision_usd=decision_usd,
                events=events,
            )

        if verdict.should_escalate and _allow_escalation is not None and not _allow_escalation():
            if selected_s1.diff.strip():
                verdict = AttemptEvaluation(
                    p_fails=verdict.p_fails,
                    p_system2=verdict.p_system2,
                    score=verdict.score,
                    risk=verdict.risk,
                    should_escalate=False,
                    reason=f"cloud budget cap reached, keeping local patch ({verdict.reason})",
                    decided_by="budget_exceeded",
                    verification=verdict.verification,
                    raw_answers=verdict.raw_answers,
                    usage=verdict.usage,
                    seconds=verdict.seconds,
                )
                verdict_facts = {
                    "p_fails": verdict.p_fails,
                    "p_system2": verdict.p_system2,
                    "score": round(verdict.score, 4),
                    "risk": verdict.risk if verdict.risk is not None else verdict.p_fails,
                    "reason": verdict.reason,
                    "decided_by": verdict.decided_by,
                }
            else:
                raise CloudBudgetExceededError(selected_s1, verdict, decision_usd=decision_usd)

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
            raise EmptyCloudAttemptError(selected_s1, s2, verdict, decision_usd=decision_usd)
        self._event(
            None,
            session_id=session_id,
            task_id=task_id,
            event_type="orchestrator_task_done",
            summary=f"Completed via System 2 escalation (${s2.usd:.2f})",
            payload=done_payload("system2", s2),
        )
        return outcome("system2", s2)

    async def run_batch(
        self,
        tasks: Sequence[BatchTask],
        *,
        concurrency: int = 1,
        max_cloud_usd: float = 0.0,
        on_budget_exceeded: Literal["stop", "keep_local"] = "stop",
        checkpoint_path: str | Path | None = None,
        session_id: str = "",
    ) -> BatchResult:
        """Run many tasks concurrently through this gate with optional budget cap and checkpointing."""
        from s2gate.batch import run_batch as _run_batch

        return await _run_batch(
            self,
            tasks,
            concurrency=concurrency,
            max_cloud_usd=max_cloud_usd,
            on_budget_exceeded=on_budget_exceeded,
            checkpoint_path=checkpoint_path,
            session_id=session_id,
        )

    def run_task_sync(
        self,
        *,
        goal: str,
        run_system1: Callable[..., AgentAttempt | dict[str, Any]],
        run_system2: Callable[[AttemptEvaluation], AgentAttempt | dict[str, Any]],
        session_id: str = "",
    ) -> OrchestratorOutcome:
        """Blocking form of `run_task` for agent loops that are plain functions.

        Each function runs in a worker thread. Call this from ordinary code, not from inside a
        running event loop.
        """
        if _accepts_guard(run_system1):

            async def _system1_with_guard(guard: System1Guard) -> AgentAttempt | dict[str, Any]:
                return await asyncio.to_thread(run_system1, guard)

            s1_async: Callable[..., Awaitable[AgentAttempt | dict[str, Any]]] = _system1_with_guard
        else:

            async def _system1_no_guard() -> AgentAttempt | dict[str, Any]:
                return await asyncio.to_thread(run_system1)

            s1_async = _system1_no_guard

        async def _system2(verdict: AttemptEvaluation) -> AgentAttempt | dict[str, Any]:
            return await asyncio.to_thread(run_system2, verdict)

        return asyncio.run(
            self.run_task(
                goal=goal, run_system1=s1_async, run_system2=_system2, session_id=session_id
            )
        )
