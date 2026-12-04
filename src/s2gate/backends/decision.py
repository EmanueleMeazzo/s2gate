"""Decision-model client (`Microsoft-Decision-1` / `vllm-sr/d3`) for System 1 <-> System 2 routing."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field


class BackendError(RuntimeError):
    """Raised when a decision backend request is invalid or fails."""

_SCORE5_CRITERIA = [
    "Very unlikely to resolve it",
    "Unlikely to resolve it",
    "Could go either way",
    "Likely to resolve it",
    "Very likely to resolve it",
]


class DecisionRouteResult(BaseModel):
    """Structured pre-task routing output from a SystemOne decision model."""

    choice: Literal["system1", "system2"]
    p_system2: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    raw_answers: dict[str, Any] = Field(default_factory=dict)
    usage: dict[str, Any] = Field(default_factory=dict)
    seconds: float = 0.0


class AttemptEvaluation(BaseModel):
    """Post-attempt acceptance or escalation verdict on a System 1 candidate patch."""

    p_fails: float = Field(ge=0.0, le=1.0)
    p_system2: float = Field(ge=0.0, le=1.0)
    score: float = 0.0
    should_escalate: bool
    reason: str = ""
    raw_answers: dict[str, Any] = Field(default_factory=dict)
    usage: dict[str, Any] = Field(default_factory=dict)
    seconds: float = 0.0


class DecisionClient:
    """Async HTTP client for Azure AI Foundry SystemOne and local vLLM-SR decision endpoints."""

    def __init__(
        self,
        *,
        provider: Literal["azure_foundry", "vllm_systemone"] = "azure_foundry",
        base_url: str,
        model: str = "decision-1",
        api_key: str = "",
        timeout_seconds: float = 30.0,
    ) -> None:
        cleaned = base_url.strip().rstrip("/")
        if not cleaned:
            raise BackendError("DecisionClient requires a non-empty base_url")
        if provider == "azure_foundry" and cleaned.endswith("/anthropic"):
            cleaned = cleaned.removesuffix("/anthropic")
        elif provider == "azure_foundry" and cleaned.endswith("/openai/v1"):
            cleaned = cleaned.removesuffix("/openai/v1")
        self.provider = provider
        self.base_url = cleaned
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.last_usage: dict[str, Any] | None = None
        self.last_seconds: float = 0.0

    def _endpoint_and_headers(self) -> tuple[str, dict[str, str]]:
        headers = {"Content-Type": "application/json"}
        if self.provider == "azure_foundry":
            if not self.api_key:
                raise BackendError("Missing API key for Azure AI Foundry DecisionClient")
            headers["api-key"] = self.api_key
            return f"{self.base_url}/providers/microsoft/v1/systemone", headers
        headers["Authorization"] = f"Bearer {self.api_key or 'local'}"
        return f"{self.base_url}/systemone", headers

    async def query(self, state: str, questions: dict[str, Any]) -> dict[str, Any]:
        """Send one structured `/systemone` forward-pass query and return parsed JSON body."""
        url, headers = self._endpoint_and_headers()
        payload = {"model": self.model, "state": state, "questions": questions}
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp: httpx.Response | None = None
            for attempt in range(4):
                resp = await client.post(url, headers=headers, json=payload)
                if resp.status_code not in {408, 429, 500, 502, 503, 504}:
                    break
                await asyncio.sleep(2**attempt)
        self.last_seconds = round(time.perf_counter() - started, 3)
        assert resp is not None
        if resp.status_code >= 400:
            raise BackendError(f"Decision HTTP {resp.status_code}: {resp.text[:300]}")
        body = resp.json()
        self.last_usage = dict(body.get("usage") or {})
        return body

    async def route_task(
        self,
        goal: str,
        context: str = "",
        *,
        threshold: float = 0.5,
    ) -> DecisionRouteResult:
        """Predict before execution whether to route `goal` to `system1` or `system2`."""
        state = f"## Task\n{goal}"
        if context.strip():
            state += f"\n\n## Context\n{context}"
        questions = {
            "route": {
                "type": "choice",
                "instructions": (
                    "Should this task be handled by a fast local System 1 coding model (system1) "
                    "or escalated directly to a frontier System 2 model (system2)?"
                ),
                "criteria": {
                    "system1": "Localized, self-contained task likely solvable cleanly by a fast small coding agent",
                    "system2": "Architectural, multi-file, or subtle task best handled by a frontier model",
                },
            },
            "difficulty": {
                "type": "score",
                "instructions": "How likely is a strong coding agent to fail or need deep exploration on this task?",
                "criteria": ["Trivial", "Simple", "Moderate", "Hard", "Very hard"],
            },
        }
        body = await self.query(state, questions)
        answers = body.get("answers") or {}
        route_ans = answers.get("route") or {}
        probs = route_ans.get("probabilities") or {}
        p_s2 = float(probs.get("system2", 0.5))
        p_s2 = max(0.0, min(1.0, p_s2))
        choice: Literal["system1", "system2"] = "system2" if p_s2 >= threshold else "system1"
        conf = float(route_ans.get("confidence", abs(p_s2 - 0.5) * 2.0))
        conf = max(0.0, min(1.0, conf))
        return DecisionRouteResult(
            choice=choice,
            p_system2=p_s2,
            confidence=conf,
            raw_answers=answers,
            usage=dict(body.get("usage") or {}),
            seconds=self.last_seconds,
        )

    async def evaluate_attempt(
        self,
        goal: str,
        diff: str,
        context: str = "",
        *,
        exit_status: str = "Submitted",
        steps: int = 0,
        threshold: float = 0.5,
    ) -> AttemptEvaluation:
        """Evaluate a System 1 attempt and decide whether to accept or escalate to System 2."""
        if not diff.strip() or exit_status != "Submitted":
            return AttemptEvaluation(
                p_fails=1.0,
                p_system2=1.0,
                score=0.0,
                should_escalate=True,
                reason=f"auto-escalate: incomplete System 1 exit_status={exit_status!r} (patch_chars={len(diff)})",
                raw_answers={},
                usage={"input_tokens": 0, "output_tokens": 0},
                seconds=0.0,
            )

        state = (
            f"## Issue\n{goal}\n\n"
            f"## System 1 Exit\nexit_status={exit_status}, steps={steps}\n\n"
            f"## Candidate Patch\n```diff\n{diff}\n```"
        )
        if context.strip():
            state += f"\n\n## Source Context\n{context}"
        questions = {
            "fails": {
                "type": "noul",
                "instructions": "Will this candidate patch fail the project's test suite?",
            },
            "score5": {
                "type": "score",
                "instructions": "How likely is this candidate patch to resolve the issue completely?",
                "criteria": list(_SCORE5_CRITERIA),
            },
            "route": {
                "type": "choice",
                "instructions": "Should this candidate patch be accepted from System 1 or escalated to a frontier System 2 model?",
                "criteria": {
                    "system1": "Patch cleanly resolves the issue and can be accepted",
                    "system2": "Patch is incomplete, risky, or broken and should escalate to System 2",
                },
            },
        }
        body = await self.query(state, questions)
        answers = body.get("answers") or {}
        p_fails = float((answers.get("fails") or {}).get("noul", 0.5))
        p_fails = max(0.0, min(1.0, p_fails))
        route_probs = (answers.get("route") or {}).get("probabilities") or {}
        p_s2 = float(route_probs.get("system2", p_fails))
        p_s2 = max(0.0, min(1.0, p_s2))
        score = float((answers.get("score5") or {}).get("score", 2.0))
        should_escalate = p_fails >= threshold
        reason = (
            f"escalate (p_fails={p_fails:.2f} >= {threshold:.2f}, p_system2={p_s2:.2f})"
            if should_escalate
            else f"accept System 1 (p_fails={p_fails:.2f} < {threshold:.2f}, p_system2={p_s2:.2f})"
        )
        return AttemptEvaluation(
            p_fails=p_fails,
            p_system2=p_s2,
            score=score,
            should_escalate=should_escalate,
            reason=reason,
            raw_answers=answers,
            usage=dict(body.get("usage") or {}),
            seconds=self.last_seconds,
        )
