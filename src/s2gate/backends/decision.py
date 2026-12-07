"""Decision-model client that scores a local attempt.

A decision model reads one `state` (text) and named `questions`, and answers each question
with probabilities instead of text. Three question types are used here:

- `noul`: a yes/no question. The answer's `noul` field is the probability of "yes".
- `score`: an ordered rubric. The answer's `score` field is the expected level.
- `choice`: pick one option. The answer's `probabilities` field has one entry per option.

Questions are written in the SystemOne request format, and every reply comes back in the
SystemOne form, whichever provider answered. Providers and the request each one takes:

- `azure_foundry`, `vllm_systemone`, `typesafe`: SystemOne (`POST .../systemone`).
  https://github.com/vllm-project/semantic-router and
  https://github.com/typesafe-docs/typesafeai/blob/main/docs/09-api-reference.md
- `google`: the Gemini Decisions API (`POST .../v1beta/decisions`). Same questions and
  answers; the text goes in `input` and the token counts have other names.
  https://aistudio.google.com/docs/decisions-api
- `openai`: the OpenAI Decisions API (`POST .../v1/decisions`). Questions are a list,
  `noul` is called `predicate`, and options and levels are lists of objects.
  https://developers.openai.com/api/reference/resources/decisions/methods/create/
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from s2gate.diff_context import extract_context_by_file, merge_dual_context, split_diff_by_file


class BackendError(RuntimeError):
    """Raised when a decision request cannot be sent, fails, or returns an unusable answer."""


# The benchmark cut the patch and the source context to these sizes before scoring.
MAX_DIFF_CHARS = 16_000
MAX_CONTEXT_CHARS = 12_000

# 529 is TypeSafe's "temporarily overloaded".
_RETRY_STATUS = {408, 429, 500, 502, 503, 504, 529}
# The longest pause a `Retry-After` header can ask for, in seconds.
_MAX_RETRY_PAUSE = 30.0

DecisionProvider = Literal["azure_foundry", "vllm_systemone", "typesafe", "google", "openai"]


@dataclass(frozen=True)
class ProviderSpec:
    """Where one provider's decision endpoint is and how a request to it is written."""

    name: str
    wire: Literal["systemone", "google", "openai"]
    path: str
    key_header: str
    key_prefix: str = ""
    key_required: bool = True
    default_base_url: str = ""
    default_model: str = ""
    key_env: str = ""
    """The provider's own variable for the key, read when s2gate's variable is empty."""
    default_threshold: float = 0.60
    """Calibrated 'saving most' escalation cutoff for this provider's usual model."""


PROVIDERS: dict[str, ProviderSpec] = {
    "azure_foundry": ProviderSpec(
        name="Azure AI Foundry",
        wire="systemone",
        path="/providers/microsoft/v1/systemone",
        key_header="api-key",
        default_model="decision-1",
        default_threshold=0.60,
    ),
    "vllm_systemone": ProviderSpec(
        name="self-hosted SystemOne endpoint",
        wire="systemone",
        path="/systemone",
        key_header="Authorization",
        key_prefix="Bearer ",
        key_required=False,
        default_base_url="http://127.0.0.1:8012/v1",
        default_model="vllm-sr/d3",
        default_threshold=0.30,
    ),
    "typesafe": ProviderSpec(
        name="TypeSafe AI",
        wire="systemone",
        path="/systemone",
        key_header="Authorization",
        key_prefix="Bearer ",
        default_base_url="https://api.typesafe.ai/v1",
        default_model="jev-latest",
        key_env="TYPESAFE_API_KEY",
        default_threshold=0.50,
    ),
    "google": ProviderSpec(
        name="Gemini API",
        wire="google",
        path="/decisions",
        key_header="x-goog-api-key",
        default_base_url="https://generativelanguage.googleapis.com/v1beta",
        default_model="gemini-decision-1",
        key_env="GEMINI_API_KEY",
        default_threshold=0.60,
    ),
    "openai": ProviderSpec(
        name="OpenAI",
        wire="openai",
        path="/decisions",
        key_header="Authorization",
        key_prefix="Bearer ",
        default_base_url="https://api.openai.com/v1",
        default_model="gpt-6-luna",
        key_env="OPENAI_API_KEY",
        default_threshold=0.50,
    ),
}

_SCORE5_CRITERIA = [
    "Very unlikely to resolve it",
    "Unlikely to resolve it",
    "Could go either way",
    "Likely to resolve it",
    "Very likely to resolve it",
]


def _probability(value: Any, what: str) -> float:
    """Read a probability from a decision answer, or raise if it is missing or not a number."""
    try:
        prob = float(value)
    except (TypeError, ValueError):
        prob = math.nan
    if math.isnan(prob):
        raise BackendError(f"Decision response has no usable {what} (got {value!r})")
    return max(0.0, min(1.0, prob))


def _number_or(value: Any, default: float) -> float:
    """Read a number that is recorded but does not decide anything; fall back when absent."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(number) else number


def _mapping(value: Any) -> dict[str, Any]:
    """`value` when it is a JSON object, else an empty one, so an odd reply cannot crash a lookup."""
    return value if isinstance(value, dict) else {}


def _openai_questions(questions: dict[str, Any]) -> list[dict[str, Any]]:
    """Write SystemOne questions as the list the OpenAI Decisions API takes."""
    converted = []
    for name, question in questions.items():
        kind = question.get("type")
        item: dict[str, Any] = {
            "type": "predicate" if kind == "noul" else kind,
            "name": name,
            "instructions": question.get("instructions", ""),
        }
        criteria = question.get("criteria")
        if kind == "choice":
            item["choices"] = [
                {"value": value, "description": text} if text else {"value": value}
                for value, text in (criteria or {}).items()
            ]
        elif kind == "score":
            # Levels are numbered from 0, as in the SystemOne legend.
            item["levels"] = [
                {"label": str(level), "description": text} for level, text in enumerate(criteria or [])
            ]
        converted.append(item)
    return converted


def _openai_answers(answers: Any, names: list[str]) -> dict[str, Any]:
    """Turn the answer list of the OpenAI Decisions API into SystemOne answers by name.

    A refused question keeps its type and carries no probability, so whoever needs that
    answer raises `BackendError`.
    """
    by_name: dict[str, Any] = {}
    if not isinstance(answers, list):
        return by_name
    for position, answer in enumerate(answers):
        if not isinstance(answer, dict):
            continue
        name = answer.get("name")
        if not isinstance(name, str) or not name:
            # Answers come back in question order, so an unnamed one is matched by position.
            if position >= len(names):
                continue
            name = names[position]
        kind = answer.get("type")
        levels = [p for p in answer.get("probabilities") or [] if isinstance(p, dict) and "value" in p]
        if kind == "predicate":
            by_name[name] = {"type": "noul", "noul": answer.get("probability")}
        elif kind == "choice":
            by_name[name] = {
                "type": "choice",
                "choice": answer.get("choice"),
                "confidence": answer.get("confidence"),
                "probabilities": {str(p["value"]): p.get("probability") for p in levels},
            }
        elif kind == "score":
            by_name[name] = {
                "type": "score",
                "score": answer.get("score"),
                "confidence": answer.get("confidence"),
                "legend": {str(p["value"]): p.get("label") for p in levels},
                "probabilities": {str(p["value"]): p.get("probability") for p in levels},
            }
        else:
            by_name[name] = {"type": str(kind)}
    return by_name


def _retry_pause(busy: httpx.Response | None, attempt: int) -> float:
    """Seconds to wait before the next try: 1, 2, 4, ... or what `Retry-After` asks, if longer."""
    pause = float(2**attempt)
    if busy is not None:
        asked = _number_or(busy.headers.get("retry-after"), 0.0)
        pause = max(pause, min(asked, _MAX_RETRY_PAUSE))
    return pause


class DecisionRouteResult(BaseModel):
    """What the decision model said about a task before any attempt (`s2gate route`)."""

    choice: Literal["system1", "system2"]
    p_system2: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    raw_answers: dict[str, Any] = Field(default_factory=dict)
    usage: dict[str, Any] = Field(default_factory=dict)
    seconds: float = 0.0


class AttemptScore(BaseModel):
    """What the decision model said about one finished local attempt."""

    p_fails: float = Field(ge=0.0, le=1.0)
    p_system2: float = Field(ge=0.0, le=1.0)
    score: float = 0.0
    raw_answers: dict[str, Any] = Field(default_factory=dict)
    usage: dict[str, Any] = Field(default_factory=dict)
    seconds: float = 0.0

    @property
    def score5_risk(self) -> float:
        """Risk mapped linearly from `score` in `[0, 4]` as `1 - score / 4`."""
        clamped = max(0.0, min(4.0, float(self.score)))
        return max(0.0, min(1.0, 1.0 - clamped / 4.0))

    @property
    def blend_risk(self) -> float:
        """Equal blend of `p_fails` and `score5_risk`."""
        return max(0.0, min(1.0, 0.5 * (self.p_fails + self.score5_risk)))


class PairwiseComparison(BaseModel):
    """Position-debiased pairwise comparison between candidate patches A and B."""

    preferred: Literal["A", "B", "neither", "tie"]
    p_a_better: float = Field(ge=0.0, le=1.0)
    p_b_better: float = Field(ge=0.0, le=1.0)
    p_both_bad: float = Field(ge=0.0, le=1.0)
    p_both_good: float = Field(default=0.0, ge=0.0, le=1.0)
    swap_consistent: bool = True
    ab_choice: str = ""
    ba_choice: str = ""
    usage: dict[str, Any] = Field(default_factory=dict)
    seconds: float = 0.0


class ProgressScore(BaseModel):
    """Mid-run semantic progress assessment for an in-flight System 1 trajectory."""

    progress_score: float = Field(ge=0.0, le=4.0)
    progress_risk: float = Field(ge=0.0, le=1.0)
    will_fail: float = Field(ge=0.0, le=1.0)
    usage: dict[str, Any] = Field(default_factory=dict)
    seconds: float = 0.0

    @property
    def combined_risk(self) -> float:
        """Equal blend of `progress_risk` and `will_fail`."""
        return max(0.0, min(1.0, 0.5 * (self.progress_risk + self.will_fail)))


def _sum_usage(usages: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum numeric token counters across multiple decision-model calls."""
    totals: dict[str, int] = {}
    for usage in usages:
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            val = usage.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
                totals[key] = totals.get(key, 0) + int(val)
    if "total_tokens" not in totals and ("input_tokens" in totals or "output_tokens" in totals):
        totals["total_tokens"] = totals.get("input_tokens", 0) + totals.get("output_tokens", 0)
    return dict(totals)


class DecisionClient:
    """Async HTTP client for the decision endpoints listed in `PROVIDERS`.

    `base_url` and `model` may be left empty for a provider that has a usual endpoint and
    model (see `PROVIDERS`); Azure AI Foundry needs the URL of your resource.
    """

    def __init__(
        self,
        *,
        provider: DecisionProvider = "azure_foundry",
        base_url: str = "",
        model: str = "",
        api_key: str = "",
        timeout_seconds: float = 30.0,
        max_attempts: int = 4,
        max_diff_chars: int = MAX_DIFF_CHARS,
        max_context_chars: int = MAX_CONTEXT_CHARS,
    ) -> None:
        spec = PROVIDERS.get(provider)
        if spec is None:
            raise BackendError(
                f"Unknown decision provider {provider!r}; expected one of {', '.join(PROVIDERS)}"
            )
        cleaned = (base_url.strip() or spec.default_base_url).rstrip("/")
        if not cleaned:
            raise BackendError(f"DecisionClient requires a non-empty base_url for {spec.name}")
        if provider == "azure_foundry" and cleaned.endswith("/anthropic"):
            cleaned = cleaned.removesuffix("/anthropic")
        elif provider == "azure_foundry" and cleaned.endswith("/openai/v1"):
            cleaned = cleaned.removesuffix("/openai/v1")
        self.provider = provider
        self.spec = spec
        self.base_url = cleaned
        self.model = model.strip() or spec.default_model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max(1, max_attempts)
        self.max_diff_chars = max_diff_chars
        self.max_context_chars = max_context_chars
        self.last_usage: dict[str, Any] | None = None
        self.last_seconds: float = 0.0

    def _endpoint_and_headers(self) -> tuple[str, dict[str, str]]:
        headers = {"Content-Type": "application/json"}
        if not self.api_key and self.spec.key_required:
            raise BackendError(f"Missing API key for {self.spec.name} DecisionClient")
        headers[self.spec.key_header] = f"{self.spec.key_prefix}{self.api_key or 'local'}"
        return f"{self.base_url}{self.spec.path}", headers

    def _request_body(self, state: str, questions: dict[str, Any]) -> dict[str, Any]:
        if self.spec.wire == "google":
            return {"model": self.model, "input": state, "questions": questions}
        if self.spec.wire == "openai":
            return {"model": self.model, "input": state, "questions": _openai_questions(questions)}
        return {"model": self.model, "state": state, "questions": questions}

    def _as_systemone(self, body: dict[str, Any], names: list[str]) -> dict[str, Any]:
        """Give a provider's reply the SystemOne shape the rest of the package reads."""
        if self.spec.wire == "systemone":
            return body
        reply = dict(body)
        usage = body.get("usage")
        usage = dict(usage) if isinstance(usage, dict) else {}
        if self.spec.wire == "google":
            # Google names the counts total_input_tokens and total_output_tokens.
            for short in ("input_tokens", "output_tokens"):
                if short not in usage and f"total_{short}" in usage:
                    usage[short] = usage[f"total_{short}"]
        else:
            reply["answers"] = _openai_answers(body.get("answers"), names)
        reply["usage"] = usage
        return reply

    async def query(self, state: str, questions: dict[str, Any]) -> dict[str, Any]:
        """Ask the decision model `questions` about `state` and return the reply.

        `questions` are in the SystemOne format (see the module text). The reply is returned
        in the SystemOne form for every provider: `answers` by question name and `usage` with
        `input_tokens`.

        Network errors and the retryable statuses (408, 429, 5xx) are retried with a growing
        pause, or the pause a `Retry-After` header asks for, up to 30 seconds. Whatever still
        fails after `max_attempts` is raised as `BackendError`.
        """
        url, headers = self._endpoint_and_headers()
        payload = self._request_body(state, questions)
        started = time.perf_counter()
        resp: httpx.Response | None = None
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            for attempt in range(self.max_attempts):
                is_last = attempt == self.max_attempts - 1
                busy: httpx.Response | None = None
                try:
                    resp = await client.post(url, headers=headers, json=payload)
                except httpx.HTTPError as exc:
                    if is_last:
                        self.last_seconds = round(time.perf_counter() - started, 3)
                        raise BackendError(
                            f"Decision request to {url} failed: {type(exc).__name__}: {exc}"
                        ) from exc
                else:
                    if resp.status_code not in _RETRY_STATUS or is_last:
                        break
                    busy = resp
                await asyncio.sleep(_retry_pause(busy, attempt))
        self.last_seconds = round(time.perf_counter() - started, 3)
        assert resp is not None
        if resp.status_code >= 400:
            raise BackendError(f"Decision HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            body = resp.json()
        except ValueError as exc:
            raise BackendError(f"Decision response is not JSON: {resp.text[:300]}") from exc
        if not isinstance(body, dict):
            raise BackendError(f"Decision response is not a JSON object: {resp.text[:300]}")
        body = self._as_systemone(body, list(questions))
        self.last_usage = dict(_mapping(body.get("usage")))
        return body

    async def route_task(
        self,
        goal: str,
        context: str = "",
        *,
        threshold: float = 0.5,
    ) -> DecisionRouteResult:
        """Ask, before any attempt, whether `goal` looks like a local-model or cloud-model task.

        This reads the task text only. It was the weaker signal in the benchmark; the gate
        itself uses `score_attempt` on the finished attempt.
        """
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
        answers = _mapping(body.get("answers"))
        route_ans = _mapping(answers.get("route"))
        probs = _mapping(route_ans.get("probabilities"))
        p_s2 = _probability(probs.get("system2"), "answers.route.probabilities.system2")
        choice: Literal["system1", "system2"] = "system2" if p_s2 >= threshold else "system1"
        conf = _number_or(route_ans.get("confidence"), abs(p_s2 - 0.5) * 2.0)
        conf = max(0.0, min(1.0, conf))
        return DecisionRouteResult(
            choice=choice,
            p_system2=p_s2,
            confidence=conf,
            raw_answers=answers,
            usage=_mapping(body.get("usage")),
            seconds=self.last_seconds,
        )

    async def score_attempt(
        self,
        goal: str,
        diff: str,
        context: str = "",
        *,
        steps: int = 0,
    ) -> AttemptScore:
        """Ask the decision model how likely a finished local patch is to fail the tests.

        `context` is the source as it was before the patch, around the changed lines (see
        `s2gate.diff_context`). The patch and the context are cut to `max_diff_chars` and
        `max_context_chars`.

        The state layout and the three questions below are the ones the published benchmark
        sent. Only `fails` decides; `score5` and `route` are recorded. Changing any of this
        text changes the scores, so the benchmark figures would no longer describe it.
        """
        diff = diff[: self.max_diff_chars]
        context = context[: self.max_context_chars]
        # Only finished attempts are scored, and the benchmark's agent reported those as
        # "Submitted", so that word is part of the benchmarked state.
        state = (
            f"## Issue\n{goal}\n\n"
            f"## System 1 Exit\nexit_status=Submitted, steps={steps}\n\n"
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
        answers = _mapping(body.get("answers"))
        p_fails = _probability(_mapping(answers.get("fails")).get("noul"), "answers.fails.noul")
        route_probs = _mapping(_mapping(answers.get("route")).get("probabilities"))
        p_s2 = max(0.0, min(1.0, _number_or(route_probs.get("system2"), p_fails)))
        score = _number_or(_mapping(answers.get("score5")).get("score"), 2.0)
        return AttemptScore(
            p_fails=p_fails,
            p_system2=p_s2,
            score=score,
            raw_answers=answers,
            usage=_mapping(body.get("usage")),
            seconds=self.last_seconds,
        )

    async def score_attempt_by_file(
        self,
        goal: str,
        diff: str,
        context: str = "",
        *,
        steps: int = 0,
        aggregate: Literal["max", "mean"] = "max",
        concurrency: int = 4,
    ) -> AttemptScore:
        """Score each changed file separately via `score_attempt` and aggregate risk.

        Useful when a multi-file patch would otherwise truncate past `max_diff_chars`.
        Single-file diffs run a single `score_attempt` call unchanged.
        """
        chunks = split_diff_by_file(diff)
        if len(chunks) <= 1:
            return await self.score_attempt(goal, diff, context, steps=steps)

        started = time.perf_counter()
        ctx_by_file = extract_context_by_file(context)
        fallback_ctx = context if (context.strip() and not ctx_by_file) else ""
        sem = asyncio.Semaphore(max(1, concurrency))

        async def _score_one(path: str, file_diff: str) -> tuple[str, int, AttemptScore]:
            file_ctx = ctx_by_file.get(path, fallback_ctx)
            async with sem:
                res = await self.score_attempt(goal, file_diff, file_ctx, steps=steps)
            return path, len(file_diff), res

        scored = await asyncio.gather(*(_score_one(path, chunk) for path, chunk in chunks))
        results = [item[2] for item in scored]
        if aggregate == "mean":
            n = float(len(results))
            agg_p_fails = sum(r.p_fails for r in results) / n
            agg_p_s2 = sum(r.p_system2 for r in results) / n
            agg_score = sum(r.score for r in results) / n
        else:
            agg_p_fails = max(r.p_fails for r in results)
            agg_p_s2 = max(r.p_system2 for r in results)
            agg_score = min(r.score for r in results)

        worst_path, _, _ = max(scored, key=lambda item: (item[2].p_fails, -item[2].score))
        per_file = [
            {
                "path": path,
                "chars": chars,
                "p_fails": res.p_fails,
                "p_system2": res.p_system2,
                "score": res.score,
            }
            for path, chars, res in scored
        ]
        total_usage = _sum_usage([r.usage for r in results])
        wall_seconds = round(time.perf_counter() - started, 3)
        self.last_usage = dict(total_usage)
        self.last_seconds = wall_seconds
        return AttemptScore(
            p_fails=max(0.0, min(1.0, agg_p_fails)),
            p_system2=max(0.0, min(1.0, agg_p_s2)),
            score=max(0.0, min(4.0, agg_score)),
            raw_answers={
                "aggregate": aggregate,
                "worst_file": worst_path,
                "per_file": per_file,
            },
            usage=total_usage,
            seconds=wall_seconds,
        )

    async def compare_attempts(
        self,
        goal: str,
        diff_a: str,
        diff_b: str,
        *,
        context_a: str = "",
        context_b: str = "",
        steps_a: int = 0,
        steps_b: int = 0,
        max_diff_chars_per_candidate: int = 7500,
        max_context_chars: int = 6000,
    ) -> PairwiseComparison:
        """Compare two candidate patches with A/B and B/A swap-debiasing."""
        started = time.perf_counter()
        merged_ctx = merge_dual_context(context_a, context_b, max_chars=max_context_chars)
        da = diff_a[:max_diff_chars_per_candidate]
        db = diff_b[:max_diff_chars_per_candidate]

        def _build_state(d1: str, s1: int, d2: str, s2: int) -> str:
            parts = [
                f"## Issue\n{goal}",
                f"## Candidate 1 (steps={s1})\n```diff\n{d1}\n```",
                f"## Candidate 2 (steps={s2})\n```diff\n{d2}\n```",
            ]
            if merged_ctx.strip():
                parts.append(f"## Source Context\n{merged_ctx}")
            return "\n\n".join(parts)

        questions = {
            "winner": {
                "type": "choice",
                "instructions": "Which candidate patch better and more safely resolves the issue?",
                "criteria": {
                    "first": "Candidate 1 resolves the issue better than Candidate 2",
                    "second": "Candidate 2 resolves the issue better than Candidate 1",
                    "both_good": "Both candidate patches resolve the issue equally well",
                    "both_bad": "Neither candidate patch resolves the issue cleanly",
                },
            }
        }
        body_ab, body_ba = await asyncio.gather(
            self.query(_build_state(da, steps_a, db, steps_b), questions),
            self.query(_build_state(db, steps_b, da, steps_a), questions),
        )

        ans_ab = _mapping(_mapping(body_ab.get("answers")).get("winner"))
        ans_ba = _mapping(_mapping(body_ba.get("answers")).get("winner"))
        probs_ab = _mapping(ans_ab.get("probabilities"))
        probs_ba = _mapping(ans_ba.get("probabilities"))

        def _prob_or_choice(probs: dict[str, Any], choice: str, key: str) -> float:
            if probs:
                return max(0.0, min(1.0, _number_or(probs.get(key), 0.0)))
            return 1.0 if choice == key else 0.0

        raw_ab_choice = str(ans_ab.get("choice") or "")
        raw_ba_choice = str(ans_ba.get("choice") or "")
        p_a = 0.5 * (
            _prob_or_choice(probs_ab, raw_ab_choice, "first")
            + _prob_or_choice(probs_ba, raw_ba_choice, "second")
        )
        p_b = 0.5 * (
            _prob_or_choice(probs_ab, raw_ab_choice, "second")
            + _prob_or_choice(probs_ba, raw_ba_choice, "first")
        )
        p_bb = 0.5 * (
            _prob_or_choice(probs_ab, raw_ab_choice, "both_bad")
            + _prob_or_choice(probs_ba, raw_ba_choice, "both_bad")
        )
        p_bg = 0.5 * (
            _prob_or_choice(probs_ab, raw_ab_choice, "both_good")
            + _prob_or_choice(probs_ba, raw_ba_choice, "both_good")
        )

        ab_canon = {"first": "A", "second": "B"}.get(raw_ab_choice, raw_ab_choice)
        ba_canon = {"first": "B", "second": "A"}.get(raw_ba_choice, raw_ba_choice)
        swap_consistent = bool(ab_canon and ba_canon and ab_canon == ba_canon)

        preferred: Literal["A", "B", "neither", "tie"]
        if p_bb > 0.0 and p_bb >= max(p_a, p_b, p_bg):
            preferred = "neither"
        elif (p_bg > max(p_a, p_b) + 0.15) or abs(p_a - p_b) <= 1e-6:
            preferred = "tie"
        elif p_a > p_b:
            preferred = "A"
        else:
            preferred = "B"

        total_usage = _sum_usage([_mapping(body_ab.get("usage")), _mapping(body_ba.get("usage"))])
        wall_seconds = round(time.perf_counter() - started, 3)
        self.last_usage = dict(total_usage)
        self.last_seconds = wall_seconds
        return PairwiseComparison(
            preferred=preferred,
            p_a_better=max(0.0, min(1.0, p_a)),
            p_b_better=max(0.0, min(1.0, p_b)),
            p_both_bad=max(0.0, min(1.0, p_bb)),
            p_both_good=max(0.0, min(1.0, p_bg)),
            swap_consistent=swap_consistent,
            ab_choice=ab_canon,
            ba_choice=ba_canon,
            usage=total_usage,
            seconds=wall_seconds,
        )

    async def score_progress(
        self,
        goal: str,
        snapshot: str,
        *,
        max_snapshot_chars: int = 8000,
    ) -> ProgressScore:
        """Assess mid-run trajectory productivity before System 1 finishes."""
        snap = snapshot[:max_snapshot_chars]
        state = f"## Issue\n{goal}\n\n## Agent Trajectory Snapshot\n{snap}"
        questions = {
            "progress": {
                "type": "score",
                "instructions": "How productively is the coding agent progressing toward solving this issue?",
                "criteria": [
                    "0: Stuck or looping without relevant edits",
                    "1: Unclear direction or drifting off-task",
                    "2: Exploring relevant area slowly",
                    "3: Making clear progress toward a valid fix",
                    "4: Nearly finished with targeted, coherent changes",
                ],
            },
            "will_fail": {
                "type": "noul",
                "instructions": "Will this trajectory fail to produce a passing patch?",
            },
        }
        body = await self.query(state, questions)
        answers = _mapping(body.get("answers"))
        prog_raw = _number_or(_mapping(answers.get("progress")).get("score"), 2.0)
        prog_clamped = max(0.0, min(4.0, prog_raw))
        progress_risk = max(0.0, min(1.0, 1.0 - prog_clamped / 4.0))
        will_fail = _probability(
            _mapping(answers.get("will_fail")).get("noul"),
            "answers.will_fail.noul",
        )
        return ProgressScore(
            progress_score=prog_clamped,
            progress_risk=progress_risk,
            will_fail=will_fail,
            usage=_mapping(body.get("usage")),
            seconds=self.last_seconds,
        )
