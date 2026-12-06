"""Offline tests for `DecisionClient`: wire format, retries, and unusable replies."""

from __future__ import annotations

import httpx
import pytest
from conftest import FakeDecisionServer, decision_payload

from s2gate.backends.decision import BackendError, DecisionClient

DIFF = "diff --git a/a.py b/a.py\n+x=1\n"


def _local() -> DecisionClient:
    return DecisionClient(provider="vllm_systemone", base_url="http://127.0.0.1:8012/v1", model="vllm-sr/d3")


async def test_wire_format_for_both_providers(decision_server: FakeDecisionServer) -> None:
    decision_server.reply(decision_payload(p_system2=0.72), decision_payload(p_fails=0.68))

    azure = DecisionClient(
        provider="azure_foundry",
        base_url="https://foundry.invalid/anthropic",
        model="decision-1",
        api_key="az-secret",
    )
    route = await azure.route_task("Refactor compiler", threshold=0.65)
    assert route.choice == "system2"
    assert route.p_system2 == pytest.approx(0.72)
    sent = decision_server.requests[0]
    assert str(sent.url) == "https://foundry.invalid/providers/microsoft/v1/systemone"
    assert sent.headers["api-key"] == "az-secret"

    scored = await _local().score_attempt("Fix parser", DIFF)
    assert scored.p_fails == pytest.approx(0.68)
    sent = decision_server.requests[1]
    assert str(sent.url) == "http://127.0.0.1:8012/v1/systemone"
    assert sent.headers["authorization"] == "Bearer local"
    assert decision_server.bodies[1]["model"] == "vllm-sr/d3"


def test_client_needs_a_base_url_and_azure_needs_a_key() -> None:
    with pytest.raises(BackendError):
        DecisionClient(provider="azure_foundry", base_url="", api_key="k")
    keyless = DecisionClient(provider="azure_foundry", base_url="https://foundry.invalid")
    with pytest.raises(BackendError, match="Missing API key"):
        keyless._endpoint_and_headers()


async def test_score_attempt_sends_the_benchmarked_request(decision_server: FakeDecisionServer) -> None:
    """The state layout and the questions are what the published benchmark sent."""
    decision_server.reply(decision_payload())
    await _local().score_attempt("Fix parser", DIFF, "1: old line", steps=7)

    body = decision_server.bodies[0]
    assert body["state"] == (
        "## Issue\nFix parser\n\n"
        "## System 1 Exit\nexit_status=Submitted, steps=7\n\n"
        f"## Candidate Patch\n```diff\n{DIFF}\n```"
        "\n\n## Source Context\n1: old line"
    )
    assert list(body["questions"]) == ["fails", "score5", "route"]
    assert body["questions"]["fails"] == {
        "type": "noul",
        "instructions": "Will this candidate patch fail the project's test suite?",
    }


async def test_score_attempt_cuts_patch_and_context_to_the_benchmark_sizes(
    decision_server: FakeDecisionServer,
) -> None:
    decision_server.reply(decision_payload())
    await _local().score_attempt("Fix", "d" * 20_000, "c" * 20_000)

    state = decision_server.bodies[0]["state"]
    assert "d" * 16_000 in state and "d" * 16_001 not in state
    assert "c" * 12_000 in state and "c" * 12_001 not in state


async def test_retries_a_busy_endpoint_then_succeeds(
    decision_server: FakeDecisionServer, retry_pauses: list[float]
) -> None:
    decision_server.reply(httpx.Response(503, text="overloaded"), decision_payload(p_fails=0.4))
    scored = await _local().score_attempt("Fix", DIFF)
    assert scored.p_fails == pytest.approx(0.4)
    assert len(decision_server.requests) == 2
    assert retry_pauses == [1]


async def test_gives_up_after_max_attempts_without_a_trailing_pause(
    decision_server: FakeDecisionServer, retry_pauses: list[float]
) -> None:
    decision_server.reply(*[httpx.Response(503, text="overloaded")] * 4)
    with pytest.raises(BackendError, match="Decision HTTP 503"):
        await _local().score_attempt("Fix", DIFF)
    assert len(decision_server.requests) == 4
    assert retry_pauses == [1, 2, 4]


async def test_network_errors_are_retried_and_reported_as_backend_errors(
    decision_server: FakeDecisionServer, retry_pauses: list[float]
) -> None:
    decision_server.reply(httpx.ConnectError("refused"), decision_payload(p_fails=0.3))
    scored = await _local().score_attempt("Fix", DIFF)
    assert scored.p_fails == pytest.approx(0.3)

    decision_server.reply(*[httpx.ConnectError("refused")] * 4)
    with pytest.raises(BackendError, match="ConnectError"):
        await _local().score_attempt("Fix", DIFF)
    assert retry_pauses == [1, 1, 2, 4]


async def test_a_client_error_is_not_retried(
    decision_server: FakeDecisionServer, retry_pauses: list[float]
) -> None:
    decision_server.reply(httpx.Response(400, text="invalid_request"))
    with pytest.raises(BackendError, match="Decision HTTP 400"):
        await _local().score_attempt("Fix", DIFF)
    assert retry_pauses == []


@pytest.mark.parametrize(
    "reply",
    [
        {"answers": {}, "usage": {}},
        {"answers": {"fails": {"type": "noul"}}},
        {"answers": {"fails": {"type": "noul", "noul": "n/a"}}},
        {"error": {"code": "question_failed"}},
        {"answers": ["fails"], "usage": "none"},
        {"answers": {"fails": 0.4, "route": {"probabilities": [{"value": "system2"}]}}},
        httpx.Response(200, text="<html>gateway</html>"),
        httpx.Response(200, json=["not", "an", "object"]),
    ],
)
async def test_a_reply_without_a_failure_probability_is_an_error_not_a_score(
    decision_server: FakeDecisionServer, reply: object
) -> None:
    """A missing score must never turn into a number that sits below the threshold."""
    decision_server.reply(reply)
    with pytest.raises(BackendError):
        await _local().score_attempt("Fix", DIFF)


async def test_route_task_needs_the_route_probability(decision_server: FakeDecisionServer) -> None:
    decision_server.reply({"answers": {"route": {"type": "choice", "choice": "system1"}}})
    with pytest.raises(BackendError, match="route.probabilities.system2"):
        await _local().route_task("Rewrite compiler backend")


async def test_recorded_only_answers_fall_back_when_absent(decision_server: FakeDecisionServer) -> None:
    decision_server.reply({"answers": {"fails": {"type": "noul", "noul": 0.35}}})
    scored = await _local().score_attempt("Fix", DIFF)
    assert scored.p_fails == pytest.approx(0.35)
    assert scored.p_system2 == pytest.approx(0.35)
    assert scored.score == 2.0


# What `score_attempt` asks, as each provider documents its reply.
JEV_REPLY = {
    "model": "jev-1.14.0",
    "answers": {
        "fails": {"type": "noul", "noul": 0.71},
        "score5": {
            "type": "score",
            "score": 1.4,
            "confidence": 0.5,
            "legend": {"0": "Very unlikely to resolve it"},
            "probabilities": {"0": 0.2, "1": 0.5, "2": 0.3, "3": 0.0, "4": 0.0},
        },
        "route": {
            "type": "choice",
            "choice": "system2",
            "confidence": 0.3,
            "probabilities": {"system1": 0.35, "system2": 0.65},
        },
    },
    "usage": {"input_tokens": 812, "output_tokens": 65},
}
GEMINI_REPLY = {
    "answers": {**JEV_REPLY["answers"], "fails": {"type": "noul", "noul": 0.71, "confidence": 0.42}},
    "usage": {
        "total_input_tokens": 812,
        "input_tokens_by_modality": [{"modality": "text", "tokens": 812}],
        "total_output_tokens": 0,
        "total_tokens": 812,
    },
}
OPENAI_REPLY = {
    "model": "gpt-6-luna",
    "answers": [
        {"type": "predicate", "name": "fails", "probability": 0.71},
        {
            "type": "score",
            "name": "score5",
            "score": 1.4,
            "confidence": 0.5,
            "probabilities": [
                {"value": 0, "label": "0", "probability": 0.2},
                {"value": 1, "label": "1", "probability": 0.5},
                {"value": 2, "label": "2", "probability": 0.3},
            ],
        },
        {
            "type": "choice",
            "name": "route",
            "choice": "system2",
            "confidence": 0.3,
            "probabilities": [
                {"value": "system1", "probability": 0.35},
                {"value": "system2", "probability": 0.65},
            ],
        },
    ],
    "usage": {"input_tokens": 812, "output_tokens": 0, "total_tokens": 812},
}
BENCHMARKED_TEXT = (
    "## Issue\nFix parser\n\n"
    "## System 1 Exit\nexit_status=Submitted, steps=7\n\n"
    f"## Candidate Patch\n```diff\n{DIFF}\n```"
)


async def test_jev_is_asked_in_systemone_at_typesafe(decision_server: FakeDecisionServer) -> None:
    decision_server.reply(JEV_REPLY)
    scored = await DecisionClient(provider="typesafe", api_key="ts-key").score_attempt(
        "Fix parser", DIFF, steps=7
    )

    sent = decision_server.requests[0]
    assert str(sent.url) == "https://api.typesafe.ai/v1/systemone"
    assert sent.headers["authorization"] == "Bearer ts-key"
    body = decision_server.bodies[0]
    assert body["model"] == "jev-latest"
    assert body["state"] == BENCHMARKED_TEXT
    assert list(body["questions"]) == ["fails", "score5", "route"]
    assert (scored.p_fails, scored.p_system2, scored.score) == (0.71, 0.65, 1.4)
    assert scored.usage["input_tokens"] == 812


async def test_gemini_decision_takes_the_same_questions_with_the_text_as_input(
    decision_server: FakeDecisionServer,
) -> None:
    decision_server.reply(GEMINI_REPLY, decision_payload())
    google = DecisionClient(provider="google", api_key="g-key")
    scored = await google.score_attempt("Fix parser", DIFF, steps=7)

    sent = decision_server.requests[0]
    assert str(sent.url) == "https://generativelanguage.googleapis.com/v1beta/decisions"
    assert sent.headers["x-goog-api-key"] == "g-key"
    assert "authorization" not in sent.headers
    body = decision_server.bodies[0]
    assert body["model"] == "gemini-decision-1"
    assert body["input"] == BENCHMARKED_TEXT and "state" not in body

    # The questions are the ones a SystemOne endpoint gets, word for word.
    await _local().score_attempt("Fix parser", DIFF, steps=7)
    assert body["questions"] == decision_server.bodies[1]["questions"]

    assert (scored.p_fails, scored.p_system2, scored.score) == (0.71, 0.65, 1.4)
    # The gate prices the decision call from `input_tokens`.
    assert scored.usage["input_tokens"] == 812
    assert scored.usage["output_tokens"] == 0
    assert google.last_usage == scored.usage


async def test_openai_decisions_gets_a_question_list_and_answers_come_back_by_name(
    decision_server: FakeDecisionServer,
) -> None:
    decision_server.reply(OPENAI_REPLY)
    scored = await DecisionClient(provider="openai", api_key="oa-key").score_attempt(
        "Fix parser", DIFF, steps=7
    )

    sent = decision_server.requests[0]
    assert str(sent.url) == "https://api.openai.com/v1/decisions"
    assert sent.headers["authorization"] == "Bearer oa-key"
    body = decision_server.bodies[0]
    assert body["model"] == "gpt-6-luna"
    assert body["input"] == BENCHMARKED_TEXT
    fails, score5, route = body["questions"]
    assert fails == {
        "type": "predicate",
        "name": "fails",
        "instructions": "Will this candidate patch fail the project's test suite?",
    }
    assert score5["type"] == "score" and score5["name"] == "score5"
    assert score5["levels"][0] == {"label": "0", "description": "Very unlikely to resolve it"}
    assert [level["label"] for level in score5["levels"]] == ["0", "1", "2", "3", "4"]
    assert route["type"] == "choice" and route["name"] == "route"
    assert [choice["value"] for choice in route["choices"]] == ["system1", "system2"]
    assert route["choices"][0]["description"] == "Patch cleanly resolves the issue and can be accepted"

    assert (scored.p_fails, scored.p_system2, scored.score) == (0.71, 0.65, 1.4)
    assert scored.raw_answers["fails"] == {"type": "noul", "noul": 0.71}
    assert scored.raw_answers["route"]["probabilities"] == {"system1": 0.35, "system2": 0.65}
    assert scored.raw_answers["score5"]["probabilities"] == {"0": 0.2, "1": 0.5, "2": 0.3}
    assert scored.usage["input_tokens"] == 812


async def test_openai_route_task_reads_the_choice_probabilities(
    decision_server: FakeDecisionServer,
) -> None:
    decision_server.reply(
        {
            "answers": [
                {
                    "type": "choice",
                    "name": "route",
                    "choice": "system2",
                    "confidence": 0.64,
                    "probabilities": [
                        {"value": "system1", "probability": 0.18},
                        {"value": "system2", "probability": 0.82},
                    ],
                },
                {"type": "score", "name": "difficulty", "score": 3.1, "probabilities": []},
            ]
        }
    )
    route = await DecisionClient(provider="openai", api_key="oa-key").route_task(
        "Rewrite compiler backend", threshold=0.65
    )
    assert route.choice == "system2"
    assert route.p_system2 == pytest.approx(0.82)
    assert route.confidence == pytest.approx(0.64)
    assert [q["name"] for q in decision_server.bodies[0]["questions"]] == ["route", "difficulty"]


async def test_an_openai_refusal_is_an_error_not_a_score(decision_server: FakeDecisionServer) -> None:
    decision_server.reply({"answers": [{"type": "refusal", "name": "fails"}], "usage": {}})
    with pytest.raises(BackendError, match="answers.fails.noul"):
        await DecisionClient(provider="openai", api_key="oa-key").score_attempt("Fix", DIFF)


@pytest.mark.parametrize("provider", ["typesafe", "google", "openai"])
def test_a_hosted_provider_needs_a_key_but_no_url_or_model(provider: str) -> None:
    keyless = DecisionClient(provider=provider)
    assert keyless.base_url.startswith("https://") and keyless.model
    with pytest.raises(BackendError, match="Missing API key"):
        keyless._endpoint_and_headers()


def test_an_unknown_provider_is_refused() -> None:
    with pytest.raises(BackendError, match="Unknown decision provider"):
        DecisionClient(provider="anthropic", base_url="https://example.invalid")


async def test_a_busy_reply_can_say_how_long_to_wait(
    decision_server: FakeDecisionServer, retry_pauses: list[float]
) -> None:
    """TypeSafe answers 429 or 529 with `Retry-After`; an hour-long wait is cut to 30 seconds."""
    decision_server.reply(
        httpx.Response(429, headers={"retry-after": "7"}, text="rate limited"),
        httpx.Response(529, headers={"retry-after": "3600"}, text="overloaded"),
        httpx.Response(429, headers={"retry-after": "soon"}, text="rate limited"),
        JEV_REPLY,
    )
    scored = await DecisionClient(provider="typesafe", api_key="ts-key").score_attempt("Fix", DIFF)
    assert scored.p_fails == pytest.approx(0.71)
    assert retry_pauses == [7, 30, 4]
