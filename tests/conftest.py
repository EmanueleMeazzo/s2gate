"""Shared test helpers: a fake decision endpoint and a recorder for retry pauses."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from s2gate.backends import decision as decision_module


def decision_payload(
    *,
    p_system2: float = 0.2,
    p_fails: float = 0.2,
    score: float = 3.2,
    input_tokens: int = 250,
) -> dict[str, Any]:
    """A well-formed `/systemone` reply to both the pre-task and the post-attempt questions."""
    return {
        "model": "decision-1",
        "answers": {
            "route": {
                "type": "choice",
                "choice": "system2" if p_system2 >= 0.5 else "system1",
                "confidence": abs(p_system2 - 0.5) * 2.0,
                "probabilities": {"system1": 1.0 - p_system2, "system2": p_system2},
            },
            "difficulty": {"type": "score", "score": 2.0, "probabilities": {}},
            "fails": {"type": "noul", "noul": p_fails},
            "score5": {"type": "score", "score": score, "probabilities": {}},
        },
        "usage": {"input_tokens": input_tokens, "output_tokens": 3},
    }


class FakeDecisionServer:
    """Answers every `DecisionClient` request from a queue of scripted replies.

    A reply is a dict (sent as 200 JSON), an `httpx.Response`, or an exception to raise as a
    network failure. A request with no reply queued fails the test.
    """

    def __init__(self) -> None:
        self.replies: list[Any] = []
        self.requests: list[httpx.Request] = []

    def reply(self, *replies: Any) -> None:
        self.replies.extend(replies)

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(req.content) for req in self.requests]

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if not self.replies:
            raise AssertionError(f"Unexpected decision request: {request.url}")
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, httpx.Response):
            return item
        return httpx.Response(200, json=item)


@pytest.fixture
def decision_server(monkeypatch: pytest.MonkeyPatch) -> FakeDecisionServer:
    server = FakeDecisionServer()
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(server.handle), **kw),
    )
    return server


@pytest.fixture
def retry_pauses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Replace the pause between retries with a recorder, so retry tests do not wait."""
    pauses: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        pauses.append(seconds)

    monkeypatch.setattr(decision_module.asyncio, "sleep", fake_sleep)
    return pauses
