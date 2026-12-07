"""Offline tests for `System1Guard`, live orchestrator aborts, and `TokenCapProxy`."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
import pytest
from conftest import FakeDecisionServer, decision_payload

from s2gate import (
    AgentAttempt,
    DecisionClient,
    System1AbortError,
    System1Guard,
    SystemOrchestrator,
    TokenCapProxy,
)

DIFF = "diff --git a/a.py b/a.py\n+1\n"


class _FakeOpenAIUpstream:
    """Tiny asyncio HTTP server simulating local vLLM / llama.cpp OpenAI endpoints."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, dict[str, Any]]] = []
        self.stream_chunks_written = 0
        self.stream_aborted_by_client = False
        self.next_completion_tokens = 250
        self.omit_usage = False
        self._server: asyncio.Server | None = None
        self.port = 0

    async def start(self) -> _FakeOpenAIUpstream:
        self._server = await asyncio.start_server(self._handle, host="127.0.0.1", port=0)
        assert self._server.sockets
        self.port = int(self._server.sockets[0].getsockname()[1])
        return self

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            abort_clients = getattr(self._server, "abort_clients", None)
            if callable(abort_clients):
                abort_clients()
            try:
                await asyncio.wait_for(self._server.wait_closed(), timeout=2.0)
            except TimeoutError:
                pass
            self._server = None

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw_head = await reader.readuntil(b"\r\n\r\n")
            lines = raw_head.decode("latin-1").split("\r\n")
            method, target, _ = lines[0].split(" ", 2)
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            cl = int(headers.get("content-length", "0"))
            raw_body = await reader.readexactly(cl) if cl > 0 else b""
            body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            self.requests.append((method, target, body))

            if method == "GET" and target.endswith("/models"):
                payload = json.dumps({"data": [{"id": "qwen4"}]}).encode("utf-8")
                head = (
                    f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n"
                ).encode("latin-1")
                writer.write(head + payload)
                await writer.drain()
                return

            if target.endswith("/responses"):
                payload = json.dumps(
                    {
                        "id": "resp_1",
                        "output_text": "done",
                        "usage": {"input_tokens": 50, "output_tokens": self.next_completion_tokens},
                    }
                ).encode("utf-8")
                head = (
                    f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n"
                ).encode("latin-1")
                writer.write(head + payload)
                await writer.drain()
                return

            if body.get("stream"):
                self.stream_chunks_written = 0
                self.stream_aborted_by_client = False
                head = (
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("latin-1")
                writer.write(head)
                await writer.drain()
                # 6 chunks * 40 chars (~10 tok each = ~60 tok), plus final usage chunk
                for _idx in range(6):
                    chunk = {
                        "id": "cmpl_1",
                        "choices": [{"index": 0, "delta": {"content": "A" * 40}}],
                    }
                    try:
                        writer.write(f"data: {json.dumps(chunk)}\n\n".encode())
                        await writer.drain()
                        self.stream_chunks_written += 1
                        await asyncio.sleep(0.015)
                    except (ConnectionError, BrokenPipeError):
                        self.stream_aborted_by_client = True
                        return
                end_chunk = {
                    "id": "cmpl_1",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 65},
                }
                try:
                    writer.write(f"data: {json.dumps(end_chunk)}\n\ndata: [DONE]\n\n".encode())
                    await writer.drain()
                except (ConnectionError, BrokenPipeError):
                    self.stream_aborted_by_client = True
                return

            resp: dict[str, Any] = {
                "id": "cmpl_1",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "x" * 80}}],
            }
            if not self.omit_usage:
                resp["usage"] = {"prompt_tokens": 100, "completion_tokens": self.next_completion_tokens}
            payload = json.dumps(resp).encode("utf-8")
            head = (
                f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n"
            ).encode("latin-1")
            writer.write(head + payload)
            await writer.drain()
        except Exception:
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


def test_system1_guard_caps_loops_callbacks_and_idempotency() -> None:
    seen: list[System1AbortError] = []
    guard = System1Guard(
        max_output_tokens=100,
        max_steps=5,
        max_repeated_actions=3,
        on_abort=seen.append,
    )
    assert guard.record(tokens_out=40, steps=1, action="ls") is True
    assert guard.record(tokens_out=30, steps=1, action="cat a.py") is True
    assert guard.record(tokens_out=20, steps=1, action="cat a.py") is True
    with pytest.raises(System1AbortError) as caught:
        guard.record(tokens_out=5, steps=1, action="cat a.py")
    assert caught.value.decided_by == "loop_detected"
    assert guard.cancel_thread_event.is_set()
    assert len(seen) == 1

    # Idempotent manual abort does not re-fire callbacks.
    guard.abort("manual", "second", partial_diff="partial")
    assert len(seen) == 1
    att = guard.to_aborted_attempt()
    assert att.completed is False
    assert att.exit_status == "Aborted:loop_detected"
    assert att.tokens_out == 95 and att.steps == 4

    # Asynchronous cancel event works both before and after abort.
    loop_guard = System1Guard(max_output_tokens=10)
    assert loop_guard.record(tokens_out=5, raise_on_abort=False) is True
    loop_guard.abort("token_cap", "too big")
    assert loop_guard.to_aborted_attempt(diff="d").diff == "d"


async def test_orchestrator_live_abort_wall_clock_sync_and_unrelated_timeout(
    decision_server: FakeDecisionServer,
) -> None:
    events: list[dict[str, Any]] = []
    client = DecisionClient(provider="vllm_systemone", base_url="http://127.0.0.1:8012/v1")
    gate = SystemOrchestrator(
        client,
        max_system1_output_tokens=100,
        on_event=events.append,
    )

    async def s1_streaming(guard: System1Guard) -> AgentAttempt:
        guard.record(tokens_out=60, steps=1)
        guard.record(tokens_out=50, steps=1)
        return AgentAttempt(diff=DIFF)

    async def s2(_verdict) -> AgentAttempt:
        return AgentAttempt(diff="fixed", usd=0.35)

    out = await gate.run_task(goal="Fix bug", run_system1=s1_streaming, run_system2=s2)
    assert out.escalated is True
    assert out.final_diff == "fixed"
    assert out.post_eval.decided_by == "token_cap"
    assert "live-abort" in out.post_eval.reason
    assert out.system1.completed is False and out.system1.tokens_out == 110
    assert decision_server.requests == []
    assert any(ev["event_type"] == "orchestrator_s1_abort" for ev in events)

    # Hard wall-clock timeout on a 0-arg runaway System 1.
    time_gate = SystemOrchestrator(client, max_system1_seconds=0.1)

    async def slow_s1() -> AgentAttempt:
        await asyncio.sleep(2.0)
        return AgentAttempt(diff=DIFF)

    t_out = await time_gate.run_task(goal="Slow", run_system1=slow_s1, run_system2=s2)
    assert t_out.escalated is True and t_out.post_eval.decided_by == "time_cap"
    assert decision_server.requests == []

    # Unrelated TimeoutError inside run_system1 is NOT swallowed as time_cap.
    no_timeout_gate = SystemOrchestrator(client, max_system1_seconds=0.0)

    async def raises_timeout() -> AgentAttempt:
        raise TimeoutError("database connect timeout")

    with pytest.raises(TimeoutError, match="database connect timeout"):
        await no_timeout_gate.run_task(goal="DB", run_system1=raises_timeout, run_system2=s2)


def test_run_task_sync_passes_guard_when_accepted() -> None:
    gate = SystemOrchestrator(None, max_system1_output_tokens=50)

    def sync_s1(guard: System1Guard) -> AgentAttempt:
        guard.record(tokens_out=60, steps=1)
        return AgentAttempt(diff=DIFF)

    out = gate.run_task_sync(
        goal="Sync abort",
        run_system1=sync_s1,
        run_system2=lambda v: AgentAttempt(diff=f"s2:{v.decided_by}", usd=0.1),
    )
    assert out.final_diff == "s2:token_cap"


async def test_token_cap_proxy_non_streaming_streaming_responses_and_no_double_v1() -> None:
    upstream = await _FakeOpenAIUpstream().start()
    try:
        upstream_v1 = f"http://127.0.0.1:{upstream.port}/v1"

        # 1. Non-streaming chat completions + GET /models + /responses + fast HTTP 400 abort.
        guard = System1Guard(max_output_tokens=400)
        async with TokenCapProxy(upstream_v1, guard=guard) as proxy:
            async with httpx.AsyncClient() as http:
                models = await http.get(f"{proxy.base_url}/models")
                assert models.status_code == 200
                assert proxy.stats.metered_requests == 0

                r1 = await http.post(
                    f"{proxy.base_url}/chat/completions",
                    json={"model": "qwen4", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r1.status_code == 200
                assert guard.tokens_out == 250 and guard.steps == 1

                # Second turn exceeds 400 -> proxy rejects with non-retryable HTTP 400 s2gate_abort.
                r2 = await http.post(
                    f"{proxy.base_url}/chat/completions",
                    json={"model": "qwen4", "messages": [{"role": "user", "content": "more"}]},
                )
                assert r2.status_code == 400
                err_body = r2.json()["error"]
                assert err_body["code"] == "s2gate_budget_exceeded"
                assert guard.aborted is True and guard.abort_error is not None
                assert guard.abort_error.decided_by == "token_cap"

                # Subsequent request after abort fails fast without calling upstream.
                before_calls = len(upstream.requests)
                r3 = await http.post(
                    f"{proxy.base_url}/chat/completions",
                    json={"model": "qwen4", "messages": [{"role": "user", "content": "again"}]},
                )
                assert r3.status_code == 400
                assert len(upstream.requests) == before_calls

        # Ensure /v1/v1 never happened.
        assert all("/v1/v1" not in target for _, target, _ in upstream.requests)

        # 2. Streaming SSE within budget reconciles final usage cleanly without double counting.
        upstream.next_completion_tokens = 250
        stream_guard_ok = System1Guard(max_output_tokens=200)
        async with TokenCapProxy(upstream_v1, guard=stream_guard_ok) as proxy:
            async with httpx.AsyncClient() as http:
                async with http.stream(
                    "POST",
                    f"{proxy.base_url}/chat/completions",
                    json={"model": "qwen4", "stream": True, "messages": []},
                ) as resp:
                    assert resp.status_code == 200
                    lines = [ln async for ln in resp.aiter_lines() if ln]
            assert any("[DONE]" in ln for ln in lines)
            assert stream_guard_ok.tokens_out == 65
            assert stream_guard_ok.aborted is False

        # 3. Streaming SSE over tight cap aborts mid-stream before upstream sends all 6 chunks.
        tight_guard = System1Guard(max_output_tokens=25)
        async with TokenCapProxy(upstream_v1, guard=tight_guard) as proxy:
            async with httpx.AsyncClient() as http:
                try:
                    async with http.stream(
                        "POST",
                        f"{proxy.base_url}/chat/completions",
                        json={"model": "qwen4", "stream": True, "messages": []},
                    ) as resp:
                        _ = [ln async for ln in resp.aiter_lines()]
                except httpx.HTTPError:
                    pass
            await asyncio.sleep(0.05)
            assert tight_guard.aborted is True
            assert upstream.stream_chunks_written < 6

        # 4. Responses API + fallback estimator.
        upstream.omit_usage = True
        resp_guard = System1Guard(max_output_tokens=500)
        async with TokenCapProxy(upstream_v1, guard=resp_guard) as proxy:
            async with httpx.AsyncClient() as http:
                res_resp = await http.post(f"{proxy.base_url}/responses", json={"input": "hi"})
                assert res_resp.status_code == 200
                res_chat = await http.post(f"{proxy.base_url}/chat/completions", json={"messages": []})
                assert res_chat.status_code == 200
        assert resp_guard.tokens_out >= 250 + 20
        assert time.monotonic() > 0
    finally:
        await upstream.close()


async def test_proxy_works_alongside_active_decision_server_fixture(
    decision_server: FakeDecisionServer,
) -> None:
    from s2gate.proxy import _REAL_ASYNC_CLIENT

    upstream = await _FakeOpenAIUpstream().start()
    try:
        guard = System1Guard(max_output_tokens=500)
        decision_server.reply(decision_payload(p_fails=0.1))
        async with TokenCapProxy(f"http://127.0.0.1:{upstream.port}/v1", guard=guard) as proxy:
            async with _REAL_ASYNC_CLIENT() as real_http:
                res = await real_http.post(f"{proxy.base_url}/chat/completions", json={"messages": []})
                assert res.status_code == 200
        verdict = await DecisionClient(provider="vllm_systemone").score_attempt("g", "d")
        assert verdict.p_fails == pytest.approx(0.1)
        assert guard.tokens_out == 250
        assert len(decision_server.requests) == 1
    finally:
        await upstream.close()
