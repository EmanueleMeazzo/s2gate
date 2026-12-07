"""Transparent local OpenAI-compatible HTTP proxy for live token metering and abort."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable
from http import HTTPStatus
from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel

from s2gate.guard import System1AbortError, System1Guard

# Captured at import time so test monkeypatches on `httpx.AsyncClient` do not redirect proxy traffic.
_REAL_ASYNC_CLIENT = httpx.AsyncClient

_HOP_BY_HOP_HEADERS = {
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "proxy-connection",
    "te",
    "trailers",
    "upgrade",
    "content-encoding",
}

_METERED_SUFFIXES = ("/chat/completions", "/completions", "/responses")


class ProxyStats(BaseModel):
    """Snapshot of traffic and token accounting seen by `TokenCapProxy`."""

    requests: int = 0
    metered_requests: int = 0
    tokens_out: int = 0
    aborted: bool = False
    abort_reason: str = ""


def _status_phrase(code: int) -> str:
    try:
        return HTTPStatus(code).phrase
    except ValueError:
        return "Status"


def _extract_usage_tokens(obj: dict[str, Any]) -> int | None:
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        resp = obj.get("response")
        if isinstance(resp, dict):
            usage = resp.get("usage")
    if not isinstance(usage, dict):
        return None
    for key in ("completion_tokens", "output_tokens"):
        val = usage.get(key)
        if isinstance(val, (int, float)) and val >= 0:
            return int(val)
    return None


def _estimate_response_tokens(obj: dict[str, Any]) -> int:
    text_parts: list[str] = []
    choices = obj.get("choices")
    if isinstance(choices, list):
        for ch in choices:
            if not isinstance(ch, dict):
                continue
            if isinstance(ch.get("text"), str):
                text_parts.append(ch["text"])
            msg = ch.get("message")
            if isinstance(msg, dict):
                for field in ("content", "reasoning_content"):
                    if isinstance(msg.get(field), str):
                        text_parts.append(msg[field])
                tcs = msg.get("tool_calls")
                if isinstance(tcs, list):
                    for tc in tcs:
                        if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                            fn = tc["function"]
                            if isinstance(fn.get("name"), str):
                                text_parts.append(fn["name"])
                            if isinstance(fn.get("arguments"), str):
                                text_parts.append(fn["arguments"])
    output_items = obj.get("output")
    if isinstance(output_items, list):
        for item in output_items:
            if isinstance(item, dict):
                for field in ("text", "arguments"):
                    if isinstance(item.get(field), str):
                        text_parts.append(item[field])
                content = item.get("content")
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            text_parts.append(part["text"])
    if isinstance(obj.get("output_text"), str):
        text_parts.append(obj["output_text"])
    joined = "".join(text_parts)
    return max(1, (len(joined) + 3) // 4) if joined else 0


def _extract_stream_delta_text(obj: dict[str, Any]) -> str:
    parts: list[str] = []
    choices = obj.get("choices")
    if isinstance(choices, list):
        for ch in choices:
            if not isinstance(ch, dict):
                continue
            if isinstance(ch.get("text"), str):
                parts.append(ch["text"])
            delta = ch.get("delta")
            if isinstance(delta, dict):
                for field in ("content", "reasoning_content"):
                    if isinstance(delta.get(field), str):
                        parts.append(delta[field])
                tcs = delta.get("tool_calls")
                if isinstance(tcs, list):
                    for tc in tcs:
                        if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                            fn = tc["function"]
                            if isinstance(fn.get("name"), str):
                                parts.append(fn["name"])
                            if isinstance(fn.get("arguments"), str):
                                parts.append(fn["arguments"])
    if isinstance(obj.get("delta"), str):
        parts.append(obj["delta"])
    return "".join(parts)


async def _read_chunked_body(reader: asyncio.StreamReader) -> bytes:
    chunks: list[bytes] = []
    while True:
        size_line = await reader.readline()
        if not size_line:
            break
        size_str = size_line.split(b";", 1)[0].strip()
        if not size_str:
            continue
        size = int(size_str, 16)
        if size == 0:
            # Drain optional trailers until blank line.
            while True:
                trailer = await reader.readline()
                if trailer in (b"", b"\r\n", b"\n"):
                    break
            break
        chunks.append(await reader.readexactly(size))
        await reader.readexactly(2)  # trailing \r\n
    return b"".join(chunks)


def _format_response_headers(
    status: int,
    headers: Iterable[tuple[str, str]],
    *,
    content_length: int | None = None,
) -> bytes:
    lines = [f"HTTP/1.1 {status} {_status_phrase(status)}"]
    has_content_type = False
    for key, val in headers:
        low = key.lower()
        if low in _HOP_BY_HOP_HEADERS:
            continue
        if low == "content-type":
            has_content_type = True
        lines.append(f"{key}: {val}")
    if content_length is not None:
        lines.append(f"Content-Length: {content_length}")
    elif not has_content_type:
        lines.append("Content-Type: text/event-stream; charset=utf-8")
    lines.append("Connection: close")
    lines.append("")
    lines.append("")
    return "\r\n".join(lines).encode("latin-1")


class TokenCapProxy:
    """Localhost OpenAI-compatible HTTP proxy that meters System 1 output and aborts on budget overrun."""

    def __init__(
        self,
        upstream_base_url: str,
        *,
        guard: System1Guard,
        host: str = "127.0.0.1",
        port: int = 0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        cleaned = upstream_base_url.strip().rstrip("/")
        split = urlsplit(cleaned)
        if not split.scheme or not split.netloc:
            raise ValueError(f"Invalid upstream_base_url: {upstream_base_url!r}")
        self._upstream_origin = f"{split.scheme}://{split.netloc}"
        self._upstream_base_path = split.path.rstrip("/")
        self.guard = guard
        self._host = host
        self._port = port
        self._external_client = client
        self._owned_client: httpx.AsyncClient | None = None
        self._server: asyncio.Server | None = None
        self._bound_port = 0
        self._requests = 0
        self._metered_requests = 0

    @property
    def base_url(self) -> str:
        if self._bound_port <= 0:
            raise RuntimeError("TokenCapProxy has not been started")
        connect_host = "127.0.0.1" if self._host in ("0.0.0.0", "") else self._host
        return f"http://{connect_host}:{self._bound_port}{self._upstream_base_path}"

    @property
    def stats(self) -> ProxyStats:
        return ProxyStats(
            requests=self._requests,
            metered_requests=self._metered_requests,
            tokens_out=self.guard.tokens_out,
            aborted=self.guard.aborted,
            abort_reason=self.guard.abort_error.reason if self.guard.abort_error else "",
        )

    async def start(self) -> TokenCapProxy:
        if self._server is not None:
            return self
        if self._external_client is None:
            self._owned_client = _REAL_ASYNC_CLIENT(timeout=httpx.Timeout(300.0, connect=15.0))
        self._server = await asyncio.start_server(
            self._handle_connection, host=self._host, port=self._port
        )
        sockets = self._server.sockets
        if not sockets:
            raise RuntimeError("TokenCapProxy failed to bind a socket")
        self._bound_port = int(sockets[0].getsockname()[1])
        return self

    async def close(self) -> None:
        if self._owned_client is not None:
            await self._owned_client.aclose()
            self._owned_client = None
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

    async def __aenter__(self) -> TokenCapProxy:
        return await self.start()

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    def _upstream_url(self, target: str) -> tuple[str, str]:
        req = urlsplit(target)
        req_path = req.path or "/"
        if self._upstream_base_path:
            if req_path == self._upstream_base_path or req_path.startswith(
                self._upstream_base_path + "/"
            ):
                full_path = req_path
            else:
                suffix = req_path if req_path.startswith("/") else f"/{req_path}"
                full_path = f"{self._upstream_base_path}{suffix}"
        else:
            full_path = req_path
        url = f"{self._upstream_origin}{full_path}"
        if req.query:
            url = f"{url}?{req.query}"
        return url, req_path

    async def _send_abort(self, writer: asyncio.StreamWriter, err: System1AbortError) -> None:
        # HTTP 400 with a dedicated error code so OpenAI/LiteLLM clients fail fast rather than retrying.
        payload = json.dumps(
            {
                "error": {
                    "message": f"s2gate aborted System 1: {err.reason}",
                    "type": "s2gate_abort",
                    "code": "s2gate_budget_exceeded",
                }
            }
        ).encode("utf-8")
        head = _format_response_headers(
            400, [("Content-Type", "application/json")], content_length=len(payload)
        )
        writer.write(head + payload)
        await writer.drain()

    async def _send_buffered(
        self,
        writer: asyncio.StreamWriter,
        resp: httpx.Response,
    ) -> None:
        content = resp.content
        head = _format_response_headers(
            resp.status_code,
            resp.headers.multi_items(),
            content_length=len(content),
        )
        writer.write(head + content)
        await writer.drain()

    async def _handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            try:
                raw_head = await reader.readuntil(b"\r\n\r\n")
            except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError):
                return

            lines = raw_head.decode("latin-1").split("\r\n")
            if not lines or " " not in lines[0]:
                return
            method, target, _version = lines[0].split(" ", 2)

            headers: list[tuple[str, str]] = []
            header_map: dict[str, str] = {}
            for line in lines[1:]:
                if not line or ":" not in line:
                    continue
                k, v = line.split(":", 1)
                headers.append((k.strip(), v.strip()))
                header_map[k.strip().lower()] = v.strip()

            te = header_map.get("transfer-encoding", "").lower()
            if "chunked" in te:
                body = await _read_chunked_body(reader)
            elif "content-length" in header_map:
                length = max(0, int(header_map["content-length"]))
                body = await reader.readexactly(length) if length > 0 else b""
            else:
                body = b""

            self._requests += 1
            upstream_url, req_path = self._upstream_url(target)
            fwd_headers = [(k, v) for k, v in headers if k.lower() not in _HOP_BY_HOP_HEADERS]

            is_metered = method.upper() == "POST" and req_path.rstrip("/").endswith(
                _METERED_SUFFIXES
            )
            client = self._external_client or self._owned_client
            assert client is not None

            if not is_metered:
                resp = await client.request(
                    method, upstream_url, headers=fwd_headers, content=body
                )
                await self._send_buffered(writer, resp)
                return

            self._metered_requests += 1
            try:
                self.guard.check()
            except System1AbortError as exc:
                await self._send_abort(writer, exc)
                return

            is_stream = False
            if body:
                try:
                    req_json = json.loads(body)
                    if isinstance(req_json, dict):
                        is_stream = bool(req_json.get("stream"))
                except ValueError:
                    is_stream = False

            if not is_stream:
                resp = await client.request(
                    method, upstream_url, headers=fwd_headers, content=body
                )
                if resp.status_code < 400:
                    tokens_out = 0
                    try:
                        resp_json = resp.json()
                    except ValueError:
                        resp_json = None
                    if isinstance(resp_json, dict):
                        usage_tok = _extract_usage_tokens(resp_json)
                        tokens_out = (
                            usage_tok
                            if usage_tok is not None
                            else _estimate_response_tokens(resp_json)
                        )
                    if not self.guard.record(
                        tokens_out=tokens_out, steps=1, raise_on_abort=False
                    ):
                        assert self.guard.abort_error is not None
                        await self._send_abort(writer, self.guard.abort_error)
                        return
                await self._send_buffered(writer, resp)
                return

            if not self.guard.record(steps=1, raise_on_abort=False):
                assert self.guard.abort_error is not None
                await self._send_abort(writer, self.guard.abort_error)
                return

            async with client.stream(
                method, upstream_url, headers=fwd_headers, content=body
            ) as resp:
                if resp.status_code >= 400:
                    await resp.aread()
                    await self._send_buffered(writer, resp)
                    return

                stream_headers = [
                    (k, v)
                    for k, v in resp.headers.multi_items()
                    if k.lower() not in _HOP_BY_HOP_HEADERS
                ]
                head = _format_response_headers(resp.status_code, stream_headers)
                writer.write(head)
                await writer.drain()

                call_counted = 0
                async for line in resp.aiter_lines():
                    if self.guard.aborted:
                        break
                    if line.startswith("data:"):
                        raw_data = line[5:].strip()
                        if raw_data and raw_data != "[DONE]":
                            try:
                                chunk = json.loads(raw_data)
                            except ValueError:
                                chunk = None
                            if isinstance(chunk, dict):
                                inc = 0
                                usage_tok = _extract_usage_tokens(chunk)
                                if usage_tok is not None:
                                    if usage_tok > call_counted:
                                        inc = usage_tok - call_counted
                                        call_counted = usage_tok
                                else:
                                    delta_txt = _extract_stream_delta_text(chunk)
                                    if delta_txt:
                                        inc = max(1, (len(delta_txt) + 3) // 4)
                                        call_counted += inc
                                if inc > 0 and not self.guard.record(
                                    tokens_out=inc, raise_on_abort=False
                                ):
                                    break
                    if self.guard.aborted:
                        break
                    writer.write((line + "\n").encode("utf-8"))
                    await writer.drain()
        except (ConnectionError, BrokenPipeError):
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
