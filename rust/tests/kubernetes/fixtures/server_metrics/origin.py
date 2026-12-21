# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stdlib-only Prometheus origin for server-metrics checkpoint acceptance."""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

_METRICS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
_COUNTER_NAME = "aiperf_acceptance_requests_total"
_GAUGE_NAME = "aiperf_acceptance_gauge"
_MODES = frozenset({"small", "small_then_large"})


def _metrics_document(help_suffix: str = "") -> bytes:
    return (
        f"# HELP {_COUNTER_NAME} Fake acceptance request counter.{help_suffix}\n"
        f"# TYPE {_COUNTER_NAME} counter\n"
        f"{_COUNTER_NAME} 1\n"
        f"# HELP {_GAUGE_NAME} Fake acceptance gauge.{help_suffix}\n"
        f"# TYPE {_GAUGE_NAME} gauge\n"
        f"{_GAUGE_NAME} 1\n"
    ).encode()


_SMALL_DOCUMENT = _metrics_document()
_LARGE_DOCUMENT = _metrics_document("x" * (2 * 1024 * 1024))


class _OriginState:
    """Bounded counters and the atomic small-to-large scrape transition."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.lock = threading.Lock()
        self.scrapes = 0
        self.small_responses = 0
        self.large_responses = 0
        self.first_response_bytes = 0
        self.max_response_bytes = 0
        self.inference_responses = 0

    def next_metrics(self) -> bytes:
        with self.lock:
            self.scrapes += 1
            is_large = self.mode == "small_then_large" and self.scrapes >= 2
            document = _LARGE_DOCUMENT if is_large else _SMALL_DOCUMENT
            if is_large:
                self.large_responses += 1
            else:
                self.small_responses += 1
            if self.scrapes == 1:
                self.first_response_bytes = len(document)
            self.max_response_bytes = max(self.max_response_bytes, len(document))
            return document

    def record_inference(self) -> None:
        with self.lock:
            self.inference_responses += 1

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "scrapes": self.scrapes,
                "small_responses": self.small_responses,
                "large_responses": self.large_responses,
                "first_response_bytes": self.first_response_bytes,
                "max_response_bytes": self.max_response_bytes,
                "inference_responses": self.inference_responses,
            }


class _OriginServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], mode: str) -> None:
        self.state = _OriginState(mode)
        super().__init__(address, _OriginHandler)


class _OriginHandler(BaseHTTPRequestHandler):
    server: _OriginServer

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        route = self.path.split("?", 1)[0]
        if route == "/healthz":
            self._send(200, b"{}\n", "application/json")
            return
        if route in {"/metrics", "/v1/metrics"}:
            self._send(200, self.server.state.next_metrics(), _METRICS_CONTENT_TYPE)
            return
        if route == "/admin/state":
            body = (
                json.dumps(
                    self.server.state.snapshot(), separators=(",", ":"), sort_keys=True
                ).encode()
                + b"\n"
            )
            self._send(200, body, "application/json")
            return
        self._send(404, b"not found\n", "text/plain; charset=utf-8")

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
        if self.path.split("?", 1)[0] != "/v1/chat/completions":
            self._send(404, b"not found\n", "text/plain; charset=utf-8")
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send(400, b"invalid content length\n", "text/plain; charset=utf-8")
            return
        if not 0 <= length <= 1024 * 1024:
            self._send(413, b"request too large\n", "text/plain; charset=utf-8")
            return
        try:
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise TypeError("request is not an object")
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
            self._send(400, b"invalid JSON request\n", "text/plain; charset=utf-8")
            return
        response = {
            "id": "chatcmpl-smcheckpoints",
            "object": "chat.completion",
            "created": 0,
            "model": str(request.get("model", "mock-model")),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "fake acceptance response",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            },
        }
        body = json.dumps(response, separators=(",", ":")).encode() + b"\n"
        self.server.state.record_inference()
        self._send(200, body, "application/json")


def main() -> None:
    mode = os.environ.get("ORIGIN_MODE", "small")
    if mode not in _MODES:
        raise ValueError(f"ORIGIN_MODE must be one of {sorted(_MODES)}, got {mode!r}")
    port = int(os.environ.get("ORIGIN_PORT", "9100"))
    if not 1 <= port <= 65535:
        raise ValueError(f"ORIGIN_PORT must be in 1..65535, got {port}")
    server = _OriginServer(("0.0.0.0", port), mode)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
