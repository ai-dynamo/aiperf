# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isolated signed datasets and authenticated chat with non-secret hit logs."""

from __future__ import annotations

import hashlib
import hmac
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import monotonic
from urllib.parse import parse_qs, urlsplit

DATASET_CREDENTIAL = "named-dataset-credential"
# Test-only verifier: do not persist the endpoint bearer canary in the origin
# ConfigMap. This digest is not a production credential or password verifier.
ENDPOINT_KEY_SHA256 = "e09d5ca64909ae2a15a1d2a677f3ad39176129485ba0bd333d0f65b122e01517"
CHAT_ROUTE = "/v1/chat/completions"
MAX_CHAT_REQUEST_BYTES = 64 * 1024
RECORDS = "".join(
    f'{{"session_id":"r{index}","timestamp":{index},"text":"record {index}"}}\n'
    for index in range(4)
)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:
        return

    def _send(
        self,
        status: int,
        body: str,
        content_type: str,
        etag: str,
        *,
        log_hit: bool = True,
    ) -> None:
        payload = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("ETag", etag)
        self.end_headers()
        if log_hit:
            print(
                json.dumps(
                    {
                        "method": self.command,
                        "route": self.path_without_query,
                        "status": status,
                        "client": self.client_address[0],
                    }
                ),
                flush=True,
            )
        if self.command != "HEAD":
            self.wfile.write(payload)

    def _inference_authorized(self) -> bool:
        auth = self.headers.get_all("Authorization", [])
        return (
            len(auth) == 1
            and auth[0].startswith("Bearer ")
            and hmac.compare_digest(
                hashlib.sha256(auth[0][len("Bearer ") :].encode()).hexdigest(),
                ENDPOINT_KEY_SHA256,
            )
        )

    def _discard_rejected_chat_body(self) -> None:
        # Send the denial first, then drain bounded, unambiguous framing so an
        # unread POST body cannot reset the connection and discard the response.
        lengths = self.headers.get_all("Content-Length", [])
        if (
            self.headers.get("Transfer-Encoding") is not None
            or len(lengths) != 1
            or not lengths[0].isascii()
            or not lengths[0].isdigit()
            or len(lengths[0]) > 10
        ):
            return
        remaining = int(lengths[0])
        if remaining > MAX_CHAT_REQUEST_BYTES:
            return
        deadline = monotonic() + 5
        try:
            while remaining:
                timeout = deadline - monotonic()
                if timeout <= 0:
                    return
                self.connection.settimeout(timeout)
                chunk = self.rfile.read1(min(remaining, 8192))
                if not chunk:
                    return
                remaining -= len(chunk)
        except OSError:
            # The denial is already complete; a disconnected or stalled client
            # must not produce another response or expose its request in logs.
            return

    def _chat_request_body(self) -> bytes | None:
        lengths = self.headers.get_all("Content-Length", [])
        if (
            self.headers.get("Transfer-Encoding") is not None
            or len(lengths) != 1
            or not lengths[0].isascii()
            or not lengths[0].isdigit()
            or len(lengths[0]) > 10
        ):
            self._send(400, "invalid framing\n", "text/plain", '"invalid"')
            return None
        length = int(lengths[0])
        if length > MAX_CHAT_REQUEST_BYTES:
            self._send(413, "request too large\n", "text/plain", '"invalid"')
            return None
        self.connection.settimeout(5)
        try:
            payload = self.rfile.read(length)
        except TimeoutError:
            self._send(408, "request timeout\n", "text/plain", '"invalid"')
            return None
        if len(payload) != length:
            self._send(400, "incomplete body\n", "text/plain", '"invalid"')
            return None
        return payload

    def do_POST(self) -> None:
        # Never log authored paths, query strings, headers, or request bodies.
        self.path_without_query = CHAT_ROUTE
        if urlsplit(self.path).path != CHAT_ROUTE:
            self.path_without_query = "/unmatched"
            self._send(404, "not found\n", "text/plain", '"missing"')
            return
        if not self._inference_authorized():
            self._send(
                401,
                '{"error":"authentication required"}\n',
                "application/json",
                '"denied"',
            )
            self._discard_rejected_chat_body()
            return
        payload = self._chat_request_body()
        if payload is None:
            return
        try:
            # The isolated origin image intentionally has only the stdlib.
            body = json.loads(payload)  # noqa: TID251
        except (ValueError, UnicodeError, RecursionError):
            self._send(400, "invalid JSON\n", "text/plain", '"invalid"')
            return
        if (
            not isinstance(body, dict)
            or body.get("model") != "mock"
            or body.get("stream") is not True
            or not isinstance(body.get("messages"), list)
            or not body["messages"]
        ):
            self._send(400, "streaming chat required\n", "text/plain", '"invalid"')
            return
        # Fixed synthetic counts and content, not a timing or tokenization reference.
        # Native ChatChunk consumes deltas, a terminal choice, a usage-only
        # trailer, then the transport's [DONE] marker. Never echo the prompt.
        envelope = {
            "id": "remote-fixture-chat",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "mock",
        }
        frames = [
            {"choices": [{"index": 0, "delta": {"role": "assistant"}}]},
            {"choices": [{"index": 0, "delta": {"content": "o"}}]},
            {"choices": [{"index": 0, "delta": {"content": "k"}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 2,
                    "total_tokens": 3,
                },
            },
        ]
        # The isolated origin image intentionally has only the stdlib.
        stream = "".join(
            f"data: {json.dumps(envelope | frame)}\n\n"
            for frame in frames  # noqa: TID251
        )
        self._send(
            200, stream + "data: [DONE]\n\n", "text/event-stream", '"chat-fixture-v1"'
        )

    def _handle(self) -> None:
        parsed = urlsplit(self.path)
        self.path_without_query = parsed.path
        if parsed.path == "/health":
            self._send(200, "{}\n", "application/json", '"health"', log_hit=False)
            return
        query = parse_qs(parsed.query)
        signature = query.get("X-Amz-Signature", [""])[0]
        name = parsed.path.rsplit("/", 1)[-1]
        if name.endswith(".aiperf.json"):
            base = name[: -len(".jsonl.aiperf.json")]
            block_size = {"first": 128, "second": 256}.get(base)
            if block_size is None:
                self._send(404, "not found\n", "text/plain", '"missing"')
                return
            body = json.dumps(
                {
                    "aiperf_manifest_version": 1,
                    "format": "random_pool",
                    "block_size": block_size,
                }
            )
            self._send(200, body, "application/json", f'"{base}-manifest"')
            return
        if name in {"unauthorized.jsonl", "forbidden.jsonl"}:
            status = 401 if name == "unauthorized.jsonl" else 403
            body = f"{self.path}\n{DATASET_CREDENTIAL}\n"
            self._send(status, body, "text/plain", '"denied"')
            return
        if name not in {
            "data.jsonl",
            "first.jsonl",
            "second.jsonl",
            "timing-free.jsonl",
        }:
            self._send(404, "not found\n", "text/plain", '"missing"')
            return
        if signature != DATASET_CREDENTIAL:
            self._send(401, "signature required\n", "text/plain", '"denied"')
            return
        body = RECORDS
        if name == "first.jsonl":
            body = RECORDS.replace("record 0", "ORIGIN_A_CANARY", 1)
        elif name == "second.jsonl":
            body = RECORDS.replace("record 0", "ORIGIN_B_CANARY", 1)
        elif name == "data.jsonl":
            body = RECORDS.replace("record 0", "ORIGIN_A_CANARY", 1)
        if name == "timing-free.jsonl":
            body = "".join(
                f'{{"session_id":"r{index}","text":"record {index}"}}\n'
                for index in range(4)
            )
        self._send(200, body, "application/x-ndjson", f'"{name}-v1"')

    do_GET = _handle
    do_HEAD = _handle


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
