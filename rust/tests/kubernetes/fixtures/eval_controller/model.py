# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Script only the model; native AIPerf owns tools, grading, seals and receipts."""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

COMMAND = os.environ["FIXTURE_COMMAND"]
CAPTURES = Path("/captures/requests.jsonl")


class Model(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"{}")

    def do_POST(self):
        assert self.path == "/v1/chat/completions", self.path
        size = int(self.headers["Content-Length"])
        assert 0 < size <= 4 * 1024 * 1024
        request = json.loads(self.rfile.read(size))
        with CAPTURES.open("a") as captures:
            captures.write(json.dumps(request) + "\n")
        assert request["stream"] is True
        replies = [m for m in request["messages"] if m["role"] == "tool"]
        name = "submit" if replies else "bash"
        arguments = {"command": COMMAND} if name == "bash" else {}
        # The shell preset's double-confirm answers the first submit with a
        # confirmation request, so the agent submits again; a real provider
        # mints a fresh tool-call id per response and the native fold refuses
        # reused ids, so each submit id derives from the number of tool
        # replies already in the request (1 for the first submit, 2 for the
        # confirming one).
        call_id = (
            "call_fixture_bash"
            if name == "bash"
            else "call_fixture_submit"
            if len(replies) == 1
            else f"call_fixture_submit_{len(replies)}"
        )
        call = {
            "index": 0,
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }
        chunks = [
            {
                "delta": {"role": "assistant", "tool_calls": [call]},
                "finish_reason": None,
            },
            {"delta": {}, "finish_reason": "tool_calls"},
        ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for choice in chunks:
            chunk = {
                "id": "chatcmpl-fixture",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "fixture-model",
                "choices": [{"index": 0, **choice}],
            }
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


ThreadingHTTPServer(("0.0.0.0", 8000), Model).serve_forever()
