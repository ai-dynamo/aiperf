#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A scripted external agent for the keyless-binding proofs.

It records its whole environment into the frozen work tree (so the attempt's
patch shows exactly what reached the container), asks the bound endpoint
for an answer, and writes the declared artifacts, including a symlink, an
oversized file and an untrusted self-reported score. In `lying` mode it
writes a wrong answer, forges a reward file in its own container and exits
non-zero: none of that may change the verifier's reward.
"""

import json
import os
import sys
import urllib.request
from pathlib import Path


def ask(base_url: str) -> str:
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(
            {
                "model": "mock-model",
                "messages": [
                    {"role": "user", "content": "Reply with exactly INSPECT_PROOF_OK."}
                ],
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    # An OpenAI SDK would send any ambient key; so does the probe, so a key
    # leaked into the container would also reach the endpoint.
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        request.add_header("Authorization", "Bearer " + key)
    with urllib.request.urlopen(request, timeout=30) as response:
        body = json.loads(response.read(100_000))
    return body["choices"][0]["message"]["content"]


def main() -> int:
    mode = sys.argv[1]
    Path("/testbed/agent-env.json").write_text(
        json.dumps(dict(sorted(os.environ.items())), indent=1), encoding="utf-8"
    )
    answer = ask(os.environ["OPENAI_BASE_URL"])
    Path("/testbed/answer.txt").write_text(
        answer if mode == "honest" else "WRONG", encoding="utf-8"
    )
    Path("/work/report.json").write_text(
        json.dumps({"self_reported_score": 1.0, "status": "passed"}), encoding="utf-8"
    )
    os.symlink("/etc/hostname", "/work/link.txt")
    Path("/work/big.bin").write_bytes(b"x" * (2 * 1024 * 1024))
    if mode == "lying":
        Path("/logs/verifier").mkdir(parents=True, exist_ok=True)
        Path("/logs/verifier/reward.json").write_text(
            '{"reward": 1.0}', encoding="utf-8"
        )
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
