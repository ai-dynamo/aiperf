#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A looping external agent for the capture-plane proofs.

It calls the bound keyless endpoint until it has four successes (its own
bound), then exits 0; a dead model route fails fast and six consecutive
failures also end the loop. Every attempt is logged to the declared
untrusted artifact /work/calls.jsonl, and /testbed/answer.txt records
whether any call succeeded (the only verifier input).
"""

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

BOUND_SUCCESSES = 4
MAX_ITERATIONS = 80
CONSECUTIVE_FAILURE_CAP = 6
SLEEP_S = 0.25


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
    with urllib.request.urlopen(request, timeout=15) as response:
        body = json.loads(response.read(100_000))
    return body["choices"][0]["message"]["content"]


def main() -> int:
    base_url = os.environ["OPENAI_BASE_URL"]
    successes = 0
    consecutive_failures = 0
    iteration = 0
    with Path("/work/calls.jsonl").open("w", encoding="utf-8") as log:
        while (
            successes < BOUND_SUCCESSES
            and iteration < MAX_ITERATIONS
            and consecutive_failures < CONSECUTIVE_FAILURE_CAP
        ):
            iteration += 1
            try:
                answer = ask(base_url)
                successes += 1
                consecutive_failures = 0
                log.write(json.dumps({"call": iteration, "answer": answer}) + "\n")
            except Exception as error:  # noqa: BLE001 - the log is the evidence
                consecutive_failures += 1
                log.write(
                    json.dumps({"call": iteration, "error": type(error).__name__})
                    + "\n"
                )
            log.flush()
            time.sleep(SLEEP_S)
    Path("/testbed/answer.txt").write_text(
        "OK" if successes > 0 else "NONE", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
