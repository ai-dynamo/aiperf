#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The external agent command around the pinned public Inspect CLI.

`aiperf eval run` runs this once inside the task container with
`agent.kind: external`; the keyless endpoint arrives as `OPENAI_BASE_URL`.
Inspect writes its answer into the frozen work tree (`/testbed`) and its
launch record and eval log under `/work`, the task's declared untrusted
artifacts.
"""

import json
import os
import subprocess
from pathlib import Path


def main() -> None:
    if not os.environ.get("OPENAI_BASE_URL"):
        raise RuntimeError("keyless model endpoint was not bound to the Inspect agent")
    with Path("/work/inspect-launch.jsonl").open("w", encoding="utf-8") as output:
        subprocess.run(
            [
                "inspect",
                "eval",
                "inspect_task.py",
                "--model",
                "openai/mock-model",
                "-M",
                "streaming=false",
                "-M",
                "responses_api=false",
                "--display",
                "none",
                "--log-dir",
                "/work/inspect-logs",
                "--max-retries",
                "0",
                "--json",
            ],
            cwd="/environment",
            stdout=output,
            # Keep JSONL separate, but inherit the wrapper's stderr so AIPerf's
            # bounded, secret-redacted command capture retains Inspect failures.
            # Do not persist an additional raw stderr artifact here.
            stderr=None,
            timeout=60,
            check=True,
        )
    with Path("/work/inspect-launch.jsonl").open("rb") as output:
        launch = output.read(1_000_001)
    if len(launch) > 1_000_000:
        raise RuntimeError("Inspect launch output exceeded its bound")
    records = [json.loads(line) for line in launch.splitlines()]
    if not any(
        record.get("event") == "done"
        and len(record.get("logs", [])) == 1
        and record["logs"][0].get("status") == "success"
        for record in records
    ):
        raise RuntimeError("Inspect task did not finish successfully")
    if not Path("/testbed/inspect-answer.txt").is_file():
        raise RuntimeError("Inspect did not produce the declared model response")
    logs = list(Path("/work/inspect-logs").glob("*.eval"))
    if len(logs) != 1 or logs[0].stat().st_size > 1_000_000:
        raise RuntimeError("Inspect did not produce one bounded eval log")
    Path("/work/inspect-log.eval").write_bytes(logs[0].read_bytes())


if __name__ == "__main__":
    main()
