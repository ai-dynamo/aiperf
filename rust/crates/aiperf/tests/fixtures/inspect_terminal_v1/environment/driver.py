#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A task-local terminal_v1 Driver around the pinned public Inspect CLI."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def emit(
    trial_id: str, span: str, operation: str, sequence: int, message: dict
) -> None:
    frame = {
        "version": 1,
        "trial_id": trial_id,
        "span": span,
        "sequence": sequence,
        "operation": operation,
        "message": message,
    }
    print(json.dumps(frame, separators=(",", ":")), flush=True)


def main() -> None:
    sequence = 0
    for line in sys.stdin:
        request = json.loads(line)
        message = request["message"]
        kind = message["type"]
        if kind == "hello":
            emit(
                request["trial_id"],
                request["span"],
                request["operation"],
                sequence,
                {
                    "type": "ready",
                    "protocol_version": 1,
                    "capabilities": ["driver"],
                    "implementation_digest": "blake3:" + "a" * 64,
                },
            )
            sequence += 1
        elif kind == "request_trial_terminal":
            if not os.environ.get("OPENAI_BASE_URL"):
                raise RuntimeError(
                    "keyless model endpoint was not bound to Inspect Driver"
                )
            with Path("/work/inspect-launch.jsonl").open(
                "w", encoding="utf-8"
            ) as output:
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
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
            with Path("/work/inspect-launch.jsonl").open("rb") as output:
                records = map(json.loads, output)
                complete = False
                for record in records:
                    if (
                        record.get("event") == "done"
                        and len(record.get("logs", [])) == 1
                        and (record["logs"][0].get("status") == "success")
                    ):
                        complete = True
                if not complete:
                    raise RuntimeError("Inspect task did not finish successfully")
            if not Path("/work/inspect-answer.txt").is_file():
                raise RuntimeError(
                    "Inspect did not produce the declared model response"
                )
            logs = list(Path("/work/inspect-logs").glob("*.eval"))
            if len(logs) != 1:
                raise RuntimeError("Inspect did not produce one eval log")
            shutil.copyfile(logs[0], Path("/work/inspect-log.eval"))
            emit(
                request["trial_id"],
                request["span"],
                request["operation"],
                sequence,
                {
                    "type": "trial_terminal_candidate",
                    "output": {"status": "complete"},
                },
            )
            return


if __name__ == "__main__":
    main()
