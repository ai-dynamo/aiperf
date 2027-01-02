# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate or byte-check the runner schema from the native wire Rust types."""

import argparse
import os
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="reject schema drift")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.pop("AIPERF_REGENERATE_BENCHMARK_RUN_SCHEMA", None)
    if not args.check:
        env["AIPERF_REGENERATE_BENCHMARK_RUN_SCHEMA"] = "1"
    subprocess.run(
        [
            os.environ.get("CARGO", "cargo"),
            "test",
            "--locked",
            "-p",
            "aiperf-core",
            "--test",
            "integration",
            "protocol_benchmark_run_schema::",
        ],
        cwd=root,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
