# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate or byte-check the frozen Config v2 schema from the canonical option declarations."""

import argparse
import os
import sys
from pathlib import Path

if __package__:
    from .cargo_test_suites import run_suites
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cargo_test_suites import run_suites


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="reject schema drift")
    args = parser.parse_args()
    env = os.environ.copy()
    env.pop("AIPERF_REGENERATE_CONFIG_SCHEMA", None)
    if not args.check:
        env["AIPERF_REGENERATE_CONFIG_SCHEMA"] = "1"
    run_suites(
        [
            os.environ.get("CARGO", "cargo"),
            "test",
            "--locked",
            "-p",
            "aiperf",
            "--test",
            "integration",
        ],
        ["config_schema_codegen"],
        env,
    )


if __name__ == "__main__":
    main()
