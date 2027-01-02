#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run registered Rust suites with exact, nonempty compiled-test selection."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__:
    from .build_input_freshness import LEASE_OWNER_ENV, arm_lease_lifetime
else:
    # Isolated direct-script invocations exclude the script directory from
    # sys.path. Add only this explicitly selected repository tool directory,
    # never the ambient cwd or an environment-supplied search path.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_input_freshness import LEASE_OWNER_ENV, arm_lease_lifetime

REPO_ROOT = Path(__file__).resolve().parents[1]


def built_libtest(artifacts: Path, manifest: Path) -> str:
    """Select one library test executable from a successful Cargo build."""
    messages = [json.loads(line) for line in artifacts.read_text().splitlines()]
    if not messages or messages[-1] != {"reason": "build-finished", "success": True}:
        raise ValueError("test artifacts must come from a successful Cargo build")
    executables = {
        message["executable"]
        for message in messages
        if message.get("reason") == "compiler-artifact"
        and Path(message["manifest_path"]).resolve() == manifest.resolve()
        and message["target"]["kind"] == ["lib"]
        and message["profile"]["test"]
        and message.get("executable")
    }
    if len(executables) != 1:
        raise ValueError("expected exactly one built library test executable")
    executable = Path(executables.pop())
    if not executable.is_absolute() or not executable.is_file():
        raise ValueError("built library test executable does not exist")
    return str(executable)


def select_tests(listing: str, selectors: Sequence[str]) -> list[str]:
    """Match complete test names or anchored module prefixes, never suffixes."""
    available = [
        line.removesuffix(": test")
        for line in listing.splitlines()
        if line.endswith(": test")
    ]
    selected = []
    for selector in selectors:
        matches = [
            name
            for name in available
            if name == selector or name.startswith(f"{selector}::")
        ]
        if not matches:
            raise ValueError(f"{selector}: no compiled tests in the test listing")
        selected.extend(matches)
    return list(dict.fromkeys(selected))


def run_suites(
    command: Sequence[str],
    selectors: Sequence[str],
    environment: dict[str, str] | None = None,
    harness_args: Sequence[str] = (),
    *,
    direct_libtest: bool = False,
    include_ignored: bool = True,
) -> None:
    """Require each selector and execute its exact members.

    Ignored cases are included by default. With ``include_ignored=False`` they
    are left out of both the selection and the run, so a selector whose only
    members are ignored still fails as empty rather than passing vacuously.
    """
    prefix = [*command] if direct_libtest else [*command, "--"]

    def list_tests(*flags: str) -> str:
        return subprocess.run(
            [*prefix, "--list", *flags],
            cwd=REPO_ROOT,
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        ).stdout

    if include_ignored:
        listing = list_tests("--include-ignored")
    else:
        ignored = set(list_tests("--ignored").splitlines())
        listing = "\n".join(
            line for line in list_tests().splitlines() if line not in ignored
        )
    names = select_tests(listing, selectors)
    for selector in selectors:
        count = sum(
            name == selector or name.startswith(f"{selector}::") for name in names
        )
        print(f"{selector}: selected {count} exact tests", flush=True)
    ignored_flag = ["--include-ignored"] if include_ignored else []
    subprocess.run(
        [*prefix, "--exact", *ignored_flag, *names, *harness_args],
        cwd=REPO_ROOT,
        env=environment,
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", action="append", required=True)
    parser.add_argument("--test-threads", type=int)
    parser.add_argument("--built-test-artifacts", type=Path)
    parser.add_argument("--test-manifest", type=Path)
    parser.add_argument(
        "--skip-ignored",
        action="store_true",
        help="select and run only non-ignored members; ignored cases are left to whatever tier owns them, if any",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    direct_libtest = args.built_test_artifacts is not None
    if direct_libtest != (args.test_manifest is not None):
        parser.error("--built-test-artifacts and --test-manifest must be used together")
    if direct_libtest == bool(command):
        parser.error("provide either a Cargo test command or built test artifacts")
    harness_args = []
    if args.test_threads is not None:
        if args.test_threads < 1:
            parser.error("--test-threads must be positive")
        harness_args.append(f"--test-threads={args.test_threads}")
    # This driver sits between the recipe shell and the proof harness that takes
    # the source/target lease. Arm its own lifetime against the owner the recipe
    # declared, and declare this process as the harness's owner, so the harness
    # binds its owner-process watch to the process that actually created it
    # rather than to whatever `getppid()` reports after an early owner exit.
    # Both calls stay after argument parsing: `--help` and usage errors must not
    # arm a watch or refuse before printing.
    arm_lease_lifetime()
    environment = os.environ.copy()
    environment[LEASE_OWNER_ENV] = str(os.getpid())
    try:
        if direct_libtest:
            command = [built_libtest(args.built_test_artifacts, args.test_manifest)]
        run_suites(
            command,
            args.suite,
            environment,
            harness_args,
            direct_libtest=direct_libtest,
            include_ignored=not args.skip_ignored,
        )
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as error:
        return error.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
