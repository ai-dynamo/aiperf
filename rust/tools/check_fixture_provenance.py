#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fail when a committed fixture records the machine that captured it.

A fixture's provenance is the pinned revision it was captured from, not the
host that captured it: the revision is recorded separately, and nothing reads
host paths. This check fails when a tracked fixture carries a host path.

This check is the enforcement: a re-captured fixture that forgets to redact
cannot land the leak. It matches a host path wherever it sits — a whole value
or the path an oracle named inside an error message — because the embedded
occurrence is the one a prefix test misses.

The rule is deliberately generic — a host mount prefix, not a list of names —
so this file carries no sensitive string of its own and can ship.

    python3 tools/check_fixture_provenance.py [--base REV]

Exit status is 1 when a tracked fixture carries a host path.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

if __package__:
    from .repo_layout import in_git_work_tree
else:
    # Direct and isolated (``python -I``) runs need the script's own directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from repo_layout import in_git_work_tree

# A host path anywhere in a string value: developer homes, scratch and cluster
# filesystems. The rule is a mount prefix rather than a list of names, so it
# carries no sensitive string. It is matched wherever it sits — an oracle error
# message names a path mid-sentence — but a repository-relative reference, a URL
# path, and a path rooted at a documented `<PLACEHOLDER>` never match.
HOST_PATH = re.compile(
    r"(?<![\w>])/(?:home|Users|work-[a-z]+|nvme|mnt|scratch|lustre|raid|net|gpfs)/"
)

# Only these extensions are parsed; the check is about structured fixtures.
SUFFIXES = (".json", ".jsonl")

# Planted canaries: deliberate test values that must survive verbatim, because
# the exporter's private-identity refusal needs something to refuse. They are
# asserted in `crates/aiperf/tests/e2e/test_eval_export_harbor.rs` and in the
# eval-export unit tests, so redacting them would break those tests.
CANARIES = frozenset({"/home/canary-vault-zx88/private-task"})


def tracked_files(root: Path, base: str | None) -> list[str]:
    args = ["git", "-C", str(root), "ls-files", "-z"]
    if base:
        args = [
            "git",
            "-C",
            str(root),
            "diff",
            "--name-only",
            # Paths relative to (and limited to) ``root``, which may be a
            # subdirectory of the repository, like ``ls-files`` above.
            "--relative",
            "--diff-filter=ACMR",
            "-z",
            base,
        ]
    out = subprocess.run(args, check=True, capture_output=True).stdout
    return sorted(p for p in out.decode("utf-8", "surrogateescape").split("\0") if p)


def host_paths(value: object, trail: str = "") -> list[tuple[str, str]]:
    """Every string value holding a host path, with its key trail.

    The match is a search, not a prefix test: an oracle reports a path inside a
    message or a captured stdout line, and that occurrence is the leak.
    """
    found: list[tuple[str, str]] = []
    if isinstance(value, dict):
        for key, item in value.items():
            found += host_paths(item, f"{trail}.{key}" if trail else str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found += host_paths(item, f"{trail}[{index}]")
    elif (
        isinstance(value, str)
        and HOST_PATH.search(value)
        and not any(canary in value for canary in CANARIES)
    ):
        found.append((trail, value))
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="repository root (default: cwd)")
    parser.add_argument(
        "--base",
        default=None,
        help="only check files changed against this revision (default: every tracked file)",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not in_git_work_tree(root):
        print(f"error: {root} is not a git working tree", file=sys.stderr)
        return 2

    findings: list[tuple[str, str, str]] = []
    scanned = 0
    for rel in tracked_files(root, args.base):
        if not rel.endswith(SUFFIXES):
            continue
        path = root / rel
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        if b"\0" in raw[:8192]:
            continue
        scanned += 1
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            # A .jsonl fixture is one document per line.
            for line in raw.decode("utf-8", "replace").splitlines():
                if not line.strip():
                    continue
                try:
                    findings += [(rel, t, v) for t, v in host_paths(json.loads(line))]
                except json.JSONDecodeError:
                    continue
            continue
        findings += [(rel, t, v) for t, v in host_paths(decoded)]

    if not findings:
        print(
            f"check-fixture-provenance: clean ({scanned} structured fixture(s) scanned)"
        )
        return 0

    print(
        f"check-fixture-provenance: {len(findings)} host path(s) in committed fixtures\n"
    )
    for rel, trail, value in findings:
        print(f"  {rel}\n      {trail} = {value}")
    print(
        "\nRedact these in the capture tool that writes the fixture, then "
        "normalize the committed file."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
