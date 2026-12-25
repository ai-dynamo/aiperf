#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Print a bounded section-preserving view of a run's current state."""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import stat
from pathlib import Path
from types import ModuleType


def load_run_storage() -> ModuleType:
    """Load the sibling storage module by path so the script runs standalone."""
    path = Path(__file__).resolve().with_name("run_storage.py")
    spec = importlib.util.spec_from_file_location("aiperf_run_storage", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_storage = load_run_storage()

MAX_STATE_BYTES = 128 * 1024
MAX_SECTION_LINES = 20
MAX_OUTPUT_BYTES = 16 * 1024


def parse_sections(markdown: str) -> list[tuple[str | None, str]]:
    """Retain section order and fenced examples, including repeated headings."""
    sections: list[tuple[str | None, str]] = []
    active: str | None = None
    lines: list[str] = []
    fence: tuple[str, int] | None = None
    for line in markdown.splitlines():
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if marker:
            delimiter, suffix = marker.groups()
            if fence is None:
                fence = (delimiter[0], len(delimiter))
            elif (
                delimiter[0] == fence[0]
                and len(delimiter) >= fence[1]
                and not suffix.strip()
            ):
                fence = None
            lines.append(line)
        elif fence is None and line.startswith("## "):
            sections.append((active, "\n".join(lines).strip()))
            active = line[3:].strip() or "State"
            lines = []
        else:
            lines.append(line)
    sections.append((active, "\n".join(lines).strip()))
    return sections


def read_state(run_dir: Path, configured: Path) -> bytes:
    """Bound state reads through pinned, no-follow directory descriptors."""
    _, run_fd = run_storage.open_run(run_dir, configured)
    try:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        state_fd = os.open("state.md", flags, dir_fd=run_fd)
        try:
            if not stat.S_ISREG(os.fstat(state_fd).st_mode):
                raise ValueError("state.md must be a regular file")
            raw = bytearray()
            while len(raw) <= MAX_STATE_BYTES:
                chunk = os.read(
                    state_fd, min(64 * 1024, MAX_STATE_BYTES + 1 - len(raw))
                )
                if not chunk:
                    if not raw.strip():
                        raise ValueError("state.md is empty")
                    return bytes(raw)
                raw.extend(chunk)
            raise ValueError(
                f"state.md exceeds {MAX_STATE_BYTES} bytes; keep current state compact and history in journals"
            )
        finally:
            os.close(state_fd)
    finally:
        os.close(run_fd)


def render_sections(markdown: str) -> str:
    """Limit display volume while retaining visible truncation markers."""
    rendered: list[str] = []
    remaining = MAX_OUTPUT_BYTES - len(b"\n\n[output truncated]\n")
    for heading, value in parse_sections(markdown):
        if heading is None and not value:
            continue
        lines = value.splitlines()
        label = f"## {heading}" if heading is not None else "[preamble]"
        block = label + "\n" + ("\n".join(lines[:MAX_SECTION_LINES]) or "(empty)")
        if len(lines) > MAX_SECTION_LINES:
            block += "\n[section truncated]"
        raw = (block + "\n\n").encode("utf-8")
        if len(raw) > remaining:
            rendered.append(raw[:remaining].decode("utf-8", errors="ignore"))
            rendered.append("\n[output truncated]")
            break
        rendered.append(block + "\n")
        remaining -= len(raw)
    return "\n".join(rendered)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="run directory printed by create_run.py, or a workers/<run> descendant",
    )
    parser.add_argument(
        "--root",
        help=(
            "storage root (default: $"
            f"{run_storage.ROOT_ENVIRONMENT_VARIABLE}, else .agents/runs"
            " beside the skills directory)"
        ),
    )
    args = parser.parse_args()
    try:
        state = read_state(args.run_dir, run_storage.configured_root(args.root))
    except (OSError, ValueError) as error:
        parser.error(f"cannot read run state: {error}")
    print(render_sections(state.decode("utf-8", errors="replace")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
