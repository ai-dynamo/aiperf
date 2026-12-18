#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Byte-check the shipped ``full`` capability catalog against its fixture.

``aiperf --capabilities`` prints the linked distribution's catalog as one JSON
document: the plugins.yaml-shaped inventory of endpoint dialects, transports,
dataset samplers, and (for a streaming build) streaming sources, formats,
session programs and action sinks. Capability registrations are feature-gated
but never target-gated (a repository check enforces that), so
the catalog is reviewed contract, not a build detail.

This tool compares that output byte for byte with
``crates/aiperf/tests/fixtures/capabilities-full.json``. A registration that
appears or disappears without a fixture re-bless fails before the distribution
ships, instead of surfacing as an "unknown component" refusal at run time.

The producer is the executable this checkout actually built: ``AIPERF_BIN``
wins, otherwise the search follows Cargo's target directory
(``CARGO_TARGET_DIR`` when set, else ``target/``) and prefers the debug
profile. Resolving a fixed ``target/debug`` regardless would compare a stale
executable whenever the build went somewhere else.

Usage:
    tools/check_capabilities_catalog.py --binary dist/bin/aiperf
    tools/check_capabilities_catalog.py --binary target/debug/aiperf --write
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "crates/aiperf/tests/fixtures/capabilities-full.json"
# The catalog is a few dozen kilobytes; this bound refuses a runaway producer
# instead of holding its output in memory.
MAX_CATALOG_BYTES = 4 * 1024 * 1024
# One structured diff is diagnostic output, not a second catalog dump.
MAX_DIFF_LINES = 60
# A failing producer's stderr is a diagnostic, not a second catalog.
MAX_ERROR_BYTES = 4096
# Producer stdout is read in fixed chunks so the bound above is enforced while
# reading, not after the whole document is already in memory.
READ_CHUNK = 1 << 16


class CatalogError(Exception):
    """The catalog could not be produced or does not match the fixture."""


def _display(path: Path) -> str:
    """A repository-relative path when possible, the absolute one otherwise."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _binary_name(stem: str, platform: str | None = None) -> str:
    """The executable's file name on ``platform`` (defaults to this one)."""
    return f"{stem}.exe" if (platform or os.name) == "nt" else stem


def default_binary() -> Path:
    """The ``aiperf`` executable this checkout produced.

    ``AIPERF_BIN`` names it outright. Otherwise the search follows Cargo:
    ``CARGO_TARGET_DIR`` when set, else this checkout's ``target/``, preferring
    the debug profile the Makefile and CI build.
    """
    override = os.environ.get("AIPERF_BIN")
    if override:
        return Path(override)
    target = Path(os.environ.get("CARGO_TARGET_DIR") or (ROOT / "target"))
    name = _binary_name("aiperf")
    for profile in ("debug", "release"):
        candidate = target / profile / name
        if candidate.is_file():
            return candidate
    return target / "debug" / name


def _command(binary: Path) -> list[str]:
    """The argv that prints one catalog document and exits."""
    return [str(binary), "--capabilities"]


def _bounded_read(path: Path, what: str) -> bytes:
    """Read a regular file with an explicit size bound and no special files."""
    try:
        fd = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
        )
    except OSError as error:
        # A missing, unreadable or symlinked fixture is a catalog error, not a
        # traceback with the same status as a real mismatch.
        raise CatalogError(f"{what} could not be read: {path}: {error}") from error
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise CatalogError(f"{what} is not a regular file: {path}")
        if info.st_size > MAX_CATALOG_BYTES:
            raise CatalogError(f"{what} exceeds {MAX_CATALOG_BYTES} bytes: {path}")
        chunks: list[bytes] = []
        remaining = MAX_CATALOG_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(remaining, READ_CHUNK))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        if len(data) > MAX_CATALOG_BYTES:
            raise CatalogError(f"{what} exceeds {MAX_CATALOG_BYTES} bytes: {path}")
        return data
    finally:
        os.close(fd)


class _ErrorTail:
    """The diagnostic prefix of a producer's stderr, bounded in memory.

    The producer's stderr is drained continuously so a runaway failure cannot
    block on a full pipe or fill the disk; only the prefix is retained.
    """

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._data = bytearray()
        self.total = 0

    def append(self, chunk: bytes) -> None:
        self.total += len(chunk)
        room = self._limit - len(self._data)
        if room > 0:
            self._data += chunk[:room]

    def text(self) -> str:
        return bytes(self._data).decode("utf-8", "replace").strip()


def _drain(stream: Any, tail: _ErrorTail) -> None:
    """Read a producer's stderr to EOF, keeping only the bounded prefix."""
    try:
        while True:
            chunk = stream.read(READ_CHUNK)
            if not chunk:
                break
            tail.append(chunk)
    except (OSError, ValueError):
        pass
    finally:
        with contextlib.suppress(OSError):
            stream.close()


def _terminate(process: subprocess.Popen[bytes]) -> None:
    """Reap the producer, killing it only if it is still running.

    A closed stdout is not an exit: a producer may finish writing and then
    clean up. Killing on EOF would fail a correct run, so the kill is reserved
    for the deadline and the overflow path.
    """
    if process.poll() is None:
        process.kill()
    process.wait()
    if process.stdout is not None:
        process.stdout.close()


def _read_bounded(process: subprocess.Popen[bytes], binary: Path) -> bytes:
    """Read the producer's stdout up to the catalog bound.

    ``capture_output=True`` buffers a runaway producer's entire output before
    any size verdict; this reads fixed chunks and stops at the bound.
    """
    chunks: list[bytes] = []
    total = 0
    stream = process.stdout
    if stream is None:
        raise CatalogError(f"{binary} produced no readable stdout")
    while True:
        chunk = stream.read(READ_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_CATALOG_BYTES:
            process.kill()
            raise CatalogError(
                f"capability catalog exceeds {MAX_CATALOG_BYTES} bytes: {binary}"
            )
        chunks.append(chunk)
    return b"".join(chunks)


def run_catalog(binary: Path, timeout: float) -> bytes:
    """Run ``binary --capabilities`` and return its exact stdout bytes."""
    # The producer runs with ``cwd=ROOT``; resolve first so a path the caller
    # named relative to its own directory is not reinterpreted from the root.
    binary = binary.resolve()
    if not binary.is_file():
        raise CatalogError(
            f"binary not found: {binary}; set AIPERF_BIN or CARGO_TARGET_DIR, or "
            "build it: cargo build -p aiperf --features full"
        )
    try:
        process = subprocess.Popen(
            _command(binary),
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as error:
        raise CatalogError(f"could not run {binary}: {error}") from error

    expired = threading.Event()

    def expire() -> None:
        expired.set()
        process.kill()

    tail = _ErrorTail(MAX_ERROR_BYTES)
    assert process.stderr is not None
    drain = threading.Thread(target=_drain, args=(process.stderr, tail), daemon=True)
    drain.start()
    timer = threading.Timer(timeout, expire)
    timer.start()
    try:
        stdout = _read_bounded(process, binary)
        # Wait for the producer's own exit rather than treating EOF as one.
        status = process.wait()
    finally:
        timer.cancel()
        _terminate(process)
        drain.join(timeout=5.0)
    if expired.is_set():
        raise CatalogError(f"{binary} --capabilities timed out after {timeout}s")
    if status != 0:
        raise CatalogError(
            f"{binary} --capabilities exited {status}: {tail.text() or 'no stderr'}"
        )
    parse_catalog(stdout, f"{binary} --capabilities")
    return stdout


def parse_catalog(data: bytes, source: str) -> dict[str, Any]:
    """Decode and shape-check one catalog document."""
    try:
        document = json.loads(data)
    except json.JSONDecodeError as error:
        raise CatalogError(f"{source} is not JSON: {error}") from error
    if not isinstance(document, dict):
        raise CatalogError(f"{source} is not a JSON object")
    version = document.get("schema_version")
    if not isinstance(version, str) or not version:
        raise CatalogError(f"{source} has no string `schema_version`")
    return document


def _entry_diff(actual: Any, expected: Any, path: str, out: list[str]) -> None:
    """Collect bounded, readable differences between two catalog subtrees."""
    if len(out) >= MAX_DIFF_LINES:
        return
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual)):
            child = f"{path}.{key}" if path else key
            if key not in actual:
                out.append(f"missing in produced catalog: {child}")
            elif key not in expected:
                out.append(f"new in produced catalog: {child}")
            else:
                _entry_diff(actual[key], expected[key], child, out)
            if len(out) >= MAX_DIFF_LINES:
                return
        return
    if actual != expected:
        out.append(f"changed: {path}: {expected!r} -> {actual!r}")


def differences(actual: bytes, expected: bytes) -> list[str]:
    """Describe how the produced catalog left the reviewed fixture."""
    produced = parse_catalog(actual, "produced catalog")
    reviewed = parse_catalog(expected, "fixture")
    out: list[str] = []
    _entry_diff(produced, reviewed, "", out)
    if len(out) >= MAX_DIFF_LINES:
        out.append(f"... diff truncated at {MAX_DIFF_LINES} lines")
    if not out and actual != expected:
        # Same document, different bytes: key order or whitespace moved. The
        # structural diff has nothing to say, so name the byte offset instead
        # of reporting a "registration changed" with no detail.
        limit = min(len(actual), len(expected))
        offset = next(
            (index for index in range(limit) if actual[index] != expected[index]),
            limit,
        )
        out.append(
            f"changed: bytes differ at offset {offset} with no structural "
            f"difference (produced {len(actual)} bytes, fixture {len(expected)})"
        )
    return out


def write_fixture(path: Path, data: bytes) -> None:
    """Replace the fixture atomically after validating it decodes."""
    parse_catalog(data, "produced catalog")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary",
        type=Path,
        default=None,
        help=(
            "built aiperf binary (default: $AIPERF_BIN, else the Cargo target "
            "directory's debug then release profile)"
        ),
    )
    parser.add_argument(
        "--expected",
        type=Path,
        default=FIXTURE,
        help=f"reviewed fixture (default: {FIXTURE.relative_to(ROOT)})",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="re-bless the fixture from the binary (review the diff before committing)",
    )
    parser.add_argument(
        "--timeout", type=float, default=120.0, help="seconds to wait for the binary"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    binary = args.binary if args.binary is not None else default_binary()
    try:
        actual = run_catalog(binary, args.timeout)
        if args.write:
            write_fixture(args.expected, actual)
            print(
                f"capabilities: wrote {_display(args.expected)} from {_display(binary)}"
            )
            return 0
        expected = _bounded_read(args.expected, "capability fixture")
        if actual == expected:
            print(
                f"capabilities: {len(actual)} bytes match "
                f"{_display(args.expected)} ({_display(binary)})"
            )
            return 0
        print(
            f"capabilities: produced catalog differs from {_display(args.expected)}",
            file=sys.stderr,
        )
        lines = differences(actual, expected)
        for line in lines:
            print(f"  {line}", file=sys.stderr)
        if any(line.startswith("changed: bytes differ at offset") for line in lines):
            print(
                "The catalog bytes changed without a structural difference. "
                "Re-bless with --write only after reviewing the byte diff.",
                file=sys.stderr,
            )
        else:
            print(
                "A capability registration changed. Re-bless with --write and "
                "review the fixture diff.",
                file=sys.stderr,
            )
        return 1
    except CatalogError as error:
        print(f"capabilities: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
