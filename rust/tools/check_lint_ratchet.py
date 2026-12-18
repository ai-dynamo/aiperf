#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Count-ratchet a named set of Clippy lints per workspace crate against a committed baseline.

Each lint set (``LINT_SETS``) names its lints and its baseline file:

* ``panic`` -- ``unwrap_used``, ``expect_used``, ``panic``, ``unreachable``, ``todo`` and
  ``unimplemented``; baseline ``tools/panic_lint_baseline.json``. These are also warned
  workspace-wide, and crate roots that still contain sites carry ``#![expect(...)]``
  attributes; the count catches a new site in a crate that already has hundreds.
* ``cast`` -- ``cast_possible_truncation``, ``cast_sign_loss``, ``cast_possible_wrap`` and
  ``cast_precision_loss``; baseline ``tools/cast_lint_baseline.json``. These are counted
  only: they are not in ``[workspace.lints.clippy]`` and carry no ``expect`` attributes.
* ``parser`` -- ``arithmetic_side_effects`` and ``indexing_slicing``, counted only inside
  ``PARSER_SCOPE``: the modules that frame or decode untrusted peer or file bytes (HTTP
  stream framing, gRPC decoding, dataset file loaders, mock-server request parsing).
  Baseline ``tools/parser_lint_baseline.json``. Outside the scope these lints are noise
  and are not counted.

The script reads ``cargo clippy --message-format=json`` output produced with the set's lints
forced to warn (``--force-warn`` overrides any crate-level ``expect``/``allow``),
de-duplicates diagnostics on ``(lint, file, line, column)``, counts them per
``(crate, lint)``, and compares with the set's baseline.

* A count that rises is a new production site: fail, and list every site currently
  reported for the offending (crate, lint) pair, sorted, so the new one can be found.
* A count that falls is progress that must be locked in: fail until the baseline is
  lowered, so the ratchet only tightens.

The count covers production crates only: ``aiperf-test-support`` and ``aiperf-macros`` carry
permanent ``allow``s and are excluded from the Cargo invocation (``--force-warn`` would
otherwise override those allows and count them); diagnostics attributed to them are also
dropped here, because a workspace crate built as a dependency is still linted.

Source-only: it never invokes Cargo itself. One Clippy run can serve every set, because each
set ignores the other sets' lints. Typical use (the CI step)::

    cargo clippy --workspace --exclude aiperf-test-support --exclude aiperf-macros \\
      --lib --bins --all-features --locked --message-format=json -- \\
      $(python3 tools/check_lint_ratchet.py --print-force-warn panic cast parser) \\
      > lint-ratchet.json
    python3 tools/check_lint_ratchet.py --set panic lint-ratchet.json
    python3 tools/check_lint_ratchet.py --set cast lint-ratchet.json
    python3 tools/check_lint_ratchet.py --set parser lint-ratchet.json

``--write-baseline`` rewrites the set's baseline from the input (use it after fixing sites).
An input without a successful cargo ``build-finished`` message is rejected in both modes, so
a failed or truncated cargo run can never blank the baseline. A successful build with zero
diagnostics is a valid observation: it passes against a ``{}`` baseline, which is the
all-clear state.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

TOOLS_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class LintSet:
    lints: tuple[str, ...]
    baseline: Path
    advice: str
    # Workspace-relative file or directory prefixes (directories end in `/`). Empty means
    # the whole workspace; otherwise only diagnostics whose primary span is in one of these
    # files are counted.
    paths: tuple[str, ...] = ()


# Modules that parse untrusted bytes: a peer's response stream, a request to the mock server,
# or a user-supplied dataset file. Keep in sync with CONTRIBUTING.md ("Parser-lint ratchet").
PARSER_SCOPE: tuple[str, ...] = (
    # HTTP response framing: SSE, NDJSON, chunked heads, gzip, AWS event streams.
    "crates/core/src/transport_http_wire/sse/",
    "crates/core/src/transport_http_wire/sse.rs",
    "crates/core/src/transport_http_wire/ndjson/",
    "crates/core/src/transport_http_wire/ndjson.rs",
    "crates/core/src/transport_http_wire/client/socket_reads.rs",
    "crates/core/src/transport_http_wire/client/gzip.rs",
    "crates/core/src/transport_http_wire/client/aws_eventstream.rs",
    "crates/core/src/model/exchange/measure/sse.rs",
    # gRPC / protobuf framing and decoding.
    "crates/engine/src/grpc_wire/",
    "crates/engine/src/grpc_wire.rs",
    "crates/core/src/endpoints/kserve/grpc_codec.rs",
    # Dataset file loaders (JSONL, traces, raw payloads).
    "crates/workloads/src/dataset/loaders/",
    "crates/workloads/src/dataset/loaders.rs",
    # Mock-server request parsing (HTTP/1 heads, gRPC tensors, WebSocket frames).
    "crates/mock-server/src/http_core.rs",
    "crates/mock-server/src/grpc/",
    "crates/mock-server/src/grpc.rs",
    "crates/mock-server/src/websocket/wire.rs",
)


LINT_SETS: dict[str, LintSet] = {
    "panic": LintSet(
        lints=(
            "unwrap_used",
            "expect_used",
            "panic",
            "unreachable",
            "todo",
            "unimplemented",
        ),
        baseline=TOOLS_DIR / "panic_lint_baseline.json",
        advice="Return an error or use a non-panicking construct instead of adding sites.",
    ),
    "cast": LintSet(
        lints=(
            "cast_possible_truncation",
            "cast_sign_loss",
            "cast_possible_wrap",
            "cast_precision_loss",
        ),
        baseline=TOOLS_DIR / "cast_lint_baseline.json",
        advice=(
            "Use a checked or explicit conversion instead of adding `as` sites: "
            "`T::try_from(x)` with the error handled, a saturating/clamping helper, or "
            "`f64::from` for lossless widening."
        ),
    ),
    "parser": LintSet(
        lints=("arithmetic_side_effects", "indexing_slicing"),
        baseline=TOOLS_DIR / "parser_lint_baseline.json",
        advice=(
            "These modules parse untrusted bytes: use checked/saturating arithmetic and "
            "`get`/`split_at_checked` so hostile input yields an error, not a panic or a "
            "wrapped length."
        ),
        paths=PARSER_SCOPE,
    ),
}
# Crates with permanent `allow`s (see CONTRIBUTING.md). `--exclude` keeps cargo from selecting
# them, but a workspace crate built as a dependency (the proc-macro crate) is still linted with
# the forced warnings, so their diagnostics are dropped here as well.
EXEMPT_CRATES = frozenset({"aiperf-test-support", "aiperf-macros"})


def package_name(package_id: str) -> str:
    """Return the crate name from either Cargo ``package_id`` spelling."""
    if "#" in package_id:
        base, fragment = package_id.rsplit("#", 1)
        if "@" in fragment:
            return fragment.split("@", 1)[0]
        return base.rstrip("/").rsplit("/", 1)[-1]
    return package_id.split(" ", 1)[0]


def force_warn_args(set_names: Iterable[str]) -> list[str]:
    """Return the ``--force-warn clippy::<lint>`` arguments for the named sets, in order."""
    args: list[str] = []
    for name in set_names:
        for lint in LINT_SETS[name].lints:
            flag = f"clippy::{lint}"
            if flag not in args:
                args += ["--force-warn", flag]
    return args


class Observation(NamedTuple):
    counts: dict[str, dict[str, int]]
    sites: dict[tuple[str, str], list[tuple[str, int, int]]]
    errors: list[str]
    build_success: bool | None


def in_scope(file_name: str, paths: tuple[str, ...]) -> bool:
    """Whether ``file_name`` is covered by ``paths`` (empty ``paths`` covers everything)."""
    if not paths:
        return True
    normalized = file_name.replace("\\", "/")
    return any(
        normalized.startswith(path) if path.endswith("/") else normalized == path
        for path in paths
    )


def count_diagnostics(
    lines: Iterable[str], lints: tuple[str, ...], paths: tuple[str, ...] = ()
) -> Observation:
    """Return per-(crate, lint) counts and sites, compiler errors and cargo's build verdict.

    Only diagnostics for ``lints`` whose primary span is ``in_scope`` of ``paths`` are
    counted. The verdict is the ``success`` field of
    cargo's ``build-finished`` message, or ``None`` when the stream never carries one (cargo
    did not run to completion, or was not asked for JSON). A successful build with zero
    diagnostics is a valid, fully ratcheted state; a stream without a successful
    ``build-finished`` is not an observation.
    """
    seen: set[tuple[str, str, str, int, int]] = set()
    counts: dict[str, dict[str, int]] = {}
    sites: dict[tuple[str, str], list[tuple[str, int, int]]] = {}
    errors: list[str] = []
    build_success: bool | None = None
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("reason") == "build-finished":
            build_success = bool(record.get("success"))
            continue
        if record.get("reason") != "compiler-message":
            continue
        message = record.get("message") or {}
        if message.get("level") == "error":
            errors.append(
                str(message.get("rendered") or message.get("message")).strip()
            )
            continue
        code = (message.get("code") or {}).get("code") or ""
        lint = code.removeprefix("clippy::")
        if not code.startswith("clippy::") or lint not in lints:
            continue
        primary = [span for span in message.get("spans", []) if span.get("is_primary")]
        if not primary or not in_scope(primary[0]["file_name"], paths):
            continue
        crate = package_name(record.get("package_id", ""))
        if crate in EXEMPT_CRATES:
            continue
        key = (
            crate,
            lint,
            primary[0]["file_name"],
            primary[0]["line_start"],
            primary[0]["column_start"],
        )
        if key in seen:
            continue
        seen.add(key)
        per_crate = counts.setdefault(crate, {})
        per_crate[lint] = per_crate.get(lint, 0) + 1
        sites.setdefault((crate, lint), []).append(key[2:])
    return Observation(counts, sites, errors, build_success)


def render_baseline(counts: dict[str, dict[str, int]], lints: tuple[str, ...]) -> str:
    ordered = {
        crate: {lint: counts[crate][lint] for lint in lints if counts[crate].get(lint)}
        for crate in sorted(counts)
        if any(counts[crate].get(lint) for lint in lints)
    }
    return json.dumps(ordered, indent=2, sort_keys=False) + "\n"


def compare(
    observed: dict[str, dict[str, int]],
    baseline: dict[str, dict[str, int]],
    lints: tuple[str, ...],
) -> tuple[list[str], list[str]]:
    """Return ``(increases, decreases)`` as human-readable lines."""
    increases: list[str] = []
    decreases: list[str] = []
    for crate in sorted(set(observed) | set(baseline)):
        for lint in lints:
            now = observed.get(crate, {}).get(lint, 0)
            then = baseline.get(crate, {}).get(lint, 0)
            if now > then:
                increases.append(f"{crate} clippy::{lint}: {then} -> {now}")
            elif now < then:
                decreases.append(f"{crate} clippy::{lint}: {then} -> {now}")
    return increases, decreases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "input", nargs="?", default="-", help="cargo JSON messages (default: stdin)"
    )
    parser.add_argument(
        "--set",
        dest="lint_set",
        choices=sorted(LINT_SETS),
        help="the lint set to ratchet (required unless --print-force-warn)",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        help="override the set's baseline path (default: the set's committed baseline)",
    )
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help="rewrite the baseline from the input",
    )
    parser.add_argument(
        "--print-force-warn",
        nargs="+",
        metavar="SET",
        choices=sorted(LINT_SETS),
        help="print the clippy --force-warn arguments for the named sets and exit",
    )
    args = parser.parse_args(argv)

    if args.print_force_warn:
        print(" ".join(force_warn_args(args.print_force_warn)))
        return 0
    if args.lint_set is None:
        parser.error("--set is required")
    name = args.lint_set
    lint_set = LINT_SETS[name]
    baseline_path: Path = args.baseline or lint_set.baseline
    label = f"{name}-lint ratchet"

    if args.input == "-":
        observation = count_diagnostics(sys.stdin, lint_set.lints, lint_set.paths)
    else:
        with open(args.input, encoding="utf-8") as stream:
            observation = count_diagnostics(stream, lint_set.lints, lint_set.paths)
    observed, errors, build_success = (
        observation.counts,
        observation.errors,
        observation.build_success,
    )
    if errors:
        print(
            f"{label}: cargo reported compiler errors; counts would be incomplete:",
            file=sys.stderr,
        )
        for error in errors[:5]:
            print(error, file=sys.stderr)
        return 2
    if build_success is not True:
        print(
            f"{label}: the input has no successful cargo `build-finished` message "
            "(did cargo run to completion with --message-format=json?); refusing to treat it "
            "as zero sites",
            file=sys.stderr,
        )
        return 2

    if args.write_baseline:
        baseline_path.write_text(
            render_baseline(observed, lint_set.lints), encoding="utf-8"
        )
        total = sum(sum(per.values()) for per in observed.values())
        print(
            f"{label}: wrote {baseline_path} ({total} sites across {len(observed)} crates)"
        )
        return 0

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    increases, decreases = compare(observed, baseline, lint_set.lints)
    rising = [
        (crate, lint)
        for crate in sorted(observed)
        for lint in lint_set.lints
        if observed[crate].get(lint, 0) > baseline.get(crate, {}).get(lint, 0)
    ]
    if increases:
        print(
            f"{label}: new {name}-lint sites (counts must not rise):",
            file=sys.stderr,
        )
        for line in increases:
            print(f"  {line}", file=sys.stderr)
        print(
            "Sites currently reported for the rising pairs (sorted):", file=sys.stderr
        )
        for crate, lint in rising:
            for file, line_no, column in sorted(observation.sites[(crate, lint)]):
                print(
                    f"  {crate} clippy::{lint} {file}:{line_no}:{column}",
                    file=sys.stderr,
                )
        print(lint_set.advice, file=sys.stderr)
    if decreases:
        print(
            f"{label}: counts dropped; update the baseline (lower it) so the gain is locked in:",
            file=sys.stderr,
        )
        for line in decreases:
            print(f"  {line}", file=sys.stderr)
        print(
            "Run the cargo command in this script's docstring and pipe its output into "
            f"`python3 tools/check_lint_ratchet.py --set {name} --write-baseline`, "
            "then commit the result.",
            file=sys.stderr,
        )
    if increases or decreases:
        return 1
    total = sum(sum(per.values()) for per in observed.values())
    print(
        f"{label}: ok ({total} sites across {len(observed)} crates match the baseline)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
