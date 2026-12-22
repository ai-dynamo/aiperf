#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate and summarize the allocation and thread-CPU counter samples.

Nothing is reported unless the run matches the approved workload exactly. The
gate binds, in order:

* the declared matrix from `provenance.txt`: fragments exactly `[64, 128]`, side
  budgets exactly 63 (unset default) and 1024, 30 pairs per size, 120 measured
  samples, 5 warmups per size and 20 retained warmups;
* the declared workload: `message_bytes` derives the exact expected body length
  per fragment count, and both declared reference digest maps
  (`expect_oracle_shas`, `expect_recv_shas`) must bind each size's oracle and
  received digests;
* every measured cell `(fragments, pair, side)` exactly once, every row's
  budget, representation, wire variant, status and workload identity;
* every warmup cell exactly once, parsed from its own CSV, with the same field
  and identity checks -- filenames alone are not execution evidence;
* the COMPLETE marker, written last, whose counts must agree with all of it.

A duplicate, a missing cell, an undeclared workload value, a digest that differs
from the declared reference, or an absent marker fails the run. Only then are
medians and paired differences computed. No significance test, confidence
interval or pass/fail threshold is produced: the shared pod is not a valid timing
host, and the thread-CPU values are observed, not a comparative measurement.

In claim mode the report is always a NEW file: the destination is checked for
identity against every bound input (samples, provenance, summary, COMPLETE, each
pair CSV, and the reference supplement) and then created exclusively, so a
symlink, hard link, or relative alias to an input can never be overwritten --
including on a validation failure. Bare mode writes its summary in place.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

COUNTERS = (
    ("factory_alloc_events", "allocation events"),
    ("factory_alloc_bytes", "allocated bytes"),
    ("factory_cpu_ns", "factory thread CPU (ns)"),
)

REQUIRED_PROVENANCE = (
    "pairs_per_size",
    "fragments",
    "warmup",
    "side_a_budget",
    "side_b_budget",
    "samples_expected",
    "warmups_expected",
    "message_bytes",
    "expect_oracle_shas",
)
# Optional: when the run declares its received-reference digests, every sample's
# received digest must equal them. Runs recorded before that map existed are
# bound by constancy instead, and the summary says so.
OPTIONAL_RECV_REFERENCE = "expect_recv_shas"

# The approved workload and matrix for this packet. A run that declares anything
# else is not the evidence this gate accepts, however self-consistent it is.
EXPECTED_FRAGMENTS = (64, 128)
EXPECTED_SIDE_BUDGETS = {"a": 63, "b": 1024}
EXPECTED_PAIRS_PER_SIZE = 30
EXPECTED_SIZES = 2
EXPECTED_SAMPLES = 120
EXPECTED_WARMUPS_PER_SIZE = 5
EXPECTED_WARMUPS = 20

# The declared envelope, exactly as the producer serializes it (compact JSON).
ENVELOPE_PREFIX = '{"model":"benchmark","messages":['
ENVELOPE_SUFFIX = '],"stream":false}'
MESSAGE_PREFIX = '{"role":"user","content":"'
MESSAGE_SUFFIX = '"}'

SIDE_REPRESENTATION = {"a": "wire", "b": "views"}
SIDE_VARIANT = {"a": "contiguous", "b": "views"}
# Integer counters whose medians the report computes.
COUNTER_FIELDS = ("factory_alloc_events", "factory_alloc_bytes", "factory_cpu_ns")

# Claim mode binds every sample to a reference that was derived independently of
# the observed received bytes: the oracle body reconstructed from the declared
# workload, plus the declared request framing.
CLAIM_MODE = "claim"
BARE_MODE = "bare"
DERIVATION_SOURCE = "oracle-value-tree+declared-framing"
SUPPLEMENT_SCHEMA_VERSION = 2
REQUEST_LINE = "POST /v1/chat/completions HTTP/1.1"
REQUEST_HOST = "benchmark.invalid"
REQUEST_CONTENT_TYPE = "application/json"

# Column order written by the harness for one sample.
ROW_FIELDS = (
    "pair",
    "side",
    "fragments",
    "body_bytes",
    "representation",
    "wire_variant",
    "factory_alloc_events",
    "factory_alloc_bytes",
    "factory_cpu_ns",
    "recv_sha256",
    "recv_len",
    "status",
    "max_slices",
    "oracle_sha256",
)


def expected_body_len(fragments: int, message_bytes: int) -> int:
    """Exact expected body length for the declared workload."""
    per_message = len(MESSAGE_PREFIX) + message_bytes + len(MESSAGE_SUFFIX)
    return (
        len(ENVELOPE_PREFIX)
        + fragments * per_message
        + (fragments - 1)
        + len(ENVELOPE_SUFFIX)
    )


def oracle_body_bytes(fragments: int, message_bytes: int) -> bytes:
    """The declared envelope, reconstructed from the value tree (oracle path)."""
    message = (MESSAGE_PREFIX + "x" * message_bytes + MESSAGE_SUFFIX).encode()
    return (
        ENVELOPE_PREFIX.encode()
        + b",".join([message] * fragments)
        + ENVELOPE_SUFFIX.encode()
    )


def oracle_body_sha(fragments: int, message_bytes: int) -> tuple[str, int]:
    """Digest and length of the oracle body, reconstructed from the workload."""
    body = oracle_body_bytes(fragments, message_bytes)
    return hashlib.sha256(body).hexdigest(), len(body)


def full_request_sha(fragments: int, message_bytes: int) -> tuple[str, int]:
    """Digest of the declared head plus the reconstructed oracle body."""
    body = oracle_body_bytes(fragments, message_bytes)
    head = (
        f"{REQUEST_LINE}\r\n"
        f"host: {REQUEST_HOST}\r\n"
        f"content-type: {REQUEST_CONTENT_TYPE}\r\n"
        f"content-length: {len(body)}\r\n\r\n"
    ).encode()
    return hashlib.sha256(head + body).hexdigest(), len(body)


def parse_provenance(path: Path) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in path.read_text(errors="replace").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            fields[key.strip()] = value.strip()
    return fields


def parse_digest_map(raw: str, label: str, problems: list[str]) -> dict[int, str]:
    entries: dict[int, str] = {}
    for entry in raw.split(","):
        if not entry:
            continue
        key, separator, value = entry.partition("=")
        if not separator or len(value) != 64:
            problems.append(f"{label} entry is malformed: {entry!r}")
            continue
        try:
            fragments = int(key)
        except ValueError:
            problems.append(f"{label} key is not an integer: {key!r}")
            continue
        entries[fragments] = value
    return entries


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read sample rows, with or without the concatenated header line.

    The harness writes one bare data row per sample file; `samples.csv` is those
    rows joined under a header. Both forms are real evidence, so the parser
    detects the header instead of assuming it.
    """
    text = path.read_text(errors="replace")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    if lines[0].split(",")[: len(ROW_FIELDS)] == list(ROW_FIELDS):
        lines = lines[1:]
    rows: list[dict[str, str]] = []
    for line in lines:
        values = next(csv.reader([line]))
        if len(values) != len(ROW_FIELDS):
            rows.append({})
            continue
        rows.append(dict(zip(ROW_FIELDS, values, strict=True)))
    return rows


def row_problems(
    row: dict[str, str],
    cell: tuple[int, int, str],
    *,
    side_budget: dict[str, int],
    oracle_ref: dict[int, str],
    recv_ref: dict[int, str],
    message_bytes: int,
    label: str,
) -> list[str]:
    """Bind one sample row to the declared workload and side contract."""
    fragments, _pair, side = cell
    problems: list[str] = []
    if side not in side_budget:
        return [f"{label} {cell}: unknown side {side!r}"]
    if row.get("max_slices") != str(side_budget[side]):
        problems.append(
            f"{label} {cell}: max_slices {row.get('max_slices')!r} != "
            f"declared {side_budget[side]}"
        )
    if row.get("representation") != SIDE_REPRESENTATION[side]:
        problems.append(
            f"{label} {cell}: representation {row.get('representation')!r} != "
            f"declared {SIDE_REPRESENTATION[side]}"
        )
    if row.get("wire_variant") != SIDE_VARIANT[side]:
        problems.append(
            f"{label} {cell}: wire_variant {row.get('wire_variant')!r} != "
            f"declared {SIDE_VARIANT[side]}"
        )
    if row.get("status") != "204":
        problems.append(f"{label} {cell}: status {row.get('status')!r} != 204")
    expected_len = expected_body_len(fragments, message_bytes)
    if row.get("body_bytes") != str(expected_len):
        problems.append(
            f"{label} {cell}: body_bytes {row.get('body_bytes')!r} != "
            f"declared-workload {expected_len}"
        )
    if row.get("oracle_sha256") != oracle_ref.get(fragments):
        problems.append(
            f"{label} {cell}: oracle_sha256 {row.get('oracle_sha256')!r} != "
            f"declared reference {oracle_ref.get(fragments)!r}"
        )
    if fragments in recv_ref and row.get("recv_sha256") != recv_ref[fragments]:
        problems.append(
            f"{label} {cell}: recv_sha256 {row.get('recv_sha256')!r} != "
            f"declared reference {recv_ref[fragments]!r}"
        )
    # The counters feed medians; a non-integer must be a reported validation
    # problem rather than an uncaught exception after the checks above pass.
    for counter in COUNTER_FIELDS:
        value = row.get(counter, "")
        try:
            parsed = int(value)
        except ValueError:
            problems.append(f"{label} {cell}: {counter} {value!r} is not an integer")
            continue
        if parsed < 0:
            problems.append(f"{label} {cell}: {counter} {parsed} is negative")
    return problems


def write_new_report(destination: Path, lines: list[str]) -> bool:
    """Create a brand-new claim report, never an existing path.

    Exclusive creation is what makes a symlink, hard link, or relative alias to
    a bound input impossible to write through: re-analysis outputs must be new
    files.
    """
    try:
        descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        print(
            f"claim output path already exists; refusing to overwrite: {destination}",
            file=sys.stderr,
        )
        return False
    with os.fdopen(descriptor, "w") as handle:
        handle.write("\n".join(lines) + "\n")
    return True


def main() -> int:
    args = sys.argv[1:]
    if not args or args[0].startswith("--"):
        print(
            "usage: live_fallback_alloc_summarize.py <run-dir> "
            "[--mode claim|bare] [--references <supplement.json>] "
            "[--summary-out <path>]",
            file=sys.stderr,
        )
        return 2
    root = Path(args[0])
    mode = CLAIM_MODE
    references_path: Path | None = None
    summary_out: Path | None = None
    index = 1
    while index < len(args):
        if args[index] == "--mode" and index + 1 < len(args):
            mode = args[index + 1]
            index += 2
        elif args[index] == "--references" and index + 1 < len(args):
            references_path = Path(args[index + 1])
            index += 2
        elif args[index] == "--summary-out" and index + 1 < len(args):
            summary_out = Path(args[index + 1])
            index += 2
        else:
            print(f"unknown argument {args[index]!r}", file=sys.stderr)
            return 2
    if mode not in (CLAIM_MODE, BARE_MODE):
        print(f"unknown mode {mode!r}", file=sys.stderr)
        return 2
    # Claim mode analyses hash-bound evidence. Its report must never land on a
    # bound input, including on a validation failure, so require a destination
    # outside the analysed directory and refuse any bound artifact path.
    if mode == CLAIM_MODE:
        if summary_out is None:
            print(
                "claim mode requires --summary-out pointing outside the analysed "
                "run directory",
                file=sys.stderr,
            )
            return 2
        destination = summary_out
        resolved_destination = destination.resolve()
        resolved_root = root.resolve()
        protected = [
            root / name
            for name in ("samples.csv", "provenance.txt", "summary.md", "COMPLETE")
        ]
        protected.extend(sorted(root.glob("pair-*-f*.csv")))
        if references_path is not None:
            protected.append(references_path)
        # An existing destination can be a bound input reached through a symlink,
        # a hard link, or a relative alias. Compare actual file identity against
        # every protected input first, then refuse any pre-existing path outright.
        if os.path.lexists(destination):
            for candidate in protected:
                try:
                    if os.path.exists(candidate) and os.path.samefile(
                        destination, candidate
                    ):
                        print(
                            "claim mode refuses to overwrite a bound artifact: "
                            f"{destination}",
                            file=sys.stderr,
                        )
                        return 2
                except OSError:
                    continue
        if (
            resolved_destination == resolved_root
            or resolved_root in resolved_destination.parents
        ):
            print(
                "claim mode refuses --summary-out inside the analysed evidence "
                f"directory: {destination}",
                file=sys.stderr,
            )
            return 2
        if os.path.lexists(destination):
            # The report is created exclusively, so re-analysis outputs must be
            # new files; an existing path may alias a protected input.
            print(
                "claim mode requires a new output file and refuses to write over "
                f"an existing path: {destination}",
                file=sys.stderr,
            )
            return 2
    else:
        destination = summary_out or (root / "summary.md")
    samples_path = root / "samples.csv"
    provenance_path = root / "provenance.txt"
    complete_path = root / "COMPLETE"
    if not complete_path.exists():
        print(
            "run is INCOMPLETE: no COMPLETE marker (a transport disconnect is not "
            "completion)",
            file=sys.stderr,
        )
        return 1
    if not provenance_path.exists():
        print(f"missing {provenance_path}", file=sys.stderr)
        return 1
    if not samples_path.exists():
        print(f"missing {samples_path}", file=sys.stderr)
        return 1

    provenance = parse_provenance(provenance_path)
    missing_keys = [key for key in REQUIRED_PROVENANCE if key not in provenance]
    if missing_keys:
        print(f"provenance missing {missing_keys}", file=sys.stderr)
        return 1

    parse_problems: list[str] = []
    try:
        pairs_per_size = int(provenance["pairs_per_size"])
        warmup_count = int(provenance["warmup"])
        fragments_declared = sorted(
            int(value)
            for value in provenance["fragments"].replace(" ", ",").split(",")
            if value
        )
        side_budget = {
            "a": int(provenance["side_a_budget"]),
            "b": int(provenance["side_b_budget"]),
        }
        samples_expected = int(provenance["samples_expected"])
        warmups_expected = int(provenance["warmups_expected"])
        message_bytes = int(provenance["message_bytes"])
    except ValueError as error:
        print(f"provenance value is not an integer: {error}", file=sys.stderr)
        return 1
    oracle_ref = parse_digest_map(
        provenance["expect_oracle_shas"], "expect_oracle_shas", parse_problems
    )
    recv_ref: dict[int, str] = {}
    if references_path is not None:
        if not references_path.exists():
            print(f"references file missing: {references_path}", file=sys.stderr)
            return 1
        try:
            supplement = json.loads(references_path.read_text())
        except ValueError as error:
            print(f"references file is not valid JSON: {error}", file=sys.stderr)
            return 1
        if supplement.get("schema_version") != SUPPLEMENT_SCHEMA_VERSION:
            print(
                "references schema_version "
                f"{supplement.get('schema_version')!r} != {SUPPLEMENT_SCHEMA_VERSION}",
                file=sys.stderr,
            )
            return 1
        if supplement.get("derivation_source") != DERIVATION_SOURCE:
            print(
                "references were not derived from the oracle path: "
                f"{supplement.get('derivation_source')!r}",
                file=sys.stderr,
            )
            return 1
        # Claim mode requires the artifact binding: the reference map alone
        # cannot establish that the analysed counter rows are the retained ones.
        recorded = supplement.get("retained_artifact_hashes")
        required_files = ("samples.csv", "provenance.txt", "summary.md", "COMPLETE")
        required_aggregates = ("pair_csv_count", "pair_csv_aggregate_sha256")
        if not isinstance(recorded, dict) or not recorded:
            print(
                "claim mode requires the supplement's retained_artifact_hashes "
                "binding; an absent or empty binding fails",
                file=sys.stderr,
            )
            return 1
        missing_binding = [
            key
            for key in (*required_files, *required_aggregates)
            if key not in recorded
        ]
        if missing_binding:
            print(
                f"supplement is missing required artifact binding: {missing_binding}",
                file=sys.stderr,
            )
            return 1
        for name in required_files:
            path = root / name
            if not path.exists():
                print(
                    f"references name {name} but the run dir lacks it", file=sys.stderr
                )
                return 1
            if hashlib.sha256(path.read_bytes()).hexdigest() != recorded[name]:
                print(
                    f"{name} does not match the artifact the references were "
                    "derived from",
                    file=sys.stderr,
                )
                return 1
        pair_files = sorted(root.glob("pair-*-f*.csv"))
        if recorded["pair_csv_count"] != len(pair_files):
            print("pair CSV count does not match the references", file=sys.stderr)
            return 1
        aggregate = hashlib.sha256(
            "".join(
                f"{path.name}:{hashlib.sha256(path.read_bytes()).hexdigest()}\n"
                for path in pair_files
            ).encode()
        ).hexdigest()
        if aggregate != recorded["pair_csv_aggregate_sha256"]:
            print(
                "pair CSV aggregate does not match the references",
                file=sys.stderr,
            )
            return 1
        for entry in supplement.get("sizes", []):
            fragments_entry = entry.get("fragments")
            recv_ref[fragments_entry] = entry.get("full_request_sha256", "")
            oracle_ref[fragments_entry] = entry.get("oracle_sha256", "")
        if not recv_ref:
            print("references declare no sizes", file=sys.stderr)
            return 1
        # Re-derive each reference independently and require agreement.
        for fragments_entry, entry in (
            (entry["fragments"], entry) for entry in supplement["sizes"]
        ):
            derived_oracle, derived_len = oracle_body_sha(
                fragments_entry, message_bytes
            )
            derived_full, _ = full_request_sha(fragments_entry, message_bytes)
            if entry.get("oracle_sha256") != derived_oracle:
                print(
                    f"references oracle digest for fragments={fragments_entry} "
                    "does not agree with the independently reconstructed oracle",
                    file=sys.stderr,
                )
                return 1
            if entry.get("full_request_sha256") != derived_full:
                print(
                    f"references received digest for fragments={fragments_entry} "
                    "does not agree with the independently derived head+oracle",
                    file=sys.stderr,
                )
                return 1
            if entry.get("expected_body_bytes") != derived_len:
                print(
                    f"references body length for fragments={fragments_entry} "
                    "does not agree with the declared workload",
                    file=sys.stderr,
                )
                return 1
            head = (
                f"{REQUEST_LINE}\r\n"
                f"host: {REQUEST_HOST}\r\n"
                f"content-type: {REQUEST_CONTENT_TYPE}\r\n"
                f"content-length: {derived_len}\r\n\r\n"
            ).encode()
            if entry.get("message_bytes") != message_bytes:
                print(
                    f"references message_bytes for fragments={fragments_entry} "
                    "does not agree with the declared workload",
                    file=sys.stderr,
                )
                return 1
            if entry.get("received_body_sha256") != derived_oracle:
                print(
                    f"references received-body digest for fragments={fragments_entry} "
                    "does not agree with the reconstructed oracle body",
                    file=sys.stderr,
                )
                return 1
            if entry.get("request_head_bytes") != len(head):
                print(
                    f"references request head length for fragments={fragments_entry} "
                    "does not agree with the declared framing",
                    file=sys.stderr,
                )
                return 1
            if entry.get("request_head_sha256") != hashlib.sha256(head).hexdigest():
                print(
                    f"references request head digest for fragments={fragments_entry} "
                    "does not agree with the declared framing",
                    file=sys.stderr,
                )
                return 1
    elif mode == BARE_MODE and OPTIONAL_RECV_REFERENCE in provenance:
        # Inline declarations are accepted only in bare mode: without the v2
        # supplement there is no independent derivation and no artifact binding.
        recv_ref = parse_digest_map(
            provenance[OPTIONAL_RECV_REFERENCE],
            OPTIONAL_RECV_REFERENCE,
            parse_problems,
        )
    elif OPTIONAL_RECV_REFERENCE in provenance:
        print(
            "claim mode requires the validated v2 supplement: inline "
            "expect_recv_shas carries no independent derivation or artifact "
            "binding, so it is accepted only under --mode bare",
            file=sys.stderr,
        )
        return 1
    if mode == CLAIM_MODE and not recv_ref:
        print(
            "claim mode requires the validated v2 supplement (--references); "
            "constancy and inline declarations are not available in claim mode",
            file=sys.stderr,
        )
        return 1
    if parse_problems:
        for problem in parse_problems:
            print(problem, file=sys.stderr)
        return 1

    # Fail closed on the approved workload and matrix before reading a sample.
    matrix_problems: list[str] = []
    if tuple(fragments_declared) != EXPECTED_FRAGMENTS:
        matrix_problems.append(
            f"fragments {fragments_declared} != approved {list(EXPECTED_FRAGMENTS)}"
        )
    if side_budget != EXPECTED_SIDE_BUDGETS:
        matrix_problems.append(
            f"side budgets {side_budget} != approved {EXPECTED_SIDE_BUDGETS}"
        )
    if len(fragments_declared) != EXPECTED_SIZES:
        matrix_problems.append(
            f"body sizes {len(fragments_declared)} != approved {EXPECTED_SIZES}"
        )
    if pairs_per_size != EXPECTED_PAIRS_PER_SIZE:
        matrix_problems.append(
            f"pairs_per_size {pairs_per_size} != approved {EXPECTED_PAIRS_PER_SIZE}"
        )
    if samples_expected != EXPECTED_SAMPLES:
        matrix_problems.append(
            f"samples_expected {samples_expected} != approved {EXPECTED_SAMPLES}"
        )
    if warmup_count != EXPECTED_WARMUPS_PER_SIZE:
        matrix_problems.append(
            f"warmup {warmup_count} != approved {EXPECTED_WARMUPS_PER_SIZE}"
        )
    if warmups_expected != EXPECTED_WARMUPS:
        matrix_problems.append(
            f"warmups_expected {warmups_expected} != approved {EXPECTED_WARMUPS}"
        )
    if message_bytes <= 0:
        matrix_problems.append(f"message_bytes {message_bytes} is not positive")
    for fragments in fragments_declared:
        if fragments not in oracle_ref:
            matrix_problems.append(
                f"expect_oracle_shas has no reference digest for fragments={fragments}"
            )
        if recv_ref and fragments not in recv_ref:
            matrix_problems.append(
                f"{OPTIONAL_RECV_REFERENCE} has no reference digest for "
                f"fragments={fragments}"
            )
    if matrix_problems:
        for problem in matrix_problems:
            print(problem, file=sys.stderr)
        return 1

    # The completion marker must agree with the declared matrix.
    complete = parse_provenance(complete_path)
    marker_expected = {
        "measured": samples_expected,
        "warmups": warmups_expected,
        "pairs_per_size": pairs_per_size,
        "distinct_size_pairs": len(fragments_declared) * pairs_per_size,
    }
    marker_problems = [
        f"COMPLETE {key}={complete.get(key)!r} != expected {value}"
        for key, value in marker_expected.items()
        if complete.get(key) != str(value)
    ]
    if marker_problems:
        for problem in marker_problems:
            print(problem, file=sys.stderr)
        return 1

    problems: list[str] = []
    rows = read_csv_rows(samples_path)
    if len(rows) != samples_expected:
        problems.append(
            f"samples.csv has {len(rows)} rows, provenance declares {samples_expected}"
        )

    # Exact measured matrix, each cell once, every row bound to the workload.
    declared_cells = {
        (fragments, pair, side)
        for fragments in fragments_declared
        for pair in range(1, pairs_per_size + 1)
        for side in ("a", "b")
    }
    seen: dict[tuple[int, int, str], dict[str, str]] = {}
    for row in rows:
        try:
            cell = (int(row["fragments"]), int(row["pair"]), row["side"])
        except (KeyError, ValueError):
            problems.append(f"unparseable row: {row}")
            continue
        if cell in seen:
            problems.append(f"duplicate cell {cell}")
            continue
        seen[cell] = row
    missing_cells = sorted(declared_cells - set(seen))
    extra_cells = sorted(set(seen) - declared_cells)
    if missing_cells:
        problems.append(f"{len(missing_cells)} missing cells, e.g. {missing_cells[:3]}")
    if extra_cells:
        problems.append(f"{len(extra_cells)} undeclared cells, e.g. {extra_cells[:3]}")
    for cell in sorted(set(seen) & declared_cells):
        problems.extend(
            row_problems(
                seen[cell],
                cell,
                side_budget=side_budget,
                oracle_ref=oracle_ref,
                recv_ref=recv_ref,
                message_bytes=message_bytes,
                label="samples.csv",
            )
        )
    if not recv_ref:
        # No declared received reference: bind by constancy and label it.
        for fragments in fragments_declared:
            digests = {
                row.get("recv_sha256")
                for row in rows
                if row.get("fragments") == str(fragments)
            }
            if len(digests) != 1:
                problems.append(
                    f"fragments={fragments}: {len(digests)} distinct received digests "
                    "and the run declares no received reference"
                )

    # Warmups are execution evidence, not filenames: parse every file and require
    # exactly the declared warmup cells with the same field and identity checks.
    declared_warmups = {
        (fragments, index, side)
        for fragments in fragments_declared
        for index in range(1, warmup_count + 1)
        for side in ("a", "b")
    }
    warmup_dir = root / "warmup"
    warmup_rows: dict[tuple[int, int, str], dict[str, str]] = {}
    if not warmup_dir.exists():
        problems.append("warmup/ directory is missing")
    else:
        for path in sorted(warmup_dir.glob("*.csv")):
            file_rows = read_csv_rows(path)
            if len(file_rows) != 1:
                problems.append(
                    f"warmup {path.name} holds {len(file_rows)} rows, expected 1"
                )
                continue
            row = file_rows[0]
            try:
                cell = (int(row["fragments"]), int(row["pair"]), row["side"])
            except (KeyError, ValueError):
                problems.append(f"warmup {path.name} is unparseable")
                continue
            if cell in warmup_rows:
                problems.append(f"duplicate warmup cell {cell}")
                continue
            warmup_rows[cell] = row
        missing_warmups = sorted(declared_warmups - set(warmup_rows))
        extra_warmups = sorted(set(warmup_rows) - declared_warmups)
        if missing_warmups:
            problems.append(
                f"{len(missing_warmups)} missing warmup cells, e.g. {missing_warmups[:3]}"
            )
        if extra_warmups:
            problems.append(
                f"{len(extra_warmups)} undeclared warmup cells, e.g. {extra_warmups[:3]}"
            )
        for cell in sorted(set(warmup_rows) & declared_warmups):
            problems.extend(
                row_problems(
                    warmup_rows[cell],
                    cell,
                    side_budget=side_budget,
                    oracle_ref=oracle_ref,
                    recv_ref=recv_ref,
                    message_bytes=message_bytes,
                    label="warmup/",
                )
            )

    lines = ["# Allocation and thread-CPU counters", ""]
    if problems:
        lines.append("## Validation")
        lines.append("")
        for problem in problems:
            lines.append(f"- FAIL: {problem}")
        lines.append("")
        if mode == CLAIM_MODE:
            if not write_new_report(destination, lines):
                return 2
        else:
            destination.write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print("problems:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    lines.append(
        f"accounting: {len(fragments_declared)} sizes x {pairs_per_size} pairs PER SIZE "
        f"x 2 sides = {samples_expected} measured samples; "
        f"{len(fragments_declared)} sizes x {warmup_count} warmups x 2 sides = "
        f"{warmups_expected} warmups parsed and retained in warmup/ (excluded); "
        f"{samples_expected + warmups_expected} executions total"
    )
    if references_path is not None:
        reference_source = f"v2 supplement {references_path.name}"
    elif recv_ref:
        reference_source = "provenance expect_recv_shas"
    else:
        reference_source = "none (constancy path)"
    lines.append(f"mode: {mode}; reference source: {reference_source}")
    if mode == BARE_MODE:
        lines.append("bare mode: this analysis is NOT valid for the current claim")
    lines.append(
        f"declared workload: fragments={' '.join(str(v) for v in fragments_declared)}; "
        f"message_bytes={message_bytes}; budgets a={side_budget['a']} (unset default) "
        f"b={side_budget['b']}; reference digests bound from provenance"
    )
    lines.append("")

    lines.append("## Byte identity (bound to the declared references)")
    lines.append("")
    for fragments in fragments_declared:
        group = [row for row in rows if int(row["fragments"]) == fragments]
        observed_recv = sorted({row["recv_sha256"] for row in group})
        recv_label = (
            f"declared reference {recv_ref[fragments][:12]}…"
            if fragments in recv_ref
            else f"observed {observed_recv[0][:12]}… (no declared reference map)"
        )
        lines.append(
            f"- fragments={fragments}: {len(group)} samples, body {group[0]['body_bytes']} B "
            f"(declared-workload length {expected_body_len(fragments, message_bytes)}), "
            f"oracle {oracle_ref[fragments][:12]}…, received {recv_label}"
        )
    lines.append("")

    lines.append("## Per-side medians (counted scope only)")
    lines.append("")
    for fragments in fragments_declared:
        group = [row for row in rows if int(row["fragments"]) == fragments]
        lines.append(f"### fragments={fragments} (body {group[0]['body_bytes']} B)")
        lines.append("")
        lines.append(
            "| side | representation | samples | allocation events | "
            "allocated bytes | thread CPU ns |"
        )
        lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
        for side in ("a", "b"):
            side_rows = [row for row in group if row["side"] == side]
            cells = [
                str(int(statistics.median(int(row[counter]) for row in side_rows)))
                for counter, _ in COUNTERS
            ]
            lines.append(
                f"| {side} | {side_rows[0]['representation']} | {len(side_rows)} | "
                + " | ".join(cells)
                + " |"
            )
        lines.append("")

        lines.append(f"### fragments={fragments}: paired differences (b - a)")
        lines.append("")
        lines.append("| counter | pairs | median delta | min delta | max delta |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        by_pair: dict[int, dict[str, dict[str, str]]] = {}
        for row in group:
            by_pair.setdefault(int(row["pair"]), {})[row["side"]] = row
        for counter, label in COUNTERS:
            deltas = [
                int(pair["b"][counter]) - int(pair["a"][counter])
                for pair in by_pair.values()
                if "a" in pair and "b" in pair
            ]
            lines.append(
                f"| {label} | {len(deltas)} | {int(statistics.median(deltas))} | "
                f"{min(deltas)} | {max(deltas)} |"
            )
        lines.append("")

    lines.append("## Scope and caveats")
    lines.append("")
    lines.append(
        "- Status: CANDIDATE measurement pending the three reviews; verified only "
        "after they clear."
    )
    lines.append(
        "- Counted scope: exactly two production calls, `production_body` and "
        "`RequestBody::into_wire_body`, on one thread before any runtime or "
        "receiver thread exists."
    )
    lines.append(
        "- Not counted: the message value, the independent oracle (cloning and "
        "serializing the expected body is verification work), argument parsing, "
        "the runtime, the connection and the send."
    )
    lines.append(
        "- The thread-CPU medians and paired deltas are OBSERVED values shown for "
        "transparency. They are not a reliable comparative performance "
        "measurement (shared pod, loadavg recorded in provenance), and no "
        "performance, latency or throughput claim is made."
    )
    lines.append(
        "- TTFT/ITL remains OPEN: it needs a quiet venue and an end-to-end CLI "
        "workload, and is a residual, not a waiver."
    )
    lines.append(
        "- The two sides are byte-identical on the wire; a budget change alters "
        "the emission policy, not the payload."
    )
    if recv_ref:
        lines.append(
            "- Oracle and received digests are bound to the declared reference maps."
        )
    else:
        lines.append(
            "- Oracle digests are bound to the declared reference map. This run "
            "declares no received-reference map (it predates one), so its received "
            "digests are bound by constancy across all samples of each size only."
        )
    lines.append("")

    if mode == CLAIM_MODE:
        if not write_new_report(destination, lines):
            return 2
    else:
        destination.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
