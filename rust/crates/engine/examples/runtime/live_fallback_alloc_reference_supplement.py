#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Derive a post-hoc reference supplement (schema v2) from a retained run.

Every reference value is computed from the declared workload and the independent
oracle path, never from the observed received bytes:

* the oracle body is reconstructed from `fragments` x `message_bytes` through the
  declared value-tree envelope;
* the request head is the declared request line plus the declared headers, with
  `content-length` equal to the reconstructed body length;
* `oracle_sha256 = sha256(oracle body)`, `received_body_sha256 = sha256(oracle
  body)`, `full_request_sha256 = sha256(head + oracle body)`.

The retained rows are then CROSS-CHECKED against those independently derived
values. A mismatch fails the derivation; nothing is written. Deriving the
reference from a received artifact would be circular and is not done here.

The supplement records its own generator commit, the raw artifact hashes it was
paired with, and states plainly that it is post-hoc bound evidence: it builds no
pre-registered reference and carries the acceptance limits.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

SCHEMA_VERSION = 2
DERIVATION_SOURCE = "oracle-value-tree+declared-framing"
KIND = "post-hoc-derived-reference-supplement"

ENVELOPE_PREFIX = '{"model":"benchmark","messages":['
ENVELOPE_SUFFIX = '],"stream":false}'
MESSAGE_PREFIX = '{"role":"user","content":"'
MESSAGE_SUFFIX = '"}'

REQUEST_LINE = "POST /v1/chat/completions HTTP/1.1"
REQUEST_HOST = "benchmark.invalid"
REQUEST_CONTENT_TYPE = "application/json"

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


def oracle_body(fragments: int, message_bytes: int) -> bytes:
    """The declared envelope, assembled from the value tree (independent path)."""
    message = MESSAGE_PREFIX.encode() + b"x" * message_bytes + MESSAGE_SUFFIX.encode()
    return (
        ENVELOPE_PREFIX.encode()
        + b",".join([message] * fragments)
        + ENVELOPE_SUFFIX.encode()
    )


def request_head(body_len: int) -> bytes:
    """The declared request head, exactly as the witness composes it."""
    return (
        f"{REQUEST_LINE}\r\n"
        f"host: {REQUEST_HOST}\r\n"
        f"content-type: {REQUEST_CONTENT_TYPE}\r\n"
        f"content-length: {body_len}\r\n\r\n"
    ).encode()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_hex(path.read_bytes())


def read_rows(path: Path) -> list[dict[str, str]]:
    text = path.read_text(errors="replace")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    if lines[0].split(",")[: len(ROW_FIELDS)] == list(ROW_FIELDS):
        lines = lines[1:]
    rows = []
    for line in lines:
        values = line.split(",")
        if len(values) != len(ROW_FIELDS):
            continue
        rows.append(dict(zip(ROW_FIELDS, values, strict=True)))
    return rows


def parse_provenance(path: Path) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in path.read_text(errors="replace").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            fields[key.strip()] = value.strip()
    return fields


def main() -> int:
    args = sys.argv[1:]
    if len(args) < 3 or args[1] != "--out":
        print(
            "usage: live_fallback_alloc_reference_supplement.py <run-dir> "
            "--out <json> [--generator-commit <sha>]",
            file=sys.stderr,
        )
        return 2
    root = Path(args[0])
    out_path = Path(args[2])
    generator_commit = "unknown"
    if len(args) >= 5 and args[3] == "--generator-commit":
        generator_commit = args[4]

    provenance_path = root / "provenance.txt"
    samples_path = root / "samples.csv"
    if not provenance_path.exists() or not samples_path.exists():
        print("run dir lacks provenance.txt or samples.csv", file=sys.stderr)
        return 1
    provenance = parse_provenance(provenance_path)
    try:
        message_bytes = int(provenance["message_bytes"])
        fragments = sorted(
            int(value)
            for value in provenance["fragments"].replace(" ", ",").split(",")
            if value
        )
    except (KeyError, ValueError) as error:
        print(f"provenance is missing the declared workload: {error}", file=sys.stderr)
        return 1

    problems: list[str] = []
    raw_rows: list[dict[str, str]] = []
    pair_files = sorted(root.glob("pair-*-f*.csv"))
    if not pair_files:
        problems.append("no per-sample pair-*.csv files")
    for path in pair_files:
        raw_rows.extend(read_rows(path))
    samples_rows = read_rows(samples_path)
    if len(raw_rows) != len(samples_rows):
        problems.append(
            f"per-sample rows {len(raw_rows)} != samples.csv rows {len(samples_rows)}"
        )

    sizes = []
    for fragment_count in fragments:
        # Independent derivation first; the retained rows only cross-check it.
        body = oracle_body(fragment_count, message_bytes)
        head = request_head(len(body))
        oracle_sha = sha256_hex(body)
        full_sha = sha256_hex(head + body)

        rows = [row for row in raw_rows if row.get("fragments") == str(fragment_count)]
        if not rows:
            problems.append(f"fragments={fragment_count}: no raw rows")
            continue
        recorded_recv = {row["recv_sha256"] for row in rows}
        recorded_oracle = {row["oracle_sha256"] for row in rows}
        recorded_body = {row["body_bytes"] for row in rows}
        if recorded_recv != {full_sha}:
            problems.append(
                f"fragments={fragment_count}: retained full-request digest "
                f"{sorted(recorded_recv)[:2]} != independently derived {full_sha}"
            )
        if recorded_oracle != {oracle_sha}:
            problems.append(
                f"fragments={fragment_count}: retained oracle digest "
                f"{sorted(recorded_oracle)[:2]} != independently derived {oracle_sha}"
            )
        if recorded_body != {str(len(body))}:
            problems.append(
                f"fragments={fragment_count}: retained body length "
                f"{sorted(recorded_body)[:2]} != independently derived {len(body)}"
            )
        sizes.append(
            {
                "fragments": fragment_count,
                "message_bytes": message_bytes,
                "expected_body_bytes": len(body),
                "request_head_bytes": len(head),
                "request_head_sha256": sha256_hex(head),
                "oracle_sha256": oracle_sha,
                "received_body_sha256": oracle_sha,
                "full_request_sha256": full_sha,
                "raw_row_count": len(rows),
                "retained_recorded_received_sha256": sorted(recorded_recv)[0]
                if len(recorded_recv) == 1
                else None,
            }
        )

    if problems:
        for problem in problems:
            print(f"derivation failed: {problem}", file=sys.stderr)
        return 1

    pair_digests = sorted((path.name, sha256_file(path)) for path in pair_files)
    aggregate = sha256_hex(
        "".join(f"{name}:{digest}\n" for name, digest in pair_digests).encode()
    )
    artifact_hashes = {
        "samples.csv": sha256_file(samples_path),
        "provenance.txt": sha256_file(provenance_path),
        "pair_csv_count": len(pair_files),
        "pair_csv_aggregate_sha256": aggregate,
    }
    for extra in ("summary.md", "COMPLETE"):
        path = root / extra
        if path.exists():
            artifact_hashes[extra] = sha256_file(path)

    supplement = {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "derivation_source": DERIVATION_SOURCE,
        "generator_commit": generator_commit,
        "derived_from_run_dir": str(root),
        "retained_artifact_hashes": artifact_hashes,
        "sizes": sizes,
        "limits": (
            "POST-HOC BOUND evidence derived from retained raw artifacts and the "
            "declared workload. It establishes actual byte identity now; it is "
            "not a pre-registered reference frozen before the run, and it does "
            "not substitute for reviewer or human acceptance."
        ),
    }
    out_path.write_text(json.dumps(supplement, indent=2) + "\n")
    print(json.dumps(supplement, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
