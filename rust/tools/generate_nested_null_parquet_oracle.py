#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate a nested-null Parquet fixture and its exact oracle expectations.

Run only against a clean checkout of ai-dynamo/aiperf at the pinned commit.
The output directory is exclusive-created so an earlier oracle result cannot
be overwritten or accidentally reused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ORACLE_COMMIT = "bb79be22fdc8ce7860e7b81eda1e7765474d568c"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--oracle-checkout", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    checkout = args.oracle_checkout.resolve(strict=True)
    output = args.output_dir
    if not checkout.is_dir():
        raise SystemExit("oracle checkout is not a directory")
    head = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != ORACLE_COMMIT:
        raise SystemExit(f"oracle HEAD must be {ORACLE_COMMIT}, got {head}")
    dirty = subprocess.run(
        ["git", "-C", str(checkout), "status", "--porcelain=v1"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty:
        raise SystemExit("oracle checkout must be clean")

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(checkout / "src"))
    import pyarrow as pa
    import pyarrow.parquet as pq
    from aiperf.common.record_files import iter_records

    schema = pa.schema(
        [
            pa.field("text", pa.string()),
            pa.field(
                "metadata",
                pa.struct(
                    [
                        pa.field("optional_note", pa.string()),
                        pa.field(
                            "nested",
                            pa.struct(
                                [
                                    pa.field("required_id", pa.int64()),
                                    pa.field("optional_flag", pa.bool_()),
                                ]
                            ),
                        ),
                    ]
                ),
            ),
            pa.field(
                "turns",
                pa.list_(
                    pa.struct(
                        [
                            pa.field("role", pa.string()),
                            pa.field("content", pa.string()),
                        ]
                    )
                ),
            ),
            pa.field("optional_top", pa.string()),
        ]
    )
    rows = [
        {
            "text": "hello",
            "metadata": {
                "optional_note": None,
                "nested": {"required_id": 7, "optional_flag": None},
            },
            "turns": [
                {"role": "user", "content": None},
                {"role": None, "content": "kept"},
                None,
            ],
            "optional_top": None,
        },
        {
            "text": "world",
            "metadata": None,
            "turns": [],
            "optional_top": "present",
        },
    ]
    expected = [
        {
            "text": "hello",
            "metadata": {"nested": {"required_id": 7}},
            "turns": [{"role": "user"}, {"content": "kept"}, None],
        },
        {"text": "world", "turns": [], "optional_top": "present"},
    ]

    output.mkdir(parents=True, exist_ok=False)
    parquet_path = output / "nested-null.parquet"
    expected_path = output / "nested-null.expected.json"
    provenance_path = output / "nested-null.provenance.json"
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), parquet_path)
    observed = list(iter_records(parquet_path))
    if observed != expected:
        raise SystemExit(
            "oracle output diverged from the required nested-null expectation: "
            + json.dumps(observed, sort_keys=True)
        )
    with expected_path.open("x", encoding="utf-8") as stream:
        json.dump(observed, stream, indent=2, sort_keys=True)
        stream.write("\n")
    provenance = {
        "oracle": {
            "repository": "ai-dynamo/aiperf",
            "commit": ORACLE_COMMIT,
            "record_files_sha256": digest(
                checkout / "src/aiperf/common/record_files.py"
            ),
            "utils_sha256": digest(checkout / "src/aiperf/common/utils.py"),
            "pyarrow_version": pa.__version__,
        },
        "generator_sha256": digest(Path(__file__).resolve()),
        "fixture_sha256": digest(parquet_path),
        "expected_sha256": digest(expected_path),
        "records": len(observed),
        "null_list_elements_preserved": True,
        "null_object_keys_dropped_recursively": True,
    }
    with provenance_path.open("x", encoding="utf-8") as stream:
        json.dump(provenance, stream, indent=2, sort_keys=True)
        stream.write("\n")
    dirty_after = subprocess.run(
        ["git", "-C", str(checkout), "status", "--porcelain=v1"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty_after:
        raise SystemExit("oracle checkout was modified during fixture generation")
    print(
        "ORACLE_NESTED_NULL_PASS "
        f"records={len(observed)} commit={ORACLE_COMMIT} "
        f"fixture_sha256={provenance['fixture_sha256']} "
        f"expected_sha256={provenance['expected_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
