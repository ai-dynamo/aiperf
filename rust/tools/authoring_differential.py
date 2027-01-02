#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fold and compare authoring differential-equivalence recordings.

The `aiperf` lib tests record one line per compilation into
``$AIPERF_AUTHORING_DIFFERENTIAL_DIR/records.jsonl`` (see
``crates/aiperf/src/authoring_differential.rs``). This tool folds one or more
recordings into a baseline and compares a later recording against it.

    # record twice, fold into a baseline (keys whose digest differs across
    # or within runs are marked unstable and excluded from comparison)
    AIPERF_AUTHORING_DIFFERENTIAL_DIR=/tmp/a cargo test -p aiperf --lib
    AIPERF_AUTHORING_DIFFERENTIAL_DIR=/tmp/b cargo test -p aiperf --lib
    tools/authoring_differential.py fold BASELINE.json /tmp/a /tmp/b \
        --source "$(git rev-parse HEAD)"

    # compare a new recording directory (the AIPERF_AUTHORING_DIFFERENTIAL_DIR
    # holding records.jsonl and outcomes/, not a folded JSON); exit 1 on any
    # stable-key mismatch
    tools/authoring_differential.py compare BASELINE.json /tmp/c \
        [--baseline-outcomes /tmp/a] [--allow ALLOW.json]

``ALLOW.json`` maps a case key (or its 16-character prefix) to the exact new
masked digests it accepts and a non-empty reason describing the change:
``{"<key>": {"digests": ["<digest>", ...], "reason": "<why the outcome changed>"}}``.
An entry with ``"missing": true`` instead permits the case to be absent from
the recording (a retired or rotated case); it may name ``"successor"`` — the
key or prefix of the replacement case, which the recording must then contain.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# Values that legitimately differ between identical compilations: the run's
# freshly minted benchmark identity and the wall-clock epoch (seconds or
# milliseconds) time-aware templates (`user_files.yaml`) render into string
# content. An epoch renders only inside a JSON string, so the mask is
# string-scoped: a bare numeric leaf with epoch magnitude (a `random_seed`
# of 1700000000, say) is real configuration and must keep its exact value.
MASKS = ((re.compile(r'"benchmark_id":"[0-9a-f]{12}"'), '"benchmark_id":"<ID>"'),)

# Ten digits (seconds) or thirteen (milliseconds) in the 2020-2033 range.
_EPOCH = re.compile(r"1[6-9][0-9]{8}(?:[0-9]{3})?(?![0-9])")


def _mask_epochs(text: str) -> str:
    """Mask epoch-shaped digit runs inside JSON strings.

    Recordings are serde_json-compact, so an unescaped ``"`` toggles string
    context and a backslash escapes the next byte; digit runs outside
    strings are configuration, not wall-clock renders.
    """
    out: list[str] = []
    index = 0
    in_string = False
    while index < len(text):
        char = text[index]
        if in_string and char == "\\":
            out.append(text[index : index + 2])
            index += 2
            continue
        if char == '"':
            in_string = not in_string
            out.append(char)
            index += 1
            continue
        if in_string and char == "1" and (index == 0 or not text[index - 1].isdigit()):
            # Only a digit run that STARTS here can be an epoch: without the
            # preceding-character check, an epoch-shaped tail of a longer
            # digit run ("21700000000") would mask to "2<EPOCH>" and corrupt
            # the digest key for a legitimate value.
            match = _EPOCH.match(text, index)
            if match is not None:
                out.append("<EPOCH>")
                index = match.end()
                continue
        out.append(char)
        index += 1
    return "".join(out)


def masked_digest(record_dir: Path, outcome: str) -> str:
    text = (record_dir / "outcomes" / f"{outcome}.json").read_text(encoding="utf-8")
    for pattern, replacement in MASKS:
        text = pattern.sub(replacement, text)
    return hashlib.sha256(_mask_epochs(text).encode("utf-8")).hexdigest()


def read_records(record_dir: Path) -> list[dict]:
    """Records with ``digest`` replaced by the masked-outcome digest and the
    raw outcome file name kept in ``outcome``.

    A line that is not a JSON object (a torn write from an interrupted
    multi-process recording) is skipped with a warning: one corrupt
    line must not make the whole recording unreadable. A corrupt line drops
    that record, so a case recorded nowhere else still fails as missing.
    """
    path = record_dir / "records.jsonl"
    records = []
    malformed = 0
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if (
                    not isinstance(record, dict)
                    or "key" not in record
                    or "digest" not in record
                ):
                    raise ValueError("not a record")
            except ValueError:
                malformed += 1
                print(
                    f"warning: skipping malformed record at {path}:{lineno}",
                    file=sys.stderr,
                )
                continue
            records.append(record)
    if malformed:
        print(
            f"warning: {path}: skipped {malformed} malformed record(s)",
            file=sys.stderr,
        )
    cache: dict[str, str] = {}
    for record in records:
        outcome = record["digest"]
        if outcome not in cache:
            cache[outcome] = masked_digest(record_dir, outcome)
        record["outcome"] = outcome
        record["digest"] = cache[outcome]
    return records


def fold(baseline: Path, record_dirs: list[Path], source: str) -> int:
    digests: dict[str, set[str]] = defaultdict(set)
    meta: dict[str, dict] = {}
    for record_dir in record_dirs:
        for record in read_records(record_dir):
            digests[record["key"]].add(record["digest"])
            meta.setdefault(
                record["key"],
                {
                    "test": record["test"],
                    "argv": record["argv"],
                    "outcome": record["outcome"],
                },
            )
    cases = {}
    unstable = 0
    for key in sorted(digests):
        values = digests[key]
        stable = len(values) == 1
        unstable += not stable
        cases[key] = {
            "digest": next(iter(values)) if stable else None,
            "test": meta[key]["test"],
            "argv": meta[key]["argv"],
            "outcome": meta[key]["outcome"],
        }
    baseline.write_text(
        json.dumps({"cases": cases, "source": source}, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"folded {len(cases)} cases ({unstable} unstable) into {baseline}")
    return 0


def pretty(path: Path) -> list[str]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return [f"<unreadable {path}: {error}>\n"]
    return [
        line + "\n" for line in json.dumps(value, indent=1, sort_keys=True).splitlines()
    ]


def compare(
    baseline: Path,
    record_dir: Path,
    baseline_outcomes: Path | None,
    allow: Path | None,
    diff_limit: int,
) -> int:
    cases = json.loads(baseline.read_text(encoding="utf-8"))["cases"]
    allowed = json.loads(allow.read_text(encoding="utf-8")) if allow else {}
    problems = []
    for entry_key, entry in allowed.items():
        if not isinstance(entry, dict):
            problems.append(f"allow entry {entry_key!r} is not an object")
            continue
        # An entry either pins the exact new digests it accepts, or — with
        # "missing": true — permits the case to be absent from the recording
        # (a retired or rotated case, not a changed one). A missing entry may
        # name "successor": the key (or prefix) of the case that replaced it,
        # which the recording must then contain.
        if not entry.get("missing") and not entry.get("digests"):
            problems.append(
                f"allow entry {entry_key!r} has no non-empty 'digests' list"
            )
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            problems.append(f"allow entry {entry_key!r} has no non-empty 'reason'")
    if problems:
        for problem in problems:
            print(f"invalid allow list: {problem}", file=sys.stderr)
        return 1
    consumed: set[str] = set()
    seen: set[str] = set()
    mismatches: dict[str, set[str]] = defaultdict(set)
    matched = skipped = new = allowed_changes = 0
    for record in read_records(record_dir):
        key = record["key"]
        seen.add(key)
        case = cases.get(key)
        if case is None:
            new += 1
        elif case["digest"] is None:
            skipped += 1
        elif case["digest"] == record["digest"]:
            matched += 1
        elif (
            entry := allowed.get(key) or allowed.get(key[:16])
        ) is not None and record["digest"] in entry["digests"]:
            # An allow-list entry (keyed by the key or the 16-character prefix
            # the mismatch report prints) pins the exact new digests it
            # accepts, so a later change to an allowed case still fails.
            allowed_changes += 1
            consumed.add(key if key in allowed else key[:16])
        else:
            mismatches[key].add(record["outcome"])
    missing = sorted(set(cases) - seen)
    unproven_missing = []
    for key in missing:
        entry = allowed.get(key) or allowed.get(key[:16])
        if entry is not None and entry.get("missing"):
            consumed.add(key if key in allowed else key[:16])
            successor = entry.get("successor")
            if successor and not any(k.startswith(successor) for k in seen):
                unproven_missing.append((key, f"successor {successor} not recorded"))
            continue
        unproven_missing.append((key, None))
    allowed_missing = len(missing) - len(unproven_missing)
    print(
        f"matched={matched} mismatched_keys={len(mismatches)} allowed={allowed_changes} "
        f"unstable_skipped={skipped} new={new} missing_keys={len(unproven_missing)}"
        + (f" allowed_missing={allowed_missing}" if allowed_missing else "")
    )
    for stale in sorted(set(allowed) - consumed):
        print(f"STALE ALLOW {stale[:16]}: no recording consumed this entry; drop it")
    unproven_keys = {key for key, _ in unproven_missing}
    notes = dict(unproven_missing)
    for key in missing:
        case = cases[key]
        label = "MISSING" if key in unproven_keys else "ALLOWED-MISSING"
        print(f"\n{label} {key[:16]} test={case['test']}")
        print(f"  argv: {' '.join(case['argv'])}")
        if key in notes and notes[key]:
            print(f"  unproven: {notes[key]}")
    for shown, (key, new_digests) in enumerate(sorted(mismatches.items())):
        case = cases[key]
        print(f"\nMISMATCH {key[:16]} test={case['test']}")
        print(f"  argv: {' '.join(case['argv'])}")
        for outcome in sorted(new_digests):
            print(f"  baseline {case['outcome']} -> now {outcome}")
            if baseline_outcomes and shown < diff_limit:
                before = pretty(
                    baseline_outcomes / "outcomes" / f"{case['outcome']}.json"
                )
                after = pretty(record_dir / "outcomes" / f"{outcome}.json")
                sys.stdout.writelines(
                    difflib.unified_diff(before, after, "baseline", "now", n=2)
                )
    # A case the corpus does not record is unproven, not equivalent, unless
    # the allow list records its retirement or rotation with a reason.
    return 1 if mismatches or unproven_missing else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fold_parser = commands.add_parser("fold")
    fold_parser.add_argument("baseline", type=Path)
    fold_parser.add_argument(
        "record_dirs",
        type=Path,
        nargs="+",
        help="recording directories (each holding records.jsonl and outcomes/)",
    )
    fold_parser.add_argument(
        "--source",
        required=True,
        help="commit the baseline recordings were taken at",
    )
    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("baseline", type=Path)
    compare_parser.add_argument(
        "record_dir",
        type=Path,
        help="recording directory to compare (holding records.jsonl and outcomes/), not a folded JSON",
    )
    compare_parser.add_argument("--baseline-outcomes", type=Path)
    compare_parser.add_argument("--allow", type=Path)
    compare_parser.add_argument("--diff-limit", type=int, default=20)
    args = parser.parse_args()
    if args.command == "fold":
        return fold(args.baseline, args.record_dirs, args.source)
    return compare(
        args.baseline,
        args.record_dir,
        args.baseline_outcomes,
        args.allow,
        args.diff_limit,
    )


if __name__ == "__main__":
    sys.exit(main())
