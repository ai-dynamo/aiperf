# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed controls for the live-fallback allocation counter summarizer.

Every case builds a synthetic run that matches the approved workload exactly,
then mutates a COPY to prove the gate refuses it with a clear diagnostic. The
retained completed run is only ever read (the positive control copies it first
and never writes to it).

Run against a retained run:
    AIPERF_PERF_RETAINED_RUN=/path/to/retained/perf-run \
        python -m pytest --noconftest tests/unit/tools/test_live_fallback_alloc_summarize.py
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SUMMARIZER = (
    REPO_ROOT
    / "crates"
    / "engine"
    / "examples"
    / "runtime"
    / "live_fallback_alloc_summarize.py"
)
SUPPLEMENT_TOOL = (
    REPO_ROOT
    / "crates"
    / "engine"
    / "examples"
    / "runtime"
    / "live_fallback_alloc_reference_supplement.py"
)

FRAGMENTS = (64, 128)
PAIRS = 30
WARMUPS = 5
MESSAGE_BYTES = 65_536
ORACLE_SHA = {
    64: "1e3cef2b4a5911f7ee321c6356cb8887a24b025938fd7c96b1af119031874c5a",
    128: "ef01f5bfdc2772984f14198187dd0f003e9e0fa98387c9cc01a679995edb5454",
}
RECV_SHA = {
    64: "d9a1df61335bc1eae746eae8b97364bc3f860cc21e1b42c6e897317856ee105d",
    128: "439e7823cf05acc4f165e7514cb78e848cc79ed564c17dfb2b60ff00f0268985",
}

ENVELOPE_PREFIX = '{"model":"benchmark","messages":['
ENVELOPE_SUFFIX = '],"stream":false}'
MESSAGE_PREFIX = '{"role":"user","content":"'
MESSAGE_SUFFIX = '"}'

FIELDNAMES = [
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
]


def _body_len(fragments: int, message_bytes: int = MESSAGE_BYTES) -> int:
    per_message = len(MESSAGE_PREFIX) + message_bytes + len(MESSAGE_SUFFIX)
    return (
        len(ENVELOPE_PREFIX)
        + fragments * per_message
        + (fragments - 1)
        + len(ENVELOPE_SUFFIX)
    )


def _row(
    fragments: int,
    pair: int,
    side: str,
    *,
    oracle_ref: dict[int, str] | None = None,
    recv_ref: dict[int, str] | None = None,
) -> dict[str, str]:
    oracle_ref = ORACLE_SHA if oracle_ref is None else oracle_ref
    recv_ref = RECV_SHA if recv_ref is None else recv_ref
    return {
        "pair": str(pair),
        "side": side,
        "fragments": str(fragments),
        "body_bytes": str(_body_len(fragments)),
        "representation": "wire" if side == "a" else "views",
        "wire_variant": "contiguous" if side == "a" else "views",
        "factory_alloc_events": "131" if side == "a" else "134",
        "factory_alloc_bytes": "5549098" if side == "a" else "1368909",
        "factory_cpu_ns": "16763903" if side == "a" else "14277356",
        "recv_sha256": recv_ref[fragments],
        "recv_len": str(_body_len(fragments) + 200),
        "status": "204",
        "max_slices": "63" if side == "a" else "1024",
        "oracle_sha256": oracle_ref[fragments],
    }


def _write_csv(path: Path, rows: list[dict[str, str]], *, header: bool = True) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        if header:
            writer.writeheader()
        writer.writerows(rows)


def build_run(
    root: Path,
    *,
    fragments: tuple[int, ...] = FRAGMENTS,
    pairs: int = PAIRS,
    warmups: int = WARMUPS,
    message_bytes: int = MESSAGE_BYTES,
    side_a_budget: int = 63,
    side_b_budget: int = 1024,
    with_recv_ref: bool = False,
    oracle_ref: dict[int, str] | None = None,
    recv_ref: dict[int, str] | None = None,
    complete: bool = True,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    oracle_ref = ORACLE_SHA if oracle_ref is None else oracle_ref
    recv_ref = RECV_SHA if recv_ref is None else recv_ref
    oracle_map = ",".join(f"{f}={oracle_ref[f]}" for f in fragments)
    lines = [
        f"pairs_per_size={pairs}",
        f"fragments={','.join(str(f) for f in fragments)}",
        f"warmup={warmups}",
        f"side_a_budget={side_a_budget}",
        f"side_b_budget={side_b_budget}",
        f"samples_expected={len(fragments) * pairs * 2}",
        f"warmups_expected={len(fragments) * warmups * 2}",
        f"message_bytes={message_bytes}",
        f"expect_oracle_shas={oracle_map}",
    ]
    # Claim mode requires a reference map; the declared full-request digests are
    # the independently derivable ones for this workload.
    lines.append(
        "expect_recv_shas=" + ",".join(f"{f}={recv_ref[f]}" for f in fragments)
    )
    (root / "provenance.txt").write_text("\n".join(lines) + "\n")

    rows = [
        _row(f, pair, side, oracle_ref=oracle_ref, recv_ref=recv_ref)
        for f in fragments
        for pair in range(1, pairs + 1)
        for side in ("a", "b")
    ]
    for row in rows:
        row["body_bytes"] = str(_body_len(int(row["fragments"]), message_bytes))
    _write_csv(root / "samples.csv", rows)

    warmup_dir = root / "warmup"
    warmup_dir.mkdir(exist_ok=True)
    for f in fragments:
        for index in range(1, warmups + 1):
            for side in ("a", "b"):
                _write_csv(
                    warmup_dir / f"pair-{index:04}-{side}-f{f}.csv",
                    [_row(f, index, side, oracle_ref=oracle_ref, recv_ref=recv_ref)],
                )

    if complete:
        (root / "COMPLETE").write_text(
            f"measured={len(rows)}\nwarmups={len(fragments) * warmups * 2}\n"
            f"pairs_per_size={pairs}\n"
            f"distinct_size_pairs={len(fragments) * pairs}\n"
        )
    (root / "summary.md").write_text("placeholder summary\n")
    _write_supplement(root)
    return root


def run_summarizer(
    root: Path,
    *extra: str,
    summary_out: Path | None = None,
    include_summary_out: bool = True,
) -> subprocess.CompletedProcess[str]:
    args = list(extra)
    bare = "--mode" in args and args[args.index("--mode") + 1] == "bare"
    if not args:
        supplement = root / "references-v2.json"
        if supplement.exists():
            args = ["--references", str(supplement)]
    if include_summary_out and not bare and "--summary-out" not in args:
        destination = (
            summary_out
            if summary_out is not None
            else root.parent / f"{root.name}-summary-claim.md"
        )
        args = [*args, "--summary-out", str(destination)]
    return subprocess.run(
        [sys.executable, str(SUMMARIZER), str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return build_run(tmp_path / f"run-{uuid.uuid4().hex[:8]}")


def _expect_failure(root: Path, fragment: str) -> None:
    # Rebind the supplement to the mutated fixtures: the artifact binding must
    # not mask the specific gate under test.
    _write_supplement(root)
    result = run_summarizer(root)
    assert result.returncode == 1, result.stdout + result.stderr
    assert fragment in result.stderr, result.stderr


def test_positive_synthetic_run(run_dir: Path) -> None:
    result = run_summarizer(run_dir)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "120 measured samples" in result.stdout


def test_retained_completed_run_copy_passes(tmp_path: Path) -> None:
    """Positive control on a COPY of the retained completed run."""
    source = os.environ.get("AIPERF_PERF_RETAINED_RUN")
    if not source or not Path(source).is_dir():
        pytest.skip("AIPERF_PERF_RETAINED_RUN is not set to the retained run")
    copy = tmp_path / "retained-copy"
    shutil.copytree(source, copy)
    # Claim mode needs a reference; derive it from the copy's own declared
    # workload and oracle path, then bind.
    supplement = tmp_path / "references-v2.json"
    derived = subprocess.run(
        [
            sys.executable,
            str(SUPPLEMENT_TOOL),
            str(copy),
            "--out",
            str(supplement),
            "--generator-commit",
            "test",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert derived.returncode == 0, derived.stdout + derived.stderr
    result = run_summarizer(copy, "--mode", "claim", "--references", str(supplement))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "v2 supplement" in result.stdout


def test_headerless_warmup_rows_are_parsed(tmp_path: Path) -> None:
    """The harness writes bare rows; a header is not required for warmups."""
    run = build_run(tmp_path / "headerless")
    for path in sorted((run / "warmup").glob("*.csv")):
        (run / "warmup" / path.name).unlink()
    for f in FRAGMENTS:
        for index in range(1, WARMUPS + 1):
            for side in ("a", "b"):
                _write_csv(
                    run / "warmup" / f"pair-{index:04}-{side}-f{f}.csv",
                    [_row(f, index, side)],
                    header=False,
                )
    result = run_summarizer(run)
    assert result.returncode == 0, result.stdout + result.stderr


def test_missing_cell_fails(run_dir: Path) -> None:
    rows = list(csv.DictReader((run_dir / "samples.csv").open()))
    _write_csv(run_dir / "samples.csv", rows[1:])
    _expect_failure(run_dir, "missing cells")


def test_duplicate_cell_fails(run_dir: Path) -> None:
    rows = list(csv.DictReader((run_dir / "samples.csv").open()))
    _write_csv(run_dir / "samples.csv", rows + [rows[0]])
    _expect_failure(run_dir, "duplicate cell")


def test_out_of_range_pair_fails(run_dir: Path) -> None:
    rows = list(csv.DictReader((run_dir / "samples.csv").open()))
    extra = dict(rows[0], pair="31")
    _write_csv(run_dir / "samples.csv", rows + [extra])
    _expect_failure(run_dir, "undeclared cells")


def test_missing_complete_marker_fails(run_dir: Path) -> None:
    binding = _default_binding(run_dir)
    (run_dir / "COMPLETE").unlink()
    _write_supplement(
        run_dir,
        {
            "schema_version": 2,
            "kind": "post-hoc-derived-reference-supplement",
            "derivation_source": "oracle-value-tree+declared-framing",
            "generator_commit": "test",
            "retained_artifact_hashes": binding,
            "sizes": [_size_entry(f) for f in FRAGMENTS],
        },
    )
    result = run_summarizer(run_dir)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "COMPLETE marker" in result.stderr or "lacks it" in result.stderr


def test_invalid_complete_marker_fails(run_dir: Path) -> None:
    (run_dir / "COMPLETE").write_text(
        "warmups=20\npairs_per_size=30\ndistinct_size_pairs=60\n"
    )
    _expect_failure(run_dir, "COMPLETE measured")


def test_complete_count_mismatch_fails(run_dir: Path) -> None:
    (run_dir / "COMPLETE").write_text(
        "measured=119\nwarmups=20\npairs_per_size=30\ndistinct_size_pairs=60\n"
    )
    _expect_failure(run_dir, "COMPLETE measured='119'")


def test_wrong_pairs_per_size_fails(run_dir: Path) -> None:
    provenance = (run_dir / "provenance.txt").read_text()
    (run_dir / "provenance.txt").write_text(
        provenance.replace("pairs_per_size=30", "pairs_per_size=29")
    )
    _expect_failure(run_dir, "pairs_per_size 29")


def test_wrong_fragment_set_fails(tmp_path: Path) -> None:
    alternate = {64: ORACLE_SHA[64], 65: "a" * 64}
    alternate_recv = {64: RECV_SHA[64], 65: "b" * 64}
    run = build_run(
        tmp_path / "alternate",
        fragments=(64, 65),
        oracle_ref=alternate,
        recv_ref=alternate_recv,
    )
    _expect_failure(run, "!= approved [64, 128]")


def test_wrong_budget_fails(tmp_path: Path) -> None:
    run = build_run(tmp_path / "budget", side_b_budget=2048)
    _expect_failure(run, "side budgets")


def test_altered_message_bytes_fails(run_dir: Path) -> None:
    provenance = (run_dir / "provenance.txt").read_text()
    (run_dir / "provenance.txt").write_text(
        provenance.replace("message_bytes=65536", "message_bytes=65535")
    )
    _expect_failure(run_dir, "does not agree")


def test_wrong_declared_received_digest_fails(tmp_path: Path) -> None:
    run = build_run(tmp_path / "recvref")
    document = json.loads((run / "references-v2.json").read_text())
    document["sizes"][1]["full_request_sha256"] = "0" * 64
    (run / "references-v2.json").write_text(json.dumps(document))
    result = run_summarizer(run)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "received digest" in result.stderr


def test_missing_warmup_cell_fails(run_dir: Path) -> None:
    next(iter(sorted((run_dir / "warmup").glob("*.csv")))).unlink()
    _expect_failure(run_dir, "missing warmup cells")


def test_extra_warmup_cell_fails(run_dir: Path) -> None:
    warmup_dir = run_dir / "warmup"
    _write_csv(warmup_dir / "pair-0099-a-f64.csv", [_row(64, 99, "a")])
    _expect_failure(run_dir, "undeclared warmup cells")


def test_empty_warmup_csv_fails(run_dir: Path) -> None:
    target = next(iter(sorted((run_dir / "warmup").glob("*.csv"))))
    target.write_text("")
    _expect_failure(run_dir, "warmup")


def test_wrong_warmup_representation_fails(run_dir: Path) -> None:
    target = next(iter(sorted((run_dir / "warmup").glob("*-b-*.csv"))))
    row = _row(64, 1, "b")
    row["representation"] = "wire"
    row["wire_variant"] = "contiguous"
    _write_csv(target, [row])
    _expect_failure(run_dir, "warmup")


def test_warmup_count_mismatch_fails(run_dir: Path) -> None:
    files = sorted((run_dir / "warmup").glob("*.csv"))
    for path in files[16:]:
        path.unlink()
    _expect_failure(run_dir, "missing warmup cells")


# --- claim mode and post-hoc reference supplement controls -------------------


def _without_recv_map(run: Path) -> None:
    lines = [
        line
        for line in (run / "provenance.txt").read_text().splitlines()
        if not line.startswith("expect_recv_shas=")
    ]
    (run / "provenance.txt").write_text("\n".join(lines) + "\n")


def _head(fragments: int) -> bytes:
    return (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"host: benchmark.invalid\r\n"
        f"content-type: application/json\r\n"
        f"content-length: {_body_len(fragments)}\r\n\r\n"
    ).encode()


def _size_entry(fragments: int, **overrides: object) -> dict[str, object]:
    import hashlib

    head = _head(fragments)
    entry: dict[str, object] = {
        "fragments": fragments,
        "message_bytes": MESSAGE_BYTES,
        "expected_body_bytes": _body_len(fragments),
        "request_head_bytes": len(head),
        "request_head_sha256": hashlib.sha256(head).hexdigest(),
        "oracle_sha256": ORACLE_SHA[fragments],
        "received_body_sha256": ORACLE_SHA[fragments],
        "full_request_sha256": RECV_SHA[fragments],
    }
    entry.update(overrides)
    return entry


def _default_binding(run: Path) -> dict[str, object]:
    import hashlib

    pair_files = sorted(run.glob("pair-*-f*.csv"))
    aggregate = hashlib.sha256(
        "".join(
            f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}\n"
            for p in pair_files
        ).encode()
    ).hexdigest()
    return {
        "samples.csv": hashlib.sha256((run / "samples.csv").read_bytes()).hexdigest(),
        "provenance.txt": hashlib.sha256(
            (run / "provenance.txt").read_bytes()
        ).hexdigest(),
        "summary.md": hashlib.sha256((run / "summary.md").read_bytes()).hexdigest(),
        "COMPLETE": hashlib.sha256((run / "COMPLETE").read_bytes()).hexdigest(),
        "pair_csv_count": len(pair_files),
        "pair_csv_aggregate_sha256": aggregate,
    }


def _write_supplement(run: Path, document: dict[str, object] | None = None) -> Path:
    import json

    path = run / "references-v2.json"
    if document is None:
        document = {
            "schema_version": 2,
            "kind": "post-hoc-derived-reference-supplement",
            "derivation_source": "oracle-value-tree+declared-framing",
            "generator_commit": "test",
            "retained_artifact_hashes": _default_binding(run),
            "sizes": [_size_entry(f) for f in FRAGMENTS],
        }
    path.write_text(json.dumps(document))
    return path


def _supplement(
    run: Path,
    tmp_path: Path,
    *,
    derivation_source: str = "oracle-value-tree+declared-framing",
    schema: int = 2,
    oracle: dict[int, str] | None = None,
    full: dict[int, str] | None = None,
    body: dict[int, int] | None = None,
    hashes: dict[str, str] | None = None,
    entry_override: dict[str, object] | None = None,
    raw_text: str | None = None,
) -> Path:
    import json

    path = tmp_path / "references-v2.json"
    if raw_text is not None:
        path.write_text(raw_text)
        return path
    document = {
        "schema_version": schema,
        "kind": "post-hoc-derived-reference-supplement",
        "derivation_source": derivation_source,
        "generator_commit": "test",
        "retained_artifact_hashes": hashes
        if hashes is not None
        else _default_binding(run),
        "sizes": [
            _size_entry(
                f,
                expected_body_bytes=(body or {}).get(f, _body_len(f)),
                oracle_sha256=(oracle or ORACLE_SHA)[f],
                full_request_sha256=(full or RECV_SHA)[f],
                **((entry_override or {}) if f == FRAGMENTS[0] else {}),
            )
            for f in FRAGMENTS
        ],
    }
    path.write_text(json.dumps(document))
    return path


def test_claim_mode_requires_a_reference_map(run_dir: Path) -> None:
    _without_recv_map(run_dir)
    (run_dir / "references-v2.json").unlink()
    result = run_summarizer(run_dir)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "claim mode requires the validated v2 supplement" in result.stderr


def test_claim_mode_requires_a_summary_outside_the_evidence_dir(
    run_dir: Path,
) -> None:
    result = run_summarizer(run_dir, include_summary_out=False)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "claim mode requires --summary-out" in result.stderr


def test_claim_mode_refuses_a_destination_inside_the_evidence_dir(
    run_dir: Path,
) -> None:
    result = run_summarizer(run_dir, summary_out=run_dir / "summary-claim.md")
    assert result.returncode == 2, result.stdout + result.stderr
    assert "inside the analysed evidence directory" in result.stderr


def test_claim_mode_refuses_the_bound_summary(run_dir: Path) -> None:
    before = (run_dir / "summary.md").read_bytes()
    result = run_summarizer(run_dir, summary_out=run_dir / "summary.md")
    assert result.returncode == 2, result.stdout + result.stderr
    assert "refuses to overwrite a bound artifact" in result.stderr
    assert (run_dir / "summary.md").read_bytes() == before


def test_malformed_sample_claim_leaves_the_retained_summary_untouched(
    run_dir: Path, tmp_path: Path
) -> None:
    before = (run_dir / "summary.md").read_bytes()
    path = run_dir / "samples.csv"
    lines = path.read_text().splitlines()
    cells = lines[1].split(",")
    cells[6] = "not-an-integer"
    lines[1] = ",".join(cells)
    path.write_text("\n".join(lines) + "\n")
    # Rebind so the malformed-sample gate is what fails, not the artifact hash.
    _write_supplement(run_dir)
    destination = tmp_path / "claim-failure.md"
    result = run_summarizer(run_dir, summary_out=destination)
    assert result.returncode == 1, result.stdout + result.stderr
    assert destination.exists(), "the failure report goes to the requested destination"
    assert "FAIL:" in destination.read_text()
    assert (run_dir / "summary.md").read_bytes() == before


def test_positive_claim_writes_only_the_separate_destination(
    run_dir: Path, tmp_path: Path
) -> None:
    before = (run_dir / "summary.md").read_bytes()
    destination = tmp_path / "claim.md"
    result = run_summarizer(run_dir, summary_out=destination)
    assert result.returncode == 0, result.stdout + result.stderr
    assert destination.exists()
    assert "120 measured samples" in destination.read_text()
    assert (run_dir / "summary.md").read_bytes() == before, (
        "a successful claim must not rewrite the hash-bound summary"
    )


def test_claim_mode_refuses_an_external_hardlink_to_a_bound_input(
    run_dir: Path, tmp_path: Path
) -> None:
    before = (run_dir / "samples.csv").read_bytes()
    hardlink = tmp_path / "bound-hardlink.csv"
    os.link(run_dir / "samples.csv", hardlink)
    result = run_summarizer(run_dir, summary_out=hardlink)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "refuses to overwrite a bound artifact" in result.stderr
    assert hardlink.read_bytes() == before
    assert (run_dir / "samples.csv").read_bytes() == before


def test_claim_mode_refuses_the_reference_supplement_as_output(
    run_dir: Path,
) -> None:
    supplement = _write_supplement(run_dir)
    before = supplement.read_bytes()
    result = run_summarizer(run_dir, summary_out=supplement)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "refuses to overwrite a bound artifact" in result.stderr
    assert supplement.read_bytes() == before


def test_claim_mode_refuses_a_symlinked_bound_summary_target(
    run_dir: Path, tmp_path: Path
) -> None:
    external = tmp_path / "external-summary.md"
    external.write_text("external retained summary\n")
    link = run_dir / "summary.md"
    link.unlink()
    link.symlink_to(external)
    # Rebind: the binding follows the symlink to the external content.
    _write_supplement(run_dir)
    before = external.read_bytes()
    result = run_summarizer(run_dir, summary_out=external)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "refuses to overwrite a bound artifact" in result.stderr
    assert external.read_bytes() == before


def test_claim_mode_refuses_a_relative_alias_to_a_bound_file(
    run_dir: Path,
) -> None:
    alias = run_dir / ".." / run_dir.name / "summary.md"
    before = (run_dir / "summary.md").read_bytes()
    result = run_summarizer(run_dir, summary_out=alias)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "refuses to overwrite a bound artifact" in result.stderr
    assert (run_dir / "summary.md").read_bytes() == before


def test_malformed_claim_with_an_aliased_output_leaves_inputs_untouched(
    run_dir: Path, tmp_path: Path
) -> None:
    path = run_dir / "samples.csv"
    lines = path.read_text().splitlines()
    cells = lines[1].split(",")
    cells[6] = "not-an-integer"
    lines[1] = ",".join(cells)
    path.write_text("\n".join(lines) + "\n")
    _write_supplement(run_dir)
    hardlink = tmp_path / "aliased-samples.csv"
    os.link(path, hardlink)
    before = path.read_bytes()
    result = run_summarizer(run_dir, summary_out=hardlink)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "refuses to overwrite a bound artifact" in result.stderr
    assert path.read_bytes() == before


def test_bare_mode_accepts_a_fixture_without_a_supplement(run_dir: Path) -> None:
    _without_recv_map(run_dir)
    result = run_summarizer(run_dir, "--mode", "bare")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "bare mode" in result.stdout


def test_claim_mode_passes_with_a_valid_supplement(
    run_dir: Path, tmp_path: Path
) -> None:
    _without_recv_map(run_dir)
    supplement = _supplement(run_dir, tmp_path)
    result = run_summarizer(run_dir, "--mode", "claim", "--references", str(supplement))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "v2 supplement" in result.stdout


def test_supplement_derived_from_received_bytes_is_rejected(
    run_dir: Path, tmp_path: Path
) -> None:
    _without_recv_map(run_dir)
    supplement = _supplement(run_dir, tmp_path, derivation_source="received-bytes")
    _expect_failure_with(run_dir, supplement, "not derived from the oracle path")


def test_malformed_supplement_is_rejected(run_dir: Path, tmp_path: Path) -> None:
    _without_recv_map(run_dir)
    supplement = _supplement(run_dir, tmp_path, raw_text="{ not json")
    _expect_failure_with(run_dir, supplement, "not valid JSON")


def test_wrong_supplement_schema_is_rejected(run_dir: Path, tmp_path: Path) -> None:
    _without_recv_map(run_dir)
    supplement = _supplement(run_dir, tmp_path, schema=1)
    _expect_failure_with(run_dir, supplement, "schema_version")


def test_supplement_oracle_disagreement_is_rejected(
    run_dir: Path, tmp_path: Path
) -> None:
    _without_recv_map(run_dir)
    supplement = _supplement(run_dir, tmp_path, oracle={64: "0" * 64, 128: "0" * 64})
    _expect_failure_with(run_dir, supplement, "oracle digest")


def test_supplement_full_request_disagreement_is_rejected(
    run_dir: Path, tmp_path: Path
) -> None:
    _without_recv_map(run_dir)
    supplement = _supplement(run_dir, tmp_path, full={64: "1" * 64, 128: "2" * 64})
    _expect_failure_with(run_dir, supplement, "received digest")


def test_supplement_body_length_disagreement_is_rejected(
    run_dir: Path, tmp_path: Path
) -> None:
    _without_recv_map(run_dir)
    supplement = _supplement(run_dir, tmp_path, body={64: 1, 128: 2})
    _expect_failure_with(run_dir, supplement, "body length")


def test_supplement_artifact_hash_disagreement_is_rejected(
    run_dir: Path, tmp_path: Path
) -> None:
    _without_recv_map(run_dir)
    binding = _default_binding(run_dir)
    binding["samples.csv"] = "0" * 64
    supplement = _supplement(run_dir, tmp_path, hashes=binding)
    _expect_failure_with(run_dir, supplement, "does not match the artifact")


def _expect_failure_with(run: Path, supplement: Path, fragment: str) -> None:
    result = run_summarizer(run, "--mode", "claim", "--references", str(supplement))
    assert result.returncode == 1, result.stdout + result.stderr
    assert fragment in result.stderr, result.stderr


@pytest.mark.parametrize(
    "field",
    [
        "samples.csv",
        "provenance.txt",
        "summary.md",
        "COMPLETE",
        "pair_csv_count",
        "pair_csv_aggregate_sha256",
    ],
)
def test_missing_artifact_binding_field_fails(
    run_dir: Path, tmp_path: Path, field: str
) -> None:
    binding = _default_binding(run_dir)
    binding.pop(field)
    supplement = _supplement(run_dir, tmp_path, hashes=binding)
    _expect_failure_with(run_dir, supplement, "missing required artifact binding")


def test_empty_artifact_binding_fails(run_dir: Path, tmp_path: Path) -> None:
    supplement = _supplement(run_dir, tmp_path, hashes={})
    _expect_failure_with(run_dir, supplement, "absent or empty binding")


@pytest.mark.parametrize(
    ("field", "value", "fragment"),
    [
        ("message_bytes", 1, "message_bytes"),
        ("request_head_bytes", 1, "request head length"),
        ("request_head_sha256", "0" * 64, "request head digest"),
        ("received_body_sha256", "0" * 64, "references"),
    ],
)
def test_tampered_supplement_identity_field_fails(
    run_dir: Path, tmp_path: Path, field: str, value: object, fragment: str
) -> None:
    supplement = _supplement(run_dir, tmp_path, entry_override={field: value})
    _expect_failure_with(run_dir, supplement, fragment)
