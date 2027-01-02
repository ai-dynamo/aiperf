# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed controls for the live production-fallback witness analyzer.

The analyzer is the gate that turns a probe tree into a fallback receipt. Every
condition it reports must change its exit status, every absence it tolerates must
fail, and every case must be bound to the run's declared workload (budget,
fragment count, message size). These tests build synthetic probe trees in the
probe's on-disk shape and run the analyzer exactly as an operator does.

The synthetic trees are hand-written: they exercise the gate, not the live
kernel, and are no substitute for the retained run.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
ANALYZER = (
    REPO_ROOT
    / "crates"
    / "core"
    / "examples"
    / "transport_http_wire"
    / "live_fallback_body_write_analyze.py"
)
SOCKET_FD = "9<socket:[12345]>"
DEFAULT_MAX_SLICES = 63


def _oracle(fragments: int, message_bytes: int) -> bytes:
    """The declared envelope: one user message of `message_bytes` x per fragment."""
    message = {"role": "user", "content": "x" * message_bytes}
    return json.dumps(
        {"model": "benchmark", "messages": [message] * fragments, "stream": False},
        separators=(",", ":"),
    ).encode()


def _head(body_len: int, content_length: bytes | None = None) -> bytes:
    if content_length is None:
        content_length = str(body_len).encode()
    return (
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"host: benchmark.invalid\r\n"
        b"content-type: application/json\r\n"
        b"content-length: " + content_length + b"\r\n\r\n"
    )


def _trace(head_len: int, body_len: int, *, eagain: bool = True) -> str:
    lines = [f'write({SOCKET_FD}, "POST /v1/chat...", {head_len}) = {head_len}']
    if eagain:
        lines.append(
            f"writev({SOCKET_FD}, [...], 2) = -1 EAGAIN (Resource temporarily unavailable)"
        )
    lines.append(f"writev({SOCKET_FD}, [...], 2) = {body_len}")
    return "\n".join(lines) + "\n"


def _write_case(
    root: Path,
    fragments: int,
    cap: str,
    run: int,
    *,
    message_bytes: int = 8,
    representation: str | None = None,
    variant: str | None = None,
    oracle: bytes | None = None,
    content_length: bytes | None = None,
    trace: str | None = None,
    logged_fragments: str | None = None,
    logged_max_slices: str | None = None,
) -> Path:
    case = root / f"s{fragments}_cap{cap}" / f"run{run}"
    case.mkdir(parents=True, exist_ok=True)
    body = _oracle(fragments, message_bytes)
    expected = body if oracle is None else oracle
    head = _head(len(body), content_length)
    received = head + body
    representation = representation or (
        "views" if cap == "default" and fragments <= DEFAULT_MAX_SLICES else "wire"
    )
    variant = variant or ("views" if representation == "views" else "contiguous")
    effective_cap = DEFAULT_MAX_SLICES if cap == "default" else int(cap)
    (case / "received.bin").write_bytes(received)
    (case / "expected_body.bin").write_bytes(expected)
    (case / "server.log").write_text(
        f'LISTEN 127.0.0.1:41234\nhead={len(head)}\ncontent_length=["{len(body)}"]\n'
    )
    (case / "client.log").write_text(
        f"fragments={fragments if logged_fragments is None else logged_fragments} "
        f"max_slices={effective_cap if logged_max_slices is None else logged_max_slices} "
        f"representation_before={representation} transport_wire_variant={variant} "
        f"body_bytes={len(body)} declared_content_length={len(body)} "
        f"body_sha256={hashlib.sha256(body).hexdigest()} "
        f"oracle_sha256={hashlib.sha256(expected).hexdigest()} status=204\n"
    )
    (case / "client.strace").write_text(
        trace if trace is not None else _trace(len(head), len(body))
    )
    return case


def _provenance(
    root: Path,
    *,
    fragments: str = "1,64",
    runs: str = "1",
    message_bytes: int = 8,
    max_slices: str = "default",
    expectation: str = "wire",
    control_fragments: str = "1",
    supersedes: str = "none",
) -> None:
    (root / "provenance.txt").write_text(
        f"runs={runs}\nfragments={fragments}\nmessage_bytes={message_bytes}\n"
        f"max_slices={max_slices}\nexpectation={expectation}\n"
        f"control_fragments={control_fragments}\n"
        f"build_commit=test\nsupersedes={supersedes}\nbinary_sha256=deadbeef\n"
    )


def _build_matrix(root: Path, *, message_bytes: int = 8, eagain: bool = True) -> None:
    """A passing default-budget sweep: the low-count control and 64 fragments."""
    _provenance(root, message_bytes=message_bytes)
    for fragments in (1, 64):
        _write_case(
            root,
            fragments,
            "default",
            1,
            message_bytes=message_bytes,
            trace=_trace(
                len(_head(len(_oracle(fragments, message_bytes)))),
                len(_oracle(fragments, message_bytes)),
                eagain=eagain or fragments == 1,
            ),
        )


def _run(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ANALYZER), str(root)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_valid_witness_passes(tmp_path: Path) -> None:
    """Positive control: the low-count control stays vectored, 64 collapses."""
    _build_matrix(tmp_path)
    result = _run(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "| 1 | 63 | views | views | views |" in result.stdout
    assert "| 64 | 63 | wire | wire | contiguous |" in result.stdout
    assert "observed producer fallback cases: 1" in result.stdout
    assert "missing cells: 0; extra cells: 0; duplicate case dirs: 0" in result.stdout


def test_raised_budget_sweep_expects_views(tmp_path: Path) -> None:
    """A declared views hypothesis rejects the same evidence that fails wire."""
    _provenance(
        tmp_path,
        fragments="1,64",
        max_slices="1024",
        expectation="views",
        control_fragments="1",
    )
    for fragments in (1, 64):
        _write_case(
            tmp_path, fragments, "1024", 1, representation="views", variant="views"
        )

    result = _run(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "| 64 | 1024 | views | views | views |" in result.stdout


def test_representation_contradicting_hypothesis_fails(tmp_path: Path) -> None:
    """64 fragments must not claim retained views under a wire hypothesis."""
    _build_matrix(tmp_path)
    _write_case(tmp_path, 64, "default", 1, representation="views")

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "expected wire" in result.stderr


def test_transport_variant_must_follow_the_producer(tmp_path: Path) -> None:
    """A producer Wire must reach HTTP/1 as contiguous, never as views."""
    _build_matrix(tmp_path)
    _write_case(tmp_path, 64, "default", 1, variant="views")

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "expected transport contiguous" in result.stderr


def test_case_cap_must_match_provenance(tmp_path: Path) -> None:
    """A case recorded under another budget is not evidence for this sweep."""
    _build_matrix(tmp_path)
    case = tmp_path / "s64_capdefault" / "run1"
    raised = tmp_path / "s64_cap200" / "run1"
    raised.parent.mkdir()
    case.rename(raised)

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "case cap 200 != declared sweep cap 63" in result.stderr


def test_client_max_slices_must_match_provenance(tmp_path: Path) -> None:
    """The sender's recorded budget must equal the declared sweep budget."""
    _build_matrix(tmp_path)
    _write_case(tmp_path, 64, "default", 1, logged_max_slices="200")

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "client max_slices '200' != declared 63" in result.stderr


def test_client_fragments_must_match_directory(tmp_path: Path) -> None:
    """A case cannot claim a different fragment count than its directory."""
    _build_matrix(tmp_path)
    _write_case(tmp_path, 64, "default", 1, logged_fragments="65")

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "client fragments '65' != directory 64" in result.stderr


def test_oracle_message_count_must_match_declared_fragments(tmp_path: Path) -> None:
    """The oracle is validated against the declared workload, not just compared."""
    _build_matrix(tmp_path)
    _write_case(tmp_path, 64, "default", 1, oracle=_oracle(63, 8))

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "oracle has 63 messages, declared 64" in result.stderr


def test_oracle_content_must_match_declared_message_bytes(tmp_path: Path) -> None:
    """Changing the declared message size invalidates the retained oracle."""
    _build_matrix(tmp_path)
    _provenance(tmp_path, message_bytes=9)

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "does not match the declared message_bytes=9" in result.stderr


def test_wordy_supersedes_does_not_clobber_declared_fields(tmp_path: Path) -> None:
    """A free-text supersedes label naming other runs must not shadow `runs`."""
    _build_matrix(tmp_path)
    _provenance(
        tmp_path,
        supersedes="supersedes f133eab614 runs 113623Z-default and 113634Z-cap1024",
    )

    result = _run(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "supersedes: supersedes f133eab614" in result.stdout


def test_control_only_sweep_fails(tmp_path: Path) -> None:
    """A sweep with only the low-count control witnesses no fallback."""
    _provenance(tmp_path, fragments="1", control_fragments="1")
    _write_case(tmp_path, 1, "default", 1)

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "no non-control case" in result.stderr


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("max_slices", "0", "provenance max_slices must be positive"),
        ("max_slices", "-1", "provenance max_slices must be positive"),
        ("max_slices", "big", "provenance max_slices is not an integer"),
        ("message_bytes", "0", "provenance message_bytes must be positive"),
        ("message_bytes", "-8", "provenance message_bytes must be positive"),
        ("runs", "0", "provenance runs must be positive"),
        ("fragments", "0", "provenance fragments must be positive"),
        ("fragments", "-64", "provenance fragments must be positive"),
        ("control_fragments", "0", "provenance control_fragments must be positive"),
    ],
)
def test_unknown_or_nonpositive_provenance_fails(
    tmp_path: Path, field: str, value: str, expected: str
) -> None:
    """Unknown or non-positive declarations must fail, never fall back to a default."""
    _build_matrix(tmp_path)
    fields = (tmp_path / "provenance.txt").read_text().splitlines()
    rewritten = [
        f"{field}={value}" if line.startswith(f"{field}=") else line for line in fields
    ]
    (tmp_path / "provenance.txt").write_text("\n".join(rewritten) + "\n")

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert expected in result.stderr


def test_missing_budget_field_fails(tmp_path: Path) -> None:
    """A missing budget is unknown, not the production default."""
    _build_matrix(tmp_path)
    fields = [
        line
        for line in (tmp_path / "provenance.txt").read_text().splitlines()
        if not line.startswith("max_slices=")
    ]
    (tmp_path / "provenance.txt").write_text("\n".join(fields) + "\n")

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "provenance max_slices missing" in result.stderr


def test_duplicate_cells_fail(tmp_path: Path) -> None:
    """Two directories aliasing one (fragments, cap, run) cell must fail."""
    _build_matrix(tmp_path)
    original = tmp_path / "s64_capdefault" / "run1"
    alias = tmp_path / "s64_cap63" / "run1"
    alias.mkdir(parents=True)
    for name in ("client.log", "client.strace", "received.bin", "expected_body.bin"):
        (alias / name).write_bytes((original / name).read_bytes())
    (alias / "server.log").write_bytes((original / "server.log").read_bytes())

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "duplicate case dirs: 1" in result.stdout


def test_oracle_digest_must_match_expected_body(tmp_path: Path) -> None:
    """oracle_sha256 must measure expected_body.bin, not the received bytes."""
    _build_matrix(tmp_path)
    case = _write_case(tmp_path, 64, "default", 1)
    log = (case / "client.log").read_text()
    # Rewrite only the oracle token: body_sha256 and oracle_sha256 carry the same
    # value here, so a whole-string replace would also corrupt the body digest.
    tokens = [
        f"oracle_sha256={'0' * 64}" if token.startswith("oracle_sha256=") else token
        for token in log.split(" ")
    ]
    (case / "client.log").write_text(" ".join(tokens))

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "client oracle_sha256 does not match expected_body.bin" in result.stderr


def test_body_digest_must_match_the_received_body(tmp_path: Path) -> None:
    """body_sha256 must measure the wire body, not the oracle."""
    _build_matrix(tmp_path)
    case = _write_case(tmp_path, 64, "default", 1)
    log = (case / "client.log").read_text()
    (case / "client.log").write_text(
        log.replace(
            log.split("body_sha256=")[1].split()[0],
            "0" * 64,
        )
    )

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "client body_sha256 does not match the received body" in result.stderr


def test_sweep_without_observed_fallback_fails(tmp_path: Path) -> None:
    """A wire hypothesis with no observed Wire case never witnessed the fallback."""
    _build_matrix(tmp_path)
    _write_case(tmp_path, 64, "default", 1, representation="views", variant="views")

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "no observed producer fallback" in result.stderr


def test_byte_conservation_violation_fails(tmp_path: Path) -> None:
    """Returned counts that do not sum to the received bytes must fail."""
    _build_matrix(tmp_path)
    body = _oracle(64, 8)
    head = _head(len(body))
    _write_case(
        tmp_path,
        64,
        "default",
        1,
        trace=_trace(len(head), len(body)).replace(
            f"= {len(body)}\n", f"= {len(body) - 1}\n"
        ),
    )

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "does not conserve" in result.stderr


def test_missing_eagain_fails(tmp_path: Path) -> None:
    """A body too large for the socket buffers must show backpressure."""
    # 64 fragments of 16 KiB exceed the 1 MiB backpressure threshold.
    _build_matrix(tmp_path, message_bytes=16_384, eagain=False)

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "no EAGAIN observed" in result.stderr


def test_small_control_may_skip_eagain(tmp_path: Path) -> None:
    """A body that fits the socket buffers need not show backpressure."""
    _build_matrix(tmp_path)
    body = _oracle(64, 8)
    head = _head(len(body))
    _write_case(
        tmp_path, 64, "default", 1, trace=_trace(len(head), len(body), eagain=False)
    )

    result = _run(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr


def test_non_eagain_negative_return_fails(tmp_path: Path) -> None:
    """Only EAGAIN is retryable; another negative return fails closed."""
    _build_matrix(tmp_path)
    body = _oracle(64, 8)
    head = _head(len(body))
    trace = _trace(len(head), len(body)).replace("EAGAIN", "EPERM")
    _write_case(tmp_path, 64, "default", 1, trace=trace)

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "negative return that is not EAGAIN" in result.stderr


def test_body_must_match_the_independent_oracle(tmp_path: Path) -> None:
    """The received body is compared with the oracle, not with the sender's claim."""
    _build_matrix(tmp_path)
    _write_case(tmp_path, 64, "default", 1, oracle=_oracle(64, 8) + b" ")

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "body differs from the independent oracle" in result.stderr


@pytest.mark.parametrize("malformed", [b"abc", b"6_28", b"+628", b"-628", b""])
def test_framing_must_be_one_parseable_content_length(
    tmp_path: Path, malformed: bytes
) -> None:
    """A malformed or duplicated Content-Length is a framing failure."""
    _build_matrix(tmp_path)
    _write_case(tmp_path, 64, "default", 1, content_length=malformed)

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "framing violation" in result.stderr


def test_missing_provenance_fails(tmp_path: Path) -> None:
    """Absent provenance is unknown coverage, which must fail."""
    _build_matrix(tmp_path)
    (tmp_path / "provenance.txt").unlink()

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "provenance.txt missing" in result.stderr


def test_partial_matrix_fails(tmp_path: Path) -> None:
    """A sweep that retained fewer runs than it claims is non-comparative."""
    _build_matrix(tmp_path)
    _provenance(tmp_path, runs="2")

    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "missing cells: 2" in result.stdout


def test_unfinished_strace_lines_fail(tmp_path: Path) -> None:
    """A split syscall would be silently under-counted, so it is refused."""
    _build_matrix(tmp_path)
    body = _oracle(64, 8)
    head = _head(len(body))
    _write_case(
        tmp_path,
        64,
        "default",
        1,
        trace=_trace(len(head), len(body))
        + "writev(9<socket:[1]>, [...], 2 <unfinished ...>\n",
    )
    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "unfinished/resumed" in result.stderr
