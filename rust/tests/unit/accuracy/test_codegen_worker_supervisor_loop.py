# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic tests for the supervisor's explicit-batching read loop.

``run_supervisor_loop`` owns the worker's stdin framing so that requests the
client flushed together grade in ONE ``handle_batch`` call even when each JSONL
frame exceeds the pinned loop's 8 KiB userspace peek buffer (which forced
per-request serialization and a lighteval pool rebuild per problem). These
tests drive the loop over a real pipe with controlled write timing — no
lighteval, no fork — and count the batches a recording ``handle_batch`` sees.
"""

from __future__ import annotations

import io
import os
import threading
from collections import deque
from types import SimpleNamespace

import orjson
import pytest

from aiperf.rust_shims import codegen_worker_supervisor as sup

pytestmark = pytest.mark.skipif(
    os.name == "nt", reason="the supervisor's select-on-pipe loop is POSIX-only"
)


def _frame(req_id: int, pad: int = 0) -> bytes:
    return (
        orjson.dumps(
            {
                "id": req_id,
                "evaluation_sample": [{"input_output": "x" * pad}],
                "generated_code": [["c"]],
            }
        )
        + b"\n"
    )


def _drive(
    writes: list[bytes], monkeypatch: pytest.MonkeyPatch | None
) -> tuple[list[list], list[dict]]:
    """Run co-submitted writes over a real pipe, then EOF, without timed gaps."""
    calls: list[list] = []

    def recording_handle_batch(reqs, codegen_fn, compute_metrics_fn):
        calls.append(list(reqs))
        return [
            {"id": r.get("id"), "ok": True, "metrics": {"pass@1": 1.0}} for r in reqs
        ]

    if monkeypatch is not None:
        monkeypatch.setattr(sup, "handle_batch", recording_handle_batch)

    reader, writer = os.pipe()
    out = io.BytesIO()
    worker = threading.Thread(
        target=sup.run_supervisor_loop, args=(reader, out, None, None), daemon=True
    )
    worker.start()
    try:
        for payload in writes:
            if payload:
                os.write(writer, payload)
    finally:
        os.close(writer)  # EOF ends the loop
    worker.join(timeout=10)
    assert not worker.is_alive(), "supervisor loop did not exit on EOF"
    responses = [
        orjson.loads(line) for line in out.getvalue().split(b"\n") if line.strip()
    ]
    return calls, responses


def _drive_timed(
    writes: list[tuple[bytes, float]], monkeypatch: pytest.MonkeyPatch
) -> tuple[list[list], list[dict]]:
    """Deliver chunks on a virtual select/read clock, including a final EOF.

    Blocking reads advance to the next arrival; select advances only as far as
    its timeout. Real large-frame pipe coverage remains in _drive above.
    """
    chunks: deque[tuple[float, bytes]] = deque()
    now = arrival = 0.0
    for payload, delay_after in writes:
        chunks.append((arrival, payload))
        arrival += delay_after
    chunks.append((arrival, b""))
    calls: list[list] = []
    out = io.BytesIO()
    fd = 123

    def read(in_fd, size):
        nonlocal now
        assert in_fd == fd
        at, payload = chunks.popleft()
        assert len(payload) <= size
        now = max(now, at)
        return payload

    def select(readers, writers, errors, timeout):
        nonlocal now
        assert (readers, writers, errors) == ([fd], [], [])
        assert timeout == sup._BATCH_GRACE_S
        at = max(now, chunks[0][0])
        if at > now + timeout:
            now += timeout
            return [], [], []
        now = at
        return readers, [], []

    def recording_handle_batch(reqs, _codegen_fn, _compute_metrics_fn):
        calls.append(list(reqs))
        return [{"id": r["id"], "ok": True, "metrics": {"pass@1": 1.0}} for r in reqs]

    monkeypatch.setattr(sup, "os", SimpleNamespace(read=read))
    monkeypatch.setattr(sup, "select", SimpleNamespace(select=select))
    monkeypatch.setattr(sup, "handle_batch", recording_handle_batch)
    sup.run_supervisor_loop(fd, out, None, None)
    assert not chunks, "supervisor must consume the entire stream and EOF"
    return calls, [orjson.loads(line) for line in out.getvalue().splitlines()]


def test_co_submitted_large_frames_grade_in_one_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each frame is ~20 KiB — far beyond the pinned loop's 8 KiB peek buffer,
    # whose drain would stop at the first partial frame and serialize the batch.
    frames = [_frame(i, pad=20_000) for i in (1, 2, 3)]
    calls, responses = _drive(frames, monkeypatch)
    assert len(calls) == 1, f"expected one batch, got {[len(c) for c in calls]}"
    assert [req["id"] for req in calls[0]] == [1, 2, 3]
    assert [resp["id"] for resp in responses] == [1, 2, 3]


def test_split_frame_completes_within_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    first = _frame(1)
    half = len(first) // 2
    calls, responses = _drive_timed(
        [(first[:half], 0.02), (first[half:], 0.0), (_frame(2), 0.0)],
        monkeypatch,
    )
    assert len(calls) == 1, f"expected one batch, got {[len(c) for c in calls]}"
    assert [req["id"] for req in calls[0]] == [1, 2]
    assert [resp["id"] for resp in responses] == [1, 2]


def test_slow_producer_splits_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    # A pause longer than the grace window closes the batch: the loop must not
    # hold a lone completed request hostage to a slow producer.
    calls, responses = _drive_timed(
        [(_frame(1), sup._BATCH_GRACE_S + 0.15), (_frame(2), 0.0)],
        monkeypatch,
    )
    assert [len(call) for call in calls] == [1, 1]
    assert [resp["id"] for resp in responses] == [1, 2]


def test_parse_error_and_malformed_requests_use_pinned_responses() -> None:
    # Real pinned handle_batch: a bad-JSON line becomes a bad-json error
    # response and a well-formed-but-incomplete request a malformed-request
    # error; neither reaches codegen_fn.
    _calls, responses = _drive(
        [b"{not json\n" + orjson.dumps({"id": 7}) + b"\n"],
        None,
    )
    assert responses[0]["id"] is None and responses[0]["ok"] is False
    assert "bad json" in responses[0]["error"]
    assert responses[1]["id"] == 7 and responses[1]["ok"] is False
    assert "malformed request" in responses[1]["error"]


def test_unterminated_final_line_is_graded(monkeypatch: pytest.MonkeyPatch) -> None:
    # readline() semantics: a final line without a trailing newline is still a
    # line once EOF arrives.
    calls, responses = _drive([_frame(1)[:-1]], monkeypatch)
    assert len(calls) == 1 and calls[0][0]["id"] == 1
    assert [resp["id"] for resp in responses] == [1]


def test_eof_with_blank_tail_exits_without_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, responses = _drive([b"\n\n"], monkeypatch)
    assert calls == []
    assert responses == []
