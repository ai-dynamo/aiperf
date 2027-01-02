# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unpinned process entrypoint for the LCB codegen grading worker.

Launched as ``python -m aiperf.rust_shims.codegen_worker_supervisor`` by the
native accuracy evaluator's ``CodegenGradingWorker`` client
(``accuracy_worker._grade_lcb_batch``). This module is deliberately OUTSIDE the
pinned oracle-synced tree (``aiperf.accuracy``): that tree stays a verbatim
copy with no new or changed file, and the evaluator's ``worker_source_sha256`` already digests
``rust_shims/``, so the new process owner is honestly bound into the reported
source identity.

It imports the pinned grading/batch algorithm
(``aiperf.accuracy.graders._codegen_worker.handle_batch``) unchanged, but owns
two pieces of process plumbing the pinned module got wrong or cannot guarantee:

1. FD ownership: the pinned module's ``_install_stdout_guard`` /
   ``_start_death_watcher`` register ``after_in_child`` callbacks capturing raw
   descriptor NUMBERS that re-fire at every nested fork: after the first child
   closes them, multiprocessing recycles the freed numbers for its own
   pipes/sockets, and the next inherited callback closes the recycled
   descriptor — silently killing lighteval's result channel and scoring
   correct programs pass@1 = 0.0. The replacement here
   keeps both protections — forked children never inherit the client's grading
   channel, and abrupt parent death still reaps the worker's whole process
   group — with ONE-SHOT per-process child-close ownership: the close clears
   ownership BEFORE closing, so a nested fork inherits empty ownership and can
   never close a recycled descriptor number.

2. Explicit batch submission (review follow-up): the pinned loop's peek-based
   drain stops at the first partial line inside its fixed userspace buffer, so
   co-submitted requests whose frames exceed that buffer grade one codegen
   call at a time (serializing problems and rebuilding lighteval's process
   pool per problem). ``run_supervisor_loop`` instead collects every complete
   line the client has already flushed — waiting out split frames within a
   bounded grace window — before grading the batch. POSIX-only, like the
   pinned worker (select on pipe fds; LCB cannot run on Windows anyway).
"""

from __future__ import annotations

import contextlib
import os
import select
import signal
import sys
import threading
from typing import BinaryIO, Final

import orjson

# Pinned module imports: the grading/batch algorithm and the death-fd wire
# constant only. The pinned module's module-level code installs no hooks; its
# FD-owning hooks live in its main(), which this entrypoint never calls.
from aiperf.accuracy.graders._codegen_worker import (
    _DEATH_FD_ENV,
    _close_fd_quietly,
    _force_fork,
    handle_batch,
)

# The launch identity of this process owner, reported honestly in the spawn
# command (and through rust_shims/ in the evaluator's source digest).
WORKER_MODULE: Final = "aiperf.rust_shims.codegen_worker_supervisor"


def worker_command() -> list[str]:
    """The ``CodegenGradingWorker`` launch command for this supervisor.

    The native accuracy evaluator passes this as ``worker_cmd`` so the spawned
    grading process runs THIS module's entrypoint instead of the pinned
    ``aiperf.accuracy.graders._codegen_worker`` module, whose repeatedly-firing
    at-fork hooks are deliberately not executed. The command and
    this module's source are part of the evaluator's reported identity via
    ``worker_source_sha256`` (which covers rust_shims/).
    """
    return [sys.executable, "-m", WORKER_MODULE]


# Per-process ownership of the descriptors that must not leak into forked
# children. The list is copied by fork; the after_in_child hook clears the
# child's copy BEFORE closing, so each descriptor number is closed at most once
# per lineage level and a nested fork can never close a recycled number.
_owned_child_close_fds: list[int] = []
_fork_hook_registered = False


def _close_owned_fds_once() -> None:
    """``after_in_child`` hook: close this process's inherited owned fds, once.

    Clearing ownership before closing is the one-shot guarantee: a
    nested fork inherits the already-cleared list, so a later fork in the child
    can never close a descriptor number the intermediate child recycled for its
    own IPC pipes or manager sockets.
    """
    global _owned_child_close_fds
    owned, _owned_child_close_fds = _owned_child_close_fds, []
    for fd in owned:
        _close_fd_quietly(fd)


def _own_for_child_close(fd: int) -> None:
    """Mark ``fd`` as owned by this process: the first forked child closes it once.

    The first-generation child must close the parent's protocol and death
    descriptors — a sandbox child holding the protocol fd could write forged
    responses onto the parent's JSONL grading channel, and one holding the
    death fd would defeat the parent-death reap. Registering the shared hook
    here (idempotently) keeps ownership and the hook bound together.
    """
    global _fork_hook_registered
    if hasattr(os, "register_at_fork") and not _fork_hook_registered:
        os.register_at_fork(after_in_child=_close_owned_fds_once)
        _fork_hook_registered = True
    _owned_child_close_fds.append(fd)


def _install_protocol_channel() -> BinaryIO:
    """Reserve the real stdout as the private protocol stream, then point fd 1 at
    fd 2 so any library writes to stdout land on stderr instead of corrupting
    the client's JSONL response channel.

    Same protection as the pinned worker's stdout guard, with one-shot
    child-close ownership instead of a captured-number callback.
    """
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    _own_for_child_close(protocol_fd)
    return os.fdopen(protocol_fd, "wb", buffering=0)


def _start_death_watcher() -> None:
    """Reap this worker (and lighteval's forked sandbox children) when the parent
    dies abruptly — the ``os._exit`` force-kill path, where the parent cannot
    run the client's ``aclose()`` and this worker's own session
    (``start_new_session``) receives no signal from the parent's exit.

    Identical wire protocol to the pinned worker: the client holds the write
    end of a pipe whose read end arrives as ``AIPERF_CODEGEN_DEATH_FD``; a
    dedicated thread blocks reading it, and EOF (the parent's write end closed)
    makes it ``killpg`` this worker's process group. The thread stays blocked
    in ``os.read`` holding no lock, so it does not reintroduce the
    multithreaded-fork hazard when lighteval forks from the main thread. The
    descriptor is owned for one-shot child close: sandbox descendants neither
    hold the pipe open nor close a recycled descriptor number.
    """
    # Process groups (killpg) are Unix-only; without them there is nothing to
    # reap, so skip the watcher entirely (LCB can't run on Windows anyway).
    if not hasattr(os, "killpg"):
        return
    fd_str = os.environ.get(_DEATH_FD_ENV)
    if not fd_str:
        return
    death_fd = int(fd_str)
    _own_for_child_close(death_fd)

    def _watch() -> None:
        with contextlib.suppress(OSError):
            while os.read(death_fd, 4096):
                pass  # parent alive; ignore any bytes and wait for EOF
        # EOF: the parent's write end closed (it exited). Kill our own process
        # group (pgid 0 == this session, since the worker was start_new_session'd).
        with contextlib.suppress(OSError):
            os.killpg(0, signal.SIGKILL)

    threading.Thread(target=_watch, daemon=True).start()


_READ_CHUNK: Final = 65536
# Grace window to collect requests the client flushed together. The evaluator
# submits a grade_batch's requests back-to-back from one event loop, so a
# co-submitted sibling's bytes arrive within milliseconds; 100 ms absorbs
# scheduler jitter without delaying a lone request's grading. The window
# re-arms on each chunk while the client is still flushing, bounded per cycle
# by _MAX_CYCLE_LINES so a fast producer cannot starve grading indefinitely.
_BATCH_GRACE_S: Final = 0.1
_MAX_CYCLE_LINES: Final = 512


def run_supervisor_loop(
    in_fd: int,
    out: BinaryIO,
    codegen_fn,
    compute_metrics_fn,
) -> None:
    """Serve JSONL grading requests until stdin EOF, batching explicitly.

    Reads raw chunks from ``in_fd`` (no ``BufferedReader``): after the first
    complete line of a cycle arrives (blocking read), keep collecting chunks
    while the client has more flushed data, up to the grace window and the
    per-cycle line cap. Every COMPLETE line already flushed joins the batch —
    including lines larger than any userspace peek buffer, which the pinned
    loop's ``_drain_buffered`` could not see and therefore serialized. A
    partial trailing frame is held for the next cycle and never graded
    incomplete; on EOF a non-blank unterminated tail is graded as a final
    line, mirroring ``readline`` semantics in the pinned loop.

    Each cycle's lines are parsed exactly like the pinned loop (orjson;
    decode failures become ``{"_parse_error": ...}`` entries) and graded by
    the pinned ``handle_batch`` algorithm unchanged; one JSONL response per
    request is written to ``out`` and flushed per batch.
    """
    pending = b""
    eof = False
    while True:
        # Block until at least one complete line is buffered (or EOF).
        while b"\n" not in pending and not eof:
            chunk = os.read(in_fd, _READ_CHUNK)
            if not chunk:
                eof = True
            else:
                pending += chunk
        if b"\n" not in pending and eof and not pending.strip():
            return  # clean exit; nothing (or only a blank tail) remains
        # Explicit batch collection: everything the client has already flushed.
        while not eof and pending.count(b"\n") < _MAX_CYCLE_LINES:
            ready = select.select([in_fd], [], [], _BATCH_GRACE_S)[0]
            if not ready:
                break
            chunk = os.read(in_fd, _READ_CHUNK)
            if not chunk:
                eof = True
            else:
                pending += chunk
        *complete, tail = pending.split(b"\n")
        if eof:
            # Final unterminated line (readline() would return it too).
            if tail.strip():
                complete.append(tail)
            pending = b""
        else:
            pending = tail  # partial frame; completed by a future chunk
        reqs: list = []
        for raw in complete:
            raw = raw.strip()
            if not raw:
                continue
            try:
                reqs.append(orjson.loads(raw))
            except orjson.JSONDecodeError as exc:
                reqs.append({"_parse_error": str(exc)})
        if not reqs:
            if eof:
                return
            continue
        # stderr diagnostic only — never the protocol channel. The client's
        # bounded stderr tail retains it for fault forensics.
        print(f"codegen_worker_supervisor: batch_lines={len(reqs)}", file=sys.stderr)
        for resp in handle_batch(reqs, codegen_fn, compute_metrics_fn):
            out.write(orjson.dumps(resp) + b"\n")
        out.flush()
        if eof:
            return


def main() -> None:
    """Process entrypoint: own the descriptors, then serve the pinned algorithm."""
    protocol_out = _install_protocol_channel()
    # Start the death watcher before importing lighteval so an abrupt parent
    # exit reaps the worker even if the (heavy) import is still in flight.
    _start_death_watcher()
    _force_fork()
    from lighteval.tasks.tasks.lcb.codegen_metrics import (
        codegen_metrics,
        compute_metrics_from_results,
    )

    run_supervisor_loop(
        sys.stdin.buffer.fileno(),
        protocol_out,
        codegen_metrics,
        compute_metrics_from_results,
    )


if __name__ == "__main__":
    main()
