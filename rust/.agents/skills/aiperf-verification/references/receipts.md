<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AIPerf Execution Receipts

Capture consequential commands in uniquely named run logs. Preserve complete
stdout/stderr and actual terminal status; concise excerpts are navigation, not
the command record. A queued job, quiet log, passing summary or vanished PID is
not an exit status. Inspect raw semantic results as well as wrapper metadata.

## Capture and reconcile

Record exact secret-safe argv, actual cwd/target, relevant inputs, start/end time,
monotonic duration where needed, exit/signal, raw artifact and conclusion limits.
Measure revisions mechanically from the intended worktree. Use the current job's
receipt, not a prior message's SHA. Redact credentials and secret-bearing environment
values before recording; do not dump arbitrary launcher argv.

Prefer direct redirection over proof pipelines. Never pipe a running check or
commit to `tail`/`head`. If tee is needed, use a supporting shell with pipefail,
unbuffered Python output and explicit producer-status handling. `set -e` alone
does not validate expected counts. Precreate log parents; on the first background
check inspect startup errors and confirm the exact owned process is alive.

Use native completion notifications or a bounded monitor covering every terminal
state. A timeout/connection failure is not remote death; reconcile the original
job before retrying. Receipt-bearing tools may require a terminal trailer: inspect
it and the raw output. Legitimately silent commands can pass; an empty or missing
required receipt cannot establish its advertised metadata.

Store logs, receipts, reports and scripts in an ignored working directory, never
in Git. Never overwrite another attempt/owner's path. Preserve failures and
canonical logs before cleanup; [evidence](evidence.md)
owns acceptance and carry-forward judgments.

## Evidence custody

**A transfer's exit 0 is not byte completion.** `kubectl cp`, `scp`, `rsync`,
`tar | ssh` pipelines and sync tools can return 0 on a truncated copy. Before
moving evidence, record its size and SHA-256 at the source; after the copy,
recompute both at the destination and compare them before decoding, extracting
or consuming anything. Compress for transfer only when the hash of the compressed
member is taken at the source and verified at the destination before extraction.
For chunked transfers, verify each chunk and the reassembled whole. On a mismatch,
reject before decoding and keep the failed bytes under their own name. Retry
into a fresh destination; never overwrite or append over the rejected copy.

**Write evidence immutable-first.** Create every output, report and executed
script version with exclusive create (`open(path, "x")`, `O_CREAT|O_EXCL`,
`set -o noclobber`) at an attempt-versioned path (`-r1`, `-r2`, ...), and hash
the script before it runs. A rerun or revised tool gets a new version path and
leaves the earlier one untouched. An original lost to an in-place overwrite is
permanently unavailable: disclose the loss in an appended correction, because no
later probe can restore it.

**Size read guards to the artifact class.** Do not apply a generic small cap to
artifacts that are legitimately large, such as reports, exports and spools.
Derive the bound from the artifact's realistic size and keep the no-follow,
stable-fstat bounded read. If a guard rejects an existing, well-formed artifact,
that is a harness defect, not a benchmark failure. Keep the failed receipt
unchanged and record a follow-up under a new path, using a correctly sized
bounded read. Never edit the original result.
