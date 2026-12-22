<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Run authority and recovery

## Select one backend

Inspect the existing run before creating state, and record the selected authority
and run identifier. If a harness or tool owns `state.md`, change it only through
that owner's operations; do not bypass a denied file write through a shell.

| Backend | Contract |
| --- | --- |
| Local scripts (default) | [`create_run.py <name>`](../../aiperf-delivery/scripts/create_run.py) (Python stdlib, POSIX) creates a private run directory with `journals/`, `logs/`, `reports/`, `receipts/` and `workers/`, and prints its path. Write one compact `state.md` there before work and keep history in journals. [`read_run_state.py --run-dir <path>`](../../aiperf-delivery/scripts/read_run_state.py) prints a bounded view. Storage defaults to `.agents/runs/` (ignored by the repository); set `AIPERF_RUN_STATE_ROOT` or pass `--root` to choose another owned directory. Creation alone does not initialize acceptance or goals. |
| Your run-state store, if you have one | Use its create/read/status/claim/decision/lane operations. Read existing state before acting and inherit operator decisions. Keep original claim text and evidence bindings. Obey its size, identifier and completion rules. |

The local reader accepts a project/run path and repeated `workers/<run>`
descendants beneath the storage root. Reads use no-follow and ownership checks, and
the input cap is 128 KiB; another store can have different, smaller limits. Do not
infer claims or completion enforcement from a bounded Markdown view. Do not maintain
two competing snapshots or hand-edit a store that owns its own state.

For either backend retain: terminal condition, current status, operative directions,
source-backed facts, observed results, assumptions/probes, ownership/resources,
blocking risks, owed signals and next safe actions. Keep current truth concise:
target a few kilobytes, not a transcript. Logs, complete reports and chronology
belong in their own run directories, not in the state file.

## Goals and custody

The primary coordinator may retain or establish a supported active goal when the
requested delivery needs it. A goal is a driving reminder, not user consent or proof.
Workers use their assigned task/run and must not install replacement goals or stop
hooks that defeat authorized stand-down.

Coordinator-owned lifecycle and context operations — context compaction, goal
installation and stand-down — belong to the coordinator that owns the run. A lifecycle
tool result whose identity names a parent or root session is not a worker-scoped
operation; do not retry it, and request an explicit coordinator handoff instead. Do not
assume the lifecycle tool rejects a worker-originated call.

Stop owned loops when their condition is met or withdrawn. Do not schedule polling when
completion notifications already exist.

A run-state store's child-run operations own nested identifiers when it has them.
Never invent or flatten unsupported IDs. The local creator only creates top-level
runs: create a separate worker run with it and record the parent/run linkage in the
explicit handoff. Nested paths are supported by the reader, not by the creator.
Disclose a missing store feature; do not emulate it as a second claim/runtime
framework.

## Recover

Read actual state and landed Git/external effects. Classify pending work separately
from failed or ambiguous launches. Keep the original receipt identities when reusing
results. Record decisions with reasons, not dated progress paragraphs masquerading
as current state. Archive only after results are integrated and future context is
retained; archival/readability behavior is harness-specific.
