<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Replay trace contract v1

A replay trace records what decides one run's requests besides its prepared
workload: a context header (the run's identity) and the ordered,
instant-stamped observations the run received. Replaying the observations under
an equal context and the same prepared workload reproduces the run's decisions:
which requests it issues and when, which it cancels, and how each ends. Two runs
are comparable only when their contexts are equal. The trace is the input of
decision replay and of the hosted-versus-engine parity tests.

The trace is also the AISim-facing replay input: the observations carry the
decision-relevant fields of the AISim seam's `Observation`. The seam
types stay the external boundary representation; the hosted adapter converts
them to this vocabulary, and nothing on AISim's side names an AIPerf type.
Defining this file format does not change the embed contract:
`EMBED_CONTRACT_VERSION` stays 1.

[`replay-trace.schema.json`](replay-trace.schema.json) is the JSON wire form of
`aiperf_core::replay::ReplayTrace` (`crates/core/src/replay.rs`), which owns the
meaning of every field; the schema adds no field the Rust type does not carry.
Instants are signed nanoseconds on the run's logical clock. `trace_version` is
pinned to 1, and a reader refuses any other version by name rather than reading
its fields under this version's meanings. Unknown fields are refused at every
level. The schema describes what a writer emits; the reader is wider in two
places, each noted in the schema: `dispatch` is normalized for case but not
trimmed, so a padded spelling is rejected as it is for `runtime.dispatch`, and
`request` accepts every UUID text form.

[`fixtures/minimal-trace.json`](fixtures/minimal-trace.json) is a hand-authored
trace that exercises every observation class and both error-class forms. Its
`workload` digest is BLAKE3 of the empty input and names no real prepared
workload, so it is a decoding fixture, not a replayable run. The `aiperf-core`
integration suite `replay_trace_contract` decodes it, re-encodes it
byte-identically, and validates it and the in-code trace against this schema.
