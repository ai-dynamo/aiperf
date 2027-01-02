// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Versioned, read-only observation contract for AIPerf eval runs.
//!
//! This module owns the presentation-side projection of an eval suite: typed
//! observation envelopes, entity identities, authority and capability
//! descriptions, bounded snapshot/cursor semantics, the non-interfering sink
//! producers write into, and the bounded projection/reducer that folds
//! envelopes into one consistent, pageable view. It depends on the owning
//! eval model modules only — never on the CLI, the TUI, or the suite itself — so
//! suite-side adapters, the local viewer, and the detached deployment bridge
//! all consume the same versioned contract directly.
//!
//! Invariants:
//!
//! 1. Presentation never changes scheduling, agent actions, scoring, retry
//!    policy, or cleanup. Producers emit through [`sink::ObservationSink`]
//!    without blocking, I/O, or clock reads they do not already own.
//! 2. Durable progress, provisional observation, and sealed evidence remain
//!    separate [`authority::Authority`] values; consumers never pool them.
//! 3. Unknown, unsupported, redacted, dropped, and zero are distinguishable:
//!    absent fields stay absent, capability gaps carry typed reasons, and
//!    coverage counts the unknown instead of zero-filling it.
//! 4. A transport sequence is never a journal sequence; a journal position is
//!    `(generation, seq)` and travels in its own envelope field.
//! 5. Unknown schema versions and identity inconsistencies fail closed.

pub mod authority;
pub mod bounds;
pub mod capability;
pub mod envelope;
pub mod error;
pub mod identity;
pub mod payload;
pub mod reducer;
pub mod schema;
pub mod sink;
pub mod snapshot;
