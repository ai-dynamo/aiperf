// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Renderer-neutral live view contract for AIPerf benchmark runs and sweeps.
//!
//! This crate owns the presentation-side projection of a live run: the pure
//! reducer that folds validated protocol-v2 observations into semantic view
//! state, the bounded snapshot/diff wire types a browser installs and applies,
//! and the cursor/incarnation rules that make reconnect exact. It depends on
//! the owning wire contracts only — never on the CLI, the TUI, the runtime, an
//! HTTP server, or a Kubernetes client — so the terminal renderer, the local
//! browser server, and the in-cluster results server all consume the same
//! versioned contract directly.
//!
//! Invariants:
//!
//! 1. Presentation never changes execution. The reducer reads validated
//!    observations and an explicit host clock sample; it never schedules,
//!    retries, cancels, or decides convergence, and it never reads ambient
//!    wall time.
//! 2. Producer-supplied rates, ETAs, and timestamps are authoritative
//!    observations. The reducer does not recompute a measured rate from
//!    receipt time and does not invent an instantaneous value from a
//!    cumulative average.
//! 3. Absent, unknown, stale, and zero stay distinguishable. Coverage counts
//!    what was not observed instead of zero-filling it, and a percentile is
//!    never averaged or interpolated across samples.
//! 4. A projection cursor is not an upstream sequence. The projection owns its
//!    own incarnation and cursor; upstream resets re-seed the projection
//!    without renumbering browser cursors.
//! 5. Identifiers, cursors, revisions, and full-width timestamps cross the
//!    JSON boundary losslessly (decimal strings), so JavaScript parsing cannot
//!    round them. Only bounded display values are numbers.
//! 6. Unknown schema versions, identity mismatches, and stale diff bases fail
//!    closed with a typed resync instead of being partially interpreted.

pub mod bounds;
pub mod cursor;
pub mod diff;
pub mod envelope;
pub mod error;
pub mod identity;
pub mod reducer;
pub mod schema;
pub mod sweep;
pub mod value;
pub mod view;
