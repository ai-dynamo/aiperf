// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Subject identity for a live view.
//!
//! A projection is bound to exactly one observed subject: a benchmark run or a
//! sweep. The identifier is host-owned and opaque — it is never a filesystem
//! path, a Kubernetes namespace/name pair, or anything a browser can steer —
//! and the projection incarnation changes whenever retained history is
//! discarded, so a stale cursor can never resume against a different cut of
//! the same subject.

use serde::{Deserialize, Serialize};

use crate::live_view::value::DecimalU64;

/// What a projection observes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubjectKind {
    /// One benchmark run (a local profile run, a sweep child, or a cluster job).
    Run,
    /// One sweep: the cell/trial lifecycle over its child runs.
    Sweep,
}

/// The exact subject a projection serves.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LiveIdentity {
    /// Run or sweep.
    pub subject: SubjectKind,
    /// Host-owned opaque identifier. Never a path; never browser-supplied.
    pub id: String,
    /// Projection incarnation: bumped whenever retained history is discarded
    /// or the reducer is re-seeded. Independent of any upstream sequence.
    pub incarnation: DecimalU64,
}

impl LiveIdentity {
    /// Whether two identities address the same projection incarnation.
    #[must_use]
    pub fn matches(&self, other: &Self) -> bool {
        self.subject == other.subject
            && self.id == other.id
            && self.incarnation == other.incarnation
    }
}
