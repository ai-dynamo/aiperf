// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Link-time declarations for native accuracy grader factories.
//!
//! The [`Grader`] extension seam owns its registration slice:
//! each grader declares its own record in `crate::accuracy::graders`, and the
//! runtime registry reads the collected set through [`grader_declarations`]. A
//! linked record is inert until a consumer reads the slice.

use std::rc::Rc;

use aiperf_core::registry::declaration_origin::DeclarationOrigin;
use linkme::distributed_slice;

use crate::accuracy::Grader;

/// Link-time declaration for one native accuracy grader factory.
#[derive(Clone, Copy)]
pub struct GraderRegistration {
    /// Stable declaration identity for deterministic ordering and diagnostics.
    pub origin: DeclarationOrigin,
    /// Canonical grader name.
    pub name: &'static str,
    /// Product plugin id: the id `aiperf plugins accuracy_grader` lists and the
    /// oracle's `plugins.yaml` key for the same capability.
    pub plugin_id: &'static str,
    /// Alternate accepted spellings.
    pub aliases: &'static [&'static str],
    /// Fresh concrete trait implementation.
    pub factory: fn() -> Rc<dyn Grader>,
}

/// Link-time declarations for native accuracy grader factories.
#[distributed_slice]
pub static GRADER_REGISTRATIONS: [GraderRegistration];

/// Every grader declaration linked into this executable, deterministically ordered.
pub fn grader_declarations() -> Vec<&'static GraderRegistration> {
    let mut declarations = GRADER_REGISTRATIONS.iter().collect::<Vec<_>>();
    declarations.sort_by_key(|registration| (registration.name, registration.origin));
    declarations
}
