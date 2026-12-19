// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Suite profile-abort classification, separate from journal persistence.

use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::ProviderFailureClass;

/// Consecutive auth-class terminal failures that re-arm a profile's abort
/// after the profile already served (the first-call abort, extended to
/// a mid-suite credential or model-name expiry: one transiently failing trial
/// must not abort a profile whose endpoint answered, but a uniform streak of
/// `auth`/`model_not_found` terminals proves the profile can no longer serve,
/// whatever it served earlier).
pub(crate) const PROFILE_ABORT_STREAK: u32 = 3;

/// The profile-aborting class of a stop reason, when it is one (`auth` or
/// `model_not_found`).
pub(crate) fn profile_abort_class(stop: Option<AgentStopReason>) -> Option<ProviderFailureClass> {
    match stop {
        Some(AgentStopReason::ProviderFailed {
            class: class @ (ProviderFailureClass::Auth | ProviderFailureClass::ModelNotFound),
        }) => Some(class),
        _ => None,
    }
}
