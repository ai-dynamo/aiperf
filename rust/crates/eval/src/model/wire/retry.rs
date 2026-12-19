// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Retry values shared with observers: why a trial was retried. The journal
//! persisting them is `crate::runs::journal`.

use aiperf_core::model::agent::stop::{InfrastructureCause, ProviderFailureClass};
use serde::{Deserialize, Serialize};

/// Why a trial was retried.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RetryCause {
    /// An infrastructure fault consumed the execution.
    Infrastructure {
        /// The fault.
        cause: InfrastructureCause,
    },
    /// The provider failed transiently before a model-attributable terminal
    /// (`unavailable`, `rate_limit_exhausted`, `malformed`).
    Provider {
        /// The provider failure class.
        class: ProviderFailureClass,
    },
}
