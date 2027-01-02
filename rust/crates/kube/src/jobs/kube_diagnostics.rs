// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kubernetes diagnostics for AIPerfJob admission.

use anyhow::Error;

/// Convert a materialization error into diagnostic text.
pub fn materialization_error_text(error: &Error) -> String {
    error.to_string()
}
