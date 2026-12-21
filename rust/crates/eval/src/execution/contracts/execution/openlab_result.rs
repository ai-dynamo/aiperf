// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Open Lab overlay execution-state vocabulary shared with the live path.

use serde::{Deserialize, Serialize};

/// Overall execution terminal state.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OpenLabExecutionState {
    /// The declared execution reached its terminal boundary.
    Completed,
    /// Execution failed before a valid terminal result.
    Failed,
    /// Execution was cancelled.
    Cancelled,
    /// A finite budget or source boundary truncated execution.
    Truncated,
}
