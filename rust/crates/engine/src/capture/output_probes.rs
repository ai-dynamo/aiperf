// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual ordinary-output owners and native final receipts for integration proofs.

use anyhow::Result;

use crate::capture::execute::capture::RunCapture;
use crate::kernel::output_worker::OutputReceipt;

/// Reads whether the actual native record lane was enrolled.
pub fn record_lane_is_configured(capture: &RunCapture) -> bool {
    capture.record_lane.is_some()
}

/// Reads whether the actual selected-output owner was enrolled.
pub fn selected_output_is_configured(capture: &RunCapture) -> bool {
    capture.selected_outputs.is_some()
}

/// Awaits the original record-lane finish and returns its complete native receipt.
pub async fn finish_record_lane(capture: &RunCapture) -> Result<Option<OutputReceipt>> {
    capture.finish_record_lane().await
}
