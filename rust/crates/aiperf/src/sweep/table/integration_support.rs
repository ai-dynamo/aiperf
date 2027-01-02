// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Thin access to the sweep table's real console and dedicated-file emitter.

use std::fs::File;

use super::SweepTableLogger;

/// Emit one rendered block through a real table logger whose dedicated sweep
/// log is `sweep_log`, under whatever subscriber is current. The logger is
/// dropped before returning, so the file write is complete.
pub fn emit_block(rendered: &str, sweep_log: File) {
    let mut logger = SweepTableLogger::new(Vec::new(), None, 0.95, Some(sweep_log));
    logger.emit(rendered);
}
