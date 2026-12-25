// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Thin access to the actual bounded native interpreter probe.

/// Run the actual native process watchdog with caller-supplied inputs.
pub fn run_preflight_probe(
    python: &std::path::Path,
    probe: &str,
    timeout: std::time::Duration,
) -> anyhow::Result<bool> {
    super::run_preflight_probe(python, probe, timeout)
}
