// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use aiperf_eval::execution::semantic::PairedComparisonSpec;

#[test]
fn paired_report_rejects_changed_baseline_dimensions() {
    let baseline = PairedComparisonSpec::new("task", "model", 7, "policy", "image", 60).unwrap();
    let changed = PairedComparisonSpec::new("task", "model", 8, "policy", "image", 60).unwrap();

    assert!(baseline.compare_to(&changed).is_err());
}
