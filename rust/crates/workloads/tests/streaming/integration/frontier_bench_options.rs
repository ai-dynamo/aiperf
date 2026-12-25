// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Benchmark option validation without invoking any measurements.

#[path = "../../../benches/streaming/support/frontier_options.rs"]
mod frontier_options;

#[test]
fn default_is_not_opted_in_and_all_fields_validate_atomically() {
    assert_eq!(
        frontier_options::session_counts(None).unwrap(),
        Vec::<usize>::new()
    );
    assert_eq!(
        frontier_options::session_counts(Some(" 64,256 ")).unwrap(),
        [64, 256]
    );
    for invalid in ["0", "abc", "64,0", "64,bad", "", ",", "64,,256", "64,"] {
        assert!(
            frontier_options::session_counts(Some(invalid)).is_err(),
            "{invalid:?}"
        );
    }
}
