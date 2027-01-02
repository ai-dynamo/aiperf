// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compile-fail coverage for `register!` and `register_descriptor!`: a
//! malformed descriptor literal or a value of the wrong slice type is
//! rejected by the compiler at the registration site.

#[test]
fn registrations_reject_malformed_literals_at_compile_time() {
    // trybuild reads `TRYBUILD` from this process, so an ambient
    // `TRYBUILD=overwrite` would silently bless changed stderr instead of
    // failing. This module shares the `integration` binary with unrelated
    // tests, so the variable is removed in a child rather than in-process.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::registrations_reject_malformed_literals_at_compile_time"
        ),
        &[("TRYBUILD", None)],
    ) {
        return;
    }
    let cases = trybuild::TestCases::new();
    cases.compile_fail("tests/registry/ui/*.rs");
}
