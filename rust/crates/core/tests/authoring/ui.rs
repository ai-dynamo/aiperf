// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! UI coverage for canonical option declaration parsing and generated surfaces.

#[test]
fn canonical_option_declarations_have_stable_compile_time_contracts() {
    // trybuild reads `TRYBUILD` from this process, so an ambient
    // `TRYBUILD=overwrite` would silently bless changed stderr instead of
    // failing. Run the harness in a child with the variable removed;
    // `ran_in_child` also keeps the removal out of the parent's environment.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::canonical_option_declarations_have_stable_compile_time_contracts"
        ),
        &[("TRYBUILD", None)],
    ) {
        return;
    }
    let cases = trybuild::TestCases::new();
    cases.pass("tests/authoring/ui/pass/*.rs");
    cases.compile_fail("tests/authoring/ui/fail/*.rs");
}
