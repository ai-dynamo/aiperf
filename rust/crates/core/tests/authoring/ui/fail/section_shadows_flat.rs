// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A nested section key that spells the same as a flat canonical key or alias
//! in the same owner block must fail at declaration time: the closed decoder
//! would otherwise route one authored spelling to two generated fields.

use aiperf_core::canonical_options;

canonical_options! {
    owner = metrics;

    #[option(
        yaml(canonical = "steadyState"),
        absence = required,
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true"],
            yaml_invalid = ["bogus"],
        ),
    )]
    legacy_steady_state: bool;

    #[option(
        yaml(canonical = "steadyState.enabled"),
        absence = required,
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true"],
            yaml_invalid = ["bogus"],
        ),
    )]
    steady_state_enabled: bool;
}

fn main() {}
