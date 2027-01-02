// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! All leaves of one nested YAML section must carry identical `#[cfg]` gates:
//! the section field and fragment struct can only be gated as a whole, so a
//! mixed-gate section has no honest emission and must fail at declaration
//! time.

use aiperf_core::canonical_options;

canonical_options! {
    owner = metrics;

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

    #[cfg(any())]
    #[option(
        yaml(canonical = "steadyState.fraction"),
        absence = required,
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["0.9"],
            yaml_invalid = ["bogus"],
        ),
    )]
    steady_state_fraction: f64;
}

fn main() {}
