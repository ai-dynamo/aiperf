// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Two distinct section keys that derive the same fragment field ident must
//! fail at declaration time: `steadyState` and `steady_state` both derive
//! `steady_state`, so one generated section field would serve two authored
//! sections.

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

    #[option(
        yaml(canonical = "steady_state.fraction"),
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
