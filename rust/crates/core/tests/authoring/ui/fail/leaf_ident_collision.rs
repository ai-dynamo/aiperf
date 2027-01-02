// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Two distinct leaf keys in one section that derive the same fragment field
//! ident must fail at declaration time: `hybridLatency` and `hybrid_latency`
//! both derive `hybrid_latency`, so one generated leaf field would serve two
//! authored keys. The duplicate-key gate refuses it first: the first key's
//! generated case twin (`hybrid_latency`) is the second key's spelling.

use aiperf_core::canonical_options;

canonical_options! {
    owner = metrics;

    #[option(
        yaml(canonical = "steadyState.hybridLatency"),
        absence = required,
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true"],
            yaml_invalid = ["bogus"],
        ),
    )]
    hybrid_latency: bool;

    #[option(
        yaml(canonical = "steadyState.hybrid_latency"),
        absence = required,
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true"],
            yaml_invalid = ["bogus"],
        ),
    )]
    hybrid_latency_alias: bool;
}

fn main() {}
