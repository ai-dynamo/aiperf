// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `detect` auto policy combined with a standard (non-`manual`) YAML
//! apply must fail closed: the generated apply would assign the raw `auto`
//! token, so a detect leaf's YAML surface must declare `apply = manual`
//! and let the hand fold own the provenance mapping.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        cli(
            long = "endpoint-type",
            help = "Endpoint type to benchmark",
        ),
        yaml(canonical = "type"),
        absence = default(default_endpoint_type),
        validate = accept_any_authored_value,
        auto = detect("endpoint_urls"),
        samples(
            cli_valid = ["chat"],
            cli_invalid = [],
            yaml_valid = ["chat"],
            yaml_invalid = ["42"],
        ),
    )]
    endpoint_type: String;
}

fn main() {}
