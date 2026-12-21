// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `group(...)` anchor must name a declared option in the block.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    group(
        anchor = gateway_url,
        presence = "--endpoint options require --gateway-url",
    );

    #[option(
        cli(
            long = "custom-endpoint-url",
            help = "Custom endpoint URL override",
        ),
        yaml(canonical = "customUrl"),
        absence = default(default_url),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["http://localhost:4317"],
            cli_invalid = [],
            yaml_valid = ["http://localhost:4317"],
            yaml_invalid = ["42"],
        ),
    )]
    url: Option<String>;
}

fn main() {}
