// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An `enum_values` parser already owns both surfaces' decoding, so a
//! `detect` auto policy combined with it has no honest `auto` token path
//! and must fail at declaration time (the same reason `transform` rejects
//! the combination).

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        cli(
            long = "endpoint-type",
            help = "Endpoint type to benchmark",
        ),
        absence = default(default_endpoint_type),
        validate = accept_any_authored_value,
        enum_values = parse_endpoint_type,
        auto = detect("endpoint_urls"),
        samples(
            cli_valid = ["chat"],
            cli_invalid = [],
        ),
    )]
    endpoint_type: String;
}

fn main() {}
