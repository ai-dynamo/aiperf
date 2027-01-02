// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `conditional_nonempty` condition must be a `switch` CLI surface: the
//! generated check triggers on the flag's presence, which only a valueless
//! switch expresses unambiguously.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    group(
        anchor = url,
        conditional_nonempty = (
            label,
            "--label requires a nonempty --custom-endpoint-url",
            "endpoint.label requires a nonempty endpoint.customUrl",
        ),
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

    #[option(
        cli(long = "label", help = "Run label"),
        yaml(canonical = "label"),
        absence = default(default_label),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["nightly"],
            cli_invalid = [],
            yaml_valid = ["nightly"],
            yaml_invalid = ["42"],
        ),
    )]
    label: Option<String>;
}

fn main() {}
