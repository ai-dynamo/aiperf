// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `mutex` member must carry an in-block CLI surface: the generated check
//! reads the member's fragment field.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    group(
        anchor = url,
        mutex = (
            url,
            label,
            "--custom-endpoint-url cannot be combined with --label",
            "endpoint.customUrl cannot be combined with endpoint.label",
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
        yaml(canonical = "label"),
        absence = default(default_label),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            yaml_valid = ["nightly"],
            yaml_invalid = ["42"],
        ),
    )]
    label: Option<String>;
}

fn main() {}
