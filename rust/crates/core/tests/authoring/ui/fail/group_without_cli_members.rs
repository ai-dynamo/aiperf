// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `group(...)` declaration governs the block's CLI surfaces; with no
//! CLI-surfaced member at all the policy is unreachable from argv and the
//! declaration is rejected.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    group(
        anchor = url,
        presence = "--endpoint options require --custom-endpoint-url",
    );

    #[option(
        yaml(canonical = "customUrl"),
        absence = default(default_url),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            yaml_valid = ["http://localhost:4317"],
            yaml_invalid = ["42"],
        ),
    )]
    url: Option<String>;
}

fn main() {}
