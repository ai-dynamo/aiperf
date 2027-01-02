// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `group(...)` declaring `presence` without `anchor` must fail at parse
//! time: the presence policy is defined relative to the anchor, so an
//! anchor-less (mutex-only) group cannot express it.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    group(
        presence = (
            "--alpha options require --alpha-anchor",
            "endpoint.alpha requires an anchor",
        ),
    );

    /// A group member.
    #[option(
        cli(long = "alpha-name", help = "The alpha name"),
        yaml(canonical = "name"),
        absence = default(default_name),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            cli_valid = ["x"],
            cli_invalid = [""],
            yaml_valid = ["x"],
            yaml_invalid = ["1"],
        ),
    )]
    name: String;
}

fn main() {}
