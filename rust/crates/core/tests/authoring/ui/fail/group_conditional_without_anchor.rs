// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `group(...)` declaring `conditional_nonempty` without `anchor` must
//! fail at parse time: the conditional policy is defined relative to the
//! anchor, so an anchor-less (mutex-only) group cannot express it.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    group(
        conditional_nonempty = (
            name,
            "--alpha-name requires a nonempty anchor",
            "endpoint.alpha.name requires a nonempty anchor",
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
