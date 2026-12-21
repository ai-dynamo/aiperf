// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Declaring the cli `field` key on a `switch` surface must fail at
//! declaration time: a switch authors no collected value to reshape.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    /// The offending leaf.
    #[option(
        cli(
            long = "unsafe-mode",
            help = "Enable the unsafe mode",
            shape = "switch",
            field = bool
        ),
        yaml(canonical = "unsafeMode"),
        absence = default(default_unsafe_mode),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true"],
            yaml_invalid = ["bogus"],
        ),
    )]
    unsafe_mode: bool;
}

fn main() {}
