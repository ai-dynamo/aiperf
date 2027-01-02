// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A CLI label rides the authored payload of a label-carrying overlay
//! variant; a `switch` surface authors a fixed `true` payload with nothing
//! to label, so declaring `label` on it must fail at declaration time.

use aiperf_core::canonical_options;

canonical_options! {
    owner = artifacts;

    #[option(
        cli(
            long = "export-http-trace",
            help = "Export the HTTP trace",
            shape = "switch",
            label = true,
        ),
        yaml(canonical = "trace"),
        absence = required,
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true"],
            yaml_invalid = ["bogus"],
        ),
    )]
    trace: bool;
}

fn main() {}
