// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The fold merges authored bools, so a `fold_into` secondary must itself be
//! a `bool` declaration; folding a `String` leaf must fail at declaration
//! time.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        cli(long = "trace", help = "Export the HTTP trace", shape = "switch"),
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

    #[option(
        cli(long = "label", help = "Label the run"),
        yaml(canonical = "label"),
        absence = default(default_label),
        validate = accept_any_authored_value,
        auto = literal,
        fold_into = (trace, fold_trace_flags),
        samples(
            cli_valid = ["nightly"],
            cli_invalid = [],
            yaml_valid = ["\"nightly\""],
            yaml_invalid = ["42"],
        ),
    )]
    label: String;
}

fn main() {}
