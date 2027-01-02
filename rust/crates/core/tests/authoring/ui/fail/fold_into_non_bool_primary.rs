// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The fold merges authored bools into a bool primary; folding into a
//! `String` primary must fail at declaration time.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        cli(long = "label", help = "Label the run"),
        yaml(canonical = "label"),
        absence = default(default_label),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["nightly"],
            cli_invalid = [],
            yaml_valid = ["\"nightly\""],
            yaml_invalid = ["42"],
        ),
    )]
    label: String;

    #[option(
        cli(long = "show-trace-timing", help = "Show per-request trace timing", shape = "switch"),
        yaml(canonical = "show_trace_timing"),
        absence = default(default_show_trace_timing),
        validate = accept_any_authored_value,
        auto = forbidden,
        fold_into = (label, fold_trace_flags),
        samples(
            yaml_valid = ["true"],
            yaml_invalid = ["bogus"],
        ),
    )]
    show_trace_timing: bool;
}

fn main() {}
