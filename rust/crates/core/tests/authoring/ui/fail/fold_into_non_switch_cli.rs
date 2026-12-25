// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The fold's CLI half adapts switch flags via `.then_some(true)`, so a
//! `fold_into` secondary whose CLI surface authors a value cannot fold and
//! must fail at declaration time.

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
        cli(long = "show-trace-timing", help = "Show per-request trace timing"),
        yaml(canonical = "show_trace_timing"),
        absence = default(default_show_trace_timing),
        validate = accept_any_authored_value,
        auto = forbidden,
        fold_into = (trace, fold_trace_flags),
        samples(
            cli_valid = ["true"],
            cli_invalid = [],
            yaml_valid = ["true"],
            yaml_invalid = ["bogus"],
        ),
    )]
    show_trace_timing: bool;
}

fn main() {}
