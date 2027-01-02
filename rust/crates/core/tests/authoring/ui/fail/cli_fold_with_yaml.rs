// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Declaring `cli_fold` on an option that also declares a YAML surface must
//! fail at declaration time: the fold constructor consumes CLI-authored
//! values only.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    /// The fold-constructor primary.
    #[option(
        cli(
            long = "dry-run",
            help = "Run against the synthetic dry-run transport",
            shape = "switch",
            construct = dry_run_cli_overlays
        ),
        absence = grouped(dry_run_cli_overlays),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(),
    )]
    dry_run: bool;

    /// The offending member.
    #[option(
        cli(long = "dry-run-ttft-ms", help = "Synthetic TTFT floor in milliseconds"),
        yaml(canonical = "dryRun.ttftMs"),
        cli_fold = dry_run,
        absence = grouped(dry_run_cli_overlays),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(cli_valid = ["5"], yaml_valid = ["5"], yaml_invalid = ["\"x\""]),
    )]
    dry_run_ttft_ms: f64;
}

fn main() {}
