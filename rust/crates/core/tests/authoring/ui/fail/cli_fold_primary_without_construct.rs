// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Declaring `cli_fold` naming a primary that does not declare cli
//! `construct` must fail at declaration time: the fold constructor's primary
//! owns the shared overlay segment.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    /// A plain switch, not a fold-constructor primary.
    #[option(
        cli(long = "dry-run", help = "Run against the synthetic dry-run transport", shape = "switch"),
        yaml(canonical = "dryRun"),
        absence = default(default_dry_run),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(yaml_valid = ["true"], yaml_invalid = ["\"x\""]),
    )]
    dry_run: bool;

    /// The offending member.
    #[option(
        cli(long = "dry-run-ttft-ms", help = "Synthetic TTFT floor in milliseconds"),
        cli_fold = dry_run,
        absence = grouped(dry_run_cli_overlays),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(cli_valid = ["5"], cli_invalid = ["abc"]),
    )]
    dry_run_ttft_ms: f64;
}

fn main() {}
