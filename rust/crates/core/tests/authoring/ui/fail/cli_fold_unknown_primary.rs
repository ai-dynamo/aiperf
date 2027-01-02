// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Declaring `cli_fold` naming a primary the block does not declare must
//! fail at declaration time.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    /// The offending member.
    #[option(
        cli(long = "dry-run-ttft-ms", help = "Synthetic TTFT floor in milliseconds"),
        cli_fold = no_such_primary,
        absence = grouped(dry_run_cli_overlays),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(cli_valid = ["5"], cli_invalid = ["abc"]),
    )]
    dry_run_ttft_ms: f64;
}

fn main() {}
