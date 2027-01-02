// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Declaring cli `construct` on an `optional_value` surface must fail at
//! declaration time: the tri-state fold has no expression in the
//! any-presence gate.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    /// The offending leaf.
    #[option(
        cli(
            long = "dry-run",
            help = "Run against the synthetic dry-run transport",
            shape = "optional_value",
            construct = dry_run_cli_overlays
        ),
        absence = grouped(dry_run_cli_overlays),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(),
    )]
    dry_run: bool;
}

fn main() {}
