// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Declaring cli `construct` together with cli `pack` must fail at
//! declaration time: the constructor owns the overlay segment wholesale, so
//! a payload-shaping key has nothing to shape.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    /// The offending leaf.
    #[option(
        cli(
            long = "dry-run",
            help = "Run against the synthetic dry-run transport",
            shape = "switch",
            pack = pack_dry_run,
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
