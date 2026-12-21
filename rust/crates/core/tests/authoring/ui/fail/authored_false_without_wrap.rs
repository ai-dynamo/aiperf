// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Declaring cli `authored = false` on an owner whose CLI overlay
//! construction carries no authored-value wrap must fail at declaration
//! time: the opt-out exists only on an authored-overlay owner.

use aiperf_core::canonical_options;

canonical_options! {
    owner = benchmark;

    /// The offending leaf.
    #[option(
        cli(long = "unsafe-mode", help = "Enable the unsafe mode", authored = false),
        absence = grouped(unsafe_mode_fallback),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(cli_valid = ["1"], cli_invalid = ["abc"]),
    )]
    unsafe_mode: u32;
}

fn main() {}
