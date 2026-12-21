// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A negation belongs to a switch or optional_value surface, never a value.

use aiperf_core::canonical_options;

canonical_options! {
    owner = compare;

    #[option(cli(long = "stat", negation = "no-stat", help = "Stat key"))]
    stat: String;
}

fn main() {}
