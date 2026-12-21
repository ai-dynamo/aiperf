// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::canonical_options;

canonical_options! {
    owner = compare;

    #[option(cli(long = "count", visible_aliases = ["other"], help = "Count"))]
    count: u64;
    #[option(cli(long = "other", help = "Other"))]
    other: u64;
}

fn main() {}
