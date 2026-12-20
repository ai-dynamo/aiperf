// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::canonical_options;

canonical_options! {
    owner = compare;

    #[option(cli(long = "count", help = "Count"), env(var = "AIPERF_COUNT", type_hint = "int", apply = apply))]
    count: u64;
}

fn main() {}
