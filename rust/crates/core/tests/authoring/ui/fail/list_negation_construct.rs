// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::canonical_options;

canonical_options! {
    owner = compare;

    #[option(cli(long = "cache", shape = switch, negation = "no-cache", construct = build, help = "Cache"))]
    cache: bool;
}

fn main() {}
