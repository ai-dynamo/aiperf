// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A long spelling that is not a kebab-case identifier is a spanned error, not a macro panic.

use aiperf_core::canonical_options;

canonical_options! {
    owner = compare;

    #[option(cli(long = "4k-mode", shape = switch, help = "Four k mode"))]
    four_k_mode: bool;
}

fn main() {}
