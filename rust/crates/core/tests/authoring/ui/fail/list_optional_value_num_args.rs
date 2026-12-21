// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An `optional_value` surface fixes `num_args = 0..=1`.

use aiperf_core::canonical_options;

canonical_options! {
    owner = compare;

    #[option(cli(long = "force", shape = optional_value, num_args = 1.., help = "Skip the prompt"))]
    force: bool;
}

fn main() {}
