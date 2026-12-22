// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A positional surface has no `short` spelling.

use aiperf_core::canonical_options;

canonical_options! {
    owner = compare;

    #[option(cli(long = "files", positional = true, short = 'f', help = "Summaries"))]
    files: String;
}

fn main() {}
