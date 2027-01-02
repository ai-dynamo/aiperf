// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;
    #[option(cli(long = "cache", shape = "switch", visible_aliases = ["other"], help = "Cache"), absence = grouped(policy), validate = accept, auto = forbidden, samples())]
    cache: bool;
    #[option(cli(long = "other", shape = "switch", help = "Other"), absence = grouped(policy), validate = accept, auto = forbidden, samples())]
    other: bool;
}

fn main() {}
