// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;
    #[option(
        cli(long = "count", help = "Count"),
        path = "one",
        path = "two",
        absence = grouped(policy),
        validate = accept,
        auto = forbidden,
        samples(cli_valid = ["1"], cli_invalid = ["bad"]),
    )]
    count: u64;
}

fn main() {}
