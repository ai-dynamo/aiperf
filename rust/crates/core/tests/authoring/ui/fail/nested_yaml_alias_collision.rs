// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;
    #[option(yaml(canonical = "sec.foo", aliases = ["bar"]), absence = grouped(policy), validate = accept, auto = forbidden, samples(yaml_valid = ["1"], yaml_invalid = ["bad"]))]
    count: u64;
    #[option(yaml(canonical = "sec.bar"), absence = grouped(policy), validate = accept, auto = forbidden, samples(yaml_valid = ["1"], yaml_invalid = ["bad"]))]
    other: u64;
}

fn main() {}
