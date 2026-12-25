// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;
    section(key = "sec", union = bool_or, wire = crate::Wire);
    #[option(cli(long = "flag", help = "Flag", shape = "optional_value", negation = "no-flag"), yaml(canonical = "sec.flag"), absence = grouped(policy), validate = accept, auto = forbidden, samples(cli_valid = ["true"], cli_invalid = ["bad"], yaml_valid = ["true"], yaml_invalid = ["bad"]))]
    flag: bool;
}

fn main() {}
