// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One canonical option declaring the same section twice must fail to compile:
//! duplicate `cli(...)`/`yaml(...)`/`samples(...)` sections and duplicate
//! `absence`/`validate`/`auto` policies never silently last-win.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        cli(long = "request-timeout-seconds", help = "first spelling"),
        cli(long = "other-timeout-seconds", help = "second spelling"),
        yaml(canonical = "timeout"),
        absence = default(default_timeout_seconds),
        validate = validate_timeout_seconds,
        auto = forbidden,
        samples(
            cli_valid = ["5"],
            cli_invalid = ["0"],
            yaml_valid = ["30"],
            yaml_invalid = ["-1"],
        ),
    )]
    timeout_seconds: f64;
}

fn main() {}
