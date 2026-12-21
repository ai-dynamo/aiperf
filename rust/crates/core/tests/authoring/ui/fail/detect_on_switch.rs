// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `switch` CLI surface authors no value token (the valueless flag cannot
//! spell `auto`), so a `detect` auto policy on one must fail closed at
//! declaration time regardless of owner.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        cli(
            long = "gpu-telemetry",
            help = "Enable GPU telemetry collection",
            shape = "switch"
        ),
        absence = default(default_gpu_telemetry),
        validate = accept_any_authored_value,
        auto = detect("gpu_telemetry_enabled"),
        samples(),
    )]
    gpu_telemetry: bool;
}

fn main() {}
