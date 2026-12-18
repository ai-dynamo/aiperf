// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A list item option validates its YAML value: `validate` is required.

use aiperf_core::canonical_options;

canonical_options! {
    owner = phase;

    #[option(yaml(canonical = "concurrency"), absence = default(clap_default), auto = forbidden)]
    concurrency: u32;
}

fn main() {}
