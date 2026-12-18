// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::canonical_options;

canonical_options! {
    owner = phase;

    #[option(yaml(canonical = "count"), validate = accept, absence = derived(lower), auto = forbidden)]
    count: u64;
    #[option(yaml(canonical = "count"), validate = accept, absence = derived(lower), auto = forbidden)]
    other: u64;
}

fn main() {}
