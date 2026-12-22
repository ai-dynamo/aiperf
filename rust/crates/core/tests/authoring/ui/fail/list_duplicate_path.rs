// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::canonical_options;

canonical_options! {
    owner = phase;

    #[option(cli(long = "count", selector = profiling, help = "Count"), path = "one", path = "two", validate = accept, absence = derived(lower), auto = forbidden)]
    count: u64;
}

fn main() {}
