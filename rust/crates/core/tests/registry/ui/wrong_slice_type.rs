// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[linkme::distributed_slice]
static COUNTS: [u32];

aiperf_core::register! {
    slice: COUNTS,
    ty: &'static str,
    value: "not a count",
}

fn main() {}
