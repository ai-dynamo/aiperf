// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared seconds-to-nanoseconds conversion for timing/scheduling code.

pub fn seconds_to_u64_ns(value: f64) -> anyhow::Result<u64> {
    anyhow::ensure!(
        value.is_finite() && value >= 0.0 && value * 1_000_000_000.0 < i64::MAX as f64,
        "duration must be finite, non-negative, and representable in nanoseconds"
    );
    Ok((value * 1_000_000_000.0).round_ties_even() as u64)
}

pub fn seconds_to_ns(value: f64) -> anyhow::Result<i64> {
    let nanos = seconds_to_u64_ns(value)?;
    i64::try_from(nanos)
        .map_err(|_| anyhow::anyhow!("duration is outside the i64 nanosecond range"))
}
