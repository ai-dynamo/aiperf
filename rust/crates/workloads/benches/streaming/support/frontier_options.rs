// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure input validation shared by the frontier benchmark and its integration tests.

/// Parse all opt-in live-session counts before any benchmark case runs.
pub fn session_counts(raw: Option<&str>) -> Result<Vec<usize>, &'static str> {
    let Some(raw) = raw else {
        return Ok(Vec::new());
    };
    raw.split(',')
        .map(|field| {
            field
                .trim()
                .parse::<usize>()
                .ok()
                .filter(|count| *count > 0)
                .ok_or("every session count must be a positive integer")
        })
        .collect()
}
