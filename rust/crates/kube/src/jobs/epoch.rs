// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kubernetes epoch calculation.

use chrono::{DateTime, Utc};
use crc32fast::Hasher;

/// Compute the Kubernetes epoch string for a job.
pub fn kubernetes_epoch(job: &aiperf_core::kubernetes_contracts::AIPerfJob) -> String {
    let timestamp = job
        .metadata
        .extra
        .get("creationTimestamp")
        .and_then(serde_json::Value::as_str);
    let Some(timestamp) = timestamp else {
        return Utc::now().timestamp().to_string();
    };
    let Ok(parsed) = DateTime::parse_from_rfc3339(timestamp) else {
        return Utc::now().timestamp().to_string();
    };
    let seconds = parsed.timestamp();
    let micros = parsed.timestamp_subsec_micros();
    if micros != 0 {
        return format!("{seconds}{micros:06}");
    }
    format!(
        "{seconds}{:06}",
        crc32(
            job.metadata
                .extra
                .get("uid")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .as_bytes()
        ) % 1_000_000
    )
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut hasher = Hasher::new();
    hasher.update(bytes);
    hasher.finalize()
}
