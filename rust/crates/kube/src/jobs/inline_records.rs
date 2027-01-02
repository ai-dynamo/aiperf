// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inline records publication validation.

pub(super) mod bridge;
pub(super) mod refusal;

use aiperf_core::kubernetes_contracts::inline_records::InlineRecords;
use aiperf_workloads::resolve::options::config::template::SecretSnapshot;
use anyhow::Result;

use crate::jobs::credential_transport::independently_injected_header_paths;

/// Validate inline records publication.
pub fn validate_inline_records_publication(
    run: &aiperf_core::config::model::BenchmarkRun,
    carrier: &InlineRecords,
    pod_template: Option<&serde_json::Value>,
) -> Result<()> {
    let inventory = SecretSnapshot::capture().inventory();
    let paths = independently_injected_header_paths(run, pod_template)?;
    let (projection, _) = aiperf_core::protocol::controller::join::projection::SecretFreeRun::extract_platform_with_inventory(run, &inventory, &paths)
            .map_err(|_| anyhow::anyhow!("inline records publication credential classification refused"))?;
    anyhow::ensure!(
        !projection.secret_slots().iter().any(|slot| {
            slot.path() == "/cfg/datasets/0/records"
                || slot.path().starts_with("/cfg/datasets/0/records/")
        }) && !inventory.contains_text(carrier.entry().json()),
        "inline records publication requires unsupported independently delivered record credential slots"
    );
    Ok(())
}
