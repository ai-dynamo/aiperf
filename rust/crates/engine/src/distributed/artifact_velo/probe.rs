// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Timing-free access to the actual authenticated Velo artifact stream.

use super::*;

/// Ship through the production bounded compressor and authenticated streaming path.
pub async fn ship_worker_group_artifacts_velo(
    velo: &Arc<Velo>,
    controller: &PeerInfo,
    worker_group_id: u32,
    guard: &Arc<AdmittedSessionGuard>,
    worker_group_dir: &Path,
    relatives: &[String],
) -> Result<()> {
    super::ship_worker_group_artifacts_velo(
        velo,
        controller,
        worker_group_id,
        guard,
        worker_group_dir,
        relatives,
    )
    .await
}
