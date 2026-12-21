// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Process-global counting allocator for the revision-shard calibration.
//!
//! The measured loads fan downloads out over Tokio tasks (Site B) or scoped
//! OS threads (Site A), so thread-local intervals miss their allocations. The instrument is
//! owned by [`aiperf_core::host_probe::test_util`]; this module only
//! installs its process-global recorder for this executable.

use aiperf_core::host_probe::test_util::ProcessGlobalCountingAllocator;

#[global_allocator]
static REVISION_SHARD_ALLOCATOR: ProcessGlobalCountingAllocator =
    ProcessGlobalCountingAllocator::new();
