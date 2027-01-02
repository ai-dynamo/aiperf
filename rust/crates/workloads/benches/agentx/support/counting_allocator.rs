// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Counting system allocator for the AgentX load calibration.
//!
//! The instrument lives in [`aiperf_core::host_probe::test_util`]. The
//! measured region fans out to the rayon pool (`convert_traces_parallel`), so
//! this uses the process-global recorder: a thread-local interval would count
//! only the calling thread and silently miss worker allocations. This module
//! installs it for this executable, so every allocation receipt is taken through
//! the same allocator and counts are comparable across crates.

use aiperf_core::host_probe::test_util::ProcessGlobalCountingAllocator;

#[global_allocator]
static TEST_ALLOCATOR: ProcessGlobalCountingAllocator = ProcessGlobalCountingAllocator::new();
