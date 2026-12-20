// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Counting system allocator for the remote fetch/cache calibration.
//!
//! The instrument lives in [`aiperf_core::host_probe::test_util`]: that
//! module owns the `GlobalAlloc` implementation and the interval. This module
//! installs the process-global recorder for this executable, because the
//! resolver's cache write runs on Tokio's blocking pool and a thread-local
//! interval would miss those allocations.

use aiperf_core::host_probe::test_util::ProcessGlobalCountingAllocator;

#[global_allocator]
static TEST_ALLOCATOR: ProcessGlobalCountingAllocator = ProcessGlobalCountingAllocator::new();
