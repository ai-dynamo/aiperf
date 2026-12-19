// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Counting system allocator for the end-to-end dataset load calibration.
//!
//! The instrument lives in [`aiperf_core::host_probe::test_util`]: that
//! module owns the `GlobalAlloc` implementation and the interval. This module
//! installs the process-global recorder for this executable, because trace
//! composition fans prompt generation out over the rayon pool and a
//! thread-local interval would miss every worker allocation.

use aiperf_core::host_probe::test_util::ProcessGlobalCountingAllocator;

#[global_allocator]
static TEST_ALLOCATOR: ProcessGlobalCountingAllocator = ProcessGlobalCountingAllocator::new();
