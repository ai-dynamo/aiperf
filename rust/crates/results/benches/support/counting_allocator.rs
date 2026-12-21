// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Counting system allocator shared by the results benches and the library
//! unit-test binary.
//!
//! The instrument lives in [`aiperf_core::host_probe::test_util`]: that
//! module owns the `GlobalAlloc` implementation and the thread-local interval.
//! This module installs it for this executable, so every allocation receipt is
//! taken through the same allocator and counts are comparable across crates.

use aiperf_core::host_probe::test_util::ThreadLocalCountingAllocator;

#[global_allocator]
static TEST_ALLOCATOR: ThreadLocalCountingAllocator = ThreadLocalCountingAllocator::new();
