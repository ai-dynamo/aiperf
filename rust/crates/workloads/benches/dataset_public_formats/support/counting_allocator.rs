// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Counting system allocator for the public-format load calibration.
//!
//! The instrument lives in [`aiperf_core::host_probe::test_util`]: that
//! module owns the `GlobalAlloc` implementation, both probe scopes, and the
//! recorder that feeds them. This module installs it for this executable, so
//! every allocation receipt is taken through the same allocator and counts are
//! comparable across crates.
//!
//! A binary declares one `#[global_allocator]`, so the recorder feeds both
//! scopes. They stay independent: a thread-local interval still counts only
//! allocations made on its own thread, and a process-global interval counts
//! every thread's. `h_cua_perf` reads and sha256-verifies its trace on a tokio
//! blocking thread, so its measured region needs the process-global scope while
//! every other receipt in this bench stays on the thread-local one.

use aiperf_core::host_probe::test_util::{CountingAllocator, ThreadAndProcess};

#[global_allocator]
static CALIBRATION_ALLOCATOR: CountingAllocator<ThreadAndProcess> = CountingAllocator::new();
