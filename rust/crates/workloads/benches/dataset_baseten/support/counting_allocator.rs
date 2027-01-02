// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Counting system allocator for the Baseten load calibration.
//!
//! The instrument lives in [`aiperf_core::host_probe::test_util`]: that
//! module owns the `GlobalAlloc` implementation and both probe scopes. This
//! module installs the recorder that feeds both for this executable.
//!
//! The measured region is `LoaderRegistry::build_dataset`, which runs
//! `BasetenTraceComposer::compose`. The composer counts corpus pieces on the
//! rayon pool (`aiperf_workloads::dataset::loaders::compose`, `par_iter`), so the
//! allocation receipt is taken in the **process-global** scope. A thread-local
//! interval on the measuring thread would see only that thread's share and
//! report it as the whole load. The recorder still feeds the thread-local scope
//! too, so `--self-test` can show the difference on the same span instead of
//! asserting it.

use aiperf_core::host_probe::test_util::{CountingAllocator, ThreadAndProcess};

#[global_allocator]
static TEST_ALLOCATOR: CountingAllocator<ThreadAndProcess> = CountingAllocator::new();
