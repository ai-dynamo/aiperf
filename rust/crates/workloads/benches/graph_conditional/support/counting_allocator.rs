// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Counting system allocator for the conditional-trace load calibration.
//!
//! The instrument lives in [`aiperf_core::host_probe::test_util`]. The
//! measured region is not confined to the calling thread: prompt-corpus
//! tokenization fans out over rayon (`tokenize_corpus_chunked` and the deferred
//! block-preparation pass), so a thread-local interval would silently miss every
//! worker allocation. This module installs the process-global recorder for this
//! executable, which counts allocations made by any thread in the load.
//!
//! Every load-speed arm uses this recorder, so `allocation_count` means the same
//! thing in all of them and cross-arm receipts are comparable.

use aiperf_core::host_probe::test_util::ProcessGlobalCountingAllocator;

#[global_allocator]
static TEST_ALLOCATOR: ProcessGlobalCountingAllocator = ProcessGlobalCountingAllocator::new();
