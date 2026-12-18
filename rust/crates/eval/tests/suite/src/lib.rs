// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cross-crate eval verification suites.
//!
//! The eval scheduler, reporting and export packages each own their own unit
//! and integration tests. A test that reads a run directory back through a
//! *second* eval package spans more than one owner, so it lives here instead:
//! this test-only package reaches the eval packages it verifies through dev
//! edges only, and nothing depends on it. Moving these tests into
//! `eval-scheduler` would close a cycle: `eval-scheduler` tests reaching
//! `eval-reporting` or `eval-export` would run against crates that already
//! depend on the scheduler.
//!
//! There is no library surface; the suites are the package.
