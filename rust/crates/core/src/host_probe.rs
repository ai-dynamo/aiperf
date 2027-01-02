// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host and process probe vocabulary.
//!
//! This module supplies shared host and process measurement primitives:
//!
//! - [`cpu`] — positive CPU quantities without globally quantizing fractions.
//! - [`memory_footprint`] — retained-structure accounting, distinct from OS
//!   residency and allocator overhead.
//! - [`process_memory`] — bounded Linux process-memory snapshots with
//!   proportional shared-page accounting.
//! - [`host_memory`] — whole-host memory facts from `/proc/meminfo`.
//! - [`memory_headroom`] — memory this process can still use before the host's
//!   available memory or a bounding cgroup v1/v2 limit.
//! - [`hostname`] — this host's own name, as the operating system reports it.
//! - [`process`] — the child-process signal setup every spawner applies so a
//!   child inherits the command host's cancellation contract.
//! - [`allocation_probe`] — allocation accounting for deterministic unit-test
//!   and benchmark probes, with a thread-local and a process-global interval.
//! - `host_contention` — host-contention evidence for wall-clock test and
//!   bench gates; compiled only under `test` or the `test-util`
//!   feature.
//!
//! The module is self-contained: it uses no other `aiperf-core` module, and
//! consumers import it as `aiperf_core::host_probe`. Reading `/proc` and the
//! process table is real I/O, and that is the point of the module.

pub mod allocation_probe;
pub mod cpu;
#[cfg(any(test, feature = "test-util"))]
pub mod host_contention;
pub mod host_memory;
pub mod hostname;
pub mod memory_footprint;
pub mod memory_headroom;
pub mod process;
pub mod process_memory;
/// The counting global allocator for allocation-receipt benchmarks, behind the
/// `test-util` feature.
#[cfg(feature = "test-util")]
pub mod test_util;
