// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites for agent evaluation.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[cfg(unix)]
use aiperf_eval::oci;
use aiperf_eval::{capture, execution, model, source};
// Only the test-util-gated cross-package suites reach `crate::runs` from here.
#[cfg(feature = "test-util")]
use aiperf_eval::runs;

#[path = "capture/integration.rs"]
mod capture_integration;
#[path = "docker/integration.rs"]
mod docker_integration;
#[path = "execution/integration.rs"]
mod execution_integration;
#[cfg(feature = "kubernetes")]
#[path = "kubernetes/integration.rs"]
mod kubernetes_integration;
#[path = "model/core/integration.rs"]
mod model_core;
#[path = "model/observe/integration.rs"]
mod model_observe;
#[path = "model/provider/integration.rs"]
mod model_provider;
#[path = "model/report/report.rs"]
mod model_report;
#[path = "runs/integration.rs"]
mod runs_integration;
#[path = "source/integration.rs"]
mod source_integration;
// The cross-package verification suites drive the fake container runtime and the
// scheduler's test fixtures, both of which are test-util-only. CI compiles this
// target with `--features test-util`; without it the suites' glob imports resolve
// to nothing, so the module is gated rather than left to fail on missing items.
#[cfg(feature = "test-util")]
#[path = "suite/integration.rs"]
mod suite_integration;
