// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites for the operator pre-flight checker (`aiperf_kube::operator::handlers`): the client-bound
//! checks against a scripted in-process apiserver, and the full
//! `run_preflight` report contract.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[path = "support/fixture.rs"]
mod fixture;
#[path = "support/mock_apiserver.rs"]
mod mock_apiserver;

#[path = "preflight/checks.rs"]
mod checks;
#[path = "preflight/run_all.rs"]
mod run_all;
