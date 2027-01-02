// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native detached eval deployment: role composition and the public-results data plane.
//!
//! Deployment owns independently launched controller/engine and results roles
//! within the native kube composition layer.
//!
//! This module composes the detached controller and engine roles.
//! - [`contracts`] owns the strict `AIPerfEval` deployment and receipt contracts.
//! - [`results`] owns the public-only results data plane.

#[cfg(feature = "eval-kubernetes")]
pub mod authority;
#[cfg(all(feature = "eval-kubernetes", target_os = "linux"))]
pub mod authority_client;
pub mod contracts;
#[cfg(all(feature = "eval-kubernetes", target_os = "linux"))]
pub mod credentials;
#[cfg(all(feature = "eval-kubernetes", target_os = "linux"))]
pub mod engine;
#[cfg(feature = "eval-kubernetes")]
pub mod materialize;
#[cfg(all(feature = "eval-kubernetes", target_os = "linux"))]
pub mod observe_bridge;
#[cfg(all(feature = "eval-kubernetes", target_os = "linux"))]
pub mod pause;
#[cfg(all(feature = "eval-kubernetes", target_os = "linux"))]
pub mod process;
#[cfg(all(feature = "eval-kubernetes", target_os = "linux"))]
pub mod receipts;
#[cfg(all(feature = "eval-kubernetes", target_os = "linux"))]
pub mod registry_credentials;
pub mod results;
#[cfg(all(feature = "eval-kubernetes", target_os = "linux"))]
pub mod roles;
#[cfg(all(feature = "eval-kubernetes", target_os = "linux"))]
mod seal_store;
#[cfg(all(feature = "eval-kubernetes", target_os = "linux"))]
pub mod seals;
#[cfg(all(feature = "eval-kubernetes", target_os = "linux"))]
pub mod supervisor;
#[cfg(all(feature = "eval-kubernetes", target_os = "linux"))]
pub mod task_environment;
#[cfg(all(feature = "eval-kubernetes", target_os = "linux"))]
pub mod terminal;
#[cfg(feature = "eval-kubernetes")]
pub mod validation;

#[cfg(all(test, feature = "eval-kubernetes", target_os = "linux"))]
use aiperf_core::clock::test_util::frozen_clock;

#[cfg(all(test, feature = "eval-kubernetes", target_os = "linux"))]
use aiperf_test_support::isolation;
