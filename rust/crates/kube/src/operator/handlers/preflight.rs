// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The in-cluster operator's Kubernetes pre-flight checker.
//!
//! Ports the Python AIPerf operator's `preflight/`: the tiered cluster-readiness
//! checks an AIPerfJob create runs before initial resource creation and again
//! during restart re-admission. Tier 1 (Kubernetes version, JobSet CRD) and
//! tier 2 (RBAC) are blocking and sequential; the remaining seventeen checks run
//! concurrently. Everything runs under one total timeout budget driven by the
//! injected [`Clock`] — never `tokio::time` — so tests simulate it.
//!
//! Check names, status strings, messages, and hints are user-visible
//! contracts: the create handler renders them into the AIPerfJob's
//! `PreflightPassed` / `PreflightHasWarnings` conditions and the
//! `preflight_*` events, and `kubectl describe` shows them verbatim. Strings
//! reproduce the Python spelling except where the typed port documents a
//! deviation, including native idempotent restart accounting and its
//! categorized uncertainty warnings, CPython error-render text inside
//! embedded `{e}` messages, `BTreeMap` label ordering in the nodeSelector
//! message, and the unreachable "no memory estimate supplied" branch.
//!
//! - [`models`] — the `CheckResult` / `CheckStatus` / [`PreflightReport`]
//!   contract.
//! - [`checker`] — the tiered [`OperatorPreflightChecker`], the
//!   [`PreflightRequest`] input contract, and [`run_preflight`].
//! - [`error`] — [`PreflightError`] and the transient/permanent
//!   classification.
//! - [`tier1`] — the blocking cluster-compatibility and RBAC checks.
//! - [`infra`] — JobSet controller, service account, DNS, network policies,
//!   Kueue, and Pod Security Admission checks.
//! - [`resources`] — node capacity, node-selector, per-node schedulability,
//!   ResourceQuota, memory-estimation, and toleration checks.
//! - [`workload`] — secrets, image-reference, ConfigMap-size, and API-server
//!   dry-run checks.
//! - [`remote_datasets`] — typed-run source inspection, credential-free probes,
//!   URL expiry, and exact rendered-controller credential evidence.
//! - [`capacity`] — running-pod request accounting.
//! - `quota_accounting` — incumbent ownership and idempotent quota deductions.
//! - [`utils`] — the SelfSubjectAccessReview probe and the image-reference
//!   parser.
//!
//! [`Clock`]: aiperf_core::clock::Clock

pub mod capacity;
pub mod checker;
pub mod error;
pub mod infra;
pub mod models;
pub(crate) mod quota_accounting;
pub mod remote_datasets;
pub mod resources;
pub mod tier1;
pub mod utils;
pub mod workload;

pub use checker::{OperatorPreflightChecker, PreflightRequest, run_preflight};
pub use error::{PreflightError, is_transient};
pub use models::{CheckResult, CheckStatus, PreflightReport};
