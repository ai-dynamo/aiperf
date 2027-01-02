// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Eval runs: the lifecycle of one eval run plus its records.
//!
//! `trial` owns one bound task's provision → Agent → quiesce → freeze → verify
//! → close lifecycle; `run` and `external_agent` drive a single trial;
//! `run_plan` owns the run-directory contract; `scheduler` plans, journals and
//! admits the suite behind `aiperf eval run`, `resume` and `regrade`;
//! `preflight` admits endpoints and credentials; `replay` binds an existing run
//! directory as a replay source.
//!
//! The record side is `reporting` (the Protected run-directory reader and the
//! report/comparison writers), `export` (Harbor and ATIF projections plus the
//! Hub upload sweep), `evidence` (the permissioned evidence contract) and
//! `inspect` (seal verification and deterministic trajectory views).
//!
//! Runs combines lifecycle with records rather than manufacturing a crate per
//! phase; the module boundaries above are the phase and record boundaries.

// Genuine prepared-Oracle effects and their descriptive-byte tampering
// controls, shared by the trial, eligibility and reporting-reader tests. The
// fixture names eval items as `crate::runs::trial::...` and
// `crate::execution::...`, so it belongs to this crate: `aiperf-test-support`
// holds no AIPerf types. The suites import it as
// `crate::runs::prepared_oracle_program`.
#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test-only code that clippy does not treat as test code"
)]
pub(crate) mod prepared_oracle_program;

pub mod evidence;
pub mod export;
pub mod external_agent;
pub mod inspect;
pub mod journal;
pub mod preflight;
pub mod replay;
pub mod reporting;
pub mod run;
pub mod run_plan;
pub mod scheduler;
pub mod trial;
