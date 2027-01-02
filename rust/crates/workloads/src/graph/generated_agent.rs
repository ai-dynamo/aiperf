// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic generated coding-agent workload planning.
//!
//! This crate owns the `generated_agent` graph source's pure half: the
//! agent-loadgen schema-5 profile surface and its resolution, the seeded
//! per-tree planner and its plan model, the plan summary and plan-export rows,
//! the harness header dialects, and the codeword token synthesizer.
//!
//! It is a pure planner. It takes profile bytes and returns typed values: it
//! has no HTTP, Tokio, clock or filesystem dependency. Path resolution, the
//! bounded no-follow read and lowering into `GraphTraceProgram`s belong to the
//! graph-source adapter in `aiperf-engine`.
//!
//! Its one process-global input is the `AIPERF_GENERATED_AGENT_*` limit override
//! set in [`limits`], which is read once per process and cached. The defaults
//! sit far above the largest shipped profile, so a legitimate run never meets
//! one; see [`limits`] for why and for the override names.
//!
//! The parity oracle is the reference agent load generator at `ad3949b9`. For the same
//! profile and seed the planned trees, plan summary, harness headers and
//! synthesized token IDs are byte-identical to the oracle's. That fixes the
//! draw order of every random stream, so the planner's sampling is an external
//! contract rather than an implementation detail: see [`plan`].

pub mod contracts;
pub mod distribution;
pub mod error;
pub mod headers;
#[cfg(test)]
use aiperf_test_support::isolation;
pub mod limits;
pub mod model;
pub mod plan;
pub mod profile;
pub mod run_identity;
pub mod summary;
pub mod token_shape;

pub use contracts::{AgentContext, Percentiles, TraceRequest, percentiles};
pub use distribution::UIntDistribution;
pub use error::{Error, Result};
pub use headers::{HeaderDialect, HeaderInput, Headers, is_managed_header, render, stable_uuid};
pub use limits::{Limits, limits};
pub use model::{
    CompactionExpectedEffect, GeneratedCompactionAttempt, GeneratedCompactionOperation,
    GeneratedNode, GeneratedSession, GeneratedToolEvent, PlannedSegment, PlannedTree,
};
pub use plan::{
    ArrivalPlan, PlannedRun, PlannedTruncations, TreePlanner, UnownedWorkerGroup, WARMUP_TREE_BASE,
    WorkerGroupOwnershipKey, worker_group_owns,
};
pub use profile::{
    GENERATOR_SCHEMA_VERSION, GeneratorConfig, Interpolation, RateUnit, ResolvedGeneratorConfig,
    ResolvedLoad,
};
pub use run_identity::{SaltMode, canonical_execution_nonce, parse_execution_nonce};
pub use summary::{ArrivalBucket, ArrivalSummary, PlanSummary, SUMMARY_SAMPLE_TREES};
pub use token_shape::{SafeTokenAlphabet, TokenDictionary};
