// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Eval wire values: trial and repetition identities, task-name safety and
//! selection execution ids, the trial stage vocabulary, retry causes,
//! image identities and image-input provenance, and the external
//! Driver selector and allowance, and the native execution error vocabulary
//! with its producer-classified trial causes.
//!
//! This module hosts the eval vocabulary: the execution-plan and MCP
//! server values, phase policy vocabulary, package and dataset lock values,
//! the eval run request/event/terminal wire documents, task topology,
//! protocol, runtime and custody values, artifact stores and transfer
//! vocabulary, trial records, step identities and results, evidence events,
//! verifier reward/mode values, journal events, and the Harbor import lock
//! values. Behavior that needs I/O or execution authority lives in the
//! execution modules, with one exception: the Unix-only `artifacts` module owns
//! `TrialArtifactStore`, the capability-scoped artifact store — real
//! filesystem I/O (private staging/frozen directories, descriptor-scoped
//! reads and writes, drop cleanup). The capability values it handles
//! (`FrozenArtifact`, the upload/download handles, the frozen manifest) are
//! deserializable descriptors that confer nothing on their own — admission is
//! the store's own membership and capability validation, not construction
//! exclusivity. The non-Unix `artifacts` mirror is fail-closed.

#![deny(missing_docs)]

pub mod agent_stage;
pub mod artifact_capture;
pub mod artifact_transfer;
#[cfg(unix)]
pub mod artifacts;
#[cfg(not(unix))]
#[path = "wire/artifacts_unsupported.rs"]
pub mod artifacts;
pub mod budget;
pub mod dataset;
pub mod dataset_context;
pub mod eval_run;
pub mod evidence;
pub mod executable_dataset;
pub mod execution_error;
pub mod external_agent;
pub mod external_driver;
mod frame_bound;
pub mod fresh_replay;
pub mod image;
pub mod import;
pub mod input;
pub mod journal;
pub mod log_target;
pub mod mcp;
pub mod openlab;
pub mod package;
pub mod plan;
pub mod policy;
pub mod retry;
pub mod step;
pub mod task;
pub mod trial;
pub mod verification_pass;
pub mod verifier;
