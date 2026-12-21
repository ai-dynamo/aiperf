// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The pure, I/O-free reconcile logic of the in-cluster AIPerf operator.
//!
//! This module is the dependency-light half of the Python `kopf` operator port
//! (the Python AIPerf operator's `handlers/`). Every function is deterministic, takes
//! its clock and thresholds as parameters, and never touches a Kubernetes
//! client, an HTTP client, or a database. The watch/registry machinery lives
//! in `operator::engine`; the client-bound handlers in this crate build on top of both.
//!
//! Reason strings, message strings, JSON-patch op lists, and refusal
//! conditions are user- and wire-visible contracts: they reproduce the Python
//! spelling exactly. Where Python's dynamic typing would accept a
//! non-canonical JSON shape (a float where a count is declared, a numeric
//! string for a metric), the Rust port treats the value as absent unless the
//! Python code path is documented to coerce it; each module notes the cases.
//!
//! - [`claims`] — RFC 6902 JSON-patch op builders for the completion and
//!   startup-failure claim annotations, plus the claim-freshness predicates.
//! - [`completion_retry`] — the transient-fetch-failure retry gate and the
//!   progress-aware fetch backoff/stagnation math.
//! - [`jobset_failure`] — JobSet failure classification and the scheduling
//!   marker lists.
//! - [`results_flags`] — fetch-result classification, key-artifact
//!   validation and fingerprints, phase-manifest validation, and phase-count
//!   repair.
//! - [`startup_issue`] — `PodStartupIssue` extraction/ordering and the
//!   startup-issue state machine over an injected clock.
//! - [`status_builder`] — the staged `status` overlay builder every AIPerfJob
//!   handler writes through, including the terminal-condition derivation.
//! - [`status_merge`] — staged-status merge and event-patch rebase that
//!   preserve foreign condition types verbatim.
//! - [`timestamp`] — the operator's RFC 3339 timestamp format/parse helpers.

pub mod claims;
pub mod completion_retry;
pub mod jobset_failure;
pub mod results_flags;
pub mod startup_issue;
pub mod status_builder;
pub mod status_merge;
pub mod timestamp;
