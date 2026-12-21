// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The replay vocabulary: what identifies one replayable run, and the
//! instant-stamped facts about its requests that a driver feeds back to the
//! workload's arbitration.
//!
//! A run's decisions (what to send, when, and what to cancel) are a function of
//! its prepared workload, its [`ReplayContext`] and the [`Observation`]s it
//! receives. A [`ReplayTrace`] records the last two, so the same decisions can
//! be reproduced by the `workloads` virtual-time arbitration under any driver and compared between drivers. Two runs are
//! comparable only when their contexts are equal.
//!
//! Every field here is taken from a projection that already carries it across a
//! driver boundary today; each field's documentation names its source. The
//! eight sources are:
//!
//! 1. the agentic lane plan (`aiperf_workloads::agentx::trajectory_snapshot::LaneSnapshot`
//!    carried as `aiperf_workloads::scheduling::agentic_tree::AgenticLanePlan`);
//! 2. the warmup handoff (`aiperf_workloads::agentx::handoff::WarmupHandoff`);
//! 3. the replay-gate seed (`seed_replay_root`/`prepare_replay_gate` in the
//!    agentic replay driver);
//! 4. recorded timing (`recorded_api_time_ns`/`recorded_ttft_ns`, set from graph
//!    node metadata and consumed by the `dry_run` transport);
//! 5. the dispatch projection (`aiperf_request_execution`'s `project_request`,
//!    the single site that strips runtime handles before a transport);
//! 6. the portable prepared input
//!    (`aiperf_engine::phase::precache::RuntimePreparedInputSnapshot`);
//! 7. the hosted preparation inventory (`aiperf_workloads::hosted::PreparationSummary`);
//! 8. the hosted issued-request projection (`schedule_bytes` in the hosted
//!    participant-isolation tests).
//!
//! The observation fields also follow the AISim seam's `Observation`, the
//! richest producer of request facts today. That seam type stays the external
//! boundary representation; the hosted adapter converts it to these types, so
//! nothing on AISim's side names an AIPerf type and no second internal
//! observation type exists.
//!
//! The vocabulary is pure data: it holds no runtime handle, path, transport
//! object or diagnostic, so both `workloads` and `engine` can name it.

use std::collections::BTreeSet;
use std::num::NonZeroU32;

use serde::{Deserialize, Deserializer, Serialize};

use crate::clock::LogicalInstant;
use crate::config::model::DispatchMode;
use crate::digest::artifact_digest::ArtifactDigest;
use crate::model::exchange::measure::error::ErrorKind;
use crate::rng::configured::RuntimeRngBackend;

/// The replay trace format this build writes and reads.
///
/// A trace whose [`ReplayContext::trace_version`] differs is refused at
/// deserialization: its fields would otherwise be read under another
/// version's meanings.
pub const REPLAY_TRACE_VERSION: u32 = 1;

/// The identity of one request a workload issued.
///
/// Owned by `core` so `workloads` and the engine can both name it without
/// either depending on the other. It is the UUID a request carries to
/// its transport (`TransportRequest::uuid`, which the dispatch projection (5)
/// keeps while stripping every runtime handle) and the `id` of the hosted
/// issued-request projection (8). The AISim seam's `RequestId` is its external
/// boundary form; the two convert losslessly through the UUID's bytes.
///
/// How the UUID is minted is the run's [`IdentityPolicy`]. Serialized as the
/// hyphenated UUID text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize)]
#[serde(transparent)]
pub struct RequestId(uuid::Uuid);

impl RequestId {
    /// Name the request that carries `uuid`. This does not mint an identity.
    pub const fn from_uuid(uuid: uuid::Uuid) -> Self {
        Self(uuid)
    }

    /// Return the UUID the request carries.
    pub const fn as_uuid(self) -> uuid::Uuid {
        self.0
    }
}

impl std::fmt::Display for RequestId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.0, f)
    }
}

/// The identity of one replayable run: everything besides the prepared
/// workload's content and the observations that decides what the run sends.
///
/// Two runs are comparable only when their contexts are equal.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayContext {
    /// The trace format version; always [`REPLAY_TRACE_VERSION`] for a trace
    /// this build writes. Deserializing any other version fails.
    #[serde(deserialize_with = "supported_trace_version")]
    pub trace_version: u32,
    /// The prepared workload the run executed: the BLAKE3 identity of its
    /// canonical portable encoding. Source: the portable prepared input (6),
    /// whose encoding is already the vehicle that compares two drivers'
    /// preparation, and which seals the dataset payload, resolved loader and
    /// preparation parameters that the hosted inventory (7) only counts.
    pub workload: ArtifactDigest,
    /// The resolved run seed every decision stream derives from. Source: the
    /// hosted inventory's `Provenance::seed` (7) and the prepared input's
    /// `random_seed` (6); it is also the first field of a coordinate identity.
    /// A seedless run draws operating-system entropy and has no replay context.
    pub seed: u64,
    /// The algorithm the run's random streams are drawn with.
    pub rng: RngPolicy,
    /// How request and session identities are minted.
    pub identity: IdentityPolicy,
    /// The worker topology the run's lanes are laid out over.
    pub topology: Topology,
    /// The admission strategy that orders and places issued work. Source: the
    /// resolved `runtime.dispatch` selector, which decides whether one issuer
    /// draws run-level streams once or each worker draws its own share.
    pub dispatch: DispatchMode,
    /// The instant at which the run's logical clock starts. Source: the instant
    /// the hosted participant starts its clock at, and the origin from which the
    /// lane plan (1) and warmup handoff (2) measure their dispatch offsets
    /// (`next_dispatch_offset_ms`, `origin_ms`).
    pub origin: LogicalInstant,
}

/// Reject a trace written in a format version this build does not read.
fn supported_trace_version<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u32, D::Error> {
    let version = u32::deserialize(deserializer)?;
    if version == REPLAY_TRACE_VERSION {
        Ok(version)
    } else {
        Err(serde::de::Error::custom(format!(
            "replay trace version {version} is not readable by this build, which reads \
             version {REPLAY_TRACE_VERSION}; its fields would be read under another version's \
             meanings"
        )))
    }
}

/// The random-stream algorithm a run draws its decisions from.
///
/// Source: the backend both drivers' decision draws are compared under today
/// (the hosted node-policy chain's cancellation draws from one RNG root). The
/// same seed draws different streams under different backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RngPolicy {
    /// The selected runtime RNG backend.
    pub backend: RuntimeRngBackend,
    /// The backend's stream-algorithm version, independent of the trace format
    /// version. The same backend and seed can draw different streams under
    /// different algorithm versions.
    pub algorithm_version: NonZeroU32,
}

impl RngPolicy {
    /// Record the current stream algorithm of `backend`.
    pub const fn new(backend: RuntimeRngBackend) -> Self {
        Self {
            backend,
            algorithm_version: backend.algorithm_version(),
        }
    }
}

/// How a run mints request and session identities.
///
/// Native runs keep their identity defaults; a parity comparison injects one
/// deterministic policy into both drivers through the replay context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IdentityPolicy {
    /// Coordinate identity, v1 framing: a UUIDv8 of BLAKE3 over the run seed,
    /// phase, template, absolute lane, lane generation, member occurrence,
    /// session position and attempt (the workload coordinate-identity record).
    /// Source: the hosted mint behind the seam's `RequestId`, and the lane
    /// generations the warmup handoff (2) carries across the phase boundary.
    CoordinateV1,
    /// A random UUIDv4 per request and session, the native default. Source: the
    /// identities the warmup handoff (2) records as minted at realization. A
    /// trace recorded under it describes its run but cannot be replayed: a
    /// second run mints different identities, so the recorded observations name
    /// no request of the replay.
    Random,
}

/// The worker topology a run's lanes are laid out over.
///
/// Source: the absolute lane index of the lane plan (1) and warmup handoff (2),
/// which packs a worker index above a local lane, and the worker-group split
/// of the run configuration (`runtime.worker_groups`, `runtime.workers`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Topology {
    /// Distributed worker-group count; one is the single-process path.
    pub worker_groups: NonZeroU32,
    /// Resolved worker count in each group.
    pub workers_per_group: NonZeroU32,
}

/// One instant-stamped fact about a request the workload issued.
///
/// Observations that share an instant are applied in trace order, after the
/// timers due at that instant have fired.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    /// The instant the fact became visible to the client. Source: the seam
    /// observations' `at`, and the instants the recorded timing (4) reproduces
    /// in the `dry_run` transport.
    pub at: LogicalInstant,
    /// The request the fact belongs to.
    pub request: RequestId,
    /// What happened, with its decision-relevant fields.
    pub class: ObservationClass,
}

/// What an [`Observation`] reports, with the fields of that class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ObservationClass {
    /// The serving engine admitted the request. Source: the seam's `Admitted`.
    Admitted {
        /// Prefix tokens the engine reused at this admission.
        reused_tokens: u32,
    },
    /// Client-visible output tokens arrived. Source: the seam's `Token` (one
    /// token each) and the `tokens` count of the issued-request projection (8);
    /// a live streaming chunk can carry several. The first such observation of
    /// a request is its first token.
    Tokens {
        /// Output tokens delivered at this instant; never zero.
        count: NonZeroU32,
    },
    /// The request's single final outcome. Source: the seam's `Terminal` and
    /// the `end` of the issued-request projection (8). A cancellation the
    /// server acknowledges is a terminal with [`TerminalStatus::Canceled`].
    Terminal {
        /// How the request ended.
        status: TerminalStatus,
        /// Prompt tokens the engine reported served from cache; `None` when
        /// not measured, never a zero measurement. Source: the seam's `Usage`.
        cached_tokens: Option<u32>,
        /// Why a rejected or failed request ended, when the producer classified
        /// it; `None` for a completed or canceled request.
        error: Option<ErrorClass>,
    },
}

/// The final outcome of one request.
///
/// Ordered as completed, rejected, canceled, failed, the order of the hosted
/// terminal ledger's per-status counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalStatus {
    /// The request completed.
    Completed,
    /// The serving engine refused the request.
    Rejected,
    /// The request ended by a cancellation AIPerf requested.
    Canceled,
    /// The request failed while executing.
    Failed,
}

/// Why a rejected or failed request ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorClass {
    /// The request exceeds the engine's context window. Source: the seam's
    /// `RejectionCause::ContextOverflow`.
    ContextOverflow,
    /// The engine cannot allocate enough KV-cache capacity. Source: the seam's
    /// `RejectionCause::KvCapacity`.
    KvCapacity,
    /// A live request failure, by the category its record reports. Source: the
    /// request record's `ErrorDetails::kind`.
    Transport(ErrorKind),
}

/// Why a replay trace is not a valid ordered observation history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayTraceValidationError {
    /// An observation predates the logical clock's origin.
    ObservationBeforeOrigin {
        /// Index of the offending observation.
        index: usize,
        /// The offending instant.
        at: LogicalInstant,
        /// The run's logical clock origin.
        origin: LogicalInstant,
    },
    /// Trace order moved backwards on the logical clock.
    ObservationsOutOfOrder {
        /// Index of the offending observation.
        index: usize,
        /// The preceding observation's instant.
        previous_at: LogicalInstant,
        /// The offending instant.
        at: LogicalInstant,
    },
    /// A request has more than one final outcome.
    DuplicateTerminal {
        /// Index of the duplicate terminal.
        index: usize,
        /// The already-terminated request.
        request: RequestId,
    },
    /// A request has another observation after its final outcome.
    ObservationAfterTerminal {
        /// Index of the post-terminal observation.
        index: usize,
        /// The already-terminated request.
        request: RequestId,
    },
    /// A completed or canceled request carries an error.
    UnexpectedTerminalError {
        /// Index of the invalid terminal.
        index: usize,
        /// The terminated request.
        request: RequestId,
        /// The terminal status that requires a null error.
        status: TerminalStatus,
    },
}

impl std::fmt::Display for ReplayTraceValidationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ObservationBeforeOrigin { index, at, origin } => write!(
                formatter,
                "observation {index} at {at} precedes the replay origin {origin}"
            ),
            Self::ObservationsOutOfOrder {
                index,
                previous_at,
                at,
            } => write!(
                formatter,
                "observation {index} at {at} precedes the previous observation at {previous_at}"
            ),
            Self::DuplicateTerminal { index, request } => write!(
                formatter,
                "observation {index} is a duplicate terminal for request {request}"
            ),
            Self::ObservationAfterTerminal { index, request } => write!(
                formatter,
                "observation {index} follows the terminal for request {request}"
            ),
            Self::UnexpectedTerminalError {
                index,
                request,
                status,
            } => write!(
                formatter,
                "observation {index} for request {request} has status {status:?} and a non-null \
                 error; completed and canceled terminals require null errors"
            ),
        }
    }
}

impl std::error::Error for ReplayTraceValidationError {}

/// A versioned record of one run's context and the observations it received,
/// in trace order.
///
/// Replaying the observations under the same context and prepared workload
/// reproduces the run's decisions. Deserialization enforces the same invariants
/// as [`ReplayTrace::validate`].
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(try_from = "ReplayTraceFields")]
pub struct ReplayTrace {
    /// The identity of the recorded run.
    pub context: ReplayContext,
    /// Every observation the run received, in the order it was delivered.
    pub observations: Vec<Observation>,
}

impl ReplayTrace {
    /// Enforce the ordered-history and terminal-outcome invariants.
    ///
    /// Observations must not predate the context origin or move backwards in
    /// trace order. A request has at most one terminal and no later observation;
    /// completed and canceled terminals must carry no error.
    pub fn validate(&self) -> Result<(), ReplayTraceValidationError> {
        let mut previous_at = None;
        let mut terminal_requests = BTreeSet::new();
        for (index, observation) in self.observations.iter().enumerate() {
            if observation.at < self.context.origin {
                return Err(ReplayTraceValidationError::ObservationBeforeOrigin {
                    index,
                    at: observation.at,
                    origin: self.context.origin,
                });
            }
            if let Some(previous_at) = previous_at
                && observation.at < previous_at
            {
                return Err(ReplayTraceValidationError::ObservationsOutOfOrder {
                    index,
                    previous_at,
                    at: observation.at,
                });
            }
            if terminal_requests.contains(&observation.request) {
                return Err(match observation.class {
                    ObservationClass::Terminal { .. } => {
                        ReplayTraceValidationError::DuplicateTerminal {
                            index,
                            request: observation.request,
                        }
                    }
                    _ => ReplayTraceValidationError::ObservationAfterTerminal {
                        index,
                        request: observation.request,
                    },
                });
            }
            if let ObservationClass::Terminal {
                status,
                error: Some(_),
                ..
            } = observation.class
                && matches!(status, TerminalStatus::Completed | TerminalStatus::Canceled)
            {
                return Err(ReplayTraceValidationError::UnexpectedTerminalError {
                    index,
                    request: observation.request,
                    status,
                });
            }
            if matches!(observation.class, ObservationClass::Terminal { .. }) {
                terminal_requests.insert(observation.request);
            }
            previous_at = Some(observation.at);
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReplayTraceFields {
    context: ReplayContext,
    observations: Vec<Observation>,
}

impl TryFrom<ReplayTraceFields> for ReplayTrace {
    type Error = ReplayTraceValidationError;

    fn try_from(fields: ReplayTraceFields) -> Result<Self, Self::Error> {
        let trace = Self {
            context: fields.context,
            observations: fields.observations,
        };
        trace.validate()?;
        Ok(trace)
    }
}
