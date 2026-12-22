// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Portable snapshots of runtime-owned prepared workload inputs.
//!
//! Dataset and graph payloads remain encoded by their lower-level owners. This
//! module records only the runtime policy needed to publish those restored
//! inputs through a fresh process. Endpoint tables, transports, evaluator
//! instances, cancellation state, and warmup handoff carriers are never
//! serialized.

use std::path::PathBuf;
use std::sync::Arc;

use aiperf_core::model::graph::PreparedGraphInputSnapshot;
use aiperf_workloads::dataset::PreparedDatasetSnapshot;
use serde::{Deserialize, Serialize};

use aiperf_workloads::input::dataset_input::PreparedDatasetInput;
use aiperf_workloads::precache::tokenizer_identity_json;
use {
    crate::phase::execute::plan::NativeDatasetPlan,
    crate::phase::execute::plan::NativeStaticAccuracyPlan,
    crate::phase::execute::plan::NativeWorkloadPlan,
    crate::phase::execute::plan::StaticAccuracyEvaluatorFactory,
    crate::phase::execute::plan::StaticAccuracyEvaluatorProcessSpec,
    aiperf_workloads::plan::CanonicalWorkloadKind, aiperf_workloads::plan::GraphDatasetPlan,
};
use {
    aiperf_workloads::graph::tstar::TStarWindow,
    aiperf_workloads::input::graph_input::CacheBustTarget,
};
use {
    aiperf_workloads::scheduling::agentic_tree::AgenticLanePlan,
    aiperf_workloads::scheduling::agentic_tree::TreeSpec,
    aiperf_workloads::scheduling::agentic_tree::empty_warmup_handoff_carrier,
    aiperf_workloads::scheduling::agentic_tree::validate_agentic_plan,
};

const MAGIC: &[u8; 8] = b"AIPRI\0\0\0";
const FORMAT_VERSION: u32 = 6;
// Shared source windows with explicit server-authored versus client-tokenized counts.
const AGENTIC_SOURCE_PROGRAM_VERSION: u32 = 5;
const DIGEST_BYTES: usize = 32;
const HEADER_BYTES: usize = MAGIC.len() + 4 + 8 + 8;

/// Limits applied before allocating while decoding a runtime prepared-input snapshot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RuntimePreparedInputSnapshotLimits {
    /// Largest accepted complete snapshot, including its BLAKE3 footer.
    pub max_snapshot_bytes: usize,
    /// Largest accepted JSON descriptor.
    pub max_descriptor_bytes: usize,
    /// Largest accepted lower-layer payload.
    pub max_payload_bytes: usize,
}

impl Default for RuntimePreparedInputSnapshotLimits {
    fn default() -> Self {
        Self {
            max_snapshot_bytes: usize::MAX,
            max_descriptor_bytes: usize::MAX,
            max_payload_bytes: usize::MAX,
        }
    }
}

/// Failure while capturing, validating, or restoring a prepared workload input.
#[derive(Debug, thiserror::Error)]
pub enum RuntimePreparedInputSnapshotError {
    /// The scheduled dataset snapshot is invalid.
    #[error("prepared dataset snapshot: {0}")]
    Dataset(#[from] aiperf_workloads::dataset::DatasetError),
    /// The graph snapshot is invalid.
    #[error("prepared graph snapshot: {0}")]
    Graph(#[from] aiperf_core::model::graph::snapshot::PreparedGraphInputSnapshotError),
    /// The strict runtime descriptor is invalid.
    #[error("prepared runtime descriptor: {0}")]
    Descriptor(#[from] serde_json::Error),
    /// The outer snapshot framing or semantic contract is invalid.
    #[error("invalid runtime prepared-input snapshot: {0}")]
    Invalid(String),
    /// A well-formed corpus was prepared for a different preparation request
    /// than the one this run expects. The artifact is not corrupt; its recorded
    /// preparation-request fingerprint differs from this run's, so restoring it
    /// would execute the wrong corpus.
    ///
    /// The message reports both fingerprints and never claims which authored
    /// setting changed: the fingerprint is a one-way digest, so a differing
    /// setting cannot be named from it. Naming a setting here would be a guess,
    /// and a wrong guess is worse than none.
    #[error(
        "prepared corpus does not match this run's preparation request: {kind} corpus preparation \
         request mismatch (archive recorded {recorded}, this run expects {expected}; the archive \
         was prepared for a different authored configuration or by a different AIPerf version — \
         regenerate it with the current binary and the same authored configuration)"
    )]
    RequestMismatch {
        /// Which corpus arm refused the restore.
        kind: &'static str,
        /// Fingerprint recorded in the artifact, lowercase hex.
        recorded: String,
        /// Fingerprint this run computed, lowercase hex.
        expected: String,
    },
}

type Result<T> = std::result::Result<T, RuntimePreparedInputSnapshotError>;

/// Lowercase hex rendering of a recorded preparation-request fingerprint.
///
/// `None` means the archive records no request binding; it is reported as
/// absent rather than rendered as a zero digest, which could be mistaken for a
/// real fingerprint.
fn request_fingerprint_hex(fingerprint: Option<[u8; 32]>) -> String {
    match fingerprint {
        Some(bytes) => blake3::Hash::from_bytes(bytes).to_hex().to_string(),
        None => "<absent>".to_owned(),
    }
}

/// One opaque, versioned cross-process snapshot of a canonical prepared input.
#[derive(Clone, Debug, PartialEq)]
pub struct RuntimePreparedInputSnapshot {
    descriptor: SnapshotDescriptor,
    payload: Vec<u8>,
}

/// Loader provenance for the opt-in distributed corpus contract. The enclosing
/// scheduled descriptor carries the complete resolved execution metadata and
/// seals it together with the dataset payload under the snapshot digest.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct ResolvedLoaderMetadata {
    version: u32,
    #[serde(deserialize_with = "Option::deserialize")]
    detected_input_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    graph_request: Option<[u8; 32]>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "workload_kind", rename_all = "snake_case", deny_unknown_fields)]
enum SnapshotDescriptor {
    Scheduled {
        random_seed: Option<u64>,
        default_output_tokens: usize,
        skip_inputs_json: bool,
        /// Redacted remote source identity and downloaded-file provenance.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        remote_provenance: Option<serde_json::Map<String, serde_json::Value>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resolved_loader: Option<ResolvedLoaderMetadata>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_bust_target: Option<aiperf_core::model::exchange::cache_bust::CacheBustTarget>,
        /// Media-UUID suffix policy; absent in older archives means disabled.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        cache_bust_media_uuids: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        agentic_cache_bust_target:
            Option<aiperf_core::model::exchange::cache_bust::CacheBustTarget>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        agentic_source_program_version: Option<u32>,
        agentic_trees: Vec<TreeSpec>,
        #[serde(default, skip_serializing_if = "AgenticLanePlan::is_empty")]
        agentic_lanes: AgenticLanePlan,
        /// End a multi-turn conversation when a turn is truncated at the
        /// output-token cap. Absent in an archive written before the option
        /// existed, which resolves to off exactly as its run did.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        end_conversation_on_truncation: bool,
    },
    Graph {
        /// Redacted remote source identity and downloaded-file provenance.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        remote_provenance: Option<serde_json::Map<String, serde_json::Value>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resolved_loader: Option<ResolvedLoaderMetadata>,
        random_seed: Option<u64>,
        default_output_tokens: usize,
        /// Whether the resolved dataset output fallback binds the request body
        /// for nodes without an authored limit. Absent in an archive written
        /// before the field existed, which restores to no binding exactly as
        /// its run behaved.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        bind_default_output_tokens: bool,
        allow_dataset_wrap: bool,
        t_star_window: TStarWindow,
        cache_bust_target: CacheBustTarget,
        /// Media-UUID suffix policy; absent in older archives means disabled.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        cache_bust_media_uuids: bool,
        /// Verbatim conversation system prompt carried into every graph
        /// request. Absent in an archive written before the field existed,
        /// which restores to no prompt exactly as its run did.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system_prompt: Option<String>,
        ignore_trace_delays: bool,
        system_idle_gap_cap_seconds: Option<f64>,
        /// Runtime per-tree profiling idle cap, without dataset time rewriting.
        trace_idle_gap_cap_seconds: Option<f64>,
        replay_resume: bool,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        plan_fidelity_gate: bool,
    },
    StaticAccuracy {
        benchmark: String,
        tasks: Option<Vec<String>>,
        n_shots: Option<usize>,
        enable_cot: Option<bool>,
        grader: Option<String>,
        system_prompt: Option<String>,
        verbose: bool,
        python_executable: PathBuf,
        worker_module: String,
    },
    #[cfg(feature = "streaming")]
    ShadowReplay { stream_id: String },
}

impl RuntimePreparedInputSnapshot {
    /// Current strict runtime prepared-input snapshot format version.
    pub const FORMAT_VERSION: u32 = FORMAT_VERSION;

    /// Capture one finite streaming input as sealed canonical decoder output.
    #[cfg(feature = "streaming")]
    pub fn from_streaming(
        stream_id: &str,
        snapshot: &aiperf_workloads::streaming::snapshot::PreparedStreamingSnapshot,
    ) -> Result<Self> {
        if stream_id.trim().is_empty() {
            return Err(invalid("streaming archive requires a selected stream id"));
        }
        let prepared = Self {
            descriptor: SnapshotDescriptor::ShadowReplay {
                stream_id: stream_id.to_owned(),
            },
            payload: snapshot
                .encode()
                .map_err(|error| invalid(error.to_string()))?,
        };
        prepared.validate_semantics()?;
        Ok(prepared)
    }

    /// Decode the selected, fully sealed streaming plan without source I/O.
    #[cfg(feature = "streaming")]
    pub fn restore_streaming(
        &self,
        stream_id: &str,
    ) -> Result<aiperf_workloads::streaming::snapshot::PreparedStreamingSnapshot> {
        match &self.descriptor {
            SnapshotDescriptor::ShadowReplay {
                stream_id: selected,
            } if selected == stream_id => {
                aiperf_workloads::streaming::snapshot::PreparedStreamingSnapshot::decode(
                    &self.payload,
                )
                .map_err(|error| invalid(error.to_string()))
            }
            _ => Err(invalid(
                "archive does not hold the selected streaming input",
            )),
        }
    }

    /// Capture only the source-derived data from a fully lowered canonical plan.
    pub fn from_plan(plan: &NativeWorkloadPlan) -> Result<Self> {
        Self::from_dataset_plan(&plan.dataset)
    }

    /// Capture one canonical dataset plan without serializing runtime bindings.
    pub fn from_dataset_plan(plan: &NativeDatasetPlan) -> Result<Self> {
        let (descriptor, payload) = match plan {
            NativeDatasetPlan::PreparedLinear(input) => {
                let payload =
                    PreparedDatasetSnapshot::from_dataset(input.dataset.as_ref())?.encode()?;
                (
                    SnapshotDescriptor::Scheduled {
                        random_seed: input.random_seed,
                        default_output_tokens: input.default_output_tokens,
                        skip_inputs_json: input.skip_inputs_json,
                        remote_provenance: input.remote_provenance.clone(),
                        resolved_loader: None,
                        cache_bust_target: input.cache_bust_target,
                        cache_bust_media_uuids: input.cache_bust_media_uuids,
                        agentic_cache_bust_target: input.agentic_cache_bust_target,
                        agentic_source_program_version: input
                            .agentic_cache_bust_target
                            .map(|_| AGENTIC_SOURCE_PROGRAM_VERSION),
                        agentic_trees: input.agentic_trees.as_ref().clone(),
                        agentic_lanes: input.agentic_lanes.as_ref().clone(),
                        end_conversation_on_truncation: input.end_conversation_on_truncation,
                    },
                    payload,
                )
            }
            NativeDatasetPlan::Graph(input) => {
                // A snapshot carries only the immutable bundle; trees a lazy
                // source would plan later into its catalog cannot be captured.
                if input.catalog.is_some() {
                    return Err(invalid("a lazily planned graph input cannot be precached"));
                }
                // Nor does it carry a graph loop plan: a restored loop run
                // would replay as an ordinary graph run under the loop
                // scenario's label.
                if input.loop_plan.is_some() {
                    return Err(invalid(
                        "a graph loop plan cannot be precached; the snapshot carries only the \
                         immutable bundle and a restore would lose the loop",
                    ));
                }
                validate_optional_finite(
                    input.system_idle_gap_cap_seconds,
                    "graph system idle-gap cap",
                )?;
                validate_optional_finite(
                    input.trace_idle_gap_cap_seconds,
                    "graph trace idle-gap cap",
                )?;
                let payload =
                    PreparedGraphInputSnapshot::from_bundle(input.input.as_ref())?.encode()?;
                (
                    SnapshotDescriptor::Graph {
                        remote_provenance: input.remote_provenance.clone(),
                        resolved_loader: None,
                        random_seed: input.random_seed,
                        default_output_tokens: input.default_output_tokens,
                        bind_default_output_tokens: input.bind_default_output_tokens,
                        allow_dataset_wrap: input.allow_dataset_wrap,
                        t_star_window: input.t_star_window,
                        cache_bust_target: input.cache_bust_target,
                        cache_bust_media_uuids: input.cache_bust_media_uuids,
                        system_prompt: input.system_prompt.clone(),
                        ignore_trace_delays: input.ignore_trace_delays,
                        system_idle_gap_cap_seconds: input.system_idle_gap_cap_seconds,
                        trace_idle_gap_cap_seconds: input.trace_idle_gap_cap_seconds,
                        replay_resume: input.replay_resume,
                        plan_fidelity_gate: input.plan_fidelity_gate,
                    },
                    payload,
                )
            }
            NativeDatasetPlan::Agent(_) => {
                return Err(invalid(
                    "agent task plans are live session load, not cacheable prepared input",
                ));
            }
            NativeDatasetPlan::StaticAccuracy(plan) => {
                let prepared = plan.prepared.as_ref().ok_or_else(|| {
                    invalid("static accuracy requires fully materialized grading truth")
                })?;
                (
                    SnapshotDescriptor::StaticAccuracy {
                        benchmark: plan.benchmark.clone(),
                        tasks: plan.tasks.clone(),
                        n_shots: plan.n_shots,
                        enable_cot: plan.enable_cot,
                        grader: plan.grader.clone(),
                        system_prompt: plan.system_prompt.clone(),
                        verbose: plan.verbose,
                        python_executable: plan.process.python_executable.clone(),
                        worker_module: plan.process.worker_module.clone(),
                    },
                    serde_json::to_vec(prepared.as_ref())?,
                )
            }
        };
        let snapshot = Self {
            descriptor,
            payload,
        };
        snapshot.validate_semantics()?;
        Ok(snapshot)
    }

    /// Return the canonical workload kind represented by this snapshot.
    #[must_use]
    pub fn kind(&self) -> CanonicalWorkloadKind {
        match &self.descriptor {
            SnapshotDescriptor::Scheduled { .. } => CanonicalWorkloadKind::Scheduled,
            SnapshotDescriptor::Graph { .. } => CanonicalWorkloadKind::Graph,
            SnapshotDescriptor::StaticAccuracy { .. } => CanonicalWorkloadKind::StaticAccuracy,
            #[cfg(feature = "streaming")]
            SnapshotDescriptor::ShadowReplay { .. } => CanonicalWorkloadKind::ShadowReplay,
        }
    }

    /// Resolved loader format sealed by the prepared corpus producer.
    #[must_use]
    pub fn resolved_input_format(&self) -> Option<&str> {
        let metadata = match &self.descriptor {
            SnapshotDescriptor::Scheduled {
                resolved_loader, ..
            }
            | SnapshotDescriptor::Graph {
                resolved_loader, ..
            } => resolved_loader,
            _ => return None,
        };
        metadata
            .as_ref()
            .and_then(|metadata| metadata.detected_input_format.as_deref())
    }

    /// Remote source evidence from this decoded snapshot's integrity-checked
    /// descriptor, never from a second archive read or external request metadata.
    pub fn remote_provenance(&self) -> Option<&serde_json::Map<String, serde_json::Value>> {
        match &self.descriptor {
            SnapshotDescriptor::Scheduled {
                remote_provenance, ..
            }
            | SnapshotDescriptor::Graph {
                remote_provenance, ..
            } => remote_provenance.as_ref(),
            _ => None,
        }
    }

    /// Encode with the default compatibility limits.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_with_limits(RuntimePreparedInputSnapshotLimits::default())
    }

    /// Encode while enforcing explicit descriptor, payload, and total limits.
    pub fn encode_with_limits(
        &self,
        limits: RuntimePreparedInputSnapshotLimits,
    ) -> Result<Vec<u8>> {
        self.validate_semantics()?;
        let mut descriptor = serde_json::to_value(&self.descriptor)?;
        // Corpus records are complete resolved execution contracts. Ordinary
        // cache archives keep their omission/default compatibility.
        match &self.descriptor {
            SnapshotDescriptor::Scheduled {
                resolved_loader: Some(_),
                cache_bust_target,
                cache_bust_media_uuids,
                agentic_cache_bust_target,
                agentic_source_program_version,
                agentic_lanes,
                end_conversation_on_truncation,
                ..
            } => {
                descriptor["cache_bust_target"] = serde_json::to_value(cache_bust_target)?;
                descriptor["cache_bust_media_uuids"] =
                    serde_json::to_value(cache_bust_media_uuids)?;
                descriptor["agentic_cache_bust_target"] =
                    serde_json::to_value(agentic_cache_bust_target)?;
                descriptor["agentic_source_program_version"] =
                    serde_json::to_value(agentic_source_program_version)?;
                descriptor["agentic_lanes"] = serde_json::to_value(agentic_lanes)?;
                descriptor["end_conversation_on_truncation"] =
                    serde_json::to_value(end_conversation_on_truncation)?;
            }
            SnapshotDescriptor::Graph {
                resolved_loader: Some(_),
                cache_bust_media_uuids,
                system_prompt,
                plan_fidelity_gate,
                ..
            } => {
                descriptor["cache_bust_media_uuids"] =
                    serde_json::to_value(cache_bust_media_uuids)?;
                descriptor["system_prompt"] = serde_json::to_value(system_prompt)?;
                descriptor["plan_fidelity_gate"] = serde_json::to_value(plan_fidelity_gate)?;
            }
            _ => {}
        }
        let descriptor = if descriptor
            .get("resolved_loader")
            .is_some_and(|value| !value.is_null())
        {
            serde_json::to_vec(&descriptor)?
        } else {
            serde_json::to_vec(&self.descriptor)?
        };
        validate_lengths(descriptor.len(), self.payload.len(), limits)?;
        let total = HEADER_BYTES
            .checked_add(descriptor.len())
            .and_then(|value| value.checked_add(self.payload.len()))
            .and_then(|value| value.checked_add(DIGEST_BYTES))
            .ok_or_else(|| invalid("snapshot byte length overflows"))?;
        let mut bytes = Vec::with_capacity(total);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        bytes.extend_from_slice(&usize_to_u64(descriptor.len(), "descriptor")?.to_le_bytes());
        bytes.extend_from_slice(&usize_to_u64(self.payload.len(), "payload")?.to_le_bytes());
        bytes.extend_from_slice(&descriptor);
        bytes.extend_from_slice(&self.payload);
        bytes.extend_from_slice(blake3::hash(&bytes).as_bytes());
        Ok(bytes)
    }

    /// Decode and fully validate an opaque snapshot using default limits.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        Self::decode_with_limits(bytes, RuntimePreparedInputSnapshotLimits::default())
    }

    /// Decode and validate before exposing any restored prepared input.
    pub fn decode_with_limits(
        bytes: &[u8],
        limits: RuntimePreparedInputSnapshotLimits,
    ) -> Result<Self> {
        if bytes.len() > limits.max_snapshot_bytes {
            return Err(invalid("snapshot exceeds configured byte limit"));
        }
        if bytes.len() < HEADER_BYTES + DIGEST_BYTES {
            return Err(invalid("snapshot is truncated before its footer"));
        }
        let payload_end = bytes.len() - DIGEST_BYTES;
        if blake3::hash(&bytes[..payload_end]).as_bytes() != &bytes[payload_end..] {
            return Err(invalid("snapshot integrity hash mismatch"));
        }
        if &bytes[..MAGIC.len()] != MAGIC {
            return Err(invalid("unrecognized snapshot magic"));
        }
        let version = read_u32(bytes, MAGIC.len(), "format version")?;
        if version != FORMAT_VERSION {
            return Err(invalid(format!(
                "unsupported runtime prepared-input snapshot version {version}"
            )));
        }
        let descriptor_len = read_usize(bytes, MAGIC.len() + 4, "descriptor length")?;
        let payload_len = read_usize(bytes, MAGIC.len() + 4 + 8, "payload length")?;
        validate_lengths(descriptor_len, payload_len, limits)?;
        let descriptor_end = HEADER_BYTES
            .checked_add(descriptor_len)
            .ok_or_else(|| invalid("descriptor range overflows"))?;
        let expected_end = descriptor_end
            .checked_add(payload_len)
            .ok_or_else(|| invalid("payload range overflows"))?;
        if expected_end != payload_end {
            return Err(invalid("member lengths do not match snapshot byte length"));
        }
        let descriptor: serde_json::Value =
            serde_json::from_slice(&bytes[HEADER_BYTES..descriptor_end])?;
        if descriptor
            .get("resolved_loader")
            .is_some_and(|value| !value.is_null())
        {
            let required: &[&str] = match descriptor
                .get("workload_kind")
                .and_then(|value| value.as_str())
            {
                Some("scheduled") => &[
                    "random_seed",
                    "default_output_tokens",
                    "skip_inputs_json",
                    "cache_bust_target",
                    "agentic_cache_bust_target",
                    "agentic_source_program_version",
                    "agentic_trees",
                    "agentic_lanes",
                    "end_conversation_on_truncation",
                ],
                Some("graph") => &[
                    "random_seed",
                    "default_output_tokens",
                    "allow_dataset_wrap",
                    "t_star_window",
                    "cache_bust_target",
                    "system_prompt",
                    "ignore_trace_delays",
                    "system_idle_gap_cap_seconds",
                    "trace_idle_gap_cap_seconds",
                    "replay_resume",
                    "plan_fidelity_gate",
                ],
                _ => &[],
            };
            for field in required {
                if descriptor.get(*field).is_none() {
                    return Err(invalid(format!(
                        "prepared corpus lacks required execution metadata {field}"
                    )));
                }
            }
        }
        let descriptor = serde_json::from_slice(&bytes[HEADER_BYTES..descriptor_end])?;
        let snapshot = Self {
            descriptor,
            payload: bytes[descriptor_end..expected_end].to_vec(),
        };
        snapshot.validate_semantics()?;
        Ok(snapshot)
    }

    /// Capture the opt-in distributed corpus, including resolved loader facts.
    /// Ordinary cache snapshots deliberately retain their existing byte format.
    fn from_corpus_plan(plan: &NativeWorkloadPlan) -> Result<Self> {
        let NativeDatasetPlan::PreparedLinear(input) = &plan.dataset else {
            return Err(invalid("prepared corpus requires a scheduled input"));
        };
        if !aiperf_workloads::phase_decision::agentic_replay::warmup_handoff_is_sealable(
            &input.warmup_handoff,
        ) {
            return Err(invalid(
                "prepared corpus cannot serialize a live warmup handoff",
            ));
        }
        let mut snapshot = Self::from_plan(plan)?;
        let SnapshotDescriptor::Scheduled {
            resolved_loader, ..
        } = &mut snapshot.descriptor
        else {
            return Err(invalid("prepared corpus requires scheduled metadata"));
        };
        *resolved_loader = Some(ResolvedLoaderMetadata {
            version: 3,
            detected_input_format: input.detected_input_format.clone(),
            graph_request: None,
        });
        snapshot.validate_semantics()?;
        Ok(snapshot)
    }

    /// Capture scheduled input bound to the controller's run and preparation request.
    pub fn from_scheduled_corpus_plan(
        plan: &NativeWorkloadPlan,
        request: [u8; 32],
    ) -> Result<Self> {
        let mut snapshot = Self::from_corpus_plan(plan)?;
        if let SnapshotDescriptor::Scheduled {
            resolved_loader: Some(metadata),
            ..
        } = &mut snapshot.descriptor
        {
            metadata.graph_request = Some(request);
        }
        snapshot.validate_corpus()?;
        Ok(snapshot)
    }

    /// Restore scheduled input only for the identical run and preparation request.
    pub fn restore_scheduled_corpus(&self, request: [u8; 32]) -> Result<PreparedDatasetInput> {
        self.validate_corpus()?;
        let SnapshotDescriptor::Scheduled {
            resolved_loader: Some(metadata),
            ..
        } = &self.descriptor
        else {
            return Err(invalid("prepared corpus is not a scheduled input"));
        };
        if metadata.graph_request != Some(request) {
            return Err(RuntimePreparedInputSnapshotError::RequestMismatch {
                kind: "scheduled",
                recorded: request_fingerprint_hex(metadata.graph_request),
                expected: request_fingerprint_hex(Some(request)),
            });
        }
        self.restore_corpus()
    }

    /// Capture a graph or agentic corpus bound to its authored preparation request.
    /// Only an empty typed handoff can be replaced by a fresh runtime carrier.
    pub fn from_graph_corpus_plan(plan: &NativeWorkloadPlan, request: [u8; 32]) -> Result<Self> {
        let mut snapshot = match &plan.dataset {
            NativeDatasetPlan::PreparedLinear(input)
                if input.agentic_cache_bust_target.is_some() =>
            {
                Self::from_corpus_plan(plan)?
            }
            NativeDatasetPlan::Graph(graph) => {
                if graph.lazy_recipe.is_some() {
                    return Err(invalid("a lazily planned graph recipe cannot be published"));
                }
                // Publication is bound by the preparation request
                // (`graph_corpus_request`), which does not cover the phase
                // budgets, and a worker group binds its own phases. Lowering
                // applies the run's sessions budget and phase policy to the
                // bundle and executed phase, so a worker would execute a
                // different plan. An `aiperf cache` archive is different: its
                // materialization digest binds `phases` and `runtime`, and
                // restore re-applies the executed-phase rewrite
                // (`bind_restored_graph_dataset`), so archives are admitted.
                if graph.input.is_request_replay() {
                    return Err(invalid("a request-only replay corpus cannot be published"));
                }
                Self::from_plan(plan)?
            }
            _ => {
                return Err(invalid(
                    "graph corpus requires graph or legacy agentic input",
                ));
            }
        };
        let metadata = match &mut snapshot.descriptor {
            SnapshotDescriptor::Scheduled {
                resolved_loader, ..
            } => {
                resolved_loader
                    .as_mut()
                    .ok_or_else(|| invalid("missing legacy loader metadata"))?
                    .graph_request = Some(request);
                return Ok(snapshot);
            }
            SnapshotDescriptor::Graph {
                resolved_loader, ..
            } => resolved_loader,
            _ => return Err(invalid("incompatible graph corpus descriptor")),
        };
        let NativeDatasetPlan::Graph(graph) = &plan.dataset else {
            return Err(invalid("missing graph input"));
        };
        *metadata = Some(ResolvedLoaderMetadata {
            version: 3,
            detected_input_format: Some(graph.input.metadata.format.clone()),
            graph_request: Some(request),
        });
        snapshot.validate_semantics()?;
        Ok(snapshot)
    }

    /// Validate corpus-specific requirements shared by publication and worker startup.
    ///
    /// Every public constructor and decoder already validates full semantics
    /// before exposing this snapshot, whose descriptor and payload are private
    /// and immutable. Do not restore the graph again merely to check corpus
    /// eligibility; execution still binds the request before restoring input.
    pub fn validate_corpus(&self) -> Result<()> {
        let metadata = match &self.descriptor {
            SnapshotDescriptor::Scheduled {
                resolved_loader, ..
            }
            | SnapshotDescriptor::Graph {
                resolved_loader, ..
            } => resolved_loader,
            _ => return Err(invalid("unsupported prepared corpus workload")),
        };
        if metadata.is_none() {
            return Err(invalid(
                "prepared corpus lacks versioned resolved loader metadata",
            ));
        }
        if metadata
            .as_ref()
            .is_none_or(|metadata| metadata.graph_request.is_none())
        {
            return Err(invalid(
                "prepared corpus lacks preparation request identity",
            ));
        }
        Ok(())
    }

    /// Whether this snapshot was captured as an opt-in corpus artifact.
    ///
    /// A corpus capture records resolved loader metadata and the preparation
    /// request; the ordinary `from_plan` and `from_dataset_plan` constructors set
    /// the metadata to `None`. This is the same discriminator `validate_corpus`
    /// uses, applied here so an unbound restore cannot accept a corpus artifact.
    fn carries_corpus_identity(&self) -> bool {
        match &self.descriptor {
            SnapshotDescriptor::Scheduled {
                resolved_loader, ..
            }
            | SnapshotDescriptor::Graph {
                resolved_loader, ..
            } => resolved_loader.is_some(),
            _ => false,
        }
    }

    /// Restore graph or legacy data only for the identical preparation request.
    pub fn restore_graph_corpus(&self, request: [u8; 32]) -> Result<NativeDatasetPlan> {
        self.validate_corpus()?;
        let metadata = match &self.descriptor {
            SnapshotDescriptor::Scheduled {
                resolved_loader, ..
            }
            | SnapshotDescriptor::Graph {
                resolved_loader, ..
            } => resolved_loader.as_ref(),
            _ => None,
        }
        .ok_or_else(|| invalid("missing graph corpus metadata"))?;
        if metadata.graph_request != Some(request) {
            return Err(RuntimePreparedInputSnapshotError::RequestMismatch {
                kind: "graph",
                recorded: request_fingerprint_hex(metadata.graph_request),
                expected: request_fingerprint_hex(Some(request)),
            });
        }
        match &self.descriptor {
            SnapshotDescriptor::Scheduled {
                agentic_cache_bust_target: Some(_),
                ..
            } => Ok(NativeDatasetPlan::PreparedLinear(self.restore_scheduled()?)),
            SnapshotDescriptor::Graph { .. } => self.restore_graph(),
            _ => Err(invalid("graph corpus has incompatible dataset kind")),
        }
    }

    /// Restore scheduled input, including scheduled AgenticReplay state.
    /// Legacy agentic input uses `restore_graph_corpus`, which applies the graph
    /// preparation request before reaching the same scheduled decoder.
    fn restore_corpus(&self) -> Result<PreparedDatasetInput> {
        if !matches!(
            &self.descriptor,
            SnapshotDescriptor::Scheduled {
                resolved_loader: Some(_),
                ..
            }
        ) {
            return Err(invalid(
                "prepared corpus lacks versioned resolved loader metadata",
            ));
        }
        self.validate_semantics()?;
        self.restore_scheduled()
    }

    /// Restore an already-validated scheduled input without endpoint or source I/O.
    fn restore_scheduled(&self) -> Result<PreparedDatasetInput> {
        let SnapshotDescriptor::Scheduled {
            random_seed,
            default_output_tokens,
            skip_inputs_json,
            resolved_loader,
            remote_provenance,
            cache_bust_target,
            cache_bust_media_uuids,
            agentic_cache_bust_target,
            agentic_trees,
            agentic_lanes,
            end_conversation_on_truncation,
            ..
        } = &self.descriptor
        else {
            return Err(invalid("prepared corpus is not a scheduled input"));
        };
        let dataset = PreparedDatasetSnapshot::decode_and_restore(&self.payload)?;
        Ok(PreparedDatasetInput {
            dataset: Arc::new(dataset),
            resident_endpoint_binding: None,
            random_seed: *random_seed,
            default_output_tokens: *default_output_tokens,
            skip_inputs_json: *skip_inputs_json,
            detected_input_format: resolved_loader
                .as_ref()
                .and_then(|metadata| metadata.detected_input_format.clone()),
            cache_bust_target: *cache_bust_target,
            cache_bust_media_uuids: *cache_bust_media_uuids,
            agentic_cache_bust_target: *agentic_cache_bust_target,
            agentic_trees: Arc::new(agentic_trees.clone()),
            agentic_lanes: Arc::new(agentic_lanes.clone()),
            warmup_handoff: if agentic_cache_bust_target.is_some()
                && resolved_loader
                    .as_ref()
                    .is_some_and(|metadata| metadata.graph_request.is_some())
            {
                aiperf_workloads::phase_decision::agentic_replay::new_warmup_handoff_carrier()
            } else {
                empty_warmup_handoff_carrier()
            },
            remote_provenance: remote_provenance.clone(),
            end_conversation_on_truncation: *end_conversation_on_truncation,
        })
    }

    /// Restore source-independent prepared data with a fresh evaluator factory.
    ///
    /// Scheduled datasets deliberately return without a resident endpoint
    /// binding. The runtime must perform its ordinary one-time resident endpoint
    /// preparation before publishing the dataset to execution workers.
    pub fn restore(
        &self,
        evaluator_factory: Arc<dyn StaticAccuracyEvaluatorFactory>,
    ) -> Result<NativeDatasetPlan> {
        self.validate_semantics()?;
        // A corpus artifact was prepared for one specific run and carries the
        // request identity to prove it. This entry point has no request to
        // compare, so it refuses rather than restoring one without that binding;
        // corpus delivery must go through `restore_scheduled_corpus` or
        // `restore_graph_corpus`, which take the request.
        if self.carries_corpus_identity() {
            return Err(invalid(
                "prepared corpus requires restore_scheduled_corpus or restore_graph_corpus",
            ));
        }
        match &self.descriptor {
            SnapshotDescriptor::Scheduled { .. } => {
                Ok(NativeDatasetPlan::PreparedLinear(self.restore_scheduled()?))
            }
            SnapshotDescriptor::Graph { .. } => self.restore_graph(),
            #[cfg(feature = "streaming")]
            SnapshotDescriptor::ShadowReplay { .. } => Err(invalid(
                "streaming archive requires restore_streaming, not a linear dataset plan",
            )),
            SnapshotDescriptor::StaticAccuracy {
                benchmark,
                tasks,
                n_shots,
                enable_cot,
                grader,
                system_prompt,
                verbose,
                python_executable,
                worker_module,
            } => Ok(NativeDatasetPlan::StaticAccuracy(
                NativeStaticAccuracyPlan {
                    benchmark: benchmark.clone(),
                    tasks: tasks.clone(),
                    n_shots: *n_shots,
                    enable_cot: *enable_cot,
                    grader: grader.clone(),
                    system_prompt: system_prompt.clone(),
                    verbose: *verbose,
                    process: StaticAccuracyEvaluatorProcessSpec {
                        python_executable: python_executable.clone(),
                        worker_module: worker_module.clone(),
                        // Prepared archives restore into the supervised Python
                        // evaluator, which does not consume the engine
                        // selection; this value is unread on that path (the
                        // restore replaces the whole process spec,
                        // online_execution.rs `prepare_with_restored_dataset`),
                        // so any closed-set member is honest here.
                        grader_engine: Some(aiperf_core::model::metrics::GraderEngine::Python),
                        // Inert on this path for the same reason: the
                        // supervised evaluator has no grade/v1 pool.
                        grader_pool_start:
                            crate::capture::accuracy::native::GraderPoolStart::AtLoad,
                    },
                    evaluator_factory,
                    prepared: Some(Arc::new(serde_json::from_slice(&self.payload)?)),
                },
            )),
        }
    }

    fn restore_graph(&self) -> Result<NativeDatasetPlan> {
        let SnapshotDescriptor::Graph {
            remote_provenance,
            random_seed,
            default_output_tokens,
            bind_default_output_tokens,
            allow_dataset_wrap,
            t_star_window,
            cache_bust_target,
            cache_bust_media_uuids,
            system_prompt,
            ignore_trace_delays,
            system_idle_gap_cap_seconds,
            trace_idle_gap_cap_seconds,
            replay_resume,
            plan_fidelity_gate,
            ..
        } = &self.descriptor
        else {
            return Err(invalid("not a graph corpus"));
        };
        // One decode proves the sealed payload and builds the bundle: decoding
        // it once per step would leave two full segment stores resident at the
        // peak of the second, and every worker that restores a graph corpus
        // pays that.
        let input = PreparedGraphInputSnapshot::decode_and_restore(&self.payload)?;
        Ok(NativeDatasetPlan::Graph(Box::new(GraphDatasetPlan {
            input: Arc::new(input),
            remote_provenance: remote_provenance.clone(),
            random_seed: *random_seed,
            default_output_tokens: *default_output_tokens,
            bind_default_output_tokens: *bind_default_output_tokens,
            allow_dataset_wrap: *allow_dataset_wrap,
            t_star_window: *t_star_window,
            cache_bust_target: *cache_bust_target,
            cache_bust_media_uuids: *cache_bust_media_uuids,
            system_prompt: system_prompt.clone(),
            ignore_trace_delays: *ignore_trace_delays,
            system_idle_gap_cap_seconds: *system_idle_gap_cap_seconds,
            trace_idle_gap_cap_seconds: *trace_idle_gap_cap_seconds,
            replay_resume: *replay_resume,
            playback_output: None,
            plan_fidelity_gate: *plan_fidelity_gate,
            catalog: None,
            lazy_recipe: None,
            loop_plan: None,
        })))
    }

    fn validate_semantics(&self) -> Result<()> {
        match &self.descriptor {
            SnapshotDescriptor::Scheduled {
                resolved_loader,
                cache_bust_target,
                agentic_cache_bust_target,
                agentic_source_program_version,
                agentic_trees,
                agentic_lanes,
                ..
            } => {
                if let Some(metadata) = resolved_loader {
                    if metadata.version != 3 {
                        return Err(invalid("unsupported resolved loader metadata version"));
                    }
                    if let Some(format) = &metadata.detected_input_format
                        && (format.is_empty()
                            || format.len() > 256
                            || format.chars().any(char::is_control))
                    {
                        return Err(invalid(
                            "invalid detected input format in resolved metadata",
                        ));
                    }
                }
                if cache_bust_target.is_some() && agentic_cache_bust_target.is_some() {
                    return Err(invalid(
                        "scheduled archive mixes ordinary and agentic marker policies",
                    ));
                }
                let has_agentic = agentic_cache_bust_target.is_some()
                    || agentic_source_program_version.is_some()
                    || !agentic_trees.is_empty()
                    || !agentic_lanes.is_empty()
                    || !agentic_lanes.recycle_roots.is_empty()
                    || agentic_lanes.sampler_draws != 0
                    || agentic_lanes.loop_layout.is_some();
                if has_agentic {
                    if agentic_cache_bust_target.is_none()
                        || *agentic_source_program_version != Some(AGENTIC_SOURCE_PROGRAM_VERSION)
                        || agentic_trees.is_empty()
                        || agentic_lanes.is_empty()
                    {
                        return Err(invalid(
                            "scheduled agentic prepared-input archive lacks canonical source-program/original-index semantics, complete static facts, or concurrency snapshots; regenerate with `aiperf cache create -f CONFIG -o ARCHIVE` before replay",
                        ));
                    }
                    let dataset = PreparedDatasetSnapshot::decode_and_restore(&self.payload)?;
                    validate_agentic_plan(&dataset, agentic_trees, agentic_lanes).map_err(
                        |error| {
                            invalid(format!("scheduled agentic prepared-input archive: {error}"))
                        },
                    )?;
                } else {
                    PreparedDatasetSnapshot::decode(&self.payload)?;
                }
            }
            SnapshotDescriptor::Graph {
                resolved_loader,
                t_star_window,
                system_idle_gap_cap_seconds,
                trace_idle_gap_cap_seconds,
                ..
            } => {
                if let Some(metadata) = resolved_loader
                    && (metadata.version != 3 || metadata.graph_request.is_none())
                {
                    return Err(invalid(
                        "unsupported resolved graph metadata version or missing request identity",
                    ));
                }
                // One decode validates the sealed payload (digest, segment
                // stores, programs, and each concurrent window's resolved raw
                // message nodes) and exposes its recorded format; restoring the
                // bundle here would only repeat that validation.
                let sealed = PreparedGraphInputSnapshot::decode(&self.payload)?;
                if let Some(metadata) = resolved_loader
                    && metadata.detected_input_format.as_deref()
                        != Some(sealed.metadata().format.as_str())
                {
                    return Err(invalid("resolved graph format differs from sealed payload"));
                }
                validate_finite(t_star_window.start_min_ratio, "graph t-star lower ratio")?;
                validate_finite(t_star_window.start_max_ratio, "graph t-star upper ratio")?;
                validate_optional_finite(
                    *system_idle_gap_cap_seconds,
                    "graph system idle-gap cap",
                )?;
                validate_optional_finite(*trace_idle_gap_cap_seconds, "graph trace idle-gap cap")?;
            }
            SnapshotDescriptor::StaticAccuracy {
                benchmark,
                grader,
                python_executable,
                worker_module,
                ..
            } => {
                let prepared: aiperf_results::accuracy::protocol::EvaluatorPreparedArchive =
                    serde_json::from_slice(&self.payload)?;
                if prepared.loaded.benchmark != *benchmark
                    || prepared.items.is_empty()
                    || prepared.items.len() != prepared.loaded.problem_count
                    || prepared.grader_override.as_ref() != grader.as_ref()
                {
                    return Err(invalid(
                        "static-accuracy grading input does not match descriptor",
                    ));
                }
                if benchmark.trim().is_empty() {
                    return Err(invalid("static-accuracy benchmark cannot be empty"));
                }
                if python_executable.as_os_str().is_empty() {
                    return Err(invalid("static-accuracy python executable cannot be empty"));
                }
                if worker_module.trim().is_empty() {
                    return Err(invalid("static-accuracy worker module cannot be empty"));
                }
            }
            #[cfg(feature = "streaming")]
            SnapshotDescriptor::ShadowReplay { stream_id } => {
                if stream_id.trim().is_empty() {
                    return Err(invalid("streaming archive has no selected stream"));
                }
                aiperf_workloads::streaming::snapshot::PreparedStreamingSnapshot::decode(
                    &self.payload,
                )
                .map_err(|error| invalid(error.to_string()))?;
            }
        }
        Ok(())
    }
}

/// Portable archive member path holding one [`RuntimePreparedInputSnapshot`]'s
/// encoded bytes.
///
/// Shared by `aiperf cache create` (which writes it) and every
/// `RuntimePreparedInputSnapshot`-consuming restore path (`aiperf cache
/// restore` and `aiperf profile --dataset-cache-archive`), so they cannot
/// silently drift onto different member names.
pub const ARCHIVE_DATASET_SNAPSHOT_MEMBER: &str = "runtime/dataset-plan.bin";

/// Config-provenance schema version this build writes into every archive
/// created through [`build_archive_config_provenance`].
///
/// Bump this whenever a field's meaning or presence changes so an older
/// `aiperf profile --dataset-cache-archive` build fails closed on a newer
/// archive's provenance instead of silently misreading it.
///
/// Version 5 requires the stable tokenizer repository and class identity
/// together with the preparation-semantics identity, so an archive carrying
/// only one of them fails closed.
pub const ARCHIVE_PROVENANCE_SCHEMA_VERSION: u32 = 5;

/// Preparation semantics this build requires every compatible archive to declare.
///
/// This version is independent of descriptor and container codecs: it changes
/// when preparation behavior changes without necessarily changing their layouts.
pub const ARCHIVE_PREPARATION_SEMANTICS_VERSION: u32 = 1;

/// Placeholder used only between snapshot decoding and workload-factory rebinding.
/// A restored static-accuracy plan must replace this with its fresh evaluator
/// factory before execution; spawning the placeholder always fails closed.
#[derive(Debug, Default)]
pub struct UnreachableStaticAccuracyEvaluatorFactory;

#[async_trait::async_trait(?Send)]
impl crate::phase::execute::plan::StaticAccuracyEvaluatorFactory
    for UnreachableStaticAccuracyEvaluatorFactory
{
    async fn spawn(
        &self,
        _process: &crate::phase::execute::plan::StaticAccuracyEvaluatorProcessSpec,
    ) -> anyhow::Result<Box<dyn aiperf_results::accuracy::AccuracyEvaluator>> {
        anyhow::bail!(
            "static-accuracy prepared-input archives are never created by this build, so this \
             evaluator factory must never be spawned"
        )
    }
}

/// Build the honest, non-aspirational `config_provenance` JSON recorded in a
/// portable prepared-input archive's manifest.
///
/// The materialization digest binds source, tokenizer, seed, selection, and
/// graph/endpoint lowering policy without retaining the original config or
/// credentials. Execution-only URLs and output destinations may change.
pub fn build_archive_config_provenance(
    run: &aiperf_core::config::model::BenchmarkRun,
    workload_id: &str,
    transport_id: &str,
    workload_kind: &str,
    tokenizer: Option<&aiperf_core::protocol::protocol_dto::TokenizerSpec>,
) -> serde_json::Value {
    let models: Vec<String> = run
        .cfg
        .models
        .as_ref()
        .map(|models| models.items.iter().map(|item| item.name.clone()).collect())
        .unwrap_or_default();
    serde_json::json!({
        "provenance_schema_version": ARCHIVE_PROVENANCE_SCHEMA_VERSION,
        "preparation_semantics_version": ARCHIVE_PREPARATION_SEMANTICS_VERSION,
        "snapshot_format_version": RuntimePreparedInputSnapshot::FORMAT_VERSION,
        "producer": "aiperf-cache-create",
        "workload_id": workload_id,
        "transport_id": transport_id,
        "workload_kind": workload_kind,
        "models": models,
        "materialization_config_blake3": materialization_config_digest(run, tokenizer),
        "source_access_required": false,
    })
}

/// Optional root used by cache creation. Older archives remain readable;
/// this field is provenance and must not enter authored compatibility identity.
pub fn archive_effective_random_seed(provenance: &serde_json::Value) -> Result<Option<u64>> {
    match provenance.get("effective_random_seed") {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| invalid("archive effective_random_seed must be an unsigned integer")),
    }
}

/// The runtime as materialization identity, without its presentation.
///
/// `runtime.ui` selects only presentation and the live-statistics cadence,
/// neither of which changes prepared inputs, yet it varies by invocation: a
/// Config-only cache creation resolves the `dashboard` model default while a
/// piped `aiperf profile` derives `none` and `--verbose` derives `simple`.
/// Hash every run as the headless `none` run, with an unauthored cadence (the
/// UI's own default) normalized to `none`'s, so those resolutions agree and
/// every UI resolution hashes to the same digest.
///
/// An authored cadence is identity even when it equals its UI's default:
/// `stats_interval: 5` must hash the same whether cache creation resolved
/// `dashboard` and the profile resolved `none`. Authorship comes from the
/// run's recorded `input_config_fields`. Without that record, a cadence
/// equal to the UI default is treated as unauthored.
fn presentation_neutral_runtime(
    runtime: &aiperf_core::config::model::runtime::Runtime,
    input_config_fields: Option<&std::collections::BTreeSet<String>>,
) -> aiperf_core::config::model::runtime::Runtime {
    use aiperf_core::config::model::runtime::UiType;
    let mut neutral = runtime.clone();
    let cadence_authored =
        input_config_fields.is_some_and(|fields| fields.contains("runtime.stats_interval"));
    if !cadence_authored
        && neutral.stats_interval == Some(neutral.ui.default_stats_interval_seconds())
    {
        neutral.stats_interval = Some(UiType::None.default_stats_interval_seconds());
    }
    neutral.ui = UiType::None;
    neutral
}

fn materialization_config_digest(
    run: &aiperf_core::config::model::BenchmarkRun,
    tokenizer: Option<&aiperf_core::protocol::protocol_dto::TokenizerSpec>,
) -> String {
    let endpoint = run.cfg.endpoint.as_ref();
    let mut inputs = serde_json::json!({
        "datasets": run.cfg.datasets,
        "dataset_streams": run.cfg.dataset_streams,
        "models": run.cfg.models,
        "tokenizer": run.cfg.tokenizer,
        "effective_tokenizer": tokenizer.map(tokenizer_identity_json),
        "accuracy": run.cfg.accuracy,
        "phases": run.cfg.phases,
        "runtime": run.cfg.runtime.as_ref().map(|runtime| {
            presentation_neutral_runtime(runtime, run.cfg.input_config_fields.as_ref())
        }),
        // AUTHORED nullable seed, not the cache creator's effective entropy root.
        "seed": run.random_seed,
        "planned_replay_traces": run.planned_replay_traces,
        "scenario": run.cfg.scenario,
        "replay_engine": run.cfg.replay_engine,
        "system_idle_gap_cap_seconds": run.cfg.system_idle_gap_cap_seconds,
        "burst_phase_starts": run.cfg.burst_phase_starts,
        "ignore_trace_delays": run.cfg.ignore_trace_delays,
        "trajectory_start_min_ratio": run.cfg.trajectory_start_min_ratio,
        "trajectory_start_max_ratio": run.cfg.trajectory_start_max_ratio,
        // Effective WEKA fork-parent-message control. It changes the
        // materialized request bodies, so a restorable archive must not be
        // reused across a different setting.
        "weka_fork_parent_messages":
            aiperf_core::config::model::dataset::weka_fork_parent_messages_enabled(
                run.cfg.datasets.as_deref().and_then(|datasets| datasets.first()),
            ).ok(),
        "endpoint": endpoint.map(|endpoint| serde_json::json!({
            "type": endpoint.endpoint_type,
            "template": endpoint.template,
            "extra": endpoint.extra,
            "uuid_and_strip": endpoint.uuid_and_strip,
            "request_content_type": endpoint.request_content_type,
            "use_legacy_max_tokens": endpoint.use_legacy_max_tokens,
            "use_server_token_count": endpoint.use_server_token_count,
        })),
        "endpoint_profiles": run.cfg.endpoint_profiles,
    });
    if let Some(profiles) = inputs.get_mut("endpoint_profiles") {
        redact_endpoint_locations(profiles);
    }
    redact_materialization_credentials(&mut inputs);
    // Playback output is an execution-local destination, not source identity.
    // A remote file's access-stage pins are execution constraints the parent
    // adds after authoring; `check_restored_remote_pin` compares them with the
    // archive's sealed provenance instead. Format is NOT such a pin: sender-
    // controlled input_config_fields cannot authorize omitting an explicit
    // loader, and ordinary scheduled snapshots seal no resolved-loader identity
    // that could independently justify inference equivalence or reject a
    // sidecar-only loader change. Keep format bound until that proof exists.
    if let Some(datasets) = inputs
        .get_mut("datasets")
        .and_then(serde_json::Value::as_array_mut)
    {
        for dataset in datasets {
            if dataset.get("type").and_then(serde_json::Value::as_str) == Some("file")
                && let Some(fields) = dataset.as_object_mut()
            {
                for field in ACCESS_STAGE_PIN_FIELDS {
                    fields.remove(field);
                }
            }
            if let Some(graph) = dataset
                .get_mut("graph")
                .and_then(serde_json::Value::as_object_mut)
            {
                graph.remove("playback_output");
            }
        }
    }
    blake3::hash(inputs.to_string().as_bytes())
        .to_hex()
        .to_string()
}

/// Remote file-dataset fields the parent's access stage sets after authoring.
const ACCESS_STAGE_PIN_FIELDS: [&str; 2] = ["resolved_version", "resolved_sha256"];

/// Version labels that name no immutable content on their own.
fn is_mutable_remote_version(version: &str) -> bool {
    version == "unversioned" || version.starts_with("etag:W/")
}

fn is_manifest_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn archived_manifest_sha256(
    provenance: &serde_json::Map<String, serde_json::Value>,
) -> anyhow::Result<Option<&str>> {
    match provenance.get("manifest_sha256") {
        Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(digest)) if is_manifest_sha256(digest) => Ok(Some(digest)),
        _ => anyhow::bail!(
            "prepared-input archive has missing or invalid manifest evidence; recreate it from the source"
        ),
    }
}

/// Validate source binding and exact manifest-record shape from the decoded
/// snapshot. Diagnostic restore uses this without origin access or a parent pin.
/// Missing evidence never means that the publisher manifest was absent.
pub fn check_archive_remote_source_binding(
    run: &aiperf_core::config::model::BenchmarkRun,
    provenance: Option<&serde_json::Map<String, serde_json::Value>>,
) -> anyhow::Result<()> {
    for dataset in run.cfg.datasets.iter().flatten() {
        let aiperf_core::config::model::dataset::Dataset::File(file) = dataset else {
            continue;
        };
        let Some(source) = file
            .path
            .as_deref()
            .filter(|path| aiperf_workloads::dataset::remote::refs::is_remote_ref(path))
        else {
            continue;
        };
        let provenance = provenance.ok_or_else(|| {
            anyhow::anyhow!("prepared-input archive carries no remote provenance")
        })?;
        anyhow::ensure!(
            provenance
                .get("source_type")
                .and_then(serde_json::Value::as_str)
                == Some("remote_file"),
            "prepared-input archive does not identify a remote file source"
        );
        let archived_source = provenance
            .get("ref")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                anyhow::anyhow!("prepared-input archive is missing its remote source binding")
            })?;
        let identity = |value: &str| -> anyhow::Result<String> {
            let redacted = aiperf_core::model::exchange::redact::redact_url(value);
            let parsed = aiperf_workloads::dataset::remote::refs::RemoteRef::parse(&redacted)
                .map_err(|_| {
                    anyhow::anyhow!(
                        "invalid remote source binding in prepared-input archive or request"
                    )
                })?;
            Ok(parsed.canonical())
        };
        anyhow::ensure!(
            identity(source)? == identity(archived_source)?,
            "prepared-input archive remote source binding does not match this run"
        );
        let _ = archived_manifest_sha256(provenance)?;
    }
    Ok(())
}

/// Compare only a consumer's actual resolver result with its retained snapshot.
/// No wire field, marker or caller pin can replace this observation.
#[cfg(any(test, feature = "remote-datasets"))]
fn check_acquired_archive_remote_provenance(
    archived: &serde_json::Map<String, serde_json::Value>,
    acquired: &serde_json::Map<String, serde_json::Value>,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        archived_manifest_sha256(archived)? == archived_manifest_sha256(acquired)?,
        "prepared-input archive publisher manifest differs from independent source acquisition"
    );
    anyhow::ensure!(
        archived.get("resolved_version") == acquired.get("resolved_version"),
        "prepared-input archive remote source version differs from independent source acquisition"
    );
    anyhow::ensure!(
        archived.get("files") == acquired.get("files"),
        "prepared-input archive remote content inventory differs from independent source acquisition"
    );
    anyhow::ensure!(
        archived.get("layout") == acquired.get("layout"),
        "prepared-input archive remote layout differs from independent source acquisition"
    );
    Ok(())
}

/// Independently acquire final run sources under the consumer's own policy.
/// The archive has already been retained and decoded; neither an archive reopen
/// nor a sender-supplied observation is used here. Typed graph paths keep their
/// existing admission and pin checks, without introducing a new replay route.
pub(crate) fn check_archive_remote_acquisition(
    run: &aiperf_core::config::model::BenchmarkRun,
    provenance: Option<&serde_json::Map<String, serde_json::Value>>,
    context: &crate::runtime::registry::RunContext,
) -> anyhow::Result<()> {
    for dataset in run.cfg.datasets.iter().flatten() {
        let aiperf_core::config::model::dataset::Dataset::File(file) = dataset else {
            continue;
        };
        let Some(source) = file
            .path
            .as_deref()
            .filter(|path| aiperf_workloads::dataset::remote::refs::is_remote_ref(path))
        else {
            continue;
        };
        if file
            .format
            .as_deref()
            .is_some_and(aiperf_core::config::model::workload_kind::is_builtin_graph_format)
        {
            continue;
        }
        #[cfg(not(feature = "remote-datasets"))]
        {
            let _ = (source, provenance, context);
            anyhow::bail!("remote archive execution requires the `remote-datasets` feature");
        }
        #[cfg(feature = "remote-datasets")]
        {
            use anyhow::Context as _;
            let archived = provenance.ok_or_else(|| {
                anyhow::anyhow!("prepared-input archive carries no remote provenance")
            })?;
            let lowering = context.lowering_context();
            let acquisition = lowering.dataset_acquisition();
            let endpoint = lowering.default_endpoint_profile()?.endpoint_id.as_str();
            let cancellation = lowering.cancellation();
            // A scoped worker avoids nested-runtime panics for synchronous
            // embedders called from either flavor of Tokio runtime. Joining
            // retains all borrowed evidence and resolver cleanup through completion.
            let acquired = std::thread::scope(|scope| -> anyhow::Result<_> {
                std::thread::Builder::new().name("archive-source-check".to_owned())
                    .spawn_scoped(scope, || -> anyhow::Result<_> {
                        let runtime = tokio::runtime::Builder::new_current_thread()
                            .enable_all().build().context("create archive source verification runtime")?;
                        runtime.block_on(async {
                            let resolve = async { aiperf_workloads::dataset::remote::resolve_input_file_with_constraints(
                                source,
                                file.format.as_deref(),
                                aiperf_workloads::dataset::remote::ResolveConstraints {
                                    endpoint_type: Some(endpoint),
                                    max_context_length: None,
                                    aiperf_version: env!("CARGO_PKG_VERSION"),
                                    sniff_first_record_timestamp: false,
                                    authored_profiling_stop: false,
                                    // Restrictive pins reject known drift before
                                    // downloading replacement bodies. The actual
                                    // acquisition is still compared independently.
                                    expected_version: file.resolved_version.as_deref(),
                                    expected_sha256: file.resolved_sha256.as_deref(),
                                    offline: acquisition.is_cache_only(),
                                    cache_root: acquisition.remote_cache_dir(),
                                    hf_endpoint: Some(acquisition.hf_endpoint()),
                                    ambient_netrc: acquisition.permits_ambient_netrc(),
                                },
                            ).await.map_err(|error| anyhow::anyhow!("{error}")) };
                            let resolved = if let Some(cancellation) = cancellation.as_ref() {
                                tokio::select! {
                                    biased;
                                    () = cancellation.cancelled() => Err(anyhow::Error::new(
                                        aiperf_core::clock::cancellation::RunCancellationError(
                                            "archive source verification cancelled",
                                        ),
                                    )),
                                    result = resolve => result,
                                }
                            } else { resolve.await }?;
                            anyhow::ensure!(!resolved.format.as_deref().is_some_and(
                                aiperf_core::config::model::workload_kind::is_builtin_graph_format),
                                "ordinary scheduled archive source now resolves to a graph format");
                            Ok(aiperf_workloads::input::dataset_input::remote_provenance_for_input(
                                source, &resolved, file.format.as_deref().unwrap_or_default(),
                            ))
                        })
                    }).context("spawn archive source verification worker")?
                    .join().map_err(|_| anyhow::anyhow!("archive source verification worker panicked"))?
            })?;
            check_acquired_archive_remote_provenance(archived, &acquired)?;
        }
    }
    Ok(())
}

/// Refuse a restored archive whose sealed remote provenance is not the source
/// identity this run's parent pinned during its access stage.
///
/// The materialization digest binds authored configuration only, so this is
/// what keeps a changed origin from silently executing older archived
/// content. Every present version or content SHA-256 is checked independently;
/// a SHA-only pin must match exactly one archived file. A version-only pin is
/// refused when it is `unversioned` or a weak ETag, which identify no immutable
/// content. These caller-supplied constraints do not prove an acquisition took
/// place: ordinary scheduled remote replay independently resolves its source
/// and compares the result with the held snapshot as well. Diagnostics never
/// name the reference.
pub fn check_restored_remote_pin(
    run: &aiperf_core::config::model::BenchmarkRun,
    provenance: Option<&serde_json::Map<String, serde_json::Value>>,
) -> anyhow::Result<()> {
    check_archive_remote_source_binding(run, provenance)?;
    for dataset in run.cfg.datasets.iter().flatten() {
        let aiperf_core::config::model::dataset::Dataset::File(file) = dataset else {
            continue;
        };
        let pinned_version = file.resolved_version.as_deref();
        let pinned_sha256 = file.resolved_sha256.as_deref();
        if pinned_version.is_none() && pinned_sha256.is_none() {
            continue;
        }
        let Some(provenance) = provenance else {
            anyhow::bail!(
                "prepared-input archive carries no remote provenance, but this run pinned a \
                 remote source version or content digest; recreate the archive from that source"
            );
        };
        let archived_version = provenance
            .get("resolved_version")
            .and_then(serde_json::Value::as_str);
        if let Some(pinned_version) = pinned_version
            && archived_version != Some(pinned_version)
        {
            anyhow::bail!(
                "prepared-input archive holds remote source version {}, but this run pinned \
                 {pinned_version:?}; recreate the archive from the pinned source",
                archived_version
                    .map_or_else(|| "<missing>".to_owned(), |version| format!("{version:?}"))
            );
        }
        let archived_files = provenance
            .get("files")
            .and_then(serde_json::Value::as_array)
            .map_or(&[][..], Vec::as_slice);
        match (pinned_sha256, archived_files) {
            (Some(pinned), [file]) => {
                let archived = file.get("sha256").and_then(serde_json::Value::as_str);
                if archived != Some(pinned) {
                    anyhow::bail!(
                        "prepared-input archive holds remote content sha256 {}, but this run pinned \
                         {pinned}; recreate the archive from the pinned source",
                        archived.unwrap_or("<missing>")
                    );
                }
            }
            (Some(_), files) => anyhow::bail!(
                "this run pinned one remote file's content sha256, but the prepared-input archive \
                 holds {} remote files",
                files.len()
            ),
            (None, _) if pinned_version.is_some_and(is_mutable_remote_version) => anyhow::bail!(
                "this run pinned mutable remote version {pinned_version:?} without a content \
                 digest, which cannot identify the archived content"
            ),
            (None, _) => {}
        }
    }
    Ok(())
}

fn redact_endpoint_locations(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(fields) => {
            for (name, value) in fields {
                if name.eq_ignore_ascii_case("url") || name.eq_ignore_ascii_case("urls") {
                    *value = serde_json::Value::String("<execution-only>".to_owned());
                } else {
                    redact_endpoint_locations(value);
                }
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                redact_endpoint_locations(item);
            }
        }
        _ => {}
    }
}

fn redact_materialization_credentials(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(fields) => {
            for (name, value) in fields {
                let normalized = aiperf_core::registry::registry_id::normalize_ident(name);
                if normalized.contains("secret")
                    || normalized.contains("password")
                    || normalized == "token"
                    || normalized.ends_with("_token")
                    || normalized.contains("api_key")
                    || normalized == "authorization"
                    || normalized == "headers"
                    || normalized == "credentials"
                {
                    *value = serde_json::Value::String("<execution-only>".to_owned());
                } else {
                    redact_materialization_credentials(value);
                }
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                redact_materialization_credentials(item);
            }
        }
        serde_json::Value::String(text)
            if text.starts_with("https://") || text.starts_with("http://") =>
        {
            // Signed query parameters and URL userinfo must not enter a
            // persistent digest, even when a source URL is authorable.
            let without_query = text.split_once('?').map_or(text.as_str(), |(url, _)| url);
            if let Ok(mut url) = url::Url::parse(without_query) {
                let _ = url.set_username("");
                let _ = url.set_password(None);
                *text = url.to_string();
            }
        }
        _ => {}
    }
}

/// Failure reported by [`check_archive_provenance_compatible`], carrying the
/// exact mismatched field so a fail-closed refusal is diagnosable.
#[derive(Debug, thiserror::Error)]
#[error("prepared-input archive is incompatible with this execution config: {0}")]
pub struct ArchiveProvenanceMismatch(pub String);

/// Reject an archive whose provenance schema predates effective tokenizer
/// identity, before any resolver or Hub/cache I/O is attempted.
pub fn check_archive_provenance_schema_version(
    provenance: &serde_json::Value,
) -> std::result::Result<(), ArchiveProvenanceMismatch> {
    let expected = serde_json::json!(ARCHIVE_PROVENANCE_SCHEMA_VERSION);
    let actual = provenance.get("provenance_schema_version");
    if actual != Some(&expected) {
        return Err(ArchiveProvenanceMismatch(format!(
            "provenance_schema_version expected {expected}, archive recorded {}",
            actual.map_or_else(|| "<missing>".to_owned(), std::string::ToString::to_string)
        )));
    }
    Ok(())
}

/// Fail closed unless an archive's recorded `config_provenance` is
/// semantically compatible with the execution config selected for a later
/// process.
///
/// Compare the versioned materialization digest as well as selected workload,
/// transport, and model identity. A mismatch never falls back to the source.
pub fn check_archive_provenance_compatible(
    provenance: &serde_json::Value,
    run: &aiperf_core::config::model::BenchmarkRun,
    workload_id: &str,
    transport_id: &str,
    tokenizer: Option<&aiperf_core::protocol::protocol_dto::TokenizerSpec>,
) -> std::result::Result<(), ArchiveProvenanceMismatch> {
    check_archive_provenance_schema_version(provenance)?;
    let expected = build_archive_config_provenance(
        run,
        workload_id,
        transport_id,
        // The workload kind is compared separately by the caller once the
        // archive has been decoded (it is cheaper to read from the decoded
        // snapshot than to re-derive it here), so this placeholder value is
        // never itself compared: only the fields below are.
        "",
        tokenizer,
    );
    let field = |value: &serde_json::Value, name: &str| value.get(name).cloned();
    let mismatch =
        |name: &str, expected: &serde_json::Value, actual: Option<&serde_json::Value>| {
            ArchiveProvenanceMismatch(format!(
                "{name} expected {expected}, archive recorded {}",
                actual.map_or_else(|| "<missing>".to_owned(), std::string::ToString::to_string)
            ))
        };
    for name in [
        "provenance_schema_version",
        "preparation_semantics_version",
        "workload_id",
        "transport_id",
        "models",
        "materialization_config_blake3",
    ] {
        let expected_value = field(&expected, name).unwrap_or(serde_json::Value::Null);
        let actual_value = provenance.get(name);
        if actual_value != Some(&expected_value) {
            return Err(mismatch(name, &expected_value, actual_value));
        }
    }
    Ok(())
}

fn validate_lengths(
    descriptor_len: usize,
    payload_len: usize,
    limits: RuntimePreparedInputSnapshotLimits,
) -> Result<()> {
    if descriptor_len > limits.max_descriptor_bytes {
        return Err(invalid("descriptor exceeds configured byte limit"));
    }
    if payload_len > limits.max_payload_bytes {
        return Err(invalid("payload exceeds configured byte limit"));
    }
    let total = HEADER_BYTES
        .checked_add(descriptor_len)
        .and_then(|value| value.checked_add(payload_len))
        .and_then(|value| value.checked_add(DIGEST_BYTES))
        .ok_or_else(|| invalid("snapshot byte length overflows"))?;
    if total > limits.max_snapshot_bytes {
        return Err(invalid("snapshot exceeds configured byte limit"));
    }
    Ok(())
}

fn validate_optional_finite(value: Option<f64>, name: &str) -> Result<()> {
    if let Some(value) = value {
        validate_finite(value, name)?;
    }
    Ok(())
}

fn validate_finite(value: f64, name: &str) -> Result<()> {
    if !value.is_finite() {
        return Err(invalid(format!("{name} must be finite")));
    }
    Ok(())
}

fn usize_to_u64(value: usize, name: &str) -> Result<u64> {
    u64::try_from(value).map_err(|_| invalid(format!("{name} length exceeds u64")))
}

fn read_u32(bytes: &[u8], offset: usize, name: &str) -> Result<u32> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| invalid(format!("{name} offset overflows")))?;
    let raw = bytes
        .get(offset..end)
        .ok_or_else(|| invalid(format!("snapshot is truncated before {name}")))?;
    let mut array = [0_u8; 4];
    array.copy_from_slice(raw);
    Ok(u32::from_le_bytes(array))
}

fn read_usize(bytes: &[u8], offset: usize, name: &str) -> Result<usize> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| invalid(format!("{name} offset overflows")))?;
    let raw = bytes
        .get(offset..end)
        .ok_or_else(|| invalid(format!("snapshot is truncated before {name}")))?;
    let mut array = [0_u8; 8];
    array.copy_from_slice(raw);
    usize::try_from(u64::from_le_bytes(array))
        .map_err(|_| invalid(format!("{name} does not fit this platform")))
}

fn invalid(message: impl Into<String>) -> RuntimePreparedInputSnapshotError {
    RuntimePreparedInputSnapshotError::Invalid(message.into())
}

#[cfg(test)]
mod tests;
