// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed, run-local AgentX provenance.
//!
//! InferenceX owns matrix selection, cluster execution, collection, and
//! publication. AIPerf owns the facts needed to judge one native run: the
//! resolved source identity, replay mode, deterministic timing inputs, native
//! validation state, and the timeout layers that shaped execution. This module
//! deliberately contains no workflow or reuse policy; it also names the
//! corpus-pinned AgentX scenarios and their pinned dataset, which the run
//! lowering, the export lowering and the AgentX workload all check.

use serde::{Deserialize, Serialize};

/// The `inferencex-agentx-mvp` scenario identifier.
pub const AGENTX_SCENARIO: &str = "inferencex-agentx-mvp";
/// The distinct named AgentX preset scenario identifier (Python `AGENTX`).
pub const AGENTX_PRESET_SCENARIO: &str = "agentx";
/// The AgentPerf v2 loop scenario identifier (Python `AGENTPERF_V2`),
/// imported from its single owner in the config model.
use crate::config::model::config::AGENTPERF_V2_SCENARIO;
/// The pinned HF repo `weka_hf` must resolve to.
pub const AGENTX_WEKA_HF_REPO: &str = "semianalysisai/cc-traces-weka-062126";
/// The pinned HF subset the AgentX corpus must resolve to.
pub const AGENTX_PINNED_HF_SUBSET: &str = "default";
/// The pinned HF split the AgentX corpus must resolve to.
pub const AGENTX_PINNED_HF_SPLIT: &str = "train";
/// The pinned HF revision the AgentX corpus must resolve to.
pub const AGENTX_PINNED_HF_REVISION: &str = "23f152f6f0f9399a85901b89a6458def0ef16729";

/// True when `name` is one of the corpus-identity-pinned AgentX scenarios
/// (Python `spec.name in _AGENTX_SCENARIOS`).
/// Both names inherit the same loader allowlist, so both are held to the same
/// pinned-corpus requirement.
#[must_use]
pub fn is_agentx_scenario(name: &str) -> bool {
    matches!(name, AGENTX_SCENARIO | AGENTX_PRESET_SCENARIO)
}

/// The canonical recorded-agent replay scenario identifier.
pub const RECORDED_AGENT_DEFAULT_SCENARIO: &str = "recorded-agent-default";

/// True when `scenario` names a registered scenario that locks
/// `timing_mode: agentic_replay`.
///
/// The export lowering reads this without the workload scenario registry;
/// `aiperf_workloads::agentx::scenario` tests hold it equal to the registry's own
/// `scenario_drops_agentic_overflow_records` for every registered name.
#[must_use]
pub fn scenario_locks_agentic_replay(scenario: Option<&str>) -> bool {
    matches!(
        scenario,
        Some(
            AGENTX_SCENARIO
                | AGENTX_PRESET_SCENARIO
                | RECORDED_AGENT_DEFAULT_SCENARIO
                | AGENTPERF_V2_SCENARIO
        )
    )
}

/// Version of the native AgentX provenance object.
pub const PROVENANCE_SCHEMA_VERSION: &str = "agentx-provenance-v1";
/// InferenceX's canonical AgentX scenario name.
pub const INFERENCEX_AGENTX_SCENARIO: &str = "inferencex-agentx-mvp";
/// Minimum profiling metric coverage required for canonical AgentX results.
pub const AGENTX_MIN_COVERAGE_RATIO: f64 = 0.95;

fn default_execution_variant() -> String {
    "canonical".to_owned()
}

/// Execution variant identity accepted by the provenance boundary.
///
/// Environment values are not trusted as arbitrary identity. Unknown or
/// missing values become `unresolved` and cannot masquerade as canonical.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentxExecutionVariant {
    /// InferenceX canonical execution.
    Canonical,
    /// Fast diagnostic execution.
    Fast,
    /// Explicit diagnostic execution.
    Diagnostic,
    /// Missing or invalid producer identity.
    Unresolved,
}

impl AgentxExecutionVariant {
    /// Parse a producer-supplied variant without accepting arbitrary labels.
    pub fn from_env(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("canonical") => Self::Canonical,
            Some("fast") => Self::Fast,
            Some("diagnostic") => Self::Diagnostic,
            _ => Self::Unresolved,
        }
    }

    /// Stable wire spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Canonical => "canonical",
            Self::Fast => "fast",
            Self::Diagnostic => "diagnostic",
            Self::Unresolved => "unresolved",
        }
    }

    /// Whether the value came from the accepted identity set.
    pub const fn is_trusted(self) -> bool {
        !matches!(self, Self::Unresolved)
    }
}

/// Dataset source and selection identity.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentxDatasetProvenance {
    /// Source kind (`public` or `file`).
    pub source_type: String,
    /// Authored catalog alias, when one was selected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alias: Option<String>,
    /// Native loader/format identifier.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loader: Option<String>,
    /// Hugging Face repository coordinate, when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_dataset: Option<String>,
    /// Hugging Face subset/configuration.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_subset: Option<String>,
    /// Hugging Face split.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_split: Option<String>,
    /// Resolved immutable revision, when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_revision: Option<String>,
    /// Corpus variant, for example `256k`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    /// Authored entry cap.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entries_requested: Option<u32>,
    /// Resolved post-filter entry count, when the loader reports it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entries_actual: Option<u32>,
    /// Distinct trace count after filtering, when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distinct_traces: Option<u32>,
    /// Context admission cap.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_context_length: Option<i64>,
    /// Sampling policy identity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampling_strategy: Option<String>,
    /// Effective sampler identity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    /// Whether trace wrapping was explicitly allowed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allow_dataset_wrap: Option<bool>,
    /// Whether the run actually wrapped the finite corpus.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dataset_wrap_used: Option<bool>,
    /// Stable filtering/selection identity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filter_identity: Option<String>,
    /// Context accumulation mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_mode: Option<String>,
    /// Whether tool-shaped message synthesis was enabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_shaped_messages: Option<bool>,
    /// Whether a forked child's first turn kept the parent's message layout.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fork_parent_messages: Option<bool>,
}

/// Replay semantics that affect comparability.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentxReplayProvenance {
    /// `recorded` is canonical; `live` is an explicitly different experiment.
    pub assistant_response_mode: String,
    /// Canonical, diagnostic, or fast execution mode.
    #[serde(default = "default_execution_variant")]
    pub execution_variant: String,
    /// Cache-bust placement used by the request composer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_bust_target: Option<String>,
}

/// Deterministic AgentX trajectory and phase inputs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentxTimingProvenance {
    /// Effective replay timing mode.
    pub execution_mode: String,
    /// Seed used for trace/lane selection.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub random_seed: Option<u64>,
    /// Effective lower trajectory-start ratio.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trajectory_start_min_ratio: Option<f64>,
    /// Effective upper trajectory-start ratio.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trajectory_start_max_ratio: Option<f64>,
    /// Global idle-gap cap in seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_idle_gap_cap_seconds: Option<f64>,
    /// Profile phase duration in seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile_duration_seconds: Option<f64>,
    /// Sustained cache-pressure warmup duration in seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agentic_cache_warmup_duration_seconds: Option<f64>,
    /// Warmup request budget per active lane.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warmup_requests_per_lane: Option<u32>,
    /// Grace period around the agentic warmup barrier.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agentic_warmup_grace_period_seconds: Option<f64>,
}

/// Timeout layers that must not be conflated in later analysis.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentxTimeoutProvenance {
    /// Per-request endpoint timeout.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_timeout_seconds: Option<f64>,
    /// Dataset-side timeout, when a source declares one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dataset_timeout_seconds: Option<f64>,
    /// Profile duration, repeated here for consumers that inspect only timeout
    /// metadata. It is not an allocation or request timeout.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile_timeout_seconds: Option<f64>,
    /// External allocation timeout, if supplied by the runner environment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allocation_timeout_seconds: Option<f64>,
}

/// Native, run-local AgentX provenance emitted inside `run_info.agentx`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentxProvenance {
    /// Schema identifier for this object.
    pub schema_version: String,
    /// Resolved AgentX scenario.
    pub scenario: String,
    /// Native validation result for this run. This does not authorize
    /// workflow-level canonicality or publication.
    pub native_submission_valid: Option<bool>,
    /// True when this envelope is evidence-only and no final coverage outcome
    /// was available at export time.
    #[serde(default)]
    pub evidence_only: bool,
    /// Static scenario-lock result, when the resolved run carried enough
    /// information to evaluate it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scenario_locks_valid: Option<bool>,
    /// Final metric coverage ratio, when post-run analysis supplied it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coverage_ratio: Option<f64>,
    /// Stable native reasons that made the run non-comparable.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub native_submission_invalid_reasons: Vec<String>,
    /// Dataset source and selection identity.
    pub dataset: AgentxDatasetProvenance,
    /// Replay semantics.
    pub replay: AgentxReplayProvenance,
    /// Timing and deterministic selection inputs.
    pub timing: AgentxTimingProvenance,
    /// Distinct timeout layers.
    pub timeouts: AgentxTimeoutProvenance,
    /// Exact redacted command used to launch this run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    /// Digest of the redacted resolved config.
    pub config_digest: String,
    /// Hardware description supplied by the endpoint owner.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hardware: Option<String>,
    /// Endpoint placement (`local`, `remote`, or an authored label).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub endpoint_placement: Option<String>,
    /// Runner image identity, when the runner supplies one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    /// Ordered model identities used by the run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
    /// Endpoint/runtime topology identity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub topology: Option<String>,
    /// Effective active lane count.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_lanes: Option<u32>,
    /// Native runtime worker-group count.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worker_groups: Option<u32>,
    /// Native runtime worker count.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workers: Option<u32>,
}

impl AgentxProvenance {
    /// Decode a report envelope while enforcing the pinned schema version.
    ///
    /// `deny_unknown_fields` prevents a newer producer from silently changing
    /// the meaning of an older consumer. A consumer that understands a future
    /// version must opt into it explicitly.
    pub fn decode(value: &serde_json::Value) -> Result<Self, String> {
        let provenance: Self =
            serde_json::from_value(value.clone()).map_err(|error| error.to_string())?;
        provenance.validate_schema()?;
        Ok(provenance)
    }

    /// Build the typed run-info adapter consumed by AgentX artifact manifests.
    pub fn to_run_info(&self) -> serde_json::Value {
        serde_json::json!({ "agentx": self })
    }

    /// Decode the typed run-info adapter emitted by a run exporter or manifest.
    pub fn from_run_info(value: &serde_json::Value) -> Result<Self, String> {
        let agentx = value
            .get("agentx")
            .ok_or_else(|| "run_info is missing the agentx provenance object".to_owned())?;
        Self::decode(agentx)
    }

    /// Validate the wire version before a consumer uses the metadata.
    pub fn validate_schema(&self) -> Result<(), String> {
        if self.schema_version == PROVENANCE_SCHEMA_VERSION {
            Ok(())
        } else {
            Err(format!(
                "unsupported AgentX provenance schema version {:?}; expected {:?}",
                self.schema_version, PROVENANCE_SCHEMA_VERSION
            ))
        }
    }

    /// Construct a provenance object with the schema and scenario identity
    /// fixed by the native owner.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        scenario: impl Into<String>,
        native_submission_valid: Option<bool>,
        native_submission_invalid_reasons: Vec<String>,
        dataset: AgentxDatasetProvenance,
        replay: AgentxReplayProvenance,
        timing: AgentxTimingProvenance,
        timeouts: AgentxTimeoutProvenance,
        command: Option<String>,
        config_digest: impl Into<String>,
        hardware: Option<String>,
        endpoint_placement: Option<String>,
        image: Option<String>,
    ) -> Self {
        Self {
            schema_version: PROVENANCE_SCHEMA_VERSION.to_owned(),
            scenario: scenario.into(),
            native_submission_valid,
            evidence_only: native_submission_valid.is_none(),
            scenario_locks_valid: None,
            coverage_ratio: None,
            native_submission_invalid_reasons,
            dataset,
            replay,
            timing,
            timeouts,
            command,
            config_digest: config_digest.into(),
            hardware,
            endpoint_placement,
            image,
            models: Vec::new(),
            topology: None,
            active_lanes: None,
            worker_groups: None,
            workers: None,
        }
    }

    /// Attach static topology and selection identity without changing the
    /// schema/version contract.
    pub fn with_identity(
        mut self,
        models: Vec<String>,
        topology: Option<String>,
        active_lanes: Option<u32>,
        worker_groups: Option<u32>,
        workers: Option<u32>,
    ) -> Self {
        self.models = models;
        self.topology = topology;
        self.active_lanes = active_lanes;
        self.worker_groups = worker_groups;
        self.workers = workers;
        self
    }

    /// Attach scheduler-owned scenario and post-run outcomes.
    ///
    /// The runtime producer may export evidence before these values exist. A
    /// coordinator or collector adapter that owns the actual lock/coverage
    /// results can call this sink later without reimplementing provenance
    /// identity or changing the wire envelope.
    pub fn with_outcomes<I>(
        mut self,
        native_submission_valid: Option<bool>,
        scenario_locks_valid: Option<bool>,
        coverage_ratio: Option<f64>,
        invalid_reasons: I,
    ) -> Result<Self, String>
    where
        I: IntoIterator<Item = String>,
    {
        let invalid_reasons: Vec<String> = invalid_reasons.into_iter().collect();
        if let Some(ratio) = coverage_ratio
            && (!ratio.is_finite() || !(0.0..=1.0).contains(&ratio))
        {
            return Err(format!("invalid AgentX coverage ratio {ratio:?}"));
        }
        let complete = scenario_locks_valid.is_some() && coverage_ratio.is_some();
        if native_submission_valid.is_some() && !complete {
            return Err(
                "native AgentX validity requires both scenario-lock and coverage outcomes"
                    .to_owned(),
            );
        }
        if native_submission_valid == Some(true)
            && (scenario_locks_valid != Some(true)
                || coverage_ratio.is_none_or(|ratio| ratio < AGENTX_MIN_COVERAGE_RATIO)
                || !invalid_reasons.is_empty())
        {
            return Err(
                "native AgentX validity cannot be true with failed or incomplete outcomes"
                    .to_owned(),
            );
        }
        if native_submission_valid == Some(false)
            && scenario_locks_valid == Some(true)
            && coverage_ratio.is_some_and(|ratio| ratio >= AGENTX_MIN_COVERAGE_RATIO)
            && invalid_reasons.is_empty()
        {
            return Err("native AgentX validity cannot be false with clean outcomes".to_owned());
        }
        self.native_submission_valid = native_submission_valid;
        self.evidence_only = native_submission_valid.is_none()
            || scenario_locks_valid.is_none()
            || coverage_ratio.is_none();
        self.scenario_locks_valid = scenario_locks_valid;
        self.coverage_ratio = coverage_ratio;
        self.native_submission_invalid_reasons
            .retain(|reason| reason != "scenario_lock_outcome_unavailable");
        self.native_submission_invalid_reasons
            .retain(|reason| reason != "coverage_outcome_unavailable");
        if scenario_locks_valid.is_none() {
            self.native_submission_invalid_reasons
                .push("scenario_lock_outcome_unavailable".to_owned());
        }
        if coverage_ratio.is_none() {
            self.native_submission_invalid_reasons
                .push("coverage_outcome_unavailable".to_owned());
        }
        self.native_submission_invalid_reasons
            .extend(invalid_reasons);
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provenance_serialization_is_stable_and_distinguishes_native_validity() {
        let provenance = AgentxProvenance::new(
            INFERENCEX_AGENTX_SCENARIO,
            Some(false),
            vec!["unsafe_override".to_owned()],
            AgentxDatasetProvenance {
                source_type: "public".to_owned(),
                alias: Some("semianalysis_cc_traces_weka_062126".to_owned()),
                loader: Some("weka_trace".to_owned()),
                hf_dataset: Some("semianalysisai/cc-traces-weka-062126".to_owned()),
                hf_subset: Some("default".to_owned()),
                hf_split: Some("train".to_owned()),
                hf_revision: Some("pinned-revision".to_owned()),
                variant: Some("full_context".to_owned()),
                entries_requested: Some(393),
                entries_actual: Some(393),
                distinct_traces: Some(393),
                max_context_length: None,
                sampling_strategy: Some("sequential".to_owned()),
                sampler: Some("sequential".to_owned()),
                allow_dataset_wrap: Some(false),
                dataset_wrap_used: Some(false),
                filter_identity: Some("max_context_length:none".to_owned()),
                context_mode: Some("deltas_without_responses".to_owned()),
                tool_shaped_messages: Some(false),
                fork_parent_messages: Some(true),
            },
            AgentxReplayProvenance {
                assistant_response_mode: "recorded".to_owned(),
                execution_variant: "canonical".to_owned(),
                cache_bust_target: Some("first_turn_prefix".to_owned()),
            },
            AgentxTimingProvenance {
                execution_mode: "agentic_replay".to_owned(),
                random_seed: Some(7),
                trajectory_start_min_ratio: Some(0.0),
                trajectory_start_max_ratio: Some(1.0),
                system_idle_gap_cap_seconds: Some(10.0),
                profile_duration_seconds: Some(1800.0),
                agentic_cache_warmup_duration_seconds: None,
                warmup_requests_per_lane: Some(10),
                agentic_warmup_grace_period_seconds: None,
            },
            AgentxTimeoutProvenance {
                request_timeout_seconds: Some(21_600.0),
                dataset_timeout_seconds: None,
                profile_timeout_seconds: Some(1800.0),
                allocation_timeout_seconds: None,
            },
            Some("aiperf profile ...".to_owned()),
            "sha256:abc",
            Some("B200".to_owned()),
            Some("remote".to_owned()),
            None,
        );

        let value = serde_json::to_value(&provenance).expect("serialize provenance");
        assert_eq!(value["schema_version"], PROVENANCE_SCHEMA_VERSION);
        assert_eq!(value["native_submission_valid"], false);
        assert_eq!(
            value["native_submission_invalid_reasons"],
            serde_json::json!(["unsafe_override"])
        );
        assert_eq!(
            value["dataset"]["hf_dataset"],
            "semianalysisai/cc-traces-weka-062126"
        );
        assert_eq!(value["replay"]["assistant_response_mode"], "recorded");
        assert_eq!(value["replay"]["execution_variant"], "canonical");
        assert_eq!(value["timing"]["trajectory_start_max_ratio"], 1.0);
        assert!(value["image"].is_null());
        let decoded = AgentxProvenance::decode(&value).expect("decode provenance");
        assert_eq!(decoded, provenance);
        let run_info = provenance.to_run_info();
        assert_eq!(
            AgentxProvenance::from_run_info(&run_info).expect("decode run-info adapter"),
            provenance
        );

        let mut prior_v1 = value.clone();
        prior_v1
            .as_object_mut()
            .expect("provenance object")
            .remove("evidence_only");
        prior_v1["replay"]
            .as_object_mut()
            .expect("replay object")
            .remove("execution_variant");
        let prior = AgentxProvenance::decode(&prior_v1).expect("decode prior v1 envelope");
        assert_eq!(prior.replay.execution_variant, "canonical");
        assert!(!prior.evidence_only);

        let completed = provenance
            .clone()
            .with_outcomes(Some(true), Some(true), Some(1.0), Vec::<String>::new())
            .expect("clean outcomes");
        assert_eq!(completed.native_submission_valid, Some(true));
        assert!(!completed.evidence_only);
        assert_eq!(completed.scenario_locks_valid, Some(true));
        assert_eq!(completed.coverage_ratio, Some(1.0));
        assert_eq!(
            completed.native_submission_invalid_reasons,
            vec!["unsafe_override"]
        );

        let error = provenance
            .clone()
            .with_outcomes(Some(false), Some(true), None, Vec::<String>::new())
            .expect_err("reject partial native validity");
        assert!(error.contains("requires both"));
        let partial = provenance
            .clone()
            .with_outcomes(None, Some(true), None, Vec::<String>::new())
            .expect("partial evidence");
        assert!(partial.evidence_only);
        assert_eq!(
            partial.native_submission_invalid_reasons,
            vec!["unsafe_override", "coverage_outcome_unavailable"]
        );
        assert_eq!(
            AgentxExecutionVariant::from_env(Some("canonical")).as_str(),
            "canonical"
        );
        assert!(!AgentxExecutionVariant::from_env(None).is_trusted());
        assert_eq!(
            AgentxExecutionVariant::from_env(Some("custom")).as_str(),
            "unresolved"
        );

        let mut unknown = value.clone();
        unknown["unexpected"] = serde_json::json!(true);
        assert!(AgentxProvenance::decode(&unknown).is_err());

        let mut unsupported = value;
        unsupported["schema_version"] = serde_json::json!("agentx-provenance-v2");
        let error = AgentxProvenance::decode(&unsupported).expect_err("reject future schema");
        assert!(error.contains("unsupported AgentX provenance schema version"));
    }
}
