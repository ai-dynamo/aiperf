// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime-owned input preparation and registry projection for strict runs.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::num::NonZeroU64;
use std::str::FromStr;

use anyhow::{Result, anyhow, bail, ensure};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Value, value::RawValue};

use aiperf_core::config::model::dataset::Dataset;
use aiperf_core::config::model::telemetry::DEFAULT_DCGM_ENDPOINTS;
use aiperf_core::config::model::transport::Transport;
use aiperf_core::transport_http_wire::transport::headers::dynamo_session_id_from_correlation_id_enabled;
use aiperf_core::transport_http_wire::transport::url::append_url_path_suffix;
use {aiperf_core::config::model::BenchmarkRun, aiperf_core::config::model::DispatchMode};
use {
    aiperf_core::config::model::phase::Phase, aiperf_core::config::model::phase::PhaseKind,
    aiperf_core::config::model::phase::PhaseRole,
    aiperf_core::config::model::phase::infer_phase_role,
};
use {
    aiperf_core::config::model::workload_kind::WorkloadKind,
    aiperf_core::config::model::workload_kind::workload_kind,
};
use {
    aiperf_core::protocol::protocol_dto::MetricsSpec,
    aiperf_core::protocol::protocol_dto::ModelsSpec,
    aiperf_core::protocol::protocol_dto::PhaseSpec,
};
use {
    aiperf_core::protocol::sidecar_input::AuthoredSidecarInput,
    aiperf_core::protocol::sidecar_input::CONTENT_SERVER_SIDECAR_ID,
    aiperf_core::protocol::sidecar_input::GPU_TELEMETRY_SIDECAR_ID,
    aiperf_core::protocol::sidecar_input::LIVE_STREAMING_SIDECAR_ID,
    aiperf_core::protocol::sidecar_input::NETWORK_LATENCY_SIDECAR_ID,
    aiperf_core::protocol::sidecar_input::SERVER_METRICS_SIDECAR_ID,
    aiperf_core::protocol::sidecar_input::SERVER_METRICS_STORAGE_FLUSH_BYTES_ENV,
    aiperf_core::protocol::sidecar_input::SERVER_METRICS_STORAGE_MAX_BYTES_ENV,
};

#[cfg(any(test, feature = "test-util"))]
use crate::dataset::loaders::format_resolution::{
    DatasetFormatResolution, resolve_graph_dataset_formats,
};

use crate::input::graph_input::generated_agent;

/// Open identifier selected through a frozen runner registry.
///
/// IDs deliberately use a small wire-safe grammar so they can be used as
/// deterministic registry keys, report values, and extension namespaces.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ComponentId(String);

impl ComponentId {
    /// Return the normalized identifier.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consume the wrapper and return its owned identifier.
    pub fn into_string(self) -> String {
        self.0
    }
}

impl fmt::Display for ComponentId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl FromStr for ComponentId {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        // Normalize case and `-`→`_` through the shared seam (every
        // discriminant matches Python's `_normalize_name`), then enforce the
        // strict runner-id grammar on the normalized form.
        let normalized = aiperf_core::registry::registry_id::normalize_ident(value);
        let mut bytes = normalized.bytes();
        let Some(first) = bytes.next() else {
            return Err("runner component ID cannot be empty".into());
        };
        if !first.is_ascii_lowercase() {
            return Err(format!(
                "runner component ID {value:?} must start with a lowercase ASCII letter"
            ));
        }
        if !bytes.all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_') {
            return Err(format!(
                "runner component ID {value:?} may contain only lowercase ASCII letters, digits, and underscores"
            ));
        }
        Ok(Self(normalized))
    }
}

impl Serialize for ComponentId {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ComponentId {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        value.parse().map_err(serde::de::Error::custom)
    }
}

/// The oracle `WorkerManager` worker-count policy: the authored count or
/// `max(1, min(int(cpu_count * utilization) - 1, cap))`, capped at the maximum
/// profiling-phase concurrency (no worker beyond the in-flight credit slots),
/// then floored at `workers_min` (or one).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkerCountPolicy {
    /// CPUs this process may use (affinity mask and cgroup CPU quota applied).
    pub cpu_count: u64,
    /// Fraction of the CPUs the default targets
    /// (`Environment.WORKER.CPU_UTILIZATION_FACTOR`).
    pub cpu_utilization: f64,
    /// Absolute ceiling on the default (`Environment.WORKER.MAX_WORKERS_CAP`).
    pub max_workers_cap: u64,
}

/// Environment override for [`WorkerCountPolicy::cpu_utilization`]
/// (oracle `Environment.WORKER.CPU_UTILIZATION_FACTOR`).
///
/// @env type: f64
/// @env default: const
/// @env description: Factor multiplied by the CPU count the process may use (its affinity mask and cgroup CPU quota applied) to derive the default worker count when `runtime.workers` is unset: `max(1, min(int(cpu_count * factor) - 1, AIPERF_WORKER_MAX_WORKERS_CAP))`, matching Python's `AIPERF_WORKER_CPU_UTILIZATION_FACTOR`. Accepted range is 0.1-1.0. Read once per engine process. A malformed, non-finite, or out-of-range value fails the run.
const WORKER_CPU_UTILIZATION_FACTOR_ENV: &str = "AIPERF_WORKER_CPU_UTILIZATION_FACTOR";
const DEFAULT_WORKER_CPU_UTILIZATION_FACTOR: f64 = 0.75;
/// Environment override for [`WorkerCountPolicy::max_workers_cap`]
/// (oracle `Environment.WORKER.MAX_WORKERS_CAP`).
///
/// @env type: u64
/// @env default: const
/// @env description: Absolute ceiling on the default worker count derived from the CPU count, matching Python's `AIPERF_WORKER_MAX_WORKERS_CAP`. Accepted range is 1-10000. Does not cap an authored `runtime.workers`. Read once per engine process. A malformed or out-of-range value fails the run.
const WORKER_MAX_WORKERS_CAP_ENV: &str = "AIPERF_WORKER_MAX_WORKERS_CAP";
const DEFAULT_WORKER_MAX_WORKERS_CAP: u64 = 32;

/// Absolute ceiling for an admissible worker width: the upper bound
/// `AIPERF_WORKER_MAX_WORKERS_CAP` accepts, shared so the credit-lane width
/// contract and the engine's worker policy never disagree on the maximum.
pub const MAX_ADMISSIBLE_WORKER_WIDTH: u64 = 10_000;

impl WorkerCountPolicy {
    /// The oracle's policy over this host's CPU count, with the
    /// `AIPERF_WORKER_*` overrides applied. Resolved once per process (as the
    /// oracle's `Environment` settings are); every later run reuses the same
    /// result, including a validation failure.
    pub fn for_host() -> Result<Self> {
        static RESOLVED: std::sync::OnceLock<std::result::Result<WorkerCountPolicy, String>> =
            std::sync::OnceLock::new();
        RESOLVED
            .get_or_init(|| {
                let read = |name: &'static str| {
                    aiperf_core::env::read_raw(name).map_err(|error| error.to_string())
                };
                Self::with_cpu_count(host_cpu_count())
                    .with_overrides(
                        read(WORKER_CPU_UTILIZATION_FACTOR_ENV)?.as_deref(),
                        read(WORKER_MAX_WORKERS_CAP_ENV)?.as_deref(),
                    )
                    .map_err(|error| format!("{error:#}"))
            })
            .clone()
            .map_err(|error| anyhow!(error))
    }

    /// Apply raw environment overrides with the oracle's validation
    /// (`CPU_UTILIZATION_FACTOR` in `[0.1, 1.0]`, `MAX_WORKERS_CAP` in
    /// `[1, 10000]`).
    pub fn with_overrides(
        mut self,
        cpu_utilization: Option<&str>,
        max_workers_cap: Option<&str>,
    ) -> Result<Self> {
        if let Some(raw) = cpu_utilization {
            let value: f64 = raw.trim().parse().map_err(|_| {
                anyhow!("{WORKER_CPU_UTILIZATION_FACTOR_ENV} must be a number, got {raw:?}")
            })?;
            ensure!(
                value.is_finite() && (0.1..=1.0).contains(&value),
                "{WORKER_CPU_UTILIZATION_FACTOR_ENV} must be in [0.1, 1.0], got {raw:?}"
            );
            self.cpu_utilization = value;
        }
        if let Some(raw) = max_workers_cap {
            let value: u64 = raw.trim().parse().map_err(|_| {
                anyhow!("{WORKER_MAX_WORKERS_CAP_ENV} must be an integer, got {raw:?}")
            })?;
            ensure!(
                (1..=MAX_ADMISSIBLE_WORKER_WIDTH).contains(&value),
                "{WORKER_MAX_WORKERS_CAP_ENV} must be in [1, 10000], got {raw:?}"
            );
            self.max_workers_cap = value;
        }
        Ok(self)
    }

    /// The oracle's defaults over an explicit CPU count.
    pub const fn with_cpu_count(cpu_count: u64) -> Self {
        Self {
            cpu_count,
            cpu_utilization: DEFAULT_WORKER_CPU_UTILIZATION_FACTOR,
            max_workers_cap: DEFAULT_WORKER_MAX_WORKERS_CAP,
        }
    }

    /// The worker count when `runtime.workers` is unset.
    pub fn default_workers(&self) -> u64 {
        let scaled = (self.cpu_count as f64 * self.cpu_utilization) as u64;
        scaled.saturating_sub(1).min(self.max_workers_cap).max(1)
    }

    /// Resolve the run's worker count.
    pub fn resolve(
        &self,
        workers: Option<u64>,
        workers_min: Option<u64>,
        max_concurrency: Option<u64>,
    ) -> u64 {
        let mut resolved = workers.unwrap_or_else(|| self.default_workers());
        if let Some(max_concurrency) = max_concurrency
            && max_concurrency < resolved
        {
            resolved = max_concurrency;
        }
        // Python's `workers_min or 1`: an authored zero floors at one too.
        resolved.max(workers_min.filter(|&minimum| minimum > 0).unwrap_or(1))
    }
}

/// The CPUs this process may actually run on: the scheduler affinity mask and
/// any cgroup CPU quota, as `std::thread::available_parallelism` resolves them.
///
/// Python's `multiprocessing.cpu_count()` reads every online CPU instead, which
/// inside a CPU-limited pod or under `taskset` sizes the worker pool for the
/// whole node: the surplus threads only add throttling and context switches
/// that land as latency on measured requests. The oracle's
/// `max(1, min(int(cpus * 0.75) - 1, 32))` formula is applied unchanged to
/// this budget, so the two agree wherever the process may use every CPU.
fn host_cpu_count() -> u64 {
    std::thread::available_parallelism()
        .map(|n| n.get() as u64)
        .unwrap_or(1)
}

/// Every online CPU on the host, as Python's `multiprocessing.cpu_count()`
/// reports it, or `None` when unknown.
fn online_cpu_count() -> Option<u64> {
    #[cfg(unix)]
    {
        // SAFETY: `sysconf` reads a process-independent system constant and has
        // no memory-safety preconditions.
        let online = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
        if online > 0 {
            return Some(online as u64);
        }
    }
    None
}

/// Say once per process that a CPU-limited run sizes an unset worker count
/// from fewer CPUs than the host's online count (and Python) would, and how to
/// override; it fires whether or not this run's count was authored. Called from the engine's execution entry, not from planning,
/// so a parent that plans and then spawns the engine does not repeat it.
pub fn note_limited_cpu_budget() {
    static NOTED: std::sync::Once = std::sync::Once::new();
    NOTED.call_once(|| {
        note_limited_cpu_budget_for(host_cpu_count(), online_cpu_count());
    });
}

fn note_limited_cpu_budget_for(cpu_budget: u64, online_cpus: Option<u64>) {
    if let Some(online_cpus) = online_cpus
        && cpu_budget < online_cpus
    {
        tracing::info!(
            cpu_budget,
            online_cpus,
            "this process may run on fewer CPUs than are online (affinity mask or cgroup \
             CPU quota); an unset worker count is sized from that budget, and \
             --workers-max overrides it"
        );
    }
}

/// The largest concurrency any profiling phase declares, or `None` when no
/// profiling phase declares one (uncapped request-rate or fixed schedule, ...).
/// Oracle `WorkerManager._max_concurrency_from_run`.
pub fn max_profiling_concurrency(phases: &[Phase]) -> Option<u64> {
    phases
        .iter()
        .filter(|phase| {
            infer_phase_role(&phase.common.name, phase.common.kind) == Some(PhaseRole::Profiling)
        })
        .filter_map(|phase| match &phase.kind {
            PhaseKind::Concurrency { concurrency } => Some(*concurrency),
            PhaseKind::Poisson { concurrency, .. }
            | PhaseKind::NeymanScott { concurrency, .. }
            | PhaseKind::BartlettLewis { concurrency, .. }
            | PhaseKind::Cox { concurrency, .. }
            | PhaseKind::Gamma { concurrency, .. }
            | PhaseKind::Constant { concurrency, .. }
            | PhaseKind::UserCentric { concurrency, .. }
            | PhaseKind::FixedSchedule { concurrency, .. } => *concurrency,
            // A `source_paced` concurrency counts root sessions, each fanning
            // out into many requests, so it is no request concurrency target.
            PhaseKind::SourcePaced { .. } => None,
        })
        .map(u64::from)
        .max()
}

/// Project the typed transport into the narrow registry-owned factory input.
pub fn factory_transport_input(run: &BenchmarkRun) -> Result<(ComponentId, Box<RawValue>)> {
    transport_component(run.cfg.transport.as_ref())
}

/// Project a direct test run through the same normalization as registry selection.
///
/// A `test-support` hook, gated with the rest of this crate's fixture surface;
/// it is `pub` rather than `pub(crate)` because the feature exists precisely so
/// a downstream crate's tests can reach it.
#[cfg(any(test, feature = "test-util"))]
pub fn factory_workload_input(run: &BenchmarkRun) -> Result<(ComponentId, Box<RawValue>)> {
    let mut resolved = run.clone();
    let format_resolution = resolve_graph_dataset_formats(
        &mut resolved,
        &crate::dataset::loaders::LoaderRegistry::with_builtin_formats()?,
    )?;
    aiperf_core::config::validate::validate_finite_replay_format_resolution(
        &resolved.cfg,
        matches!(format_resolution, DatasetFormatResolution::Deferred),
    )?;
    factory_workload_input_resolved(&resolved)
}

/// Static admission never acquires remote data. A parent, controller, or hosted
/// preparation step must supply the manifest-resolved format before selection.
#[cfg(feature = "remote-datasets")]
pub(crate) fn ensure_remote_graph_formats_prepared(run: &BenchmarkRun) -> Result<()> {
    if workload_kind(&run.cfg) != WorkloadKind::Graph && run.cfg.replay_engine.is_none() {
        return Ok(());
    }
    for dataset in run.cfg.datasets.iter().flatten() {
        let Dataset::File(file) = dataset else {
            continue;
        };
        if file.format.is_none()
            && file
                .path
                .as_deref()
                .is_some_and(crate::dataset::remote::is_remote_ref)
        {
            bail!(
                "remote graph dataset format is unresolved; prepare and pin it before static admission"
            );
        }
    }
    Ok(())
}

/// Project a run whose omitted graph formats have already been resolved.
pub fn factory_workload_input_resolved(run: &BenchmarkRun) -> Result<(ComponentId, Box<RawValue>)> {
    #[cfg(feature = "remote-datasets")]
    ensure_remote_graph_formats_prepared(run)?;
    run.validate_run_outer()?;
    let is_generated_agent = run
        .cfg
        .datasets
        .as_ref()
        .and_then(|datasets| datasets.first())
        .is_some_and(generated_agent::is_generated_agent_dataset);
    if is_generated_agent {
        let dynamo_session_id_from_correlation_id = dynamo_session_id_from_correlation_id_enabled()
            .map_err(|error| anyhow!("generated_agent run: {error}"))?;
        generated_agent::refuse_unrunnable_run(run, dynamo_session_id_from_correlation_id)?;
    }
    let workload_kind = workload_kind(&run.cfg);
    let dataset_streams = dataset_streams_for_run(run)?;
    // The typed dataset must reach the encode below: projecting it through
    // `serde_json::to_value` here would re-parse a retained raw `records`
    // member into the 64-bit `Value` domain and round recorded identifiers
    // before any adapter or recorded input sees them.
    let dataset = if dataset_streams.is_some() {
        None
    } else {
        Some(
            run.cfg
                .datasets
                .as_ref()
                .and_then(|datasets| datasets.first())
                .ok_or_else(|| anyhow!("run.cfg.datasets must contain one dataset"))?,
        )
    };
    let worker_count = worker_count_for_run(run)?;
    let tokenizer = tokenizer_for_run(run)?;
    let effective_phases = aiperf_core::config::model::phase::resolve_weka_graph_phases(&run.cfg)
        .map_err(anyhow::Error::msg)?;
    // Project the authored phases onto the strict scheduler contract before
    // encoding the workload config. The conversion is exhaustive and checked
    // at compile time (see `TryFrom<&Phase> for PhaseSpec`); it drops
    // `timing_mode`, which remains on the complete `BenchmarkRun` so scenario
    // validation sees the resolved policy but is not a scheduling field of
    // `PhaseSpec`.
    let phases: Option<Vec<PhaseSpec>> = match run.cfg.phases.as_ref() {
        Some(_) => Some(
            effective_phases
                .iter()
                .map(PhaseSpec::try_from)
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|error| anyhow!("run.cfg.phases: {error}"))?,
        ),
        None => None,
    };
    let phases =
        serde_json::to_value(&phases).map_err(|error| anyhow!("run.cfg.phases: {error}"))?;
    // Per-run failure policy is not an authoring field: each native workload
    // selects its own closed default when no policy is supplied. The
    // `generated_agent` graph source alone projects `continue`: a failed
    // planned request releases its successors, as in the agent-loadgen oracle,
    // so offered load and session shape stay as planned under errors.
    let failure_policy = if is_generated_agent {
        serde_json::json!("continue")
    } else {
        serde_json::Value::Null
    };
    let mut config = match (workload_kind, dataset) {
        (WorkloadKind::ShadowReplay, _) => {
            let streams = dataset_streams.as_ref().ok_or_else(|| {
                anyhow!(
                    "run.cfg.dataset_streams and run.cfg.shadow_replay must be authored together"
                )
            })?;
            let replay = &streams.shadow_replay;
            let stream = streams
                .items
                .iter()
                .find(|item| item.id == replay.stream)
                .ok_or_else(|| {
                    anyhow!(
                        "run.cfg.shadow_replay.stream {:?} names no configured dataset stream",
                        replay.stream
                    )
                })?;
            let digest = streams.reliability_policy_digest.ok_or_else(|| {
                anyhow!("run.cfg.dataset_streams carries no reliability policy digest; the resource was not projected from the authored policy")
            })?;
            serde_json::json!({
                "worker_count": worker_count,
                "source": stream.source.id.as_str(),
                "format": stream.format.id.as_str(),
                "session_program": stream.session_program.id.as_str(),
                "phases": phases,
                "reliability_policy_digest": digest,
            })
        }
        (WorkloadKind::StaticAccuracy, Some(dataset)) => {
            let accuracy = run.cfg.accuracy.as_ref().ok_or_else(|| {
                anyhow!("workload_kind is StaticAccuracy but cfg.accuracy is absent")
            })?;
            serde_json::json!({
                "worker_count": worker_count,
                "dataset": dataset,
                "tokenizer": tokenizer,
                "phases": phases,
                "accuracy": {
                    "benchmark": accuracy.benchmark,
                    "tasks": accuracy.tasks,
                    "n_shots": accuracy.n_shots,
                    "enable_cot": accuracy.enable_cot,
                    "grader": accuracy.grader,
                    "grader_engine": accuracy.grader_engine,
                    "system_prompt": accuracy.system_prompt,
                    // The declared default interpreter. The launch resolves
                    // `AIPERF_ACCURACY_PYTHON` first and falls back to this
                    // value; `python` on `PATH` is the documented default.
                    "python_executable": "python",
                    "worker_module": "aiperf.rust_shims.accuracy_worker",
                    "verbose": accuracy.verbose,
                },
            })
        }
        (WorkloadKind::StaticAccuracy, None) => bail!("static accuracy requires a finite dataset"),
        (WorkloadKind::Agent, Some(dataset)) => {
            let agent = run
                .cfg
                .agent
                .as_ref()
                .ok_or_else(|| anyhow!("workload_kind is Agent but cfg.agent is absent"))?;
            serde_json::json!({
                "worker_count": worker_count,
                "dataset": dataset,
                "tokenizer": tokenizer,
                "phases": phases,
                "agent": serde_json::to_value(agent)
                    .map_err(|error| anyhow!("run.cfg.agent: {error}"))?,
            })
        }
        (_, Some(dataset)) => serde_json::json!({
            "worker_count": worker_count,
            "dataset": dataset,
            "tokenizer": tokenizer,
            "phases": phases,
            "failure_policy": failure_policy,
        }),
        (_, None) => bail!("run.cfg must contain exactly one dataset"),
    };
    if matches!(workload_kind, WorkloadKind::Scheduled | WorkloadKind::Graph) {
        config["ignore_trace_delays"] = serde_json::json!(run.cfg.ignore_trace_delays);
    }
    if workload_kind == WorkloadKind::Graph {
        config["replay_engine"] = serde_json::json!(run.cfg.replay_engine);
        config["burst_phase_starts"] =
            serde_json::json!(run.cfg.burst_phase_starts.unwrap_or(false));
        config["recorded_agent_default"] =
            serde_json::json!(run.cfg.scenario.as_deref() == Some("recorded-agent-default"));
        config["planned_replay_traces"] =
            serde_json::to_value(run.planned_replay_traces.clone())
                .map_err(|error| anyhow!("run.planned_replay_traces: {error}"))?;
        if let Some(cap) = run.cfg.system_idle_gap_cap_seconds {
            config["system_idle_gap_cap_seconds"] = serde_json::json!(cap);
        }
    }
    let workload_id: ComponentId = workload_kind
        .workload_id()
        .parse()
        .map_err(|error: String| anyhow!("workload id: {error}"))?;
    let config = FactoryWorkloadConfig {
        surgery: &config,
        dataset,
    };
    Ok((
        workload_id,
        RawValue::from_string(serde_json::to_string(&config)?)?,
    ))
}

/// The canonical factory workload input encode: the surgery'd config (phase
/// projection through the typed scheduler conversion, failure-policy
/// selection, tokenizer derivation — all unchanged) with one exception — the
/// `dataset` member is written from the typed run, so a file dataset's
/// retained raw `records` text is emitted verbatim (a `Value` cannot hold
/// recorded identifiers wider than 64 bits; the surgery'd copy would round
/// them through f64). Mirrors the direct-wire codec's structured
/// `CanonicalDirectRun` wrapper
/// (`aiperf_core::protocol::runner_v2`): structured `Serialize`, no text
/// splicing.
struct FactoryWorkloadConfig<'a> {
    surgery: &'a Value,
    dataset: Option<&'a Dataset>,
}

impl Serialize for FactoryWorkloadConfig<'_> {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let object = self.surgery.as_object().ok_or_else(|| {
            serde::ser::Error::custom("factory workload config must be an object")
        })?;
        let mut wrote_dataset = false;
        let mut map = serializer.serialize_map(None)?;
        for (key, value) in object {
            if key == "dataset"
                && let Some(dataset) = self.dataset
            {
                map.serialize_entry(key, dataset)?;
                wrote_dataset = true;
            } else {
                map.serialize_entry(key, value)?;
            }
        }
        if self.dataset.is_some() && !wrote_dataset {
            return Err(serde::ser::Error::custom(
                "factory workload config surgery dropped the dataset member",
            ));
        }
        map.end()
    }
}

/// Lower the authored tokenizer policy, deriving its identity from the primary
/// model when the producer leaves the optional policy absent.
///
/// Oracle parity: when the authored policy carries no name, the
/// derived name is the primary model UNLESS that model is a placeholder —
/// the oracle substitutes the builtin tokenizer whenever no tokenizer name
/// is explicitly set (`not (tokenizer_cfg and tokenizer_cfg.name)`).
/// A name the placeholder predicate flags is treated as a fake served model
/// rather than a Hub repository id, sparing the engine a potentially failing
/// offline Hub lookup (a placeholder-looking name may still identify an
/// existing or cached repository); the predicate is a spelling heuristic and
/// performs no resolution.
///
/// Oracle parity for multi-model runs: when no tokenizer name is authored the
/// oracle resolves one name *per model*
/// (`tokenizer_validator.validate_tokenizer_early` builds
/// `{**fake_to_builtin, **resolved}` over `config.get_model_names()`, and
/// `TokenizerConfig.get_tokenizer_name_for_model` returns that entry), and
/// `InferenceResultParser` tokenizes each request with the tokenizer of the
/// model it names. The derived case therefore also emits `per_model`, keyed by
/// wire model name, with the same placeholder→`builtin` substitution applied
/// per model. An explicitly authored name wins for every model and leaves
/// `per_model` empty, exactly as the oracle collapses to
/// `{model: resolved[name] for model in model_names}`.
///
/// An empty table is never emitted. It carries no information — every consumer
/// treats an absent table and an empty one identically — so when the derived
/// table is empty the pre-existing single-model wire shape (`{"name": ...}`)
/// is preserved byte-for-byte.
fn tokenizer_for_run(run: &BenchmarkRun) -> Result<Value> {
    // `None` means "no table to emit": a single-model run's one model already
    // resolves to the derived default, so leaving the map out keeps every
    // artifact and dispatch on the pre-existing single-tokenizer path.
    let derived_per_model = |run: &BenchmarkRun| -> Result<Option<Value>> {
        let models = run
            .cfg
            .models
            .as_ref()
            .ok_or_else(|| anyhow!("run.cfg.models must be an object"))?;
        if models.items.len() <= 1 {
            return Ok(None);
        }
        let per_model: BTreeMap<&str, &str> = models
            .items
            .iter()
            .map(|model| {
                let name = if aiperf_core::config::model::tokenizer::is_placeholder_model_name(
                    &model.name,
                ) {
                    "builtin"
                } else {
                    model.name.as_str()
                };
                (model.name.as_str(), name)
            })
            .collect();
        serde_json::to_value(per_model)
            .map(Some)
            .map_err(|error| anyhow!("run.cfg.tokenizer.per_model: {error}"))
    };
    match run.cfg.tokenizer.as_ref() {
        Some(tokenizer) => {
            let mut value = serde_json::to_value(tokenizer)
                .map_err(|error| anyhow!("run.cfg.tokenizer: {error}"))?;
            if tokenizer.name.is_none() {
                value["name"] = serde_json::Value::String(derived_tokenizer_name(run)?);
                if let Some(per_model) = derived_per_model(run)? {
                    value["per_model"] = per_model;
                }
            }
            Ok(value)
        }
        None => {
            let mut value = serde_json::json!({"name": derived_tokenizer_name(run)?});
            if let Some(per_model) = derived_per_model(run)? {
                value["per_model"] = per_model;
            }
            Ok(value)
        }
    }
}

/// The tokenizer name the load path uses for `run`'s run-default tokenizer.
///
/// An authored `cfg.tokenizer.name` wins. Otherwise the name is derived from the
/// primary model: a placeholder model name resolves to `builtin`, and any other
/// name is used verbatim, because the load path resolves it as a Hugging Face
/// repository id or a local path.
///
/// This is the single derivation of the derived name: [`tokenizer_for_run`]
/// applies the same derivation when it projects the workload spec, and the
/// CLI's out-of-band prewarm reads the resolved name through this function, so
/// the encoding the child starts building before it decodes the request is the
/// same one the load path will ask for. The authored branch of
/// [`tokenizer_for_run`] serializes `cfg.tokenizer` directly instead of calling
/// this function; the two agree because both read the same `Tokenizer.name`
/// field, and `tokenizer_for_run_matches_resolved_tokenizer_name` pins that
/// equivalence for both branches.
///
/// The endpoint gate is deliberately not applied here: a run whose selected
/// endpoint neither tokenizes input nor produces tokens is lowered to `builtin`
/// later, in the runtime's `lower_tokenizer_for_endpoint`, which needs the
/// prepared endpoint descriptor. A caller that only has the run sees the
/// authored-or-derived name, which is what the workload projection carries.
///
/// The consequence for the prewarm is an accepted, bounded limitation, with two
/// distinct shapes:
///
/// - **An endpoint that needs no tokenizer.** One that sets both
///   `tokenizes_input = false` and `produces_tokens = false` — currently
///   `openai/audio_transcription`, `nim/image_retrieval` and `riva_asr` — is
///   lowered to `builtin` by the runtime after this function has already
///   answered. A non-built-in name is therefore declined, and `builtin` is
///   built on the load path instead of ahead of it. An authored built-in
///   encoding other than o200k (for example `cl100k_base`) is worse than
///   declined: the prewarm builds that encoding's table on a spare core, and
///   the load path then builds o200k, so the warmed table is unused.
/// - **A run with `tokenizer.server_url` set.** It uses a `ServerTokenizer`
///   and builds no local table at all, so a derived-placeholder run warms an
///   unused o200k table. That costs one wasted table build on a spare core and
///   changes no result.
///
/// Both are bounded to at most one wasted table build on a spare core, on hosts
/// with at least four usable cores, and neither changes a result. They are the
/// price of not resolving endpoint descriptors — and their profile validation —
/// a second time in the CLI on the spawn path, where a resolution failure must
/// never abort a valid run.
pub fn resolved_tokenizer_name(run: &BenchmarkRun) -> Result<String> {
    match run
        .cfg
        .tokenizer
        .as_ref()
        .and_then(|tokenizer| tokenizer.name.as_deref())
    {
        Some(name) => Ok(name.to_owned()),
        None => derived_tokenizer_name(run),
    }
}

/// Derive the run-default tokenizer name from the primary model.
///
/// A placeholder model name resolves to `builtin` rather than to a Hub
/// repository id, sparing the engine a potentially failing offline Hub lookup;
/// the predicate is a spelling heuristic and performs no resolution.
fn derived_tokenizer_name(run: &BenchmarkRun) -> Result<String> {
    let primary = primary_model_name(run)?;
    if aiperf_core::config::model::tokenizer::is_placeholder_model_name(primary) {
        Ok("builtin".to_owned())
    } else {
        Ok(primary.to_owned())
    }
}

fn primary_model_name(run: &BenchmarkRun) -> Result<&str> {
    run.cfg
        .models
        .as_ref()
        .ok_or_else(|| anyhow!("run.cfg.models must be an object"))?
        .items
        .first()
        .map(|primary| primary.name.as_str())
        .ok_or_else(|| anyhow!("run.cfg.models.items must contain one primary model"))
}

/// Project the authored Config-v2 stream resource onto its protocol-v2 spec.
///
/// The `Value` round-trip is deliberate and startup-only: it makes the strict
/// protocol DTO the second, authoritative decode of the authored shape, so a
/// Config-v2 type that drifts from the protocol DTO fails loudly at projection
/// rather than silently downstream. This matches the established
/// `artifacts`/`export`/`sidecars` projections.
///
/// The reliability-policy digest is derived here, never authored: it binds this
/// resource to the exact policy the host prepares from the same fields, so a
/// hand-edited wire that changes one without the other is refused before any
/// registry lookup.
/// Project optional typed stream resources onto the streaming factory input.
pub fn dataset_streams_for_run(run: &BenchmarkRun) -> Result<Option<DatasetStreamsSpecV2>> {
    match (&run.cfg.dataset_streams, &run.cfg.shadow_replay) {
        (Some(streams), Some(replay)) => {
            project_dataset_streams(streams.clone(), replay.clone()).map(Some)
        }
        (None, None) => Ok(None),
        _ => bail!("run.cfg.dataset_streams and run.cfg.shadow_replay must be authored together"),
    }
}

fn project_dataset_streams(
    streams: aiperf_core::config::model::dataset_stream::DatasetStreams,
    replay: aiperf_core::config::model::dataset_stream::ShadowReplay,
) -> Result<DatasetStreamsSpecV2> {
    let reliability = streams.reliability;
    let value = serde_json::to_value(DatasetStreamsAuthored {
        items: streams.items,
        shadow_replay: replay,
        reliability,
    })
    .map_err(|error| anyhow!("run.cfg.dataset_streams: {error}"))?;
    #[allow(unused_mut)]
    let mut spec: DatasetStreamsSpecV2 = serde_json::from_value(value)
        .map_err(|error| anyhow!("run.cfg.dataset_streams: {error}"))?;
    validate_dataset_streams_outer(&spec)?;
    #[cfg(feature = "streaming")]
    {
        let prepared = crate::input::streaming_policy::prepare_streaming_policy(&spec.reliability)
            .map_err(|error| anyhow!("run.cfg.dataset_streams.reliability: {error:?}"))?;
        spec.reliability_policy_digest = Some((*prepared.digest()).into());
    }
    Ok(spec)
}

#[derive(Serialize)]
struct DatasetStreamsAuthored {
    items: Vec<aiperf_core::config::model::dataset_stream::DatasetStream>,
    shadow_replay: aiperf_core::config::model::dataset_stream::ShadowReplay,
    reliability: aiperf_core::config::model::dataset_stream::StreamingReliabilityPolicy,
}

/// Build the runner's transport component from the typed [`Transport`].
///
/// The id comes from `canonical_id()` rather than from a string lifted out of
/// the serialized body, so it cannot drift from the variant, and the
/// factory-owned config is the serialized body minus the `type` tag. Built-in
/// ids decode typed downstream; the plugin tail keeps the config opaque.
///
/// This is the typed consumer that replaces reading the transport back out of
/// an untyped `Value`. It is deliberately kept equivalent to routing
/// the typed transport serialization, while keeping the factory payload opaque.
fn transport_component(transport: Option<&Transport>) -> Result<(ComponentId, Box<RawValue>)> {
    let transport = transport.ok_or_else(|| anyhow!("run.cfg.transport must be an object"))?;
    let component_id = match transport {
        Transport::Plugin { id, .. } => id,
        _ => transport.canonical_id(),
    };
    let id = component_id
        .parse()
        .map_err(|error: String| anyhow!("run.cfg.transport.type: {error}"))?;
    let mut object = serde_json::to_value(transport)
        .map_err(|error| anyhow!("run.cfg.transport: {error}"))?
        .as_object()
        .cloned()
        .ok_or_else(|| anyhow!("run.cfg.transport must be an object"))?;
    object.remove("type");
    if transport.is_plugin() {
        object.remove("id");
    }
    Ok((id, raw_value(Value::Object(object))?))
}

fn raw_value(value: Value) -> Result<Box<RawValue>> {
    RawValue::from_string(serde_json::to_string(&value)?).map_err(Into::into)
}

fn validate_authored_worker_counts(run: &BenchmarkRun) -> Result<()> {
    let Some(runtime) = &run.cfg.runtime else {
        return Ok(());
    };
    if let Some(workers) = runtime.workers {
        ensure!(workers >= 1, "run.cfg.runtime.workers must be at least 1");
    }
    if let Some(minimum) = runtime.workers_min {
        ensure!(
            minimum >= 1,
            "run.cfg.runtime.workers_min must be at least 1"
        );
    }
    Ok(())
}

/// Resolve the runtime-owned worker width, including concurrency caps and floors.
///
/// Controllers may reuse this for explicitly authored worker counts. Automatic
/// width depends on this process's CPU budget and environment, so distributed
/// peers resolve it on their own host and bind the resulting declaration.
pub fn worker_count_for_run(run: &BenchmarkRun) -> Result<usize> {
    validate_authored_worker_counts(run)?;
    let runtime = run.cfg.runtime.as_ref();
    let workers = WorkerCountPolicy::for_host()?.resolve(
        runtime.and_then(|runtime| runtime.workers).map(u64::from),
        runtime
            .and_then(|runtime| runtime.workers_min)
            .map(u64::from),
        max_profiling_concurrency(run.cfg.phases.as_deref().unwrap_or_default()),
    );
    ensure!(
        workers > 0 && workers <= usize::MAX as u64,
        "run.cfg.runtime.workers must be a positive usize"
    );
    Ok(workers as usize)
}

/// The width one controller-owned member actually executes with: the resolved
/// worker count, capped by the static-accuracy grading pool when the run
/// carries one — the engine caps a member at its per-group problem share
/// (`max(problems / worker_groups, 1)`), so the credit-lane width contract must
/// match that, not the raw resolved count. The corpus/adaptive-scale/
/// dynamic-rate reductions are local to autonomous (independent) dispatch and
/// do not apply to controller-owned credit-lane membership, and a virtual-clock
/// transport never reaches controller-owned routing.
pub fn effective_credit_width(
    run: &BenchmarkRun,
    accuracy_problem_count: Option<u64>,
    worker_group_count: u64,
) -> Result<u64> {
    let resolved = worker_count_for_run(run)?;
    Ok(cap_width_for_accuracy(
        resolved as u64,
        accuracy_problem_count,
        worker_group_count,
    ))
}

/// Reduce a resolved width to the static-accuracy grading pool: a member caps
/// at its per-group problem share (`max(problems / worker_groups, 1)`). Runs
/// without a static-accuracy dataset keep the resolved width.
pub fn cap_width_for_accuracy(
    resolved: u64,
    accuracy_problem_count: Option<u64>,
    worker_group_count: u64,
) -> u64 {
    match accuracy_problem_count {
        Some(problems) => resolved.min((problems / worker_group_count.max(1)).max(1)),
        None => resolved,
    }
}

/// The admissible AUTO width range `[floor, cap]` for one member's declared
/// execution width: floored at the authored `workers_min` (or one), capped at
/// the engine's worker ceiling or the largest profiling-phase concurrency
/// (whichever binds). Both bounds reduce to the static-accuracy per-group
/// problem share when the run carries one, since the engine caps the executed
/// width there — the range must bound the actual post-reduction width.
pub fn admissible_auto_width_range(
    run: &BenchmarkRun,
    accuracy_problem_count: Option<u64>,
    worker_group_count: u64,
) -> Result<(std::num::NonZeroU32, std::num::NonZeroU32)> {
    validate_authored_worker_counts(run)?;
    let runtime = run.cfg.runtime.as_ref();
    let worker_group_count = worker_group_count.max(1);
    let floor = runtime
        .and_then(|runtime| runtime.workers_min)
        .filter(|&minimum| minimum > 0)
        .unwrap_or(1);
    let concurrency_cap = max_profiling_concurrency(run.cfg.phases.as_deref().unwrap_or_default())
        .unwrap_or(MAX_ADMISSIBLE_WORKER_WIDTH);
    // The accuracy grading pool caps the executed width at the per-group
    // problem share; both the floor and the cap reduce to it.
    let floor =
        cap_width_for_accuracy(u64::from(floor), accuracy_problem_count, worker_group_count);
    let cap = cap_width_for_accuracy(
        concurrency_cap.min(MAX_ADMISSIBLE_WORKER_WIDTH).max(floor),
        accuracy_problem_count,
        worker_group_count,
    );
    let cap = cap.max(floor);
    let floor = std::num::NonZeroU32::new(floor as u32)
        .ok_or_else(|| anyhow!("admissible worker width floor is zero"))?;
    let cap = std::num::NonZeroU32::new(cap as u32)
        .ok_or_else(|| anyhow!("admissible worker width cap is zero"))?;
    Ok((floor, cap))
}

/// Resolve the effective dispatch mode through the config-owned resolver.
pub fn dispatch_for_run(run: &BenchmarkRun) -> DispatchMode {
    aiperf_core::config::model::resolve_dispatch(&run.cfg)
}

/// Lower required typed model policy for execution-owned preparation.
pub fn models_for_run(run: &BenchmarkRun) -> Result<ModelsSpec> {
    run.cfg
        .models
        .clone()
        .map(ModelsSpec::from)
        .ok_or_else(|| anyhow!("run.cfg.models must be an object"))
}

/// Lower typed metrics policy, retaining the established default only when the
/// block is absent.
///
/// A present `metrics` block that cannot be lowered is a hard error rather than
/// a silent fallback to [`MetricsSpec::default`]: one mistyped SLO value would
/// otherwise discard the entire authored metrics policy — SLOs, timeslice,
/// sketch, and steady-state — and let the run exit successfully with none of it
/// applied. Static validation refuses the same input first; this is
/// the engine-side backstop.
pub fn metrics_for_run(run: &BenchmarkRun) -> Result<MetricsSpec> {
    match run.cfg.metrics.clone() {
        Some(metrics) => MetricsSpec::try_from(metrics).map_err(|error| anyhow!("{error}")),
        None => Ok(MetricsSpec::default()),
    }
}

const SIDECAR_REACHABILITY_TIMEOUT_NS: i64 = 10_000_000_000;

/// @env type: f64 seconds
/// @env default: const
/// @env description: GPU telemetry scrape interval in seconds; accepted range is 0.01-300 seconds, matching Python's `AIPERF_GPU_COLLECTION_INTERVAL`. Read once per engine process (each Kubernetes worker pod reads its own environment). A malformed, non-finite, or out-of-range value fails the run.
const GPU_COLLECTION_INTERVAL_ENV: &str = "AIPERF_GPU_COLLECTION_INTERVAL";
/// Default telemetry scrape cadence (333 ms, ~3 Hz), matching the Python
/// `Environment.GPU.COLLECTION_INTERVAL` and
/// `Environment.SERVER_METRICS.COLLECTION_INTERVAL` defaults.
const DEFAULT_COLLECTION_INTERVAL_SECONDS: f64 = 0.333;
const GPU_COLLECTION_INTERVAL_BOUNDS_SECONDS: (f64, f64) = (0.01, 300.0);
/// @env type: f64 seconds
/// @env default: same default as AIPERF_GPU_COLLECTION_INTERVAL
/// @env description: Server-metrics scrape interval in seconds; accepted range is 0.001-300 seconds, matching Python's `AIPERF_SERVER_METRICS_COLLECTION_INTERVAL`. Read once per engine process (each Kubernetes worker pod reads its own environment). A malformed, non-finite, or out-of-range value fails the run.
const SERVER_METRICS_COLLECTION_INTERVAL_ENV: &str = "AIPERF_SERVER_METRICS_COLLECTION_INTERVAL";
const SERVER_METRICS_COLLECTION_INTERVAL_BOUNDS_SECONDS: (f64, f64) = (0.001, 300.0);
/// @env type: usize
/// @env default: const
/// @env description: Maximum distinct endpoint/name/label server-metrics series retained per run, matching Python's `AIPERF_SERVER_METRICS_MAX_SERIES` (minimum 1). Read once per engine process (each Kubernetes worker pod reads its own environment). Exceeding the budget stops server-metrics collection with an explicit error while inference results still export. A malformed or zero value fails the run.
const SERVER_METRICS_MAX_SERIES_ENV: &str = "AIPERF_SERVER_METRICS_MAX_SERIES";
/// Default distinct-series budget, matching the Python
/// `Environment.SERVER_METRICS.MAX_SERIES` default (and
/// `aiperf-results`' `server_metrics::DEFAULT_MAX_SERIES`, which the accumulator falls
/// back to when a spec omits the field).
const DEFAULT_SERVER_METRICS_MAX_SERIES: usize = 20_000;
/// Private collection-time history artifact used for streaming worker merges.
pub const SERVER_METRICS_HISTORY_FILENAME: &str = ".aiperf_server_metrics_history.msgpackl";
/// @env type: f64 seconds
/// @env default: const
/// @env description: Server-metrics settling window before the warmup boundary and final profiling scrape; accepted range is 0-30 seconds, matching Python's `AIPERF_SERVER_METRICS_COLLECTION_FLUSH_PERIOD`. Zero skips the wait but not the warmup drain and acknowledgement barrier. Read once per engine process. A malformed, non-finite, or out-of-range value fails the run.
const SERVER_METRICS_COLLECTION_FLUSH_PERIOD_ENV: &str =
    "AIPERF_SERVER_METRICS_COLLECTION_FLUSH_PERIOD";
const DEFAULT_SERVER_METRICS_COLLECTION_FLUSH_PERIOD_SECONDS: f64 = 2.0;
/// @env type: f64 seconds
/// @env default: 0 (derived)
/// @env description: Fail-closed warmup-to-profiling server-metrics barrier budget in seconds; accepted range is 0-3600 seconds, matching Python's `AIPERF_SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT`. Unset or zero derives flush + scrape_timeout * (max(reachable_collectors, 1) + 2) + 5 seconds. Cancellation skips the barrier; timeout aborts before profiling. Read once per engine process. A malformed, non-finite, or out-of-range value fails the run.
const SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT_ENV: &str =
    "AIPERF_SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT";
const SERVER_METRICS_COLLECTION_FLUSH_PERIOD_BOUNDS_SECONDS: (f64, f64) = (0.0, 30.0);
const SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT_BOUNDS_SECONDS: (f64, f64) = (0.0, 3_600.0);
const DEFAULT_SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT_SECONDS: f64 = 0.0;
/// Test-only native-role checkpoint enablement; never substitutes for Kubernetes
/// topology or claims cluster/operator proof.
#[cfg(debug_assertions)]
pub const TEST_RECORD_CHECKPOINT_ENV: &str = "AIPERF_TEST_RECORD_CHECKPOINT";

/// Whether this native controller/worker pair should exercise live checkpoints.
/// Production requires Kubernetes and an enabled records artifact. Debug test
/// runs may opt into the same native-role code path without changing launcher.
pub fn request_checkpoint_enabled(records_enabled: bool) -> Result<bool> {
    if !records_enabled {
        return Ok(false);
    }
    let kubernetes = aiperf_core::env::read_raw("AIPERF_DISTRIBUTED_LAUNCHER")?
        .is_some_and(|launcher| launcher == "k8s");
    #[cfg(debug_assertions)]
    let test_override =
        aiperf_core::env::read_raw(TEST_RECORD_CHECKPOINT_ENV)?.is_some_and(|value| value == "1");
    #[cfg(not(debug_assertions))]
    let test_override = false;
    Ok(kubernetes || test_override)
}

/// Resolve the shared server-metrics storage budget for a controller or worker.
pub fn server_metrics_storage_budget() -> Result<(u64, u64)> {
    let settings = SidecarCollectionSettings::from_env()?;
    Ok((
        settings.server_metrics_storage_max_bytes,
        settings.server_metrics_storage_flush_bytes,
    ))
}

/// Telemetry scrape cadences and the server-metrics retained-series budget,
/// resolved from the same environment variables and bounds as the Python
/// oracle's settings.
#[derive(Debug, Clone, Copy)]
struct SidecarCollectionSettings {
    gpu_ns: i64,
    server_metrics_ns: i64,
    server_metrics_max_series: usize,
    server_metrics_storage_max_bytes: u64,
    server_metrics_storage_flush_bytes: u64,
    server_metrics_flush_period_ns: i64,
    server_metrics_warmup_boundary_timeout_ns: i64,
}

impl SidecarCollectionSettings {
    /// Resolve the settings once per process; every later preparation reuses
    /// the same result (including a validation failure).
    fn from_env() -> Result<Self> {
        static RESOLVED: std::sync::OnceLock<
            std::result::Result<SidecarCollectionSettings, String>,
        > = std::sync::OnceLock::new();
        RESOLVED
            .get_or_init(|| {
                let read = |name: &'static str| {
                    aiperf_core::env::read_raw(name).map_err(|error| error.to_string())
                };
                Self::from_raw(
                    read(GPU_COLLECTION_INTERVAL_ENV)?.as_deref(),
                    read(SERVER_METRICS_COLLECTION_INTERVAL_ENV)?.as_deref(),
                    read(SERVER_METRICS_MAX_SERIES_ENV)?.as_deref(),
                    read(SERVER_METRICS_STORAGE_MAX_BYTES_ENV)?.as_deref(),
                    read(SERVER_METRICS_STORAGE_FLUSH_BYTES_ENV)?.as_deref(),
                    read(SERVER_METRICS_COLLECTION_FLUSH_PERIOD_ENV)?.as_deref(),
                    read(SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT_ENV)?.as_deref(),
                )
                .map_err(|error| format!("{error:#}"))
            })
            .clone()
            .map_err(|error| anyhow!(error))
    }

    fn from_raw(
        gpu: Option<&str>,
        server_metrics: Option<&str>,
        max_series: Option<&str>,
        storage_max_bytes: Option<&str>,
        storage_flush_bytes: Option<&str>,
        flush_period: Option<&str>,
        warmup_boundary_timeout: Option<&str>,
    ) -> Result<Self> {
        Ok(Self {
            gpu_ns: parse_seconds_env(
                GPU_COLLECTION_INTERVAL_ENV,
                gpu,
                DEFAULT_COLLECTION_INTERVAL_SECONDS,
                GPU_COLLECTION_INTERVAL_BOUNDS_SECONDS,
            )?,
            server_metrics_ns: parse_seconds_env(
                SERVER_METRICS_COLLECTION_INTERVAL_ENV,
                server_metrics,
                DEFAULT_COLLECTION_INTERVAL_SECONDS,
                SERVER_METRICS_COLLECTION_INTERVAL_BOUNDS_SECONDS,
            )?,
            server_metrics_max_series: parse_max_series_env(max_series)?,
            server_metrics_storage_max_bytes: parse_byte_budget_env(
                SERVER_METRICS_STORAGE_MAX_BYTES_ENV,
                storage_max_bytes,
                aiperf_core::protocol::sidecar_input::DEFAULT_STORAGE_MAX_BYTES,
                aiperf_core::protocol::sidecar_input::MIN_STORAGE_MAX_BYTES,
            )?,
            server_metrics_storage_flush_bytes: parse_byte_budget_env(
                SERVER_METRICS_STORAGE_FLUSH_BYTES_ENV,
                storage_flush_bytes,
                aiperf_core::protocol::sidecar_input::DEFAULT_STORAGE_FLUSH_BYTES,
                aiperf_core::protocol::sidecar_input::MIN_STORAGE_FLUSH_BYTES,
            )?,
            server_metrics_flush_period_ns: parse_seconds_env(
                SERVER_METRICS_COLLECTION_FLUSH_PERIOD_ENV,
                flush_period,
                DEFAULT_SERVER_METRICS_COLLECTION_FLUSH_PERIOD_SECONDS,
                SERVER_METRICS_COLLECTION_FLUSH_PERIOD_BOUNDS_SECONDS,
            )?,
            server_metrics_warmup_boundary_timeout_ns: parse_seconds_env(
                SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT_ENV,
                warmup_boundary_timeout,
                DEFAULT_SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT_SECONDS,
                SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT_BOUNDS_SECONDS,
            )?,
        })
    }
}

/// Parse the distinct-series budget. Unset uses the oracle default; a
/// malformed or zero value fails closed like the oracle's `ge=1` validation.
fn parse_max_series_env(raw: Option<&str>) -> Result<usize> {
    let Some(raw) = raw else {
        return Ok(DEFAULT_SERVER_METRICS_MAX_SERIES);
    };
    let value = raw
        .trim()
        .parse::<usize>()
        .ok()
        .filter(|value| *value >= 1)
        .ok_or_else(|| anyhow!("{SERVER_METRICS_MAX_SERIES_ENV} must be a positive integer"))?;
    Ok(value)
}

fn parse_byte_budget_env(name: &str, raw: Option<&str>, default: u64, minimum: u64) -> Result<u64> {
    let Some(raw) = raw else {
        return Ok(default);
    };
    raw.trim()
        .parse::<u64>()
        .ok()
        .filter(|value| *value >= minimum)
        .ok_or_else(|| anyhow!("{name} must be an integer of at least {minimum} bytes"))
}

/// Parse a seconds-valued environment variable into nanoseconds. Unset uses
/// the given default; malformed, non-finite, or out-of-bounds values fail
/// closed like the oracle's pydantic-settings validation.
fn parse_seconds_env(
    name: &str,
    raw: Option<&str>,
    default_seconds: f64,
    (min_seconds, max_seconds): (f64, f64),
) -> Result<i64> {
    let seconds = match raw {
        None => default_seconds,
        Some(raw) => raw
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite())
            .ok_or_else(|| anyhow!("{name} must be a finite number of seconds"))?,
    };
    ensure!(
        (min_seconds..=max_seconds).contains(&seconds),
        "{name} must be between {min_seconds} and {max_seconds} seconds (got {seconds})"
    );
    // Bounded to the declared range above, so the nanosecond value is
    // non-negative and far inside i64 range.
    #[allow(clippy::cast_possible_truncation)]
    let nanos = (seconds * 1e9).round() as i64;
    Ok(nanos)
}

/// Lower typed telemetry policy for coordinator-owned sidecar preparation.
///
/// The producer supplies only closed, canonical `cfg.*_telemetry` policies.
/// These factory-owned DTOs are generated here, after direct-wire decoding, so
/// a producer cannot inject prepared identities, paths, or arbitrary adapters.
/// Scrape cadences and the server-metrics series budget come from the engine
/// process environment (`AIPERF_GPU_COLLECTION_INTERVAL`,
/// `AIPERF_SERVER_METRICS_COLLECTION_INTERVAL`, `AIPERF_SERVER_METRICS_MAX_SERIES`).
pub fn sidecars_for_run(run: &BenchmarkRun) -> Result<SidecarSpecV2> {
    sidecars_for_run_with_settings(run, SidecarCollectionSettings::from_env()?)
}

fn sidecars_for_run_with_settings(
    run: &BenchmarkRun,
    settings: SidecarCollectionSettings,
) -> Result<SidecarSpecV2> {
    let gpu_telemetry = run
        .cfg
        .gpu_telemetry
        .as_ref()
        .map(|policy| {
            lower_gpu_telemetry(
                policy,
                run.cfg.artifacts.as_ref(),
                settings.gpu_ns,
                run.is_gpu_telemetry_live_from_start(),
            )
        })
        .transpose()?
        .flatten();
    let server_metrics = run
        .cfg
        .server_metrics
        .as_ref()
        .map(|policy| {
            lower_server_metrics(
                policy,
                run.cfg.endpoint.as_ref(),
                run.cfg.artifacts.as_ref(),
                matches!(run.cfg.transport, Some(Transport::DryRun(_))),
                settings.server_metrics_ns,
                settings.server_metrics_max_series,
                settings.server_metrics_storage_max_bytes,
                settings.server_metrics_storage_flush_bytes,
                settings.server_metrics_flush_period_ns,
                settings.server_metrics_warmup_boundary_timeout_ns,
            )
        })
        .transpose()?
        .flatten();
    let network_latency = run
        .cfg
        .network_latency
        .as_ref()
        .map(|policy| lower_network_latency(policy, run.cfg.artifacts.as_ref()))
        .transpose()?
        .flatten();
    let content_server = run
        .cfg
        .content_server
        .as_ref()
        .map(lower_content_server)
        .transpose()?
        .flatten();
    let live_streaming = run
        .cfg
        .export
        .as_ref()
        .and_then(|export| export.otel.as_ref())
        .filter(|otel| otel.enabled)
        .map(|otel| {
            lower_native_otel_streaming(
                otel,
                run.cfg
                    .runtime
                    .as_ref()
                    .and_then(|runtime| runtime.workers)
                    .map_or(0, u64::from),
            )
        })
        .transpose()?;
    // Exhaustive literal: every sidecar kind must make its lowering decision
    // here explicitly, so a future field addition fails this site at compile
    // time instead of silently defaulting.
    let sidecars = SidecarSpecV2 {
        gpu_telemetry,
        server_metrics,
        network_latency,
        content_server,
        live_streaming,
    };
    sidecars.validate_outer()?;
    Ok(sidecars)
}

/// Name of the environment variable that supplies the OTLP ingress queue budget
/// when `otel.buffer_capacity` is not authored (oracle
/// `Environment.OTEL.MAX_BUFFERED_RECORDS`).
///
/// @env type: usize
/// @env default: max(10000, authored workers + 1)
/// @env description: Maximum OTLP live-stream events buffered across every worker lane before the oldest pending event is dropped and counted. Read only when `otel.bufferCapacity` / `--otel-buffer-capacity` is not authored; an authored value always wins without this variable being read. Accepted range is 1-10000000, and the value must give every worker lane (authored `runtime.workers` + 1) a slot. When unset the budget is the larger of 10000 and authored `runtime.workers` + 1, not the resolved worker count. A malformed or out-of-range value fails the run.
const OTEL_MAX_BUFFERED_RECORDS_ENV: &str = "AIPERF_OTEL_MAX_BUFFERED_RECORDS";

/// Default OTLP ingress queue budget in events, the oracle's default. The live
/// service divides it across one lane per worker plus the phase lane, so the
/// default is raised to cover a run with more workers than this.
const DEFAULT_OTEL_MAX_BUFFERED_RECORDS: u64 = 10_000;

/// Resolve the OTLP ingress queue budget: authored value, else the environment,
/// else the default floored at one slot per producer lane.
fn resolve_otel_buffer_capacity(authored: Option<usize>, authored_workers: u64) -> Result<u64> {
    if let Some(capacity) = authored {
        return Ok(capacity as u64);
    }
    let Some(raw) = aiperf_core::env::read_raw(OTEL_MAX_BUFFERED_RECORDS_ENV)
        .map_err(|error| anyhow::anyhow!("{error}"))?
    else {
        return Ok(DEFAULT_OTEL_MAX_BUFFERED_RECORDS.max(authored_workers.saturating_add(1)));
    };
    let capacity: u64 = raw
        .trim()
        .parse()
        .map_err(|_| anyhow!("{OTEL_MAX_BUFFERED_RECORDS_ENV} must be a positive integer"))?;
    ensure!(
        (1..=aiperf_core::protocol::MAX_BUFFERED_RECORDS_LIMIT as u64).contains(&capacity),
        "{OTEL_MAX_BUFFERED_RECORDS_ENV} must be between 1 and {}",
        aiperf_core::protocol::MAX_BUFFERED_RECORDS_LIMIT
    );
    Ok(capacity)
}

/// Lower canonical OTLP export policy into the runtime-owned native live sink.
/// The CLI/config producer cannot author a sidecar implementation or Python
/// executable; it only supplies the closed export policy above.
fn lower_native_otel_streaming(
    otel: &aiperf_core::config::model::export::OtelExport,
    authored_workers: u64,
) -> Result<Box<RawValue>> {
    ensure!(
        !otel.endpoint.trim().is_empty(),
        "cfg.export.otel.endpoint must not be empty when OTLP is enabled"
    );
    let buffer_capacity = resolve_otel_buffer_capacity(otel.buffer_capacity, authored_workers)?;
    raw_sidecar(
        "live_streaming",
        serde_json::json!({
            "buffer_capacity": buffer_capacity,
            "otel": {
                "metrics_url": otel.endpoint,
                "stream_metrics_enabled": otel.stream_metrics_enabled,
                "stream_timing_enabled": otel.stream_timing_enabled,
                "custom_resource_attributes": otel.resource_attributes,
                "gen_ai_provider": otel.provider,
                "max_batch_records": otel.max_batch_records,
                "flush_interval_seconds": otel.flush_interval_seconds,
                "request_timeout_seconds": null,
            }
        }),
    )
}

/// Whether a canonical telemetry policy asks runtime preparation to attach at
/// least one sidecar. This is a resource-presence fact, not another wire field.
pub fn has_enabled_telemetry_sidecar_policy(run: &BenchmarkRun) -> bool {
    run.cfg
        .gpu_telemetry
        .as_ref()
        .is_some_and(|policy| policy.enabled)
        || run
            .cfg
            .server_metrics
            .as_ref()
            .is_some_and(|policy| policy.enabled)
        || run
            .cfg
            .network_latency
            .as_ref()
            .is_some_and(|policy| policy.enabled)
}

fn lower_gpu_telemetry(
    policy: &aiperf_core::config::model::telemetry::GpuTelemetryConfig,
    artifacts: Option<&aiperf_core::config::model::artifacts::Artifacts>,
    collection_interval_ns: i64,
    is_live_from_start: bool,
) -> Result<Option<Box<RawValue>>> {
    // `realtime_dashboard` additionally publishes live `gpu_telemetry`
    // events from the start of collection (see `LiveGpuTelemetry`); the
    // collected summary is identical in both modes.
    ensure!(
        matches!(policy.mode.as_str(), "summary" | "realtime_dashboard"),
        "gpu_telemetry.mode {:?} is unsupported (the native runtime implements \"summary\" and \"realtime_dashboard\")",
        policy.mode
    );
    let sources = match policy.collector.as_str() {
        "dcgm" => {
            let mut sources = DEFAULT_DCGM_ENDPOINTS
                .iter()
                .map(|url| {
                    serde_json::json!({
                        "type": "dcgm",
                        "url": normalize_metrics_url(url),
                        "is_default": true,
                    })
                })
                .collect::<Vec<_>>();
            let mut authored_urls = Vec::new();
            for url in &policy.urls {
                let normalized = normalize_metrics_url(url);
                if !authored_urls.contains(&normalized) {
                    authored_urls.push(normalized.clone());
                    let authored = serde_json::json!({
                        "type": "dcgm",
                        "url": normalized,
                        "is_default": false,
                    });
                    if let Some(implicit) = sources
                        .iter_mut()
                        .find(|source| source["url"].as_str() == Some(normalized.as_str()))
                    {
                        *implicit = authored;
                    } else {
                        sources.push(authored);
                    }
                }
            }
            sources
        }
        "pynvml" => {
            ensure!(
                policy.urls.is_empty(),
                "gpu_telemetry.urls is not supported by the \"pynvml\" collector"
            );
            ensure!(
                policy.metrics_file.is_none(),
                "gpu_telemetry.metrics_file is not supported by the \"pynvml\" collector"
            );
            vec![serde_json::json!({"type": "nvml"})]
        }
        "amdsmi" => {
            ensure!(
                policy.urls.is_empty(),
                "gpu_telemetry.urls is not supported by the \"amdsmi\" collector"
            );
            ensure!(
                policy.metrics_file.is_none(),
                "gpu_telemetry.metrics_file is not supported by the \"amdsmi\" collector"
            );
            vec![serde_json::json!({"type": "amd_smi"})]
        }
        collector => bail!(
            "gpu_telemetry.collector {collector:?} is not supported (the native runtime implements \"dcgm\", \"pynvml\", and \"amdsmi\")"
        ),
    };
    policy
        .enabled
        .then(|| {
            raw_sidecar(
                "gpu_telemetry",
                serde_json::json!({
                    "collection_interval_ns": collection_interval_ns,
                    "request_timeout_ns": SIDECAR_REACHABILITY_TIMEOUT_NS,
                    "records_path": gpu_telemetry_records_path(artifacts),
                    "sources": sources,
                    "custom_metrics": [],
                    "metrics_file": policy.metrics_file,
                    "live_from_start": is_live_from_start,
                }),
            )
        })
        .transpose()
}

fn gpu_telemetry_records_path(
    artifacts: Option<&aiperf_core::config::model::artifacts::Artifacts>,
) -> String {
    artifacts.map_or_else(
        || "gpu_telemetry_export.jsonl".to_owned(),
        |artifacts| {
            artifacts.secondary_export_name("gpu_telemetry_export.jsonl", "_gpu_telemetry.jsonl")
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn lower_server_metrics(
    policy: &aiperf_core::config::model::telemetry::ServerMetricsConfig,
    endpoint: Option<&aiperf_core::config::model::endpoint::Endpoint>,
    artifacts: Option<&aiperf_core::config::model::artifacts::Artifacts>,
    is_dry_run: bool,
    collection_interval_ns: i64,
    max_series: usize,
    storage_max_bytes: u64,
    storage_flush_bytes: u64,
    collection_flush_period_ns: i64,
    warmup_boundary_timeout_ns: i64,
) -> Result<Option<Box<RawValue>>> {
    let endpoint_urls = endpoint
        .map(|endpoint| endpoint.urls.as_slice())
        .unwrap_or_default()
        .iter()
        .map(|url| normalize_metrics_url(url))
        .collect::<Vec<_>>();
    let candidates = endpoint_urls
        .iter()
        .cloned()
        .chain(policy.urls.iter().map(|url| normalize_metrics_url(url)))
        .collect::<Vec<_>>();
    let mut urls = Vec::with_capacity(candidates.len());
    for url in candidates {
        if !urls.contains(&url) {
            urls.push(url);
        }
    }

    let mut formats = Vec::with_capacity(policy.formats.len());
    for format in &policy.formats {
        ensure!(
            matches!(format.as_str(), "json" | "csv" | "jsonl" | "parquet"),
            "server_metrics.formats contains unsupported format {format:?}"
        );
        if !formats.contains(format) {
            formats.push(format.clone());
        }
    }
    ensure!(
        !formats.is_empty(),
        "server_metrics.formats must contain at least one format"
    );
    if !policy.enabled {
        return Ok(None);
    }
    // The discovery mode is a closed enum on the sidecar wire; reject a
    // non-member here so a directly decoded run names the authored value
    // instead of failing later on an opaque variant error. Checked after the
    // enabled gate: a disabled policy's mode is unused, so a hand-written run
    // with `enabled: false` and an unknown mode must still lower.
    ensure!(
        matches!(
            policy.discovery.mode.as_str(),
            "auto" | "kubernetes" | "disabled"
        ),
        "server_metrics.discovery.mode must be one of: auto, kubernetes, disabled"
    );
    // Dry-run opens no endpoint sockets and needs no implicit scrape target.
    if urls.is_empty() && is_dry_run {
        return Ok(None);
    }
    // In-cluster pod discovery can supply the scrape targets a run did not
    // author, so an empty explicit list is accepted while discovery may still
    // contribute endpoints (the oracle's `auto`/`kubernetes` modes). The
    // capture side lowers no sidecar when discovery also finds nothing.
    let discovery_may_supply_urls = policy.discovery.mode != "disabled";
    ensure!(
        !urls.is_empty() || discovery_may_supply_urls,
        "server_metrics requires cfg.endpoint.urls or server_metrics.urls"
    );
    // The live JSONL name follows the export stem, matching the oracle's
    // `<prefix>_server_metrics.jsonl` computed path; the report reader picks
    // the name up from this same sidecar spec.
    let jsonl_name = artifacts.map_or_else(
        || "server_metrics_export.jsonl".to_owned(),
        |artifacts| {
            artifacts.secondary_export_name("server_metrics_export.jsonl", "_server_metrics.jsonl")
        },
    );
    // Endpoint-authored TLS material (paths only — contents resolve per host
    // at sidecar construction) applies to the endpoint-derived scrape URLs;
    // explicitly authored server_metrics.urls keep the ambient native-root
    // client so a cross-origin target never sees the benchmark endpoint's identity.
    let endpoint_tls = endpoint.filter(|endpoint| {
        endpoint.ssl_ca_bundle_path.is_some()
            || endpoint.ssl_client_cert_path.is_some()
            || endpoint.ssl_client_key_path.is_some()
    });
    let mut tls_urls: Vec<String> = Vec::new();
    if endpoint_tls.is_some() {
        for url in &endpoint_urls {
            if !tls_urls.contains(url) {
                tls_urls.push(url.clone());
            }
        }
    }
    raw_sidecar(
        "server_metrics",
        serde_json::json!({
            "collection_interval_ns": collection_interval_ns,
            "reachability_timeout_ns": SIDECAR_REACHABILITY_TIMEOUT_NS,
            "collection_flush_period_ns": collection_flush_period_ns,
            "warmup_boundary_timeout_ns": warmup_boundary_timeout_ns,
            "max_series": max_series,
            "storage_max_bytes": storage_max_bytes,
            "storage_flush_bytes": storage_flush_bytes,
            "urls": urls,
            "formats": formats,
            "jsonl_path": policy.formats.iter().any(|format| format == "jsonl")
                .then_some(jsonl_name),
            "parquet_wire_path": policy.formats.iter().any(|format| format == "parquet")
                .then_some(".aiperf-server-metrics-parquet-wire.jsonl"),
            "tls": endpoint_tls.map(|endpoint| serde_json::json!({
                "ssl_ca_bundle_path": endpoint.ssl_ca_bundle_path.as_deref(),
                "ssl_client_cert_path": endpoint.ssl_client_cert_path.as_deref(),
                "ssl_client_key_path": endpoint.ssl_client_key_path.as_deref(),
            })),
            "tls_urls": tls_urls,
            "discovery": serde_json::json!({
                "mode": policy.discovery.mode.as_str(),
                "namespace": policy.discovery.namespace.as_deref(),
                "label_selector": policy.discovery.label_selector.as_deref(),
            }),
        }),
    )
    .map(Some)
}

/// @env type: usize
/// @env default: const
/// @env description: Minimum number of successful RTT probe samples per target; extra probes are issued at the end of each results phase until the floor is met or the top-up budget is spent. Accepted range is 1-100000, matching Python's `AIPERF_NETWORK_LATENCY_MIN_SAMPLES`. A malformed or out-of-range value fails the run.
const NETWORK_LATENCY_MIN_SAMPLES_ENV: &str = "AIPERF_NETWORK_LATENCY_MIN_SAMPLES";
const DEFAULT_NETWORK_LATENCY_MIN_SAMPLES: f64 = 5.0;
/// @env type: f64 seconds
/// @env default: const
/// @env description: Timeout in seconds for one TCP-handshake RTT probe. Accepted range is 0.001-300, matching Python's `AIPERF_NETWORK_LATENCY_CONNECT_TIMEOUT`. A malformed or out-of-range value fails the run.
const NETWORK_LATENCY_CONNECT_TIMEOUT_ENV: &str = "AIPERF_NETWORK_LATENCY_CONNECT_TIMEOUT";
const DEFAULT_NETWORK_LATENCY_CONNECT_TIMEOUT: f64 = 5.0;
/// @env type: f64 seconds
/// @env default: const
/// @env description: Wall-clock budget in seconds, shared across targets, for the end-of-phase top-up probes that reach the sample floor. Accepted range is 0-30, matching Python's `AIPERF_NETWORK_LATENCY_COMPLETE_TOPUP_TIMEOUT`. A malformed or out-of-range value fails the run.
const NETWORK_LATENCY_COMPLETE_TOPUP_TIMEOUT_ENV: &str =
    "AIPERF_NETWORK_LATENCY_COMPLETE_TOPUP_TIMEOUT";
const DEFAULT_NETWORK_LATENCY_COMPLETE_TOPUP_TIMEOUT: f64 = 3.0;

/// Read one numeric probe knob, falling back to `default` when unset. A
/// malformed or out-of-range value is a refusal that names the variable.
fn network_latency_number_env(
    var: &'static str,
    default: f64,
    range: std::ops::RangeInclusive<f64>,
) -> Result<f64> {
    let Some(raw) = aiperf_core::env::read_raw(var).map_err(|error| anyhow!("{error}"))? else {
        return Ok(default);
    };
    let value: f64 = raw
        .trim()
        .parse()
        .map_err(|_| anyhow!("{var} must be a number"))?;
    ensure!(
        value.is_finite() && range.contains(&value),
        "{var} must be between {} and {}",
        range.start(),
        range.end()
    );
    Ok(value)
}

fn lower_network_latency(
    policy: &aiperf_core::config::model::telemetry::NetworkLatencyConfig,
    artifacts: Option<&aiperf_core::config::model::artifacts::Artifacts>,
) -> Result<Option<Box<RawValue>>> {
    if !policy.enabled {
        return Ok(None);
    }
    // The records file follows the export stem, matching the oracle's
    // `<prefix>_network_latency.jsonl` computed path.
    let records_path = artifacts.map_or_else(
        || "profile_export_network_latency.jsonl".to_owned(),
        |artifacts| {
            artifacts.secondary_export_name(
                "profile_export_network_latency.jsonl",
                "_network_latency.jsonl",
            )
        },
    );
    let value = match policy.mean_ms {
        Some(mean_ms) => {
            ensure!(
                mean_ms.is_finite() && mean_ms >= 0.0,
                "network_latency.mean_ms must be finite and non-negative"
            );
            serde_json::json!({"mean_rtt_ns": mean_ms * 1_000_000.0, "probe": null})
        }
        None => {
            ensure!(
                policy.ping_interval.is_finite() && policy.ping_interval > 0.0,
                "network_latency.ping_interval must be finite and positive"
            );
            let min_samples = network_latency_number_env(
                NETWORK_LATENCY_MIN_SAMPLES_ENV,
                DEFAULT_NETWORK_LATENCY_MIN_SAMPLES,
                1.0..=100_000.0,
            )?;
            ensure!(
                min_samples.fract() == 0.0,
                "{NETWORK_LATENCY_MIN_SAMPLES_ENV} must be a whole number"
            );
            let connect_timeout = network_latency_number_env(
                NETWORK_LATENCY_CONNECT_TIMEOUT_ENV,
                DEFAULT_NETWORK_LATENCY_CONNECT_TIMEOUT,
                0.001..=300.0,
            )?;
            let topup_timeout = network_latency_number_env(
                NETWORK_LATENCY_COMPLETE_TOPUP_TIMEOUT_ENV,
                DEFAULT_NETWORK_LATENCY_COMPLETE_TOPUP_TIMEOUT,
                0.0..=30.0,
            )?;
            serde_json::json!({
                "mean_rtt_ns": null,
                "probe": {
                    "ping_interval_ns": (policy.ping_interval * 1_000_000_000.0).round() as i64,
                    "connect_timeout_ns": (connect_timeout * 1_000_000_000.0).round() as i64,
                    "complete_topup_timeout_ns": (topup_timeout * 1_000_000_000.0).round() as i64,
                    "min_successful_samples": min_samples as u64,
                    "records_path": records_path,
                },
            })
        }
    };
    raw_sidecar("network_latency", value).map(Some)
}

/// Lower the canonical content-server policy into the run-owned sidecar spec.
///
/// The enabled filter lives here (not only in the CLI materialization) so a
/// hand-authored protocol-v2 request carrying `enabled: false` also lowers no
/// sidecar. Everything below this seam — adapter strict decode, validation,
/// confined serving, tagged-fetch correlation — is the pre-existing
/// content-server contract in the dataset content-server component and
/// `ContentServerInputAdapter`.
fn lower_content_server(
    policy: &aiperf_core::config::model::content_server::ContentServerConfig,
) -> Result<Option<Box<RawValue>>> {
    if !policy.enabled {
        return Ok(None);
    }
    raw_sidecar(
        CONTENT_SERVER_SIDECAR_ID,
        serde_json::json!({
            "host": policy.host,
            "port": policy.port,
            "content_dir": policy.content_dir,
            "max_tracked_records": policy.max_tracked_records,
        }),
    )
    .map(Some)
}

fn raw_sidecar(field: &str, value: Value) -> Result<Box<RawValue>> {
    RawValue::from_string(
        serde_json::to_string(&value)
            .map_err(|error| anyhow!("serializing runtime {field} sidecar: {error}"))?,
    )
    .map_err(|error| anyhow!("encoding runtime {field} sidecar: {error}"))
}

fn normalize_metrics_url(url: &str) -> String {
    let with_scheme = if let Some(endpoint) = url.strip_prefix("grpc://") {
        format!("http://{endpoint}")
    } else if let Some(endpoint) = url.strip_prefix("grpcs://") {
        format!("https://{endpoint}")
    } else if url.starts_with("http://") || url.starts_with("https://") {
        url.to_owned()
    } else {
        format!("http://{url}")
    };
    // A base URL may carry a query string — Azure-style endpoints require
    // `?api-version=…` on every request. The shared
    // [`append_url_path_suffix`] puts `/metrics` in the path and re-attaches
    // the operator's query verbatim; appending after the `?` would bury the
    // path inside the query, so the scrape asks for `/` and the server's
    // metrics are silently unavailable.
    append_url_path_suffix(&with_scheme, "/metrics")
}

/// Canonical 32-byte reliability-policy digest carried on the wire.
///
/// This mirrors `crate::streaming::identity::ContentDigest` without importing
/// it, so protocol-v2 decoding stays independent of the `streaming` feature. The
/// gated `From` below is the only conversion; there is no `FromStr` and no
/// authored-hex spelling, because generation one never authors this value in
/// Config v2 — it is injected internally (and by tests) so a stream resource
/// cannot be admitted against a different reliability policy than the one the
/// host prepared.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(transparent)]
pub struct ReliabilityPolicyDigestV2([u8; 32]);

impl ReliabilityPolicyDigestV2 {
    /// Construct from canonical digest bytes.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Borrow canonical digest bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

#[cfg(feature = "streaming")]
impl From<crate::streaming::identity::ContentDigest> for ReliabilityPolicyDigestV2 {
    fn from(digest: crate::streaming::identity::ContentDigest) -> Self {
        Self(*digest.as_bytes())
    }
}

/// One named component selection inside a dataset-stream resource.
///
/// The `config` body is retained as an opaque `RawValue` so the owning factory
/// performs the single strict decode during preparation. Protocol-v2 validation
/// never inspects it.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StreamComponentSpecV2 {
    /// Stable registry identifier of the selected implementation.
    pub id: ComponentId,
    /// Factory-owned opaque configuration.
    #[serde(default = "empty_raw_object")]
    pub config: Box<RawValue>,
}

impl StreamComponentSpecV2 {
    /// Validate the component identity without decoding its opaque config.
    pub fn validate_outer(&self, field: &str) -> Result<()> {
        ensure!(
            !self.id.as_str().trim().is_empty(),
            "{field}.id cannot be empty"
        );
        Ok(())
    }
}

/// Frozen per-stream retention capacities.
///
/// Every value is an exact count or byte capacity. This layer checks
/// representability and non-zero-ness for in-memory limits; `state_disk: 0`
/// disables local state snapshots. Binding these onto
/// `crate::streaming::budget::BudgetLimits` belongs to the pipeline layer that
/// owns budget construction, which is the only layer allowed to allocate.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StreamLimitsSpecV2 {
    /// Simultaneously acquired immutable partitions.
    pub acquired_partitions: u64,
    /// Simultaneously retained decoded fragments.
    pub decoded_fragments: u64,
    /// Simultaneously retained decoded bytes.
    pub decoded_bytes: u64,
    /// In-memory session/decoder state bytes.
    pub state_memory: u64,
    /// Validated spill bytes for session/decoder state.
    pub state_disk: u64,
    /// Segment-store freeze-scheduler cadence, in milliseconds. Mirrors
    /// `aiperf_core::config::model::dataset_stream::StreamLimits::batch_freeze_interval_ms`
    /// — the two structs round-trip through `serde_json` so their field sets
    /// must match exactly (deny_unknown_fields on both).
    #[serde(default = "default_batch_freeze_interval_ms")]
    pub batch_freeze_interval_ms: u64,
}

const fn default_batch_freeze_interval_ms() -> u64 {
    2_000
}

impl StreamLimitsSpecV2 {
    /// Validate that in-memory capacities are non-zero and every capacity fits the host.
    pub fn validate_outer(&self, field: &str) -> Result<()> {
        for (name, value) in [
            ("acquired_partitions", self.acquired_partitions),
            ("decoded_fragments", self.decoded_fragments),
            ("decoded_bytes", self.decoded_bytes),
            ("state_memory", self.state_memory),
        ] {
            ensure!(value > 0, "{field}.{name} must be positive");
            ensure!(
                usize::try_from(value).is_ok(),
                "{field}.{name} exceeds this host's addressable capacity"
            );
        }
        ensure!(
            usize::try_from(self.state_disk).is_ok(),
            "{field}.state_disk exceeds this host's addressable capacity"
        );
        Ok(())
    }
}

/// One authored dataset stream.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetStreamSpecV2 {
    /// Run-unique stream name referenced by shadow replay.
    pub id: String,
    /// Selected streaming source implementation.
    pub source: StreamComponentSpecV2,
    /// Selected streaming format implementation.
    pub format: StreamComponentSpecV2,
    /// Selected streaming session program.
    pub session_program: StreamComponentSpecV2,
    /// Frozen retention capacities for this stream.
    pub limits: StreamLimitsSpecV2,
}

/// Closed generation-one family of actions a session program may emit.
///
/// Mirrors `crate::streaming::unit::DatasetActionKind` so protocol-v2 decoding
/// stays independent of the `streaming` feature.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetActionKindV2 {
    /// Materialize and issue one endpoint request.
    Request,
    /// Execute one host-owned graph node.
    GraphNode,
    /// Publish a terminal session update.
    SessionTerminal,
}

impl DatasetActionKindV2 {
    /// Stable authored field name for one action kind.
    #[must_use]
    pub const fn field_name(self) -> &'static str {
        match self {
            Self::Request => "request",
            Self::GraphNode => "graph_node",
            Self::SessionTerminal => "session_terminal",
        }
    }
}

#[cfg(feature = "streaming")]
impl From<DatasetActionKindV2> for crate::streaming::unit::DatasetActionKind {
    fn from(kind: DatasetActionKindV2) -> Self {
        match kind {
            DatasetActionKindV2::Request => Self::Request,
            DatasetActionKindV2::GraphNode => Self::GraphNode,
            DatasetActionKindV2::SessionTerminal => Self::SessionTerminal,
        }
    }
}

/// Wall/event-time interpretation for shadow replay.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplayTimeModeV2 {
    /// Recorded offsets are relative to the run's replay origin.
    Relative,
    /// Recorded event times are absolute UTC instants.
    Absolute,
}

/// Time policy for shadow replay.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayTimeSpecV2 {
    /// Selected time interpretation.
    pub mode: ReplayTimeModeV2,
}

/// Completeness signal that advances the replay watermark.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WatermarkSourceV2 {
    /// Source partition order is the completeness proof.
    SourceOrder,
    /// Decoded event time is the completeness proof.
    EventTime,
}

/// Disposition for a unit that arrives behind the watermark.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LateUnitPolicyV2 {
    /// A late unit fails the run.
    Fail,
    /// A late unit is dropped with explicitly lossy semantics.
    Drop,
}

/// Ordering policy for shadow replay.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayOrderingSpecV2 {
    /// Selected watermark source.
    pub watermark: WatermarkSourceV2,
    /// Selected late-unit disposition.
    pub late: LateUnitPolicyV2,
}

/// Behavior when admission cannot keep up with the source.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OverloadModeV2 {
    /// Stall acquisition until capacity is returned.
    Backpressure,
    /// Shed admitted work with explicitly lossy semantics.
    Shed,
}

/// Overload policy for shadow replay.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayOverloadSpecV2 {
    /// Selected overload behavior.
    pub mode: OverloadModeV2,
}

/// Shadow-replay execution policy over one named dataset stream.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ShadowReplaySpecV2 {
    /// Name of the selected [`DatasetStreamSpecV2::id`].
    pub stream: String,
    /// Action-sink binding per emitted action kind, in canonical kind order.
    #[serde(deserialize_with = "unique_action_bindings")]
    pub actions: BTreeMap<DatasetActionKindV2, StreamComponentSpecV2>,
    /// Time interpretation.
    pub time: ReplayTimeSpecV2,
    /// Ordering and late-unit policy.
    pub ordering: ReplayOrderingSpecV2,
    /// Overload behavior.
    pub overload: ReplayOverloadSpecV2,
}

/// The `dataset_streams` authored run resource.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetStreamsSpecV2 {
    /// Authored streams in authored order; IDs are run-unique.
    pub items: Vec<DatasetStreamSpecV2>,
    /// Shadow-replay policy binding one of [`Self::items`].
    pub shadow_replay: ShadowReplaySpecV2,
    /// Prepared reliability policy for every stream in this resource.
    #[serde(default = "default_reliability_policy_v2")]
    pub reliability: StreamingReliabilityPolicyV2,
    /// Digest of the host-prepared reliability policy this resource was
    /// authored against.
    ///
    /// Derived by `project_dataset_streams` from [`Self::reliability`]. When
    /// present, it is compared against the prepared policy digest before any
    /// registry lookup, factory call, source poll, or issue report. A `None`
    /// digest means "not yet bound", never "matches whatever policy is
    /// prepared".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reliability_policy_digest: Option<ReliabilityPolicyDigestV2>,
}

/// Prepared reliability policy carried on the protocol-v2 stream resource.
///
/// Field-for-field identical to
/// [`aiperf_core::config::model::dataset_stream::StreamingReliabilityPolicy`]; the
/// duplication is the deliberate second, authoritative strict decode that makes
/// Config-v2 drift a loud projection failure rather than a silent downstream
/// one. Same rationale as the `artifacts`/`export`/`sidecars` projections.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StreamingReliabilityPolicyV2 {
    /// Retries before an immutable partition becomes a durable hole.
    pub partition_retry_limit: u32,
    /// Retries before one endpoint action is finalized as a failed receipt.
    pub endpoint_retry_limit: u32,
    /// Retries before a derived export is marked incomplete.
    pub export_retry_limit: u32,
    /// Clock-driven delay between retry trials, in milliseconds.
    pub retry_backoff_ms: u64,
    /// Cumulative partition holes before admission is fenced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition_holes_before_admission_fence: Option<NonZeroU64>,
    /// Cumulative quarantines before admission is fenced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quarantines_before_admission_fence: Option<NonZeroU64>,
    /// Cumulative committed failed-action receipts before admission is fenced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_failures_before_admission_fence: Option<NonZeroU64>,
}

impl StreamingReliabilityPolicyV2 {
    /// Validate the arithmetic invariants this layer can decide alone.
    ///
    /// Capability questions (may this action sink be retried at all?) need a
    /// frozen registry and belong to the registry stage, not here.
    pub fn validate_outer(&self, field: &str) -> Result<()> {
        let has_retries = self.partition_retry_limit > 0
            || self.endpoint_retry_limit > 0
            || self.export_retry_limit > 0;
        ensure!(
            !(has_retries && self.retry_backoff_ms == 0),
            "{field}.retry_backoff_ms must be positive when any retry limit is nonzero"
        );
        // The exact nanosecond-representable ceiling; the retry owner converts
        // this to nanoseconds and would otherwise overflow past it.
        ensure!(
            self.retry_backoff_ms <= u64::MAX / 1_000_000,
            "{field}.retry_backoff_ms {} is not representable as a duration",
            self.retry_backoff_ms
        );
        Ok(())
    }
}

/// The documented defaults an absent `reliability` block projects.
fn default_reliability_policy_v2() -> StreamingReliabilityPolicyV2 {
    StreamingReliabilityPolicyV2 {
        partition_retry_limit: 3,
        endpoint_retry_limit: 0,
        export_retry_limit: 3,
        retry_backoff_ms: 100,
        partition_holes_before_admission_fence: None,
        quarantines_before_admission_fence: None,
        endpoint_failures_before_admission_fence: None,
    }
}

fn empty_raw_object() -> Box<RawValue> {
    // A `{}` literal is always valid JSON, so this cannot fail; keep it an
    // explicit fallback rather than an `expect` on the decode path.
    RawValue::from_string("{}".to_owned()).unwrap_or_else(|_| RawValue::NULL.to_owned())
}

/// Deserialize the action bindings, rejecting a repeated action kind.
///
/// Collecting straight into a `BTreeMap` would silently keep the last binding
/// for a repeated key, which would make two conflicting authored action sinks
/// look like one valid selection. A `Vec<(K, V)>` cannot stand in here: serde's
/// JSON and YAML deserializers reject a map for a sequence-shaped type, and the
/// authored spelling is a map (`actions: { request: {...} }`).
fn unique_action_bindings<'de, D>(
    deserializer: D,
) -> std::result::Result<BTreeMap<DatasetActionKindV2, StreamComponentSpecV2>, D::Error>
where
    D: Deserializer<'de>,
{
    struct ActionBindingsVisitor;

    impl<'de> serde::de::Visitor<'de> for ActionBindingsVisitor {
        type Value = BTreeMap<DatasetActionKindV2, StreamComponentSpecV2>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a map of action kind to action-sink selection")
        }

        fn visit_map<A>(self, mut access: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            let mut bindings = BTreeMap::new();
            while let Some((kind, component)) =
                access.next_entry::<DatasetActionKindV2, StreamComponentSpecV2>()?
            {
                if bindings.insert(kind, component).is_some() {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate shadow_replay action binding {:?}",
                        kind.field_name()
                    )));
                }
            }
            Ok(bindings)
        }
    }

    deserializer.deserialize_map(ActionBindingsVisitor)
}

/// Wire-only invariants for the dataset-stream resource.
///
/// This is structure and arithmetic only: uniqueness, cross-references,
/// representable capacities, and finite durations. Every capability question is
/// answered later by the descriptor-only agreement, which needs a frozen
/// registry this function does not have.
fn validate_dataset_streams_outer(streams: &DatasetStreamsSpecV2) -> Result<()> {
    ensure!(
        !streams.items.is_empty(),
        "dataset_streams.items must contain at least one stream"
    );
    let mut seen = BTreeSet::new();
    for (index, stream) in streams.items.iter().enumerate() {
        ensure!(
            !stream.id.trim().is_empty(),
            "dataset_streams.items[{index}].id cannot be empty"
        );
        ensure!(
            seen.insert(stream.id.as_str()),
            "duplicate dataset_streams.items id {:?}",
            stream.id
        );
        stream
            .source
            .validate_outer(&format!("dataset_streams.items[{index}].source"))?;
        stream
            .format
            .validate_outer(&format!("dataset_streams.items[{index}].format"))?;
        stream
            .session_program
            .validate_outer(&format!("dataset_streams.items[{index}].session_program"))?;
        stream
            .limits
            .validate_outer(&format!("dataset_streams.items[{index}].limits"))?;
    }

    let replay = &streams.shadow_replay;
    ensure!(
        seen.contains(replay.stream.as_str()),
        "shadow_replay.stream {:?} names no configured dataset stream",
        replay.stream
    );
    ensure!(
        !replay.actions.is_empty(),
        "shadow_replay.actions must bind at least one action kind"
    );
    for (kind, component) in &replay.actions {
        component.validate_outer(&format!("shadow_replay.actions.{}", kind.field_name()))?;
    }
    streams
        .reliability
        .validate_outer("dataset_streams.reliability")?;
    Ok(())
}

/// Optional ancillary process/collector intent.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SidecarSpecV2 {
    /// Run-owned HTTP content-server factory config.
    #[serde(default)]
    pub content_server: Option<Box<RawValue>>,
    /// GPU telemetry factory-owned config.
    #[serde(default)]
    pub gpu_telemetry: Option<Box<RawValue>>,
    /// Network-latency factory-owned config.
    #[serde(default)]
    pub network_latency: Option<Box<RawValue>>,
    /// Server-metrics factory-owned config.
    #[serde(default)]
    pub server_metrics: Option<Box<RawValue>>,
    /// Native live OTLP worker config.
    #[serde(default)]
    pub live_streaming: Option<Box<RawValue>>,
}

impl SidecarSpecV2 {
    /// Retain each present body beside the open adapter ID selected by its key.
    ///
    /// This is a borrowed structural projection only: the coordinator passes
    /// each raw body directly to the selected adapter, which owns the sole
    /// full decode.
    pub fn authored_inputs(&self) -> Vec<AuthoredSidecarInput<'_>> {
        [
            (CONTENT_SERVER_SIDECAR_ID, self.content_server.as_deref()),
            (GPU_TELEMETRY_SIDECAR_ID, self.gpu_telemetry.as_deref()),
            (NETWORK_LATENCY_SIDECAR_ID, self.network_latency.as_deref()),
            (SERVER_METRICS_SIDECAR_ID, self.server_metrics.as_deref()),
            (LIVE_STREAMING_SIDECAR_ID, self.live_streaming.as_deref()),
        ]
        .into_iter()
        .filter_map(|(id, config)| config.map(|config| AuthoredSidecarInput { id, config }))
        .collect()
    }

    fn validate_outer(&self) -> Result<()> {
        for (field, raw) in [
            ("sidecars.content_server", self.content_server.as_deref()),
            ("sidecars.gpu_telemetry", self.gpu_telemetry.as_deref()),
            ("sidecars.network_latency", self.network_latency.as_deref()),
            ("sidecars.server_metrics", self.server_metrics.as_deref()),
            ("sidecars.live_streaming", self.live_streaming.as_deref()),
        ] {
            let Some(raw) = raw else { continue };
            let value: Value = serde_json::from_str(raw.get())
                .map_err(|error| anyhow!("{field} is invalid JSON: {error}"))?;
            ensure!(value.is_object(), "{field} must be a JSON object");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The worker-count budget must follow the CPUs this process may actually
    /// run on, not every online CPU: a thread pinned to one CPU sizes from one
    /// CPU. `sched_setaffinity` is per-thread on Linux, so the pin is confined
    /// to the spawned thread and needs no child-process isolation.
    #[cfg(target_os = "linux")]
    #[test]
    fn host_cpu_count_honors_the_affinity_mask() {
        // `available_parallelism` reads the calling thread's affinity, so a
        // thread pinned to one CPU must size from one CPU.
        let cpus = std::thread::spawn(|| {
            // SAFETY: a zeroed `cpu_set_t` is a valid empty set; the calls
            // only read and write that local set and this thread's affinity.
            unsafe {
                let mut set: libc::cpu_set_t = std::mem::zeroed();
                assert_eq!(
                    libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set),
                    0
                );
                let first = (0..libc::CPU_SETSIZE as usize)
                    .find(|&cpu| libc::CPU_ISSET(cpu, &set))
                    .expect("the thread may run on at least one CPU");
                libc::CPU_ZERO(&mut set);
                libc::CPU_SET(first, &mut set);
                assert_eq!(
                    libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set),
                    0
                );
            }
            host_cpu_count()
        })
        .join()
        .unwrap();
        assert_eq!(cpus, 1);
    }

    #[test]
    fn component_ids_are_open_normalized_and_wire_safe() {
        // Canonical forms round-trip unchanged.
        for valid in ["http", "acme_zmq4", "x"] {
            assert_eq!(valid.parse::<ComponentId>().unwrap().as_str(), valid);
        }
        // Non-canonical spellings normalize (lowercase + `-`→`_`, no trimming)
        // rather than being rejected — the discriminant follows Python's
        // `_normalize_name` convention.
        for (input, normalized) in [
            ("Online_http", "online_http"),
            ("Online", "online"),
            ("a-b", "a_b"),
            ("VENDOR-OFFLINE", "vendor_offline"),
        ] {
            assert_eq!(input.parse::<ComponentId>().unwrap().as_str(), normalized);
        }
        // Structurally invalid ids (empty, padded — whitespace is preserved and
        // then rejected, never trimmed — or characters no fold can rescue)
        // still fail closed.
        for invalid in ["", "   ", " Online_http", "a.b", "a/b", "1abc"] {
            assert!(invalid.parse::<ComponentId>().is_err(), "{invalid:?}");
        }
    }
    #[cfg(all(unix, feature = "remote-datasets"))]
    #[test]
    fn remote_selection_requires_prepared_format_without_network() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let run: BenchmarkRun = serde_json::from_value(serde_json::json!({
            "benchmark_id": "unprepared-remote-selection", "artifact_dir": "/tmp/not-created",
            "cfg": {
                "replay_engine": "graph",
                "models": {"strategy": "round_robin", "items": [{"name": "m"}]},
                "datasets": [{"type": "file", "path": format!("http://{address}/small.dag.jsonl"), "sampling": "sequential", "options": {}}],
                "phases": [{"name": "profiling", "type": "concurrency", "concurrency": 1, "requests": 1, "exclude_from_results": false, "seamless": false}]
            },
            "cli_command": null, "label": "", "random_seed": null,
            "planned_replay_traces": [], "sweep_id": null, "trial": 0,
            "variation": null, "variables": {}
        }))
        .expect("unprepared remote run");
        let mut run = run;
        run.cfg.endpoint = Some(
            aiperf_core::config::model::endpoint::Endpoint::materialized(
                "chat",
                vec!["http://127.0.0.1:8000".into()],
            ),
        );
        let error = factory_workload_input_resolved(&run)
            .expect_err("static selection requires a prepared remote format");
        assert!(
            error
                .to_string()
                .contains("prepare and pin it before static admission")
        );
        assert!(
            listener.accept().is_err(),
            "static selection contacted the origin"
        );

        let mut linear = run.clone();
        linear.cfg.replay_engine = None;
        factory_workload_input_resolved(&linear)
            .expect("an engine-less linear remote input remains outside the graph refusal");
        let mut trajectory = run;
        trajectory.cfg.replay_engine = Some("trajectory".to_owned());
        let error = factory_workload_input_resolved(&trajectory)
            .expect_err("an untyped trajectory manifest fails before its linear loader");
        assert!(
            error
                .to_string()
                .contains("prepare and pin it before static admission")
        );
        assert!(
            listener.accept().is_err(),
            "untyped graph or trajectory selection contacted the origin"
        );
    }

    #[test]
    fn gpu_lowering_gives_authored_url_precedence_over_default_collision() {
        let policy = aiperf_core::config::model::telemetry::GpuTelemetryConfig {
            urls: vec![
                "http://localhost:9400/metrics".to_string(),
                "http://localhost:9400/metrics".to_string(),
            ],
            ..Default::default()
        };
        let lowered = lower_gpu_telemetry(&policy, None, 333_000_000, false)
            .unwrap()
            .unwrap();
        let lowered: Value = serde_json::from_str(lowered.get()).unwrap();
        assert_eq!(
            lowered["sources"],
            serde_json::json!([
                {
                    "type": "dcgm",
                    "url": "http://localhost:9400/metrics",
                    "is_default": false,
                },
                {
                    "type": "dcgm",
                    "url": "http://localhost:9401/metrics",
                    "is_default": true,
                },
            ])
        );
    }
}

#[cfg(test)]
mod dispatch_mode_tests;

#[cfg(test)]
mod transport_component_tests {
    use super::*;
    use aiperf_core::config::model::transport::WebSocketTransportConfig;

    fn all_variants() -> Vec<Transport> {
        vec![
            Transport::Http,
            Transport::SageMaker,
            Transport::Grpc,
            Transport::DryRun(Box::default()),
            Transport::Websocket(WebSocketTransportConfig::default()),
            Transport::Plugin {
                id: "vendor_test_transport".to_owned(),
                parameters: serde_json::json!({"key": "val"}),
            },
        ]
    }

    #[test]
    fn typed_transport_projection_resolves_plugin_by_configured_id() {
        for transport in all_variants() {
            let (id, raw_config) = transport_component(Some(&transport))
                .unwrap_or_else(|error| panic!("typed component for {transport:?}: {error}"));
            let config: Value = serde_json::from_str(raw_config.get())
                .unwrap_or_else(|error| panic!("component config is JSON: {error}"));
            assert!(
                config.get("type").is_none(),
                "type survived for {transport:?}: {config}"
            );
            match transport {
                Transport::Plugin {
                    id: ref plugin_id, ..
                } => {
                    assert_eq!(id.as_str(), plugin_id);
                    assert!(config.get("id").is_none());
                }
                _ => assert_eq!(id.as_str(), transport.canonical_id()),
            }
        }
    }

    #[test]
    fn absent_transport_is_rejected() {
        let error = transport_component(None)
            .expect_err("an absent transport has no component")
            .to_string();
        assert!(
            error.contains("run.cfg.transport"),
            "error does not name the field: {error}"
        );
    }
}

#[cfg(test)]
mod worker_count_tests {
    use super::*;

    fn phase(value: serde_json::Value) -> Phase {
        serde_json::from_value(value).expect("phase decodes")
    }

    /// `max(1, min(int(cpu * 0.75) - 1, 32))`, pinned at the boundaries.
    #[test]
    fn default_follows_the_oracle_cpu_formula() {
        for (cpus, expected) in [
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 2),
            (8, 5),
            (32, 23),
            (44, 32),
            (192, 32),
        ] {
            assert_eq!(
                WorkerCountPolicy::with_cpu_count(cpus).default_workers(),
                expected,
                "cpus={cpus}"
            );
        }
    }

    #[test]
    fn resolution_caps_at_concurrency_then_floors_at_workers_min() {
        assert_eq!(
            WorkerCountPolicy::with_cpu_count(32).resolve(None, None, Some(4)),
            4
        );
        assert_eq!(
            WorkerCountPolicy::with_cpu_count(32).resolve(None, None, None),
            23
        );
        // The concurrency cap applies to an authored count too.
        assert_eq!(
            WorkerCountPolicy::with_cpu_count(32).resolve(Some(16), None, Some(2)),
            2
        );
        assert_eq!(
            WorkerCountPolicy::with_cpu_count(32).resolve(Some(2), None, Some(8)),
            2
        );
        assert_eq!(
            WorkerCountPolicy::with_cpu_count(32).resolve(None, Some(6), Some(4)),
            6
        );
        assert_eq!(
            WorkerCountPolicy::with_cpu_count(32).resolve(None, Some(0), Some(0)),
            1
        );
    }

    #[test]
    fn authored_zero_workers_are_refused_before_resolution() {
        for (field, value) in [("workers", 0), ("workers_min", 0)] {
            let mut runtime = serde_json::json!({
                "workers": 1,
                "workers_min": null,
                "worker_groups": 1,
                "ui": "none"
            });
            runtime[field] = serde_json::json!(value);
            let run: BenchmarkRun = serde_json::from_value(serde_json::json!({
                "benchmark_id": "zero-workers",
                "artifact_dir": "/tmp/not-created",
                "cfg": {"runtime": runtime},
                "cli_command": null,
                "label": "",
                "random_seed": null,
                "planned_replay_traces": [],
                "sweep_id": null,
                "trial": 0,
                "variation": null,
                "variables": {},
            }))
            .expect("typed run");
            let error = worker_count_for_run(&run)
                .expect_err("zero must not silently resolve to one worker");
            assert!(error.to_string().contains("at least 1"), "{error}");
            let error = admissible_auto_width_range(&run, None, 1)
                .expect_err("zero must not silently resolve to one worker");
            assert!(error.to_string().contains("at least 1"), "{error}");
        }
    }

    /// The `AIPERF_WORKER_*` overrides follow the oracle's bounds.
    #[test]
    fn overrides_apply_and_validate_like_the_oracle() {
        let policy = WorkerCountPolicy::with_cpu_count(32)
            .with_overrides(Some("0.5"), Some("8"))
            .unwrap();
        assert_eq!(policy.default_workers(), 8, "min(int(32 * 0.5) - 1, 8)");
        let policy = WorkerCountPolicy::with_cpu_count(32)
            .with_overrides(Some("1"), None)
            .unwrap();
        assert_eq!(policy.default_workers(), 31);
        for (factor, cap) in [
            (Some("0.05"), None),
            (Some("1.5"), None),
            (Some("NaN"), None),
            (Some("x"), None),
            (None, Some("0")),
            (None, Some("10001")),
            (None, Some("2.5")),
        ] {
            assert!(
                WorkerCountPolicy::with_cpu_count(32)
                    .with_overrides(factor, cap)
                    .is_err(),
                "{factor:?} {cap:?}"
            );
        }
    }

    /// Only profiling phases count, rate phases count only when capped, and a
    /// request-rate-only run keeps the CPU default.
    #[test]
    fn max_concurrency_reads_profiling_phases_only() {
        let phases = vec![
            phase(
                serde_json::json!({"exclude_from_results": false, "seamless": false, "name": "warmup", "type": "concurrency", "concurrency": 64}),
            ),
            phase(
                serde_json::json!({"exclude_from_results": false, "seamless": false, "name": "profiling", "type": "poisson", "rate": 5.0, "concurrency": 3}),
            ),
            phase(
                serde_json::json!({"name": "extra", "kind": "profiling", "type": "concurrency", "concurrency": 7, "exclude_from_results": false, "seamless": false}),
            ),
        ];
        assert_eq!(max_profiling_concurrency(&phases), Some(7));
        let rate_only = vec![phase(
            serde_json::json!({"exclude_from_results": false, "seamless": false, "name": "profiling", "type": "constant", "rate": 5.0}),
        )];
        assert_eq!(max_profiling_concurrency(&rate_only), None);
        let fixed = vec![phase(
            serde_json::json!({"exclude_from_results": false, "seamless": false, "name": "profiling", "type": "fixed_schedule", "auto_offset": true}),
        )];
        assert_eq!(max_profiling_concurrency(&fixed), None);
        // A fixed schedule's session cap counts, like the oracle's
        // `getattr(phase, "concurrency", None)`.
        let capped_fixed = vec![phase(
            serde_json::json!({"exclude_from_results": false, "seamless": false, "name": "profiling", "type": "fixed_schedule", "concurrency": 4, "auto_offset": true}),
        )];
        assert_eq!(max_profiling_concurrency(&capped_fixed), Some(4));
    }
}

#[cfg(test)]
mod tokenizer_projection_tests {
    use super::*;

    fn run(models: serde_json::Value, tokenizer: serde_json::Value) -> BenchmarkRun {
        serde_json::from_value(serde_json::json!({
            "benchmark_id": "tokenizer-projection",
            "artifact_dir": "/tmp/not-created",
            "cfg": {
                "models": models,
                "endpoint": {
                    "type": "chat", "urls": ["http://127.0.0.1:8000"], "url_strategy": "round_robin",
                    "streaming": true, "per_chunk_usage": false, "polling_interval_seconds": 0.1,
                    "proxy_from_env": false,
                    "use_legacy_max_tokens": false, "use_server_token_count": false,
                    "timeout_seconds": 21600.0, "connection_reuse": "pooled", "ssl_verify": true,
                    "connection_limit": 2500, "keepalive_timeout": 300.0,
                    "download_video_content": false, "extra": {}, "headers": {}, "http2": false,
                    "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
                    "wait_for_model_mode": "inference"
                },
                "tokenizer": tokenizer,
                "transport": {"type": "http"},
                "runtime": {"workers": 1, "workers_min": null, "worker_groups": 1, "ui": "none"},
                "datasets": [{"type":"file","format":"weka_trace","sampling":"sequential","options":{}}],
                "phases": [{"name": "profiling", "type": "concurrency", "concurrency": 1,
                    "exclude_from_results": false, "seamless": false, "requests": 1}],
            },
            "cli_command": null,
            "label": "",
            "random_seed": null,
            "planned_replay_traces": [],
            "sweep_id": null,
            "trial": 0,
            "variation": null,
            "variables": {},
        }))
        .expect("typed run")
    }

    fn two_models() -> serde_json::Value {
        serde_json::json!({
            "strategy": "round_robin",
            "items": [{"name": "acme/real-primary"}, {"name": "mock-secondary"}],
        })
    }

    /// The materializer's derived per-model table rides through the projection
    /// unchanged, so the engine can build one tokenizer per wire model.
    #[test]
    fn derived_per_model_table_reaches_the_workload_config() {
        let run = run(
            two_models(),
            serde_json::json!({
                "name": "acme/real-primary",
                "revision": "main",
                "trust_remote_code": false,
                "apply_chat_template": false,
                "per_model": {
                    "acme/real-primary": "acme/real-primary",
                    "mock-secondary": "builtin",
                },
            }),
        );
        let projected = tokenizer_for_run(&run).expect("the tokenizer projects");
        assert_eq!(
            projected["per_model"],
            serde_json::json!({
                "acme/real-primary": "acme/real-primary",
                "mock-secondary": "builtin",
            })
        );
        assert_eq!(projected["name"], serde_json::json!("acme/real-primary"));
    }

    /// An explicitly authored name wins for every model and carries no
    /// per-model table, matching the oracle's
    /// `{model: resolved[name] for model in model_names}`.
    #[test]
    fn explicit_tokenizer_name_carries_no_per_model_table() {
        let run = run(
            two_models(),
            serde_json::json!({
                "name": "acme/shared-tokenizer",
                "revision": "main",
                "trust_remote_code": false,
                "apply_chat_template": false,
            }),
        );
        let projected = tokenizer_for_run(&run).expect("the tokenizer projects");
        assert_eq!(
            projected["name"],
            serde_json::json!("acme/shared-tokenizer")
        );
        assert!(projected.get("per_model").is_none(), "{projected}");
    }

    /// A single-model run emits no per-model table: its one model already
    /// resolves to the derived default, so every artifact keeps the
    /// pre-existing shape.
    #[test]
    fn single_model_run_emits_no_per_model_table() {
        let run = run(
            serde_json::json!({
                "strategy": "round_robin",
                "items": [{"name": "acme/only-model"}],
            }),
            serde_json::Value::Null,
        );
        let projected = tokenizer_for_run(&run).expect("the tokenizer projects");
        assert_eq!(projected["name"], serde_json::json!("acme/only-model"));
        assert!(
            projected.get("per_model").is_none(),
            "an empty table must be omitted, not emitted as {{}}: {projected}"
        );
    }

    /// The resolved name is the authored one when present, else the same
    /// primary-model derivation the workload projection applies. This is the
    /// one derivation the CLI's out-of-band prewarm reads, so a derived run is
    /// prewarmed with the encoding the load path will build.
    #[test]
    fn resolved_tokenizer_name_prefers_the_authored_name_then_derives() {
        let authored = run(
            two_models(),
            serde_json::json!({
                "name": "cl100k_base",
                "revision": "main",
                "trust_remote_code": false,
                "apply_chat_template": false,
            }),
        );
        assert_eq!(
            resolved_tokenizer_name(&authored).expect("the name resolves"),
            "cl100k_base"
        );

        let derived_placeholder = run(
            serde_json::json!({
                "strategy": "round_robin",
                "items": [{"name": "mock-model"}],
            }),
            serde_json::Value::Null,
        );
        assert_eq!(
            resolved_tokenizer_name(&derived_placeholder).expect("the name resolves"),
            "builtin"
        );

        let derived_real = run(
            serde_json::json!({
                "strategy": "round_robin",
                "items": [{"name": "Qwen/Qwen3-0.6B"}],
            }),
            serde_json::Value::Null,
        );
        assert_eq!(
            resolved_tokenizer_name(&derived_real).expect("the name resolves"),
            "Qwen/Qwen3-0.6B"
        );
    }

    /// `tokenizer_for_run` keeps its own authored-name pass-through instead of
    /// calling [`resolved_tokenizer_name`]. The two agree only because both
    /// read the same `Tokenizer.name` field, so this pins the equivalence for
    /// the authored and the derived case: a serde attribute on `Tokenizer.name`
    /// would break it here rather than silently desynchronizing the prewarm
    /// from the workload projection.
    #[test]
    fn tokenizer_for_run_matches_resolved_tokenizer_name() {
        let authored = run(
            two_models(),
            serde_json::json!({
                "name": "cl100k_base",
                "revision": "main",
                "trust_remote_code": false,
                "apply_chat_template": false,
            }),
        );
        let derived = run(
            serde_json::json!({
                "strategy": "round_robin",
                "items": [{"name": "mock-model"}],
            }),
            serde_json::Value::Null,
        );
        for case in [&authored, &derived] {
            assert_eq!(
                tokenizer_for_run(case).expect("the tokenizer projects")["name"],
                serde_json::json!(resolved_tokenizer_name(case).expect("the name resolves")),
                "the workload projection and the prewarm derivation must agree"
            );
        }
    }

    /// A hand-authored run with no tokenizer section derives both the default
    /// and the per-model table from the model list, placeholder substitution
    /// included.
    #[test]
    fn absent_tokenizer_section_derives_the_per_model_table() {
        let run = run(two_models(), serde_json::Value::Null);
        let projected = tokenizer_for_run(&run).expect("the tokenizer projects");
        assert_eq!(projected["name"], serde_json::json!("acme/real-primary"));
        assert_eq!(
            projected["per_model"],
            serde_json::json!({
                "acme/real-primary": "acme/real-primary",
                "mock-secondary": "builtin",
            })
        );
    }
}

#[cfg(test)]
mod metrics_url_tests {
    use super::*;

    /// A `--url` carrying a query string (Azure-style `?api-version=…`) must
    /// keep `/metrics` in the path. Appending it after the `?` asks the server
    /// for `/` with a query value of `…/metrics`, which returns no exposition,
    /// so server metrics are silently unavailable.
    #[test]
    fn a_query_string_stays_after_the_metrics_path() {
        assert_eq!(
            normalize_metrics_url("http://host/?api-version=2024-01-01"),
            "http://host/metrics?api-version=2024-01-01"
        );
        assert_eq!(
            normalize_metrics_url("http://host/openai?api-version=2024-01-01"),
            "http://host/openai/metrics?api-version=2024-01-01"
        );
        assert_eq!(
            normalize_metrics_url("http://host/metrics?api-version=2024-01-01"),
            "http://host/metrics?api-version=2024-01-01"
        );
        assert_eq!(
            normalize_metrics_url("grpc://host:9000?tenant=blue"),
            "http://host:9000/metrics?tenant=blue"
        );
        assert_eq!(
            normalize_metrics_url("http://[::1]:9443/v1?tenant=blue"),
            "http://[::1]:9443/v1/metrics?tenant=blue"
        );
        assert_eq!(
            normalize_metrics_url("http://user:pw@host:8000/v1?tenant=blue"),
            "http://user:pw@host:8000/v1/metrics?tenant=blue"
        );
        // A fragment is never sent, so it is dropped rather than re-attached.
        assert_eq!(
            normalize_metrics_url("http://host/?api-version=1#frag"),
            "http://host/metrics?api-version=1"
        );
    }

    /// A query-free URL retains its bytes under normalization.
    #[test]
    fn a_query_free_url_normalizes_unchanged() {
        assert_eq!(
            normalize_metrics_url("http://host:9400/"),
            "http://host:9400/metrics"
        );
        assert_eq!(
            normalize_metrics_url("http://host:9400"),
            "http://host:9400/metrics"
        );
        assert_eq!(
            normalize_metrics_url("http://host:9400/metrics"),
            "http://host:9400/metrics"
        );
        assert_eq!(
            normalize_metrics_url("http://host:9400/metrics/"),
            "http://host:9400/metrics"
        );
        assert_eq!(
            normalize_metrics_url("host:9400"),
            "http://host:9400/metrics"
        );
        assert_eq!(
            normalize_metrics_url("grpc://host:9000"),
            "http://host:9000/metrics"
        );
        assert_eq!(
            normalize_metrics_url("grpcs://host:9000"),
            "https://host:9000/metrics"
        );
        assert_eq!(
            normalize_metrics_url("https://user:pw@host:8000/v1"),
            "https://user:pw@host:8000/v1/metrics"
        );
    }
}
