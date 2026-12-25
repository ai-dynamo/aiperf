// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Always-compiled distributed primitives and the [`crate::kernel::distributed_hooks::DistributedExecutionHooks`]
//! registration seam for the machinery that only exists when the `distributed`
//! feature of `aiperf-engine` is enabled.
//!
//! `crate::distributed` sits *above* `crate::runtime` (it depends on
//! `crate::kernel::graph_input`/`crate::kernel::execute`/`crate::kernel::registry`, so the reverse
//! dependency direction is not available). This module holds
//! the things that must therefore live here regardless of which module is
//! linked: the promoted-to-`aiperf_core::model::distributed` issuance primitives
//! (unconditional, no seam needed), the [`crate::kernel::distributed_hooks::WorkerGroupPartitionPayload`] DTO
//! (stays here rather than in `aiperf_core::model::distributed` because it embeds
//! `aiperf_workloads::graph`/`aiperf_results::metrics`/`aiperf_results::gpu_telemetry` types that
//! would cycle if `aiperf_core::model::distributed` depended on them —
//! `crate::runtime` already depends on all three directly, so defining it here
//! is safe), and
//! the seam trait for the handful of calls that genuinely need the heavy
//! module's machinery (artifact shipping, records shipping, tokenizer-bundle
//! validation), mirroring `crate::runtime::registry::CanonicalWorkloadExecution`.

use aiperf_core::model::distributed::heartbeat::HeartbeatCounters;
use aiperf_core::model::distributed::issuance::{
    DirectIssuanceAuthority, DistributedAutonomousIssuer, IssuanceAuthority,
};
use aiperf_workloads::plan::RecordedReplayProvenanceFacts;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use aiperf_core::model::distributed::ModuloWorkerGroupPartition;
use aiperf_core::model::distributed::WORKER_GROUP_PHASE_ORDINAL_BASES_ENV;
use aiperf_core::model::distributed::heartbeat::MetricsHeartbeat;
use aiperf_core::model::distributed::network_rtt::ProbeRttSummary;
use aiperf_core::model::metrics::RecordIngest;
use aiperf_core::protocol::protocol_dto::ArtifactSpec;
use aiperf_core::protocol::runner_v2::{
    PhaseCompletionReasonV2, PhaseKindV2, PhaseLifecycleStateV2,
};
use aiperf_results::gpu_telemetry::accumulator::GpuTelemetryWireState;
use aiperf_results::server_metrics::ServerMetricsWireState;
use aiperf_workloads::graph::placement::PreparedGraphAllocation;
use aiperf_workloads::graph::supplement::{GraphPhaseSupplement, PlannedReplayTraceInstance};
use anyhow::Result;

/// Registry key [`AIPerfRegistry::register_distributed_hooks`]/[`AIPerfRegistry::distributed_hooks`]
/// key the single hooks provider under.
///
/// [`AIPerfRegistry::register_distributed_hooks`]: aiperf_workloads::scheduling::extensions::AIPerfRegistry::register_distributed_hooks
/// [`AIPerfRegistry::distributed_hooks`]: aiperf_workloads::scheduling::extensions::AIPerfRegistry::distributed_hooks
pub const DISTRIBUTED_HOOKS_KEY: &str = "aiperf.distributed";

/// Reserved controller-side gate name for the content-server publication
/// readiness barrier: every group reports `Ready` after its own composition
/// (the primary only after persist + listen), and the controller releases the
/// gate after all planned members are Ready or controller-excused, without
/// treating an excluded primary as publisher availability. The controller arms it only
/// for runs that publish, rejects an armed run at admission when an authored
/// phase already uses this exact name, and accepts only `Ready` from known
/// groups on it; all other gate names keep their existing profiler routing.
pub const CONTENT_SERVER_PUBLICATION_GATE: &str = "aiperf.content_server.publication";

/// Reserved controller-side gate name for the content-server drain barrier:
/// every group reports `Ready` after its in-flight inference requests complete,
/// covering backend fetches made before responding. The primary waits for
/// non-excused membership, or stops waiting on cooperative cancellation so its
/// observed partial media and records can finalize and ship. Excusal does not
/// imply complete fetch coverage. Same admission, routing, and signal-kind
/// rules as [`CONTENT_SERVER_PUBLICATION_GATE`].
pub const CONTENT_SERVER_DRAIN_GATE: &str = "aiperf.content_server.drain";

/// Prefix for per-warmup server-metrics completion gates. A worker group sends
/// `Complete` only after its local warmup returns and flush/drain/final scrape
/// finish; the controller-owned issuer waits for the corresponding all-group
/// phaser advance before emitting successor-phase credits.
pub const SERVER_METRICS_WARMUP_GATE_PREFIX: &str = "aiperf.server_metrics.warmup.";
/// Reserved namespace for warmup START budget consensus, disjoint from both
/// completion names and every authored phase name under the completion prefix.
pub const SERVER_METRICS_WARMUP_START_GATE_PREFIX: &str = "aiperf.server_metrics.warmup_start.";
/// Phaser-only channel carrying the all-group maximum post-END budget.
pub const SERVER_METRICS_WARMUP_BUDGET_GATE_PREFIX: &str = "aiperf.server_metrics.warmup_budget.";

/// Name the all-worker-group warmup barrier for one authored phase.
pub fn server_metrics_warmup_gate(phase_name: &str) -> String {
    format!("{SERVER_METRICS_WARMUP_GATE_PREFIX}{phase_name}")
}

/// START budget-consensus gate for the same warmup. Its identity is distinct
/// from the completion gate so an earlier START advance can never satisfy a
/// completion wait.
pub fn server_metrics_warmup_start_gate(phase_name: &str) -> String {
    format!("{SERVER_METRICS_WARMUP_START_GATE_PREFIX}{phase_name}")
}

/// Phaser advance carrying the agreed maximum budget for one warmup.
pub fn server_metrics_warmup_budget_gate(phase_name: &str, budget_ns: i64) -> String {
    format!("{SERVER_METRICS_WARMUP_BUDGET_GATE_PREFIX}{phase_name}.{budget_ns}")
}

/// Prefix used by a worker to discover the controller's published budget.
pub fn server_metrics_warmup_budget_gate_prefix(phase_name: &str) -> String {
    format!("{SERVER_METRICS_WARMUP_BUDGET_GATE_PREFIX}{phase_name}.")
}

/// Whether a transport phase belongs to either reserved warmup gate namespace.
pub fn is_server_metrics_warmup_gate(phase: &str) -> bool {
    phase.starts_with(SERVER_METRICS_WARMUP_GATE_PREFIX)
        || phase.starts_with(SERVER_METRICS_WARMUP_START_GATE_PREFIX)
}

/// Whether this process holds the run's primary worker-group identity (group 0
/// of a partitioned run, or any non-distributed process), derived from the
/// trusted `AIPERF_WORKER_GROUP_ID`/`_COUNT` env the launcher injects — never
/// from authored content.
pub fn is_primary_worker_group() -> bool {
    ModuloWorkerGroupPartition::from_env()
        .map(|partition| {
            aiperf_core::model::distributed::WorkerGroupPartition::worker_group_count(&partition)
                <= 1
                || aiperf_core::model::distributed::WorkerGroupPartition::worker_group_id(
                    &partition,
                ) == 0
        })
        .unwrap_or(true)
}

/// Resolves the issuance authority for this process: the autonomous issuer
/// when the worker-group partition env vars are set, the identity issuer
/// otherwise. Unconditional — the "not distributed" and "distributed but the
/// partition env vars are unset" cases already produce the identical
/// [`DirectIssuanceAuthority`] through this one code path.
pub fn issuance_authority_from_env() -> Rc<dyn IssuanceAuthority> {
    match ModuloWorkerGroupPartition::from_env() {
        Some(partition) => Rc::new(DistributedAutonomousIssuer::new(partition)),
        None => Rc::new(DirectIssuanceAuthority::new()),
    }
}

/// The autonomous issuer for an explicitly supplied partition (a caller that
/// derives a per-worker partition itself rather than from the process
/// environment always wants global-ordinal stamping, so this is always the
/// autonomous issuer, never the identity one).
pub fn issuance_authority_for(partition: ModuloWorkerGroupPartition) -> Rc<dyn IssuanceAuthority> {
    Rc::new(DistributedAutonomousIssuer::new(partition))
}

/// The controller's global phase ordinal bases for THIS process, installed from
/// the authenticated join reply.
///
/// The env var above is only a carrier a *launcher* can write, because it is set
/// on a child `Command` the controller spawns. The Kubernetes and SLURM launchers
/// spawn nothing — the operator creates the pods and `srun` creates the ranks — so
/// no such `Command` exists and the variable is never set on those paths. The
/// bases still travel: the controller puts the same map in every member's join
/// reply, and the worker group installs it here before execution.
///
/// Without it a cross-host worker group falls back to computing bases from its
/// OWN sliced phase budgets, which are a per-group residue share rather than the
/// run-global totals — so every worker group would stamp the second phase from
/// its own slice, colliding with the first phase's ordinals and failing the
/// merge with `DuplicateOrdinal`.
static CONTROLLER_PHASE_ORDINAL_BASES: std::sync::OnceLock<
    std::collections::BTreeMap<String, u64>,
> = std::sync::OnceLock::new();

/// Install the controller's run-global phase ordinal bases for this process.
///
/// Set-once: the first install wins and a later one is ignored, so a worker group
/// can never be re-based mid-run. The map is kept exactly as the controller keyed
/// it — by the phase's authored name — so the runner can resolve each phase's own
/// base rather than collapsing two phases that share a role.
pub fn install_controller_phase_ordinal_bases(by_name: std::collections::BTreeMap<String, u64>) {
    let _ = CONTROLLER_PHASE_ORDINAL_BASES.set(by_name);
}

/// The controller's run-global phase ordinal bases exactly as it keyed them: by
/// each phase's authored name. Empty on the single-process path.
///
/// The join-reply install wins over the env var: it is the authenticated
/// controller-authored value, and it is the only carrier a cross-host launcher
/// has.
pub fn controller_phase_ordinal_bases_by_name() -> std::collections::BTreeMap<String, u64> {
    if let Some(bases) = CONTROLLER_PHASE_ORDINAL_BASES.get() {
        return bases.clone();
    }
    let Ok(raw) = std::env::var(WORKER_GROUP_PHASE_ORDINAL_BASES_ENV) else {
        return std::collections::BTreeMap::new();
    };
    aiperf_core::model::distributed::parse_phase_ordinal_bases(&raw)
}

/// The controller's run-global phase ordinal bases for THIS process, keyed by
/// each phase's **authored name** — exactly as the controller wrote them.
///
/// Empty on the single-process path, and empty when the env var is malformed
/// (unparseable JSON is not a reason to fail a run that has no bases to apply).
///
/// Composition passes these name-keyed bases directly to capture and sampler
/// consumers; no metric-role projection or phase-list resolver intervenes. The
/// controller, worker-group partitioner and thread slicer preserve authored names.
/// A nonempty carrier is authoritative, not a request to recompute from local
/// budgets. A missing key is a zero-base lookup, not an empty-carrier fallback.
///
/// The join-reply install wins over the env var: it is the authenticated
/// controller-authored value, and it is the only carrier a cross-host launcher
/// has.
pub fn phase_ordinal_bases_from_env() -> HashMap<String, usize> {
    controller_phase_ordinal_bases_by_name()
        .into_iter()
        .map(|(name, base)| (name, base as usize))
        .collect()
}

/// Structural facts about a run's scheduled corpus that a distributed
/// controller needs *before* it launches worker groups.
///
/// Addressing fields are conversation metadata: the controller drives its
/// conversation cursor from these while workers resolve absolute positions.
/// The optional agent source snapshot is separate runtime-only prepared custody:
/// it binds those positions to the already-acquired task bytes and supplies the
/// authenticated source-delivery plane without reopening an authored path.
/// This structure itself is never serialized on the execution wire.
///
/// The controller's copy is only authoritative because it composes the *same*
/// corpus the worker groups compose: same envelope, same dataset spec, same
/// seed. That is already the standing assumption behind
/// [`Self::sampleable_capacity`], which the controller uses to name absolute
/// conversation positions. [`Self::turns_by_draw_position`] rides on exactly
/// that assumption and adds no new one — it is seed-sensitive for datasets
/// whose composition is seeded (synthetic turn distributions), so the
/// controller computes it from a run carrying the same effective seed every
/// worker group's envelope carries.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DistributedCorpusFacts {
    /// Ordinary scheduled marker policy and authored identities, absent when disabled.
    pub cache_bust: Option<DistributedCacheBustFacts>,
    /// Present only for admitted native graph, never request-replay lowering.
    pub graph: Option<DistributedGraphCorpusFacts>,
    /// Present only for an `agentic_replay` run the controller lowered itself
    /// to drive node by node.
    pub agentic: Option<DistributedAgenticCorpusFacts>,
    /// Redacted source identity and downloaded-file hashes established while
    /// lowering the controller's corpus, for the merged report's dataset metadata.
    pub dataset_provenance: Option<serde_json::Map<String, serde_json::Value>>,
    /// Original authored position of each executed phase, parallel to
    /// [`Self::phase_identities`] (`None` for a lowering-synthesized phase).
    /// Empty means the identity map. Exported phase artifacts are keyed by the
    /// authored position, exactly as the single-process writer keys them.
    pub authored_phase_indices: Vec<Option<usize>>,
    /// Independently sampleable conversations visible to every scheduled phase
    /// (the minimum across phase-effective views).
    pub sampleable_capacity: usize,
    /// The sampler strategy this corpus was composed with, as registered. Draw
    /// position addressing is strategy-specific, so a consumer that reproduces
    /// it must check which strategy it is reproducing.
    pub sampling_strategy: String,
    /// Authored turn counts in sampleable resident order, indexed by the
    /// sampler's selected position modulo its own length. This is not absolute
    /// draw order under shuffle/random: a consumer reproducing absolute draw
    /// `d` must first resolve `sampler.at_position(d)`, then index this vector.
    ///
    /// `None` when a phase narrows the resident view before its source is built
    /// (an authored fixed schedule), because then one vector cannot describe
    /// every phase's draw order and a wrong answer would be worse than none.
    pub turns_by_draw_position: Option<Vec<u32>>,
    /// The root this run's scheduled dataset sampler is built from — what a
    /// single-process run's run-scoped sampler would draw with — so a
    /// controller that owns the run's one sampler replays the same stream.
    pub sampler_root: aiperf_core::rng::RngRoot,
    /// The replay schedule of every `fixed_schedule` phase, by authored phase
    /// index, so the controller's issuer owns its arrival timing.
    pub fixed_schedules: Vec<FixedSchedulePhaseFacts>,
    /// The admitted configured phase identities (authored name and semantic
    /// role) in configured order — the authority the controller validates each
    /// accepted member's terminal phase lifecycle carrier against. Empty for
    /// run kinds without a phase program (request-replay lowering); members
    /// of such runs ship no carrier.
    pub phase_identities:
        Vec<aiperf_core::model::metrics::phase_lifecycle::ConfiguredPhaseIdentity>,
    /// The lowered phase program the AgentX profile-metric coverage gate
    /// reads (execution-ordered phases and their authored-origin map), so the
    /// controller judges the merged tally exactly as a single-process run
    /// judges its own. Empty for run kinds without a phase program.
    pub profile_metric_coverage: crate::kernel::profile_metric_coverage::ProfileMetricCoveragePlan,
    /// Scenario outcome and source facts established by canonical recorded-replay
    /// corpus admission before distributed worker-run normalization.
    ///
    /// A worker group receives a topology-normalized run (notably with
    /// `worker_groups = 1`), so final controller provenance must retain the
    /// controller-admitted outcome rather than recomputing it from that child
    /// envelope.
    pub recorded_replay_provenance: Option<RecordedReplayProvenanceFacts>,
    /// Runtime-only immutable task bytes acquired with the admitted agent corpus.
    /// This prepared source is never serialized into `BenchmarkRun` or diagnostics.
    pub agent_task_source:
        Option<aiperf_workloads::scheduling::agent_task::AgentTaskSourceSnapshot>,
}

/// Runtime-only ordinary marker inputs projected from the admitted resident corpus.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DistributedCacheBustFacts {
    /// The run identity used by the source-owned marker digest.
    pub benchmark_id: String,
    /// Resolved ordinary policy, separate from AgentX tree marker semantics.
    pub target: aiperf_core::model::exchange::cache_bust::CacheBustTarget,
    /// Authored conversation ids in exact sampleable-corpus index order.
    pub conversation_ids: Vec<String>,
}

/// An `agentic_replay` run as the controller lowered it.
///
/// Under controller-owned routing the controller runs the agentic driver
/// itself, so it lowers the run exactly as a worker group does (tokenizer,
/// trace corpus, lane plan, compiled dataset) and keeps that lowering for the
/// whole run. A distributed agentic controller therefore needs the tokenizer
/// and memory sized for the WEKA corpus.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DistributedAgenticCorpusFacts {
    /// Lowered phases (the synthesized warmup barrier plus the authored
    /// phases), the count every worker group's lowering also produces.
    pub phase_count: usize,
    /// Distinct trajectory roots the lane plan was selected from.
    pub root_conversations: usize,
    /// The run seed the controller lowered with. Every worker group lowers
    /// the same corpus from its envelope's seed and refuses any node whose
    /// rebuild differs, so admission requires this to equal the seed the
    /// worker-group envelopes carry.
    pub lowered_random_seed: Option<u64>,
    /// The controller's prepared driver inputs, taken once at issuer spawn.
    pub execution: DistributedAgenticExecution,
}

/// Opaque, take-once handle to the controller's prepared agentic driver inputs.
///
/// The concrete type belongs to the engine's phase crate, which this crate
/// cannot name; the controller downcasts it. Equality is identity: two facts
/// are equal only when they hold the same prepared lowering.
#[derive(Clone)]
pub struct DistributedAgenticExecution(
    std::sync::Arc<std::sync::Mutex<Option<Box<dyn std::any::Any + Send>>>>,
);

impl DistributedAgenticExecution {
    /// Wrap prepared driver inputs.
    pub fn new<T: Send + 'static>(inputs: T) -> Self {
        Self(std::sync::Arc::new(std::sync::Mutex::new(Some(Box::new(
            inputs,
        )))))
    }

    /// Take the prepared inputs. `None` once taken, or if `T` is not the type
    /// that was wrapped (in which case the inputs stay in place).
    pub fn take<T: 'static>(&self) -> Option<Box<T>> {
        let mut slot = self.0.lock().ok()?;
        match slot.take()?.downcast::<T>() {
            Ok(inputs) => Some(inputs),
            Err(other) => {
                *slot = Some(other);
                None
            }
        }
    }
}

impl std::fmt::Debug for DistributedAgenticExecution {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DistributedAgenticExecution(..)")
    }
}

impl PartialEq for DistributedAgenticExecution {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for DistributedAgenticExecution {}

/// Static native graph shape from the controller's admitted lowerer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DistributedGraphCorpusFacts {
    /// Admitted direct input adapter.
    pub input_format: String,
    /// Root templates, independent of executed instances.
    pub root_count: usize,
    /// Static nodes across admitted roots.
    pub node_count: usize,
    /// Authored phases, including eagerly prepared phases that never start.
    pub phase_count: usize,
    /// The graph engine's AgentPerf v2 loop the controller drives, when the
    /// run selects it; `None` for every other graph run.
    pub graph_loop: Option<DistributedGraphLoopFacts>,
    /// Nonempty t*-effective roots for each `sessions: all` phase, by authored
    /// phase index. Controller admission must use the same population workers execute.
    pub full_pass_root_counts: std::collections::BTreeMap<usize, usize>,
    /// Distinct recorded conversations for request-replay selected summaries.
    /// This is separate from `full_pass_root_counts`, whose per-call program
    /// capacity is required for centralized admission and credit issuance.
    pub full_pass_export_session_counts: std::collections::BTreeMap<usize, usize>,
}

/// What the controller needs to drive the graph engine's loop lanes: which
/// lanes prime (the WARMUP phase issues one primer credit per primed lane,
/// unbounded when none primes) and the loop's structural digest every lane
/// instance carries
/// ([`aiperf_workloads::scheduling::credit_work::graph_loop::graph_loop_digest`]).
/// Worker groups rebuild every instance from their own lowering.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DistributedGraphLoopFacts {
    /// One flag per loop lane, in lane order: whether the lane primes.
    pub primed_lanes: Vec<bool>,
    /// The loop's structural digest.
    pub loop_digest: [u8; 32],
}

/// One `fixed_schedule` phase's replay schedule, content-free.
///
/// Projected from the phase's offset-window-filtered corpus with the same
/// rules the local fixed-schedule workload applies (schedule zero, ties-to-even
/// millisecond rounding, per-turn timestamp/delay continuation), so the
/// controller issues each turn when a single-process run would.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FixedSchedulePhaseFacts {
    /// Authored phase index.
    pub phase_index: usize,
    /// One entry per sampleable conversation of the filtered corpus, indexed
    /// by the same sampleable index a worker group resolves for this phase.
    pub conversations: Vec<FixedScheduleConversationFacts>,
    /// Every turn of every conversation the phase replays.
    pub requests: u64,
    /// Every conversation the phase replays.
    pub sessions: u64,
}

/// When each turn of one fixed-schedule conversation is issued.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FixedScheduleConversationFacts {
    /// Authored conversation id; the session is `fixed-schedule-{id}`.
    pub conversation_id: String,
    /// First turn's offset from the phase anchor.
    pub first_offset_ns: i64,
    /// When each later turn is issued, in turn order.
    pub continuations: Vec<FixedScheduleTurnTiming>,
}

/// When a fixed-schedule continuation turn is issued.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FixedScheduleTurnTiming {
    /// At this offset from the phase anchor (an authored `timestamp_ms`).
    AtOffset(i64),
    /// This long after the previous turn completes (an authored `delay_ms`).
    AfterDelay(i64),
    /// As soon as the previous turn completes.
    OnCompletion,
}

/// Project the admitted configured phase identities — authored name and
/// semantic role, in configured order — that a distributed controller
/// validates each accepted member's terminal phase lifecycle carrier
/// against.
pub fn configured_phase_identities(
    phases: &[aiperf_core::protocol::protocol_dto::PhaseSpec],
) -> Vec<aiperf_core::model::metrics::phase_lifecycle::ConfiguredPhaseIdentity> {
    phases
        .iter()
        .map(|phase| {
            let common = phase.common();
            aiperf_core::model::metrics::phase_lifecycle::ConfiguredPhaseIdentity {
                name: common.name.clone(),
                kind: match common.semantic_role() {
                    aiperf_core::protocol::protocol_dto::PhaseRoleSpec::Warmup => {
                        aiperf_core::model::metrics::Phase::Warmup
                    }
                    aiperf_core::protocol::protocol_dto::PhaseRoleSpec::Profiling => {
                        aiperf_core::model::metrics::Phase::Profiling
                    }
                },
            }
        })
        .collect()
}

/// Combined generic-lock and recorded-corpus verdict, before terminal completeness.
///
/// Artifact and summary owners consume the same outcome. In particular, clean recorded
/// admission cannot erase a generic timing violation from the original run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReplayScenarioOutcome {
    submission_valid: bool,
    invalid_reasons: Vec<String>,
}

impl ReplayScenarioOutcome {
    /// Union actual generic and corpus admission outcomes, preserving stable reason order.
    /// The presence of an unsafe-override flag alone is not a violation.
    pub fn from_admission(
        generic: Option<&aiperf_core::model::report::aggregate_output::ScenarioSubmission>,
        recorded: Option<&RecordedReplayProvenanceFacts>,
    ) -> Self {
        let mut outcome = Self {
            submission_valid: true,
            invalid_reasons: Vec::new(),
        };
        if let Some(generic) = generic {
            outcome.submission_valid &= generic.submission_valid;
            for reason in &generic.submission_invalid_reasons {
                outcome.invalidate(reason);
            }
        }
        if let Some(recorded) = recorded {
            if !recorded.submission_valid {
                outcome.invalidate("unsafe_override");
                outcome.invalidate("non_comparable");
            }
            for reason in &recorded.debug_overrides {
                outcome.invalidate(reason);
            }
        }
        outcome
    }

    fn invalidate(&mut self, reason: &str) {
        self.submission_valid = false;
        if !self
            .invalid_reasons
            .iter()
            .any(|existing| existing == reason)
        {
            self.invalid_reasons.push(reason.to_owned());
        }
    }

    /// Fold admission into an existing submission without clearing independent invalidations.
    pub fn apply_to_submission(
        &self,
        submission: &mut aiperf_core::model::report::aggregate_output::ScenarioSubmission,
    ) {
        submission.submission_valid &= self.submission_valid;
        for reason in &self.invalid_reasons {
            submission.invalidate(reason.clone());
        }
    }
}

/// Gate replay provenance on both terminal completeness and combined scenario admission.
/// Incomplete execution alone does not invent an unsafe/debug override reason.
pub fn recorded_replay_provenance_comparability(
    complete: bool,
    scenario_outcome: &ReplayScenarioOutcome,
) -> (bool, Vec<String>) {
    (
        complete && scenario_outcome.submission_valid,
        scenario_outcome.invalid_reasons.clone(),
    )
}

/// One worker group's finalize-time partition, shipped to the controller.
/// Stays here (not `aiperf_core::model::distributed`) because its fields embed
/// `aiperf_workloads::graph`/`aiperf_results::metrics`/`aiperf_results::gpu_telemetry`
/// types — see the module doc comment above.
///
/// The two shapes mirror the two worker group modes: RETAIN ships the record
/// `Vec`, fold-and-drop (exact-fold or sketch) ships the folded store.
/// Capturing is separated from shipping because the arriving partition is the
/// controller's same-host completion barrier for that worker group — ship it
/// before the local writes finish and the controller can read a
/// `worker-group-{id}` tree that is still missing a file. It also has to be
/// captured before `summarize_run_metrics` mutates the accumulator.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum WorkerGroupPartitionPayload {
    /// Attach finalized grading to either metrics partition shape.
    Accuracy {
        /// Metrics captured before summary mutation.
        partition: Box<WorkerGroupPartitionPayload>,
        /// Grading completed before the terminal publication barrier.
        accuracy: Box<aiperf_core::model::metrics::accuracy::AccuracyPartition>,
    },
    /// RETAIN: the worker group's full captured records, each carrying its dispatch ordinal.
    Records {
        /// The records the controller merges in global order.
        records: Vec<RecordIngest>,
        /// Resolved run capabilities used by the terminal heartbeat projection.
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities,
        /// This worker group's raw per-device GPU telemetry state
        /// (`union_by_device_key`), empty when GPU telemetry is not configured.
        gpu_telemetry: GpuTelemetryWireState,
        /// This worker group's observed server-metrics endpoints and phase state;
        /// endpoints may be shared with other groups.
        server_metrics: ServerMetricsWireState,
        /// Run span stamped where the partition was captured.
        epoch_ns: i64,
        /// Successful profiling graph replay facts, if this is a graph worker group.
        graph_supplement: Option<GraphPhaseSupplement>,
        /// Actual uniform prepared phase width; absent outside native graph.
        graph_allocation: Option<PreparedGraphAllocation>,
        /// Controller-authored replay assignments carried in this worker group's envelope.
        expected_replay_traces: std::collections::BTreeSet<PlannedReplayTraceInstance>,
        /// This worker group's resolved network RTT (ns). The controller stamps each
        /// of these records with its group's effective RTT while merging, so every
        /// record is adjusted by the RTT of the host that issued it.
        network_rtt_ns: Option<f64>,
        /// The probe samples behind a measured `network_rtt_ns`, which the controller
        /// pools across worker groups sharing a host.
        probe_rtt_summary: Option<ProbeRttSummary>,
        /// This worker group's profiling spans and lifecycle window.
        spans: PartitionSpans,
        /// This worker group's finalized media-fetch drain counters: `Some` (even
        /// all-zero) when its media wiring ran and drained, `None` when unwired or
        /// the drain failed to join. Attached after the media finalize, before the
        /// deferred ship. Only the primary worker group ever serves, so only the
        /// primary may carry `Some`.
        media_counters: Option<aiperf_core::model::metrics::report::MediaFetchCounters>,
        /// This worker group's terminal per-phase lifecycle facts, dated by its
        /// run-origin UTC instant. `Some` whenever the run's executor drove a
        /// phase program (scheduled and graph paths), even when no profiling
        /// window completed; `None` for phase-less request-replay lowering.
        phase_lifecycle:
            Option<aiperf_core::model::metrics::phase_lifecycle::TerminalPhaseLifecycleFacts>,
        /// This worker group's terminal errors pre-grouped by configured phase
        /// with retention-invariant first-seen representatives (including
        /// warmup phases, which the folded store's global error summary does
        /// not cover). `Some` exactly when `phase_lifecycle` is.
        phase_errors:
            Option<Vec<aiperf_core::model::metrics::phase_errors::TerminalPhaseErrorGroup>>,
        /// Primary collector's finalized distributions, attached after its drain.
        media_distributions:
            Option<aiperf_core::model::metrics::media_fetch::MediaFetchDistributions>,
        /// This worker group's run-level DAG branch counters (profiling sum).
        branch_stats: Option<aiperf_core::model::report::report_output::BranchStats>,
    },
    /// FOLD-AND-DROP (exact-fold or sketch): the folded store plus its exact counters.
    Store {
        /// The folded columnar (or t-digest) store the controller appends.
        store: aiperf_results::metrics::store::ColumnStore,
        /// This worker group's grouped profiling-phase error summary, lost once
        /// the store folds their source records away.
        error_summary: indexmap::IndexMap<
            aiperf_core::model::metrics::accumulator::ErrorSummaryKey,
            aiperf_core::model::metrics::accumulator::ErrorSummaryEntry,
        >,
        /// This worker group's raw per-device GPU telemetry state
        /// (`union_by_device_key`), empty when GPU telemetry is not configured.
        gpu_telemetry: GpuTelemetryWireState,
        /// This worker group's observed server-metrics endpoints and phase state;
        /// endpoints may be shared with other groups.
        server_metrics: ServerMetricsWireState,
        /// Issued/completed/errored totals computed over the pre-drop record set.
        counters: HeartbeatCounters,
        /// Run span stamped where the partition was captured.
        epoch_ns: i64,
        /// Successful profiling graph replay facts, if this is a graph worker group.
        graph_supplement: Option<GraphPhaseSupplement>,
        /// Actual uniform prepared phase width; absent outside native graph.
        graph_allocation: Option<PreparedGraphAllocation>,
        /// Controller-authored replay assignments carried in this worker group's envelope.
        expected_replay_traces: std::collections::BTreeSet<PlannedReplayTraceInstance>,
        /// This worker group's resolved network RTT (ns). `store`'s rows are shipped
        /// unstamped; the controller stamps them with the group's effective RTT.
        network_rtt_ns: Option<f64>,
        /// The probe samples behind a measured `network_rtt_ns`, which the controller
        /// pools across worker groups sharing a host.
        probe_rtt_summary: Option<ProbeRttSummary>,
        /// This worker group's profiling spans and lifecycle window.
        spans: PartitionSpans,
        /// This worker group's finalized media-fetch drain counters: `Some` (even
        /// all-zero) when its media wiring ran and drained, `None` when unwired or
        /// the drain failed to join. Attached after the media finalize, before the
        /// deferred ship. Only the primary worker group ever serves, so only the
        /// primary may carry `Some`.
        media_counters: Option<aiperf_core::model::metrics::report::MediaFetchCounters>,
        /// This worker group's terminal per-phase lifecycle facts, dated by its
        /// run-origin UTC instant. `Some` whenever the run's executor drove a
        /// phase program (scheduled and graph paths), even when no profiling
        /// window completed; `None` for phase-less request-replay lowering.
        phase_lifecycle:
            Option<aiperf_core::model::metrics::phase_lifecycle::TerminalPhaseLifecycleFacts>,
        /// This worker group's terminal errors pre-grouped by configured phase
        /// with retention-invariant first-seen representatives (including
        /// warmup phases, which the folded store's global error summary does
        /// not cover). `Some` exactly when `phase_lifecycle` is.
        phase_errors:
            Option<Vec<aiperf_core::model::metrics::phase_errors::TerminalPhaseErrorGroup>>,
        /// Primary collector's finalized distributions, attached after its drain.
        media_distributions:
            Option<aiperf_core::model::metrics::media_fetch::MediaFetchDistributions>,
        /// This worker group's run-level DAG branch counters (profiling sum).
        branch_stats: Option<aiperf_core::model::report::report_output::BranchStats>,
    },
}

impl WorkerGroupPartitionPayload {
    /// Refresh telemetry only after its private writer has closed, so producer
    /// receipts and fallback records match the terminal artifact on disk.
    pub fn attach_server_metrics(
        &mut self,
        wire: aiperf_results::server_metrics::ServerMetricsWireState,
    ) {
        match self {
            Self::Records { server_metrics, .. } | Self::Store { server_metrics, .. } => {
                *server_metrics = wire;
            }
            Self::Accuracy { partition, .. } => partition.attach_server_metrics(wire),
        }
    }

    /// Attach the same finalized collector's distributions through either shape
    /// and any accuracy wrapper, without reconstructing samples from counters.
    pub fn attach_media_distributions(
        &mut self,
        distributions: Option<aiperf_core::model::metrics::media_fetch::MediaFetchDistributions>,
    ) {
        match self {
            Self::Records {
                media_distributions,
                ..
            }
            | Self::Store {
                media_distributions,
                ..
            } => *media_distributions = distributions,
            Self::Accuracy { partition, .. } => partition.attach_media_distributions(distributions),
        }
    }

    /// Attach this worker group's finalized media-fetch drain counters after the
    /// media drain is finalized, before the deferred ship (and before any accuracy
    /// wrap). The payload snapshots the accumulators earlier — ahead of the drain
    /// teardown — so the counters can only be attached after construction.
    pub fn attach_media_counters(
        &mut self,
        media_counters: Option<aiperf_core::model::metrics::report::MediaFetchCounters>,
    ) {
        match self {
            WorkerGroupPartitionPayload::Records {
                media_counters: slot,
                ..
            }
            | WorkerGroupPartitionPayload::Store {
                media_counters: slot,
                ..
            } => {
                *slot = media_counters;
            }
            WorkerGroupPartitionPayload::Accuracy { partition, .. } => {
                partition.attach_media_counters(media_counters);
            }
        }
    }
}

/// A worker group's profiling time spans, shipped with its partition so the
/// controller can window the merged run like the single-process path does.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PartitionSpans {
    /// UTC-dated profiling span over every ingested record, including failures.
    pub run_span_utc_ns: Option<(i64, i64)>,
    /// UTC-dated profiling span over successful records only.
    pub successful_run_span_utc_ns: Option<(i64, i64)>,
    /// Profiling phase lifecycle window; bounds the controller's summary like
    /// the oracle's `ExportContext`.
    pub profiling_window: Option<ProfilingWindow>,
}

/// One worker group's profiling lifecycle window (phase start -> requests
/// end) on its own run-origin timeline — the one its store and records use —
/// together with that origin's UTC instant.
///
/// Worker groups run on unrelated run origins unless the shared origin is
/// enabled (`worker_group_origin`), so two groups' windows are only
/// comparable after placing each on one timeline by its origin; a plain
/// min/max over the raw windows would merge unrelated time bases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ProfilingWindow {
    /// Phase start -> requests end on this group's run-origin timeline.
    pub window_ns: (i64, i64),
    /// UTC instant of this group's run origin; `None` without a UTC anchor
    /// (a virtual clock, whose groups already share one simulated timeline).
    pub origin_utc_ns: Option<i64>,
}

impl ProfilingWindow {
    /// Earliest dated origin among these completed profiling windows.
    pub(crate) fn reference_origin(windows: impl IntoIterator<Item = Self>) -> Option<i64> {
        windows
            .into_iter()
            .filter_map(|window| window.origin_utc_ns)
            .min()
    }

    /// The run's profiling window on one controller timeline: the timeline of
    /// the earliest dated origin, each group's window shifted by how much later
    /// its origin started, then the earliest start to the latest end (the
    /// oracle's `records_tracker` min/max across groups). Windows without a
    /// dated origin cannot be placed beside dated ones and are left out; when
    /// none is dated they already share one timeline and union directly.
    pub fn union_on_one_timeline(windows: impl IntoIterator<Item = Self>) -> Option<(i64, i64)> {
        let windows: Vec<Self> = windows.into_iter().collect();
        let union = |spans: &mut dyn Iterator<Item = (i64, i64)>| {
            spans.reduce(|(start, end), (next_start, next_end)| {
                (start.min(next_start), end.max(next_end))
            })
        };
        let Some(reference) = Self::reference_origin(windows.iter().copied()) else {
            return union(&mut windows.iter().map(|window| window.window_ns));
        };
        union(&mut windows.iter().filter_map(|window| {
            let shift = window.origin_utc_ns?.checked_sub(reference)?;
            let (start, end) = window.window_ns;
            Some((start.checked_add(shift)?, end.checked_add(shift)?))
        }))
    }
}

/// Named worker-group-to-controller phase signal for the server-profiler
/// sidecar. Duplicated here (rather than named from `crate::distributed`)
/// because the seam trait below needs a concrete type this crate owns —
/// mirrors the heavy module's own `distributed::transport::WorkerGroupPhaseSignal`
/// exactly; see the module doc comment for why the trait cannot name the
/// heavy module's types directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerGroupPhaseSignal {
    /// The worker group has reached the named phase barrier and is waiting
    /// for controller action.
    Ready,
    /// The worker group has completed the named phase and is acknowledging
    /// it to the controller.
    Complete,
    /// Runtime-active warmup collection is ready, carrying this group's
    /// post-END acknowledgement budget. The controller releases START only
    /// after every group reports, so a smaller local budget cannot win.
    ReadyWithBudget { budget_ns: i64 },
    /// Local warmup setup, workload, or completion failed. The controller must
    /// fail the gate rather than leave zero-vote or partially voted runs waiting.
    Abort,
    /// The worker reached its warmup END/final local barrier. The controller
    /// starts shared grace only after every non-excused group reports this,
    /// so a healthy slow warmup cannot time out an earlier group's completion.
    WarmupEnd,
}

/// One worker group's current lifecycle view for one phase.
///
/// `crate::runtime` owns this DTO because it constructs authoritative local
/// whole-worker-group state, while `crate::distributed` only maps it into its
/// authenticated control transport.
#[derive(Clone, Debug, PartialEq)]
pub struct DistributedWorkerGroupPhaseState {
    pub phase_index: u32,
    pub phase_name: String,
    pub phase_kind: PhaseKindV2,
    pub revision: u64,
    pub state: PhaseLifecycleStateV2,
    pub observed_at_ns: i64,
    pub completion_reason: Option<PhaseCompletionReasonV2>,
    /// The group's whole-phase progress at one instant, in wall-clock time.
    pub progress: Option<aiperf_core::protocol::runner_v2::event::PhaseProgressStatsV2>,
}

/// One nonblocking whole-worker-group live-state offer.
#[derive(Clone, Debug, PartialEq)]
pub struct DistributedWorkerGroupLiveObservation {
    pub observed_at_ns: i64,
    pub phases: Vec<DistributedWorkerGroupPhaseState>,
    pub heartbeat: MetricsHeartbeat,
    /// Cumulative records this worker group has folded for its profiling
    /// phase(s). The controller sums it across groups to detect a completion
    /// stall: requests that complete without ever emitting a record leave the
    /// run-wide completion barrier permanently short.
    pub records_folded: u64,
}

/// Opaque nonblocking sender for one real worker group's live state.
///
/// `crate::distributed` owns cadence, newest-only buffering, and transport.
/// `crate::runtime` must only offer complete worker-group observations on its existing
/// record/phase and terminal paths.
pub trait DistributedWorkerGroupLiveSink: std::fmt::Debug + Send + Sync {
    /// Offer the newest whole-worker-group live state.
    ///
    /// `phases` is consumed on every offer: the adapter's phase-revision drain
    /// tracks the group's phase state regardless of cadence. `records_folded`
    /// is the group's cumulative folded profiling-record count and is carried
    /// even when the cadence drops the observation. `heartbeat` materializes the
    /// mergeable metrics snapshot and is called at most once, and only when this
    /// adapter's cadence will actually publish — so a caller never pays for a
    /// t-digest snapshot the adapter would drop.
    fn offer(
        &self,
        observed_at_ns: i64,
        phases: Vec<DistributedWorkerGroupPhaseState>,
        records_folded: u64,
        heartbeat: &mut dyn FnMut() -> MetricsHeartbeat,
    );
    /// Freeze the final measurement observation, without ending transport liveness.
    fn finish(&self, observation: DistributedWorkerGroupLiveObservation);
    /// Idempotently close transport delivery after uploads and terminal carriage
    /// finish or unwind. Final-observation liveness is re-offered until then.
    fn finish_delivery(&self) {}
    /// Replace the group's latest live GPU table, shipped with its next
    /// observation. Sinks without live GPU support ignore it.
    fn offer_gpu_telemetry(
        &self,
        _gpus: Vec<aiperf_core::protocol::runner_v2::event::GpuTelemetryGpuV2>,
    ) {
    }
    /// Offer the newest completed retained-memory census, carried on a later
    /// live snapshot. Implementations retain newest-only by census revision;
    /// the census still publishes locally over the protocol-v2 event stream
    /// whether or not a carrier is attached.
    fn offer_memory_inventory(
        &self,
        census: aiperf_core::protocol::runner_v2::event::MemoryInventoryV2,
    );
}

/// The heavy machinery for the distributed-execution paths runtime's own
/// `execute/` and `online_execution.rs` call unconditionally. `None` in a
/// build with the `distributed` feature disabled, or before it has
/// registered.
#[async_trait::async_trait(?Send)]
pub trait DistributedExecutionHooks: std::fmt::Debug + Send + Sync {
    /// Ship this worker group's per-record artifact files (+ `inputs.json`) to
    /// the controller, when shipping is enabled and an artifact authority is
    /// resolvable. A no-op on the same-host launcher or the single-process path.
    async fn ship_artifacts_if_enabled(
        &self,
        worker_group_dir: &Path,
        artifacts: &ArtifactSpec,
        additional_relatives: &[PathBuf],
    ) -> Result<()>;

    /// Run the explicit trusted terminal-write test gate only after heartbeat,
    /// partition and capture publication. This is not an artifact upload step.
    fn wait_for_terminal_write_test_gate(&self, _worker_group_dir: &Path) -> Result<()> {
        Ok(())
    }

    /// Whether this exact artifact set has a controller upload barrier. The
    /// report-release wait includes the upload allowance only when this is true.
    /// Non-distributed and test registries retain the independent caller budget.
    fn has_artifact_upload_barrier(
        &self,
        artifacts: &ArtifactSpec,
        additional_relatives: &[PathBuf],
    ) -> Result<bool> {
        let _ = (artifacts, additional_relatives);
        Ok(false)
    }

    /// Build a records shipper for the current process, when the
    /// controller/worker-group partition env vars are set and this process's
    /// security context is installed. `None` on the single-process path.
    fn records_shipper_from_env(&self) -> Result<Option<Box<dyn DistributedRecordsShipper>>>;

    /// Whether private server-metrics history uses the artifact stream. When
    /// artifact shipping is disabled, workers retain the established wire-state
    /// fallback rather than reporting a resource failure for an unreachable file.
    fn stream_server_metrics_history(&self) -> bool {
        true
    }

    /// Construct the live sender for this real worker-group process when its
    /// controller transport environment is installed. `None` retains local
    /// execution behavior without a distributed parent.
    fn worker_group_live_sink_from_env(
        &self,
        benchmark_id: &str,
    ) -> Result<Option<std::sync::Arc<dyn DistributedWorkerGroupLiveSink>>>;

    /// Construct the lossless per-request checkpoint sink for this worker group.
    /// Non-distributed and test registries retain the default `None`.
    fn request_checkpoint_sink_from_env(
        &self,
        benchmark_id: &str,
        clock: Rc<dyn aiperf_core::clock::Clock>,
    ) -> Result<
        Option<
            std::sync::Arc<dyn aiperf_results::records::request_checkpoint::RequestCheckpointSink>,
        >,
    > {
        let _ = (benchmark_id, clock);
        Ok(None)
    }

    /// The Hub repository id the controller resolved for tokenizer `name`,
    /// delivered by the cross-host tokenizer-ready signal, or `None` when no
    /// signal named it. The worker group fetches this repository verbatim
    /// instead of re-running alias resolution, so every host tokenizes with
    /// the controller's choice.
    fn controller_resolved_tokenizer_repository(&self, name: &str) -> Option<String>;

    /// The oracle `name_or_path` decision the controller's tokenizer-ready
    /// signal carried for `name`: `Some(Some(repository))` when the controller
    /// resolved the Hub online, `Some(None)` when it resolved offline (load
    /// by path), and `None` when the signal carried no decision, so the
    /// resolver keeps its compatibility behaviour.
    fn controller_tokenizer_name_or_path(&self, _name: &str) -> Option<Option<String>> {
        None
    }

    /// The local directory the controller shipped `name`'s resolved tokenizer
    /// files into, or `None` when this worker group landed no bundle.
    ///
    /// A cross-host worker group on an air-gapped or gated network cannot reach
    /// the Hub, so the controller serves the files it already resolved and the
    /// worker group loads them from this directory instead of resolving the
    /// authored name itself.
    fn controller_shipped_tokenizer_directory(&self, _name: &str) -> Option<String> {
        None
    }

    /// Block until the controller advances past `phase`'s barrier, over the
    /// distributed phaser. Called only when this process is a worker group.
    async fn await_controller_phase_advance(&self, phase: &str) -> Result<()>;

    /// Read the all-group maximum warmup budget established at START. Test
    /// hook implementations can override this; production uses phaser replay.
    async fn controller_warmup_budget(&self, phase_name: &str) -> Result<i64> {
        let _ = phase_name;
        anyhow::bail!("distributed warmup budget hook is unavailable")
    }

    /// Send this worker group's phase signal to the controller over the
    /// distributed control transport.
    async fn send_controller_phase_signal(
        &self,
        phase: &str,
        signal: WorkerGroupPhaseSignal,
    ) -> Result<()>;

    /// Agree actual autonomous issuer widths before any ordinary marker source setup.
    /// Missing implementations fail closed instead of selecting worker-local floors.
    #[cfg(feature = "distributed")]
    async fn resolve_marker_floors(
        &self,
        _benchmark_id: &str,
        _worker_slots: u32,
        _cancellation: aiperf_core::clock::cancellation::RunCancellation,
    ) -> Result<aiperf_core::model::distributed::marker_frontier::ResolvedMarkerFloors> {
        anyhow::bail!("distributed marker agreement hook is unavailable")
    }

    /// Connect this process's end of the controller-owned credit lane, for a
    /// worker group that executes credits the controller issues rather than
    /// running its own autonomous phase loop.
    ///
    /// `Ok(None)` means this process is not a controller child — it has no
    /// controller address or no worker-group partition — and must keep its
    /// existing execution path. A process that *is* a controller child but
    /// cannot bind the lane returns `Err`: silently falling back to the
    /// autonomous loop would have the controller issue credits into a void
    /// while this group ran a second, uncoordinated schedule.
    ///
    /// Returns an `Rc` rather than a `Box` because the source outlives any one
    /// phase: the lane is per process and every phase's workload shares it.
    /// `worker_slots` is the local execution width reported to the controller
    /// in `Connected`.
    ///
    /// Called on the execution reactor, which is where the returned source's
    /// `!Send` transport must live for the whole run.
    #[cfg(feature = "distributed")]
    async fn connect_credit_work_source(
        &self,
        worker_slots: u32,
    ) -> Result<Option<Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>>>;
}

/// Process-global slot for the registered hooks, for call sites that have no
/// `AIPerfRegistry` in scope.
///
/// This exists in addition to the `AIPerfRegistry`-backed
/// `register_distributed_hooks`/`distributed_hooks`: the tokenizer resolver in
/// `online_execution.rs` (`HfHubOnlineTokenizerSourceResolver::resolve`) is built
/// with no context and implements the fixed-signature `OnlineTokenizerSourceResolver`
/// trait, so no registry or `RunContext` reaches it. Capturing a snapshot of the
/// registry's hooks when the resolver is constructed would be wrong: the
/// distributed extension may register its hooks after
/// `register_online_workloads` runs, and a captured `None` would never update.
/// A `OnceLock` set when the hooks register and read on every call avoids both
/// problems without changing the trait.
static DISTRIBUTED_HOOKS_GLOBAL: std::sync::OnceLock<
    std::sync::Arc<dyn DistributedExecutionHooks>,
> = std::sync::OnceLock::new();

/// Install the process-global hooks. Called ONLY from the real CLI-startup
/// entry point (`crate::distributed::extension::register_distributed`), never
/// from `AIPerfRegistry::register_distributed_hooks` itself. That method runs
/// from `BuiltinAIPerfRegistryFactory::build()`, which tests call once per test
/// to build an independent, disposable registry; a `OnceLock` is process-wide, so
/// wiring it there would leak the first test's registration into every later
/// test in the same binary. A second call is a silent no-op (`OnceLock::set`
/// returns the rejected value, which is discarded).
///
/// The same call installs the hooks as the workloads tokenizer resolver's
/// [`ControllerTokenizerHandoff`](aiperf_workloads::tokenizer_resolution::ControllerTokenizerHandoff),
/// so the resolver reads the controller's tokenizer choices without depending
/// on this crate.
pub fn set_global_distributed_hooks(hooks: std::sync::Arc<dyn DistributedExecutionHooks>) {
    aiperf_workloads::tokenizer_resolution::set_controller_tokenizer_handoff(std::sync::Arc::new(
        HooksTokenizerHandoff(hooks.clone()),
    ));
    let _ = DISTRIBUTED_HOOKS_GLOBAL.set(hooks);
}

/// Adapts the installed [`DistributedExecutionHooks`] to the workloads
/// tokenizer resolver's handoff seam.
#[derive(Debug)]
struct HooksTokenizerHandoff(std::sync::Arc<dyn DistributedExecutionHooks>);

impl aiperf_workloads::tokenizer_resolution::ControllerTokenizerHandoff for HooksTokenizerHandoff {
    fn controller_resolved_tokenizer_repository(&self, name: &str) -> Option<String> {
        self.0.controller_resolved_tokenizer_repository(name)
    }

    fn controller_tokenizer_name_or_path(&self, name: &str) -> Option<Option<String>> {
        self.0.controller_tokenizer_name_or_path(name)
    }

    fn controller_shipped_tokenizer_directory(&self, name: &str) -> Option<PathBuf> {
        self.0
            .controller_shipped_tokenizer_directory(name)
            .map(PathBuf::from)
    }
}

/// Read-side accessor for call sites with no `AIPerfRegistry` in scope
/// (currently only the tokenizer resolution path in `online_execution.rs`).
/// Call sites that do have `registry: &AIPerfRegistry` should prefer
/// `AIPerfRegistry::distributed_hooks()`: that path is testable with a fresh
/// registry per test, while this global is not.
pub fn global_distributed_hooks() -> Option<std::sync::Arc<dyn DistributedExecutionHooks>> {
    DISTRIBUTED_HOOKS_GLOBAL.get().cloned()
}

/// Opaque handle for shipping one worker group's partition payload to the
/// controller. `Box<dyn ..>` rather than a concrete type because the concrete
/// shipper (velo or HTTP transport state) lives in `crate::distributed`, which
/// `crate::runtime` cannot name without the `distributed` feature.
///
/// `ship_waiting_for_report_commit` is a separate call from `ship`, not a
/// variant of it: `execute/compose_sidecars.rs` and `execute/entrypoints.rs` call
/// `.await_report_commit(...)`/`.acknowledge_drained()` on the guard it returns.
/// The trait is `?Send` because those callers await both methods on the same
/// current-thread runtime that owns the rest of finalize, and the guard's fields
/// (`tokio::sync::oneshot::Receiver`/`Sender`, a `JoinHandle`) are worker-local.
#[async_trait::async_trait(?Send)]
pub trait DistributedRecordsShipper: std::fmt::Debug {
    /// Ship the partition to the controller without waiting for the report commit.
    fn ship(&self, payload: WorkerGroupPartitionPayload) -> Result<()>;

    /// Ship and retain the terminal session until the controller commits the
    /// report, returning a guard the caller awaits/acknowledges.
    async fn ship_waiting_for_report_commit(
        &self,
        payload: WorkerGroupPartitionPayload,
    ) -> Result<Box<dyn DistributedOtelDrainRelease>>;
}

/// Guard returned by [`DistributedRecordsShipper::ship_waiting_for_report_commit`].
/// A release timeout abandons only the telemetry tail, not the shipped partition.
#[async_trait::async_trait(?Send)]
pub trait DistributedOtelDrainRelease {
    /// Returns whether the controller released final drain; `false` requires abandoning it.
    /// `has_artifact_upload_barrier` adds the configured upload wait to `timeout`.
    async fn await_report_commit(
        &mut self,
        timeout: std::time::Duration,
        has_artifact_upload_barrier: bool,
    ) -> Result<bool>;
    async fn acknowledge_drained(self: Box<Self>) -> Result<()>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_comparability_unions_actual_admission_and_terminal_outcomes() {
        use aiperf_core::model::report::aggregate_output::ScenarioSubmission;
        for generic_valid in [true, false] {
            for recorded_valid in [true, false] {
                let mut generic = ScenarioSubmission {
                    scenario: "recorded-agent-default".into(),
                    submission_valid: true,
                    submission_invalid_reasons: Vec::new(),
                };
                if !generic_valid {
                    for reason in ["unsafe_override", "non_comparable", "ignore_trace_delays"] {
                        generic.invalidate(reason);
                    }
                }
                let facts = RecordedReplayProvenanceFacts {
                    manifest_digest: "fixture".into(),
                    recording_digests: Default::default(),
                    request_profile_digests: Default::default(),
                    environment_digests: Default::default(),
                    hardware_description: None,
                    submission_valid: recorded_valid,
                    debug_overrides: if recorded_valid {
                        Vec::new()
                    } else {
                        vec!["unsafe_override".into(), "runtime.worker_groups".into()]
                    },
                };
                let outcome = ReplayScenarioOutcome::from_admission(Some(&generic), Some(&facts));
                let mut summary = generic;
                outcome.apply_to_submission(&mut summary);
                outcome.apply_to_submission(&mut summary);
                for complete in [true, false] {
                    let (comparable, reasons) =
                        recorded_replay_provenance_comparability(complete, &outcome);
                    assert_eq!(comparable, complete && generic_valid && recorded_valid);
                    assert_eq!(reasons, summary.submission_invalid_reasons);
                    let unique = reasons.iter().collect::<std::collections::BTreeSet<_>>();
                    assert_eq!(unique.len(), reasons.len());
                    assert!(!reasons.iter().any(|reason| reason == "incomplete_replay"));
                    assert_eq!(
                        reasons.iter().any(|reason| reason == "ignore_trace_delays"),
                        !generic_valid
                    );
                    assert_eq!(
                        reasons
                            .iter()
                            .any(|reason| reason == "runtime.worker_groups"),
                        !recorded_valid
                    );
                }
            }
        }
        let no_scenario = ReplayScenarioOutcome::from_admission(None, None);
        assert_eq!(
            recorded_replay_provenance_comparability(true, &no_scenario),
            (true, Vec::new())
        );
        assert_eq!(
            recorded_replay_provenance_comparability(false, &no_scenario),
            (false, Vec::new())
        );
    }

    fn records_payload() -> WorkerGroupPartitionPayload {
        WorkerGroupPartitionPayload::Records {
            records: Vec::new(),
            run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::default(),
            gpu_telemetry: GpuTelemetryWireState::default(),
            server_metrics: ServerMetricsWireState::default(),
            epoch_ns: 0,
            graph_supplement: None,
            graph_allocation: None,
            expected_replay_traces: std::collections::BTreeSet::new(),
            network_rtt_ns: None,
            probe_rtt_summary: None,
            spans: PartitionSpans::default(),
            media_counters: None,
            phase_lifecycle: None,
            phase_errors: None,
            media_distributions: None,
            branch_stats: None,
        }
    }

    fn store_payload() -> WorkerGroupPartitionPayload {
        WorkerGroupPartitionPayload::Store {
            store: aiperf_results::metrics::store::ColumnStore::default(),
            error_summary: indexmap::IndexMap::new(),
            gpu_telemetry: GpuTelemetryWireState::default(),
            server_metrics: ServerMetricsWireState::default(),
            counters: HeartbeatCounters::default(),
            epoch_ns: 0,
            graph_supplement: None,
            graph_allocation: None,
            expected_replay_traces: std::collections::BTreeSet::new(),
            network_rtt_ns: None,
            probe_rtt_summary: None,
            spans: PartitionSpans::default(),
            media_counters: None,
            phase_lifecycle: None,
            phase_errors: None,
            media_distributions: None,
            branch_stats: None,
        }
    }

    #[test]
    fn attach_media_counters_sets_both_partition_shapes() {
        let counters = aiperf_core::model::metrics::report::MediaFetchCounters {
            total_fetches: 4,
            completed_fetches: 4,
            incomplete_fetches: 0,
            unmatched: 0,
            negative_ttmf: 0,
        };
        for mut payload in [records_payload(), store_payload()] {
            payload.attach_media_counters(Some(counters));
            let carried = match &payload {
                WorkerGroupPartitionPayload::Records { media_counters, .. }
                | WorkerGroupPartitionPayload::Store { media_counters, .. } => *media_counters,
                WorkerGroupPartitionPayload::Accuracy { .. } => panic!("no wrap here"),
            };
            assert_eq!(carried, Some(counters));
        }
        // Unwired/failed-join stays absent: attaching None keeps None.
        let mut unwired = records_payload();
        unwired.attach_media_counters(None);
        let WorkerGroupPartitionPayload::Records { media_counters, .. } = &unwired else {
            panic!("unexpected test case")
        };
        assert_eq!(*media_counters, None);
    }

    #[test]
    fn attach_media_distributions_preserves_shapes_and_accuracy_custody() {
        use aiperf_core::model::metrics::media_fetch::MediaFetchDistributions;
        let distribution =
            |tag| aiperf_core::model::metrics::linear_distribution(tag, vec![1.0], f64::NAN, 1);
        let nonempty = MediaFetchDistributions {
            time_to_media_fetch: distribution("time_to_media_fetch"),
            media_serving_latency: distribution("media_serving_latency"),
            media_time_to_first_byte: distribution("media_time_to_first_byte"),
            media_transfer_duration: distribution("media_transfer_duration"),
            media_bytes_served: distribution("media_bytes_served"),
            media_fetch_count: distribution("media_fetch_count"),
        };
        for payload in [records_payload(), store_payload()] {
            for measured in [
                None,
                Some(MediaFetchDistributions::default()),
                Some(nonempty.clone()),
            ] {
                let mut wrapped = WorkerGroupPartitionPayload::Accuracy {
                    partition: Box::new(payload.clone()),
                    accuracy: Box::new(accuracy_fixture()),
                };
                wrapped.attach_media_distributions(measured.clone());
                let WorkerGroupPartitionPayload::Accuracy { partition, .. } = wrapped else {
                    panic!("unexpected test case")
                };
                let carried = match *partition {
                    WorkerGroupPartitionPayload::Records {
                        media_distributions,
                        ..
                    }
                    | WorkerGroupPartitionPayload::Store {
                        media_distributions,
                        ..
                    } => media_distributions,
                    _ => panic!("unexpected test case"),
                };
                assert_eq!(carried, measured);
            }
        }
    }

    fn accuracy_fixture() -> aiperf_core::model::metrics::accuracy::AccuracyPartition {
        aiperf_core::model::metrics::accuracy::AccuracyPartition {
            records: Vec::new(),
            export_records: None,
            tasks: Default::default(),
            evaluator: serde_json::from_value(serde_json::json!({
                "protocol": 1, "worker_version": "fixture", "python_version": "none",
                "python_executable": "none", "packages": {}, "worker_source_sha256": "fixture",
                "benchmark": "fixture", "grader": "fixture",
                "dataset": {"provider": "fixture", "revision": "pinned", "evaluation_splits": ["test"]}
            }))
            .unwrap(),
            run_origin_utc_ns: None,
        }
    }

    #[test]
    fn attach_media_counters_reaches_through_the_accuracy_wrap() {
        let counters = aiperf_core::model::metrics::report::MediaFetchCounters {
            total_fetches: 4,
            completed_fetches: 4,
            incomplete_fetches: 0,
            unmatched: 0,
            negative_ttmf: 0,
        };
        // The compose path attaches before wrapping; a payload already wrapped
        // in accuracy custody still receives the counters on its inner
        // partition.
        let mut wrapped = WorkerGroupPartitionPayload::Accuracy {
            partition: Box::new(store_payload()),
            accuracy: Box::new(accuracy_fixture()),
        };
        wrapped.attach_media_counters(Some(counters));
        let WorkerGroupPartitionPayload::Accuracy { partition, .. } = &wrapped else {
            panic!("unexpected test case")
        };
        let WorkerGroupPartitionPayload::Store { media_counters, .. } = partition.as_ref() else {
            panic!("unexpected test case")
        };
        assert_eq!(*media_counters, Some(counters));
    }
}

/// The controller-provisioned ordinal bases reach a worker group through two
/// carriers, and the authenticated join reply must win.
#[cfg(test)]
mod ordinal_bases_tests {
    use super::*;

    /// A cross-host worker group (a Kubernetes pod, an `srun` rank) has no
    /// launcher `Command` to carry `AIPERF_WORKER_GROUP_PHASE_ORDINAL_BASES`, so
    /// the controller's map arrives only in the join reply. When both carriers
    /// exist the reply is the run-global truth and the env var is a per-group
    /// slice; reading the slice stamps the second phase from a per-group residue
    /// share and collides with the first phase's ordinals.
    ///
    /// The install is a process-global `OnceLock`, so the whole test runs in a
    /// child process and cannot leak into a sibling that reads the same bases.
    #[test]
    fn controller_installed_bases_win_over_the_env_var() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::controller_installed_bases_win_over_the_env_var"
            ),
            &[(
                WORKER_GROUP_PHASE_ORDINAL_BASES_ENV,
                // The env var a launcher would write for ONE worker group of two:
                // each phase's authored budget halved.
                Some(r#"{"warmup":0,"profiling":50}"#),
            )],
        ) {
            return;
        }
        // The reply carries the authored, run-global totals.
        install_controller_phase_ordinal_bases(std::collections::BTreeMap::from([
            ("warmup".to_owned(), 0_u64),
            ("profiling".to_owned(), 100_u64),
        ]));
        let bases = phase_ordinal_bases_from_env();
        assert_eq!(
            bases,
            HashMap::from([
                ("warmup".to_owned(), 0_usize),
                ("profiling".to_owned(), 100_usize)
            ]),
            "the authenticated join-reply bases must win over the launcher env var, and the \
             reader keeps the controller's own authored-name keys"
        );
        // The carrier is lossless: the raw accessor keeps the authored names, so
        // the runner can resolve a phase whose name is not canonical.
        assert_eq!(
            controller_phase_ordinal_bases_by_name(),
            std::collections::BTreeMap::from([
                ("warmup".to_owned(), 0_u64),
                ("profiling".to_owned(), 100_u64),
            ]),
            "the raw carrier must keep the controller's own keys"
        );
        // The consequence the carrier exists for: two worker groups of a
        // warmup(100)+profiling(200) run stamp `0..300` with no gap and no
        // collision. Reading the env slice instead would start profiling at 50
        // and collide with warmup's `50..100`.
        let mut ordinals = Vec::new();
        for worker_group_id in 0..2_u32 {
            let issuer = DistributedAutonomousIssuer::new(
                ModuloWorkerGroupPartition::new(worker_group_id, 2).unwrap(),
            );
            // Each worker group owns half of each authored budget.
            for (name, within) in [("warmup", 50_usize), ("profiling", 100)] {
                let base = bases[name];
                for m in 0..within {
                    ordinals.push(issuer.global_ordinal(m, base, m, None));
                }
            }
        }
        ordinals.sort_unstable();
        assert_eq!(
            ordinals,
            (0..300).collect::<Vec<_>>(),
            "run-global bases must tile the merged ordinal space densely"
        );
    }

    /// The reader keeps EVERY authored phase name, including names outside the
    /// scheduled runner's two metric phases and including two phases that share
    /// one metric role. Consumers look up these names directly; role projection
    /// would discard the identity each phase needs.
    #[test]
    fn installed_bases_keep_every_authored_phase_name() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::installed_bases_keep_every_authored_phase_name"
            ),
            &[],
        ) {
            return;
        }
        install_controller_phase_ordinal_bases(std::collections::BTreeMap::from([
            ("warmup".to_owned(), 7_u64),
            ("recovery".to_owned(), 9_u64),
        ]));
        assert_eq!(
            phase_ordinal_bases_from_env(),
            HashMap::from([
                ("warmup".to_owned(), 7_usize),
                ("recovery".to_owned(), 9_usize)
            ])
        );
    }

    /// Unparseable env JSON yields an empty map rather than failing a run that
    /// has no bases to apply.
    #[test]
    fn malformed_ordinal_bases_fall_back_to_empty() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::malformed_ordinal_bases_fall_back_to_empty"
            ),
            &[(
                WORKER_GROUP_PHASE_ORDINAL_BASES_ENV,
                Some("not json at all"),
            )],
        ) {
            return;
        }
        assert!(phase_ordinal_bases_from_env().is_empty());
    }
}
