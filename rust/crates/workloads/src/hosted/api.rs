// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Seam-owned public values; no engine implementation types cross this boundary.

/// Owned, thread-safe source error retained across the embedding boundary.
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

use crate::hosted::{
    EngineLedgerDigest, HostDisclosure, RequestId, SimDuration, SimInstant, TerminalStatus,
    disclosure_is_valid,
};

// ---------- preparation: time-free, any thread ----------

/// An authored Config v2 document and explicit preparation overlays.
pub struct AuthoredRun<'a> {
    /// One Config v2 document as `aiperf profile --config` accepts it,
    /// datasets included. Never a pre-resolved run.
    pub config: ConfigSource<'a>,
    /// Explicit typed overlays applied by preparation.
    pub overrides: RunOverrides,
}

/// Borrowed configuration input; paths are acquired only by preparation.
pub enum ConfigSource<'a> {
    /// A complete Config v2 document borrowed from the caller.
    Text(&'a str),
    /// Read no-follow and bounded.
    Path(&'a std::path::Path),
}

/// Typed preparation overlays; absent values retain the authored configuration.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct RunOverrides {
    /// Replace the authored seed for deterministic preparation.
    pub random_seed: Option<u64>,
    /// Applied or refused, never ignored.
    pub concurrency: Option<std::num::NonZeroUsize>,
    /// Applied by AIPerf as a typed overlay; the host never edits dataset JSON.
    pub shard: Option<ShardSelection>,
    /// Corpus block width for a dataset that records blocks without a width.
    /// Never AISim's KV block width.
    pub corpus_block_tokens: Option<std::num::NonZeroU32>,
}

/// A deterministic shard selection over the authored request population.
#[derive(Clone, Copy, Debug)]
pub struct ShardSelection {
    /// Zero-based shard index; it must be less than count.
    pub index: usize,
    /// Number of shards into which the selection is partitioned.
    pub count: std::num::NonZeroUsize,
    /// Total authored request population to which the shard selection applies.
    pub total: std::num::NonZeroUsize,
}

/// Acquisition and tokenizer policy for time-free preparation; defaults to cache-only access.
///
/// `Debug` redacts URL userinfo and sensitive query values in `hf_endpoint`.
#[non_exhaustive]
#[derive(Clone)]
pub struct HostEnvironment {
    /// Policy for resolving authored tokenizer identities.
    pub tokenizer: TokenizerPolicy,
    /// Optional acquisition-cache location; None uses the preparation service default.
    pub cache_dir: Option<std::path::PathBuf>,
    /// Hugging Face authority captured once for dataset-cache selection.
    ///
    /// Automatically resolved dataset roots are isolated by this value. Explicit
    /// final `cache_dir` roots and tokenizer cache roots are not endpoint-scoped.
    /// Embedders and tests can replace the value without mutating `HF_ENDPOINT`.
    /// The value can carry URL credentials, so diagnostics show it redacted.
    pub hf_endpoint: String,
    /// Cache-only policy: no network fetch; an acquisition that cannot be
    /// proven cached fails closed before any request is lowered.
    ///
    /// Enforcement is a cache-only precheck (tokenizer identities and the
    /// authored dataset sources it recognizes), a refusal for a source it
    /// cannot prove cached, and a cache-only dataset load: public Hugging Face
    /// sources resolve through the same verified resolver against the same
    /// cache (`cache_dir`, else the hub-cache default for the configured Hub
    /// authority) with no metadata request or download, and remote file
    /// references are served from their verified cache. Graph-workload Hugging
    /// Face and remote sources, which are acquired outside that route, are
    /// refused. Media loading is not
    /// covered and keeps its owner's offline contract.
    pub offline: bool,
    /// Ambient credential sources that preparation's network acquisitions may
    /// send. Empty by default.
    ///
    /// With network acquisition permitted (`offline: false`), an unlisted
    /// source the run would send is refused with
    /// [`EmbedError::CredentialRefused`] before anything is lowered:
    /// - the Hugging Face source the token precedence selects, when the run has
    ///   an acquisition that would send it (a Hub tokenizer, an `hf://` file,
    ///   a public dataset, or a route not proven to send none);
    /// - the AWS default chain, when an authored dataset names an `s3://`
    ///   reference.
    ///
    /// Allowing the token variable does not allow the token file it falls back
    /// to. The ambient `.netrc` credential is never sent by hosted
    /// acquisition, so it needs no entry here.
    ///
    /// A cache-only run sends nothing and is not refused. This list does NOT
    /// stop the dataset loader from reading an ambient Hugging Face token into
    /// memory, which it does eagerly whatever the policy. A run prepared with
    /// a token present is therefore not credential-free, even though the token
    /// was never sent.
    pub allowed_credentials: std::collections::BTreeSet<CredentialSource>,
}

impl std::fmt::Debug for HostEnvironment {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Destructured exhaustively so a new field cannot silently skip this
        // redacting formatter.
        let Self {
            tokenizer,
            cache_dir,
            hf_endpoint,
            offline,
            allowed_credentials,
        } = self;
        formatter
            .debug_struct("HostEnvironment")
            .field("tokenizer", tokenizer)
            .field("cache_dir", cache_dir)
            .field(
                "hf_endpoint",
                &aiperf_core::model::exchange::redact::redact_url(hf_endpoint),
            )
            .field("offline", offline)
            .field("allowed_credentials", allowed_credentials)
            .finish()
    }
}

impl Default for HostEnvironment {
    /// Cache-only by default; no ambient credential is permitted for
    /// transmission. Ambient token reads remain possible, as documented on
    /// `allowed_credentials`.
    fn default() -> Self {
        Self {
            tokenizer: TokenizerPolicy::AsAuthored,
            cache_dir: None,
            hf_endpoint: crate::dataset::loader::hugging_face_endpoint(),
            offline: true,
            allowed_credentials: std::collections::BTreeSet::new(),
        }
    }
}

/// An ambient credential source hosted preparation can resolve.
///
/// Names a source, never its material.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CredentialSource {
    /// `HF_TOKEN`, then `HUGGING_FACE_HUB_TOKEN`.
    HuggingFaceTokenEnv,
    /// The Hugging Face token file: `HF_TOKEN_PATH`, else `$HF_HOME/token`,
    /// else the XDG or home cache `huggingface/token`.
    HuggingFaceTokenFile,
    /// The AWS default credential chain: environment keys, shared config and
    /// credentials files, web identity, and container or instance metadata.
    AwsDefaultChain,
}

impl std::fmt::Display for CredentialSource {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::HuggingFaceTokenEnv => "Hugging Face token environment variable",
            Self::HuggingFaceTokenFile => "Hugging Face token file",
            Self::AwsDefaultChain => "AWS default credential chain",
        })
    }
}

/// How preparation resolves authored tokenizer identities.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum TokenizerPolicy {
    /// Resolve the authored tokenizer exactly as `aiperf profile` does.
    AsAuthored,
    /// Resolve every authored tokenizer to a named built-in encoding before
    /// resolution. Recorded in the summary, the provenance and the report.
    OfflineBuiltin {
        /// The named built-in encoding used for every authored tokenizer.
        encoding: String,
    },
}

/// Resolve, acquire, select, lower and tokenize. Reads no clock, never
/// connects to an inference endpoint, applies no ambient `AIPERF_*` overlay,
/// and fails before any request exists. Generic Config-v2 `${VAR}` references
/// are isolated from the host process environment: `${VAR:fallback}` uses only
/// its authored fallback and a reference without a fallback is refused.
/// Acquisition of authored datasets and tokenizers goes through AIPerf's own
/// bounded acquisition services; with `HostEnvironment::offline` set, the
/// cache-only precheck refuses a miss and names the missing artifact before
/// lowering runs — see the `offline` field's own documentation for exactly
/// what that flag does and does not constrain.
pub fn prepare(
    run: AuthoredRun<'_>,
    env: &HostEnvironment,
) -> Result<PreparedWorkload, EmbedError> {
    crate::resolve::options::config::env::with_isolated_config_v2_environment_references(|| {
        let mut prepared = crate::hosted::preparation::prepare(run, env)?;
        prepared.report_stamp =
            evidence::ReportStamp::prepared(&prepared.summary, &env.tokenizer, env);
        Ok(prepared)
    })
}

/// `Send + Sync + 'static`; holds no clock and no absolute instant.
///
/// Reusable: preparation runs once, and [`PreparedWorkload::participant`]
/// builds any number of independent [`HostedWorkload`]s from it, each with a
/// fresh execution body. [`PreparedWorkload::fork`] derives an independent
/// prepared workload that offers the same requests at a different load.
///
/// Every participant owns its per-run state. Adaptive controller artifacts are
/// written under `<artifacts.dir>/<lineage>/phases/<phase>/`, where `<lineage>`
/// is `participant-<m>` for a participant of the authored preparation and
/// `fork-<a>/fork-<b>/…/participant-<m>` for a fork's participant — one
/// `fork-<n>` segment per fork level, and `<m>` the participant's creation
/// index. The layout is deterministic for the same sequence of `fork()` and
/// `participant()` calls; concurrent callers always receive distinct paths, but
/// which caller receives which ordinal depends on their order.
///
/// `artifacts.dir` must be unique per preparation: the seam contract requires
/// one preparation per worker, and a preparation cannot be re-run into a
/// directory it already used. A second preparation that reuses a participant
/// position is refused by name — it is never allowed to share or overwrite that
/// directory. The refusal is returned by `start` — not by `participant` — and
/// poisons that participant: every later call on it fails as poisoned and
/// `finish` yields a failed report. A claim that fails part-way performs no
/// pathname rollback; the refusal names the failing path and the directories it
/// recorded as created and left in place, which may since have been joined by
/// other participants.
pub struct PreparedWorkload {
    summary: PreparationSummary,
    report_stamp: evidence::ReportStamp,
    /// The closed run preparation resolved. Execution consumes it; it never
    /// crosses a serialized boundary from here. A fork's load overlay is
    /// applied to the execution body and recorded in the report stamp, not
    /// written back into this authored resolution.
    #[allow(
        dead_code,
        reason = "the execution lowering unit consumes the resolved run"
    )]
    run: aiperf_core::protocol::runner_v2::RunRequestV2,
    body: crate::hosted::corpus::PreparedBody,
    load: LoadOverlay,
    /// This workload's position in its preparation's lineage tree: the ordinal
    /// of every fork from the root, outermost first. Empty for the authored
    /// preparation. Two sibling forks take different ordinals from their
    /// parent, so their lineage paths can never coincide.
    lineage: std::sync::Arc<Vec<u64>>,
    /// Fork ordinals handed out to this workload's children.
    children: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Participants already created from this workload. The ordinal is the
    /// participant's identity within its preparation, so any per-participant
    /// state (adaptive artifacts) is derived from it rather than from a start
    /// order or a wall clock.
    participants: std::sync::Arc<std::sync::atomic::AtomicU64>,
}
impl PreparedWorkload {
    /// The lowered adaptive `maximum` of each adaptive phase, as a fork or a
    /// preparation left it.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn adaptive_maxima(&self) -> Vec<f64> {
        self.body.adaptive_maxima()
    }

    pub(crate) fn from_preparation(
        summary: PreparationSummary,
        run: aiperf_core::protocol::runner_v2::RunRequestV2,
        body: crate::hosted::corpus::PreparedBody,
    ) -> Self {
        Self {
            summary,
            run,
            body,
            load: LoadOverlay::default(),
            lineage: std::sync::Arc::new(Vec::new()),
            children: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            participants: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            report_stamp: evidence::ReportStamp::default(),
        }
    }
    /// Borrow the time-free inventory computed during preparation.
    pub fn summary(&self) -> &PreparationSummary {
        &self.summary
    }
    /// The closed run preparation resolved for the execution stage.
    ///
    /// Test-only: the execution body is built during `prepare`, so nothing on
    /// the production path needs to borrow the resolved run back out.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn resolved_run(&self) -> &aiperf_core::protocol::runner_v2::RunRequestV2 {
        &self.run
    }
    /// Test-only access to the immutable scheduled prompts used by fallback
    /// differential coverage before a participant reactor exists.
    #[cfg(any(test, feature = "test-util"))]
    #[expect(
        clippy::panic,
        reason = "test-util accessor: requesting scheduled prompts from a graph body is a test bug"
    )]
    pub fn prepared_prompts_for_test(
        &self,
    ) -> std::sync::Arc<crate::hosted::corpus::PreparedPrompts> {
        match &self.body {
            crate::hosted::corpus::PreparedBody::Scheduled { prompts, .. } => prompts.clone(),
            crate::hosted::corpus::PreparedBody::Graph(_) => {
                panic!("scheduled prepared prompts requested for a graph body")
            }
        }
    }

    /// Test-only: the authored-origin map a graph lowering left on the plan
    /// this preparation's participants execute.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    #[expect(
        clippy::panic,
        reason = "test-util accessor: requesting a graph origin map from a scheduled body is a test bug"
    )]
    pub fn graph_authored_phase_indices_for_test(&self) -> &[Option<usize>] {
        match &self.body {
            crate::hosted::corpus::PreparedBody::Graph(run) => &run.plan.authored_phase_indices,
            crate::hosted::corpus::PreparedBody::Scheduled { .. } => {
                panic!("graph origin map requested for a scheduled body")
            }
        }
    }

    /// Test-only: replace a graph plan's authored-origin map before any
    /// participant exists, so a control can drive an origin map no current
    /// lowering produces (the empty identity map).
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    #[expect(
        clippy::expect_used,
        clippy::panic,
        reason = "test-util mutator: it runs before any participant shares the plan, on a graph body"
    )]
    pub fn replace_graph_authored_phase_indices_for_test(&mut self, map: Vec<Option<usize>>) {
        match &mut self.body {
            crate::hosted::corpus::PreparedBody::Graph(run) => {
                std::sync::Arc::get_mut(&mut run.plan)
                    .expect("no participant shares the prepared plan yet")
                    .authored_phase_indices = map;
            }
            crate::hosted::corpus::PreparedBody::Scheduled { .. } => {
                panic!("graph origin map replaced on a scheduled body")
            }
        }
    }

    /// Build one independent participant. Builds nothing time-bound; `start`
    /// does. May be called any number of times: every participant gets its
    /// own fresh body, ledger and clock, and shares only immutable prepared
    /// input with its siblings. Rejects an empty or oversized disclosure label.
    ///
    /// Adaptive controller artifacts land under
    /// `<artifacts.dir>/<lineage>/phases/<phase>/`, where `<lineage>` is
    /// `participant-<m>` here and `fork-<a>/fork-<b>/…/participant-<m>` for a
    /// fork's participant, with `<m>` the participant's creation index. Both
    /// the lineage and the ordinal are derived from the participant's position
    /// in its preparation, never from a wall clock or a start time.
    ///
    /// Only an adaptive participant claims a directory, at `start` (not here),
    /// before its phases are lowered: a refusal raised while lowering leaves the
    /// claimed, empty participant directory in place, and for a fork's
    /// participant also any `fork-<n>` intermediates the claim created.
    /// `start` returns the refusal of a claimed position or linked component and
    /// poisons this participant; a non-adaptive or graph participant creates
    /// nothing and reports no artifact scope.
    pub fn participant(&self, disclosure: HostDisclosure) -> Result<HostedWorkload, EmbedError> {
        if !disclosure_is_valid(&disclosure) {
            return Err(EmbedError::Unsupported {
                what: "host disclosure".into(),
                why: "labels and fact strings must be printable, nonempty, and at most 1024 bytes"
                    .into(),
            });
        }
        let ordinal = self
            .participants
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut scope = String::new();
        for fork in self.lineage.iter() {
            scope.push_str(&format!("fork-{fork}/"));
        }
        scope.push_str(&format!("participant-{ordinal}"));
        let mut participant = HostedWorkload::from_body(self.body.factory(&scope), disclosure);
        participant.report_stamp = self.report_stamp.clone();
        participant.artifact_scope = self.body.has_adaptive().then_some(scope);
        Ok(participant)
    }

    /// Derive an independent prepared workload with `overlay` applied.
    ///
    /// The fork shares this workload's prepared corpus, prompt identities,
    /// hint inventory and summary unchanged; only the offered load differs.
    /// `self` is untouched. Forking a fork layers the new overlay over the
    /// previous one. The applied overlay is recorded in every report the fork
    /// produces, so a report never presents a changed load as the authored one.
    ///
    /// Applied or refused, never ignored: a knob the prepared phases genuinely
    /// lack is refused with [`EmbedError::Unsupported`] naming the field.
    ///
    /// For adaptive documents that omit `control.max` the maximum inferred at
    /// preparation is NOT re-derived by a fork (a known divergence): author `control.max` explicitly, or re-prepare, when
    /// forking an adaptive document.
    ///
    /// Each fork takes the next ordinal from this workload, so two sibling
    /// forks — and a nested fork beside a sibling — always have distinct
    /// lineage paths. A fork's participants write adaptive artifacts under
    /// `<artifacts.dir>/fork-<a>/…/fork-<n>/participant-<m>/phases/<phase>/`,
    /// one `fork-<n>` segment per fork level.
    pub fn fork(&self, overlay: &LoadOverlay) -> Result<PreparedWorkload, EmbedError> {
        let body = self.body.fork(overlay)?;
        let load = self.load.then(overlay);
        let mut report_stamp = self.report_stamp.clone();
        report_stamp.load_overlay = (!load.is_empty()).then(|| load.to_json());
        let ordinal = self
            .children
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut lineage = (*self.lineage).clone();
        lineage.push(ordinal);
        Ok(Self {
            summary: self.summary.clone(),
            report_stamp,
            run: self.run.clone(),
            body,
            load,
            lineage: std::sync::Arc::new(lineage),
            children: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            participants: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
        })
    }
}

/// A closed, load-only change for [`PreparedWorkload::fork`].
///
/// Deliberately this narrow. A fork reuses everything preparation produced:
/// the tokenized corpus, prompt identities, request identities, the hint
/// inventory and the summary the host checked its engine composition against.
/// The overlay may therefore change only how fast those same prepared requests
/// are offered, never which requests exist or what they contain. A seed, model,
/// dataset, request count or phase-shape change would invalidate that prepared
/// state, so it needs a fresh [`prepare`] rather than a fork; this type is not a
/// general mutation hook and gains no field that would let it become one.
///
/// Each field applies to the profiling phases that author it, and warmup phases
/// keep their authored load. Coverage is not yet uniform: `concurrency` applies
/// to the `Concurrency`, `Poisson`, `Gamma`, `Constant`, `UserCentric` and
/// `FixedSchedule` phases, and is **refused by name** for `AgenticReplay` and
/// `SourcePaced` phases, whose lanes are derived from the authored concurrency
/// rather than applied to it. That refusal is a tracked gap: AgentX lanes and
/// source-paced stream concurrency must accept the overlay, and until they do a
/// sweep cannot vary concurrency for those workloads.
///
/// Replay speedup and synthesis speedup are deliberately **not** part of this
/// overlay yet. Changing them needs the retained native timing recipes that
/// re-derive a source without re-acquiring it, and until that machinery is
/// part of the seam there is no honest way to apply them: accepting a value
/// this type cannot honour would silently present a changed workload as the
/// authored one. They arrive with that machinery, and a knob is always either
/// applied or refused by name — never accepted and ignored.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LoadOverlay {
    /// Session-concurrency target: the closed-loop limit of a concurrency
    /// phase, or the session cap of a rate, user-centric or fixed-schedule phase.
    ///
    /// For adaptive documents that omit `control.max` the maximum inferred at
    /// preparation is NOT re-derived by a fork (a known divergence): author `control.max` explicitly, or re-prepare, when
    /// forking an adaptive document.
    pub concurrency: Option<std::num::NonZeroUsize>,
    /// Mean requests per second of a Poisson, gamma or constant phase; must be
    /// finite and positive.
    pub request_rate: Option<f64>,
}

/// Time-free inventory used by the host to validate its engine composition before starting.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct PreparationSummary {
    /// Scheduled or graph execution selected for this workload.
    pub family: WorkloadFamily,
    /// Selected replay engine and its selection reason, for a `weka_trace` or
    /// `dag_jsonl` workload.
    pub replay_engine: Option<(ReplayEngine, EngineReason)>,
    /// The AgentPerf v2 loop the prepared workload replays, when its scenario
    /// lays lanes out on a loop. AIPerf runs the loop itself on either replay
    /// engine; this is the layout it prepared, for reporting and for checking
    /// the engine composition.
    pub loop_replay: Option<LoopSummary>,
    /// Prepared phases in execution order.
    pub phases: Vec<PhaseSummary>,
    /// Number of prepared sessions.
    pub sessions: u64,
    /// `None` for an open-ended closed-loop phase.
    pub requests: Option<u64>,
    /// Total prepared input-token count.
    pub prompt_tokens: u64,
    /// Total requested output-token count.
    pub requested_output_tokens: u64,
    /// Token and block counts split by identity fidelity.
    pub prompt_identity: IdentityMix,
    /// Authored corpus block width, never the host engine KV block width.
    pub corpus_block_tokens: Option<std::num::NonZeroU32>,
    /// Models targeted by the prepared workload.
    pub models: Vec<ModelKey>,
    /// Media kinds the engine composition must support.
    pub media_kinds: Vec<MediaKind>,
    /// Number of prepared requests carrying an authored cache salt.
    pub cache_salted_requests: u64,
    /// Every authored hint the prepared workload can submit, computed at
    /// `prepare` from the authored data (time-free). AISim checks it against
    /// the selected composition at engine build. A submission carrying a hint
    /// outside this inventory is an AIPerf contract violation.
    pub hints: HintInventory,
    /// Resolved tokenizer description for provenance and reporting.
    pub tokenizer: String,
    /// Input revisions and deterministic seed retained for reporting.
    pub provenance: Provenance,
    /// Field names (never values) that have no consumer in a simulated run
    /// and do not change behaviour: transport blocks, endpoint URLs, headers.
    pub ignored_fields: Vec<String>,
}

/// The prepared layout of an AgentPerf v2 loop (`--scenario agentperf-v2`).
///
/// The dataset's sessions sit end to end on one timeline, the loop. Each lane
/// enters it `burn_in` before its slice, replays its burn-in unmeasured,
/// measures its `slice`, and keeps replaying unmeasured until every lane has
/// passed its slice; the run then ends on its own. Priming requests (one
/// output token each) spread over `ramp`. Durations are loop-timeline
/// (recorded) time, not simulated time.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopSummary {
    /// Number of loop lanes, one per concurrent user.
    pub lanes: u64,
    /// Number of session roots on the loop.
    pub roots: u64,
    /// Recorded length of the loop.
    pub loop_length: SimDuration,
    /// Recorded length of each lane's measured slice.
    pub slice: SimDuration,
    /// Recorded stretch each lane replays unmeasured before its slice.
    pub burn_in: SimDuration,
    /// Span the priming requests are spread over.
    pub ramp: SimDuration,
}

/// The request-generation model selected during preparation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkloadFamily {
    /// Request generation follows a prepared arrival or concurrency schedule.
    Scheduled,
    /// Request generation follows a prepared execution graph.
    Graph,
}

/// The replay engine selected for a `weka_trace` or `dag_jsonl` workload.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayEngine {
    /// Trajectory replay: each lane enters a recorded session tree at a
    /// point in time, primes its history, replays and recycles (the agentic
    /// replay engine).
    Trajectory,
    /// The graph engine: the dataset compiled to one graph plan.
    Graph,
}

/// Why preparation selected the reported replay engine.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineReason {
    /// The author explicitly selected the engine.
    Explicit,
    /// Preparation used the default engine selection.
    Default,
    /// A fixed schedule required rerouting to the selected engine.
    FixedScheduleReroute,
    /// An authored scenario pinned the engine selection.
    ScenarioPin,
}

/// Identity and role of one prepared workload phase.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct PhaseSummary {
    /// Authored phase name.
    pub name: String,
    /// Whether this is a warmup or profiling phase.
    pub role: PhaseRole, // Warmup | Profiling
    /// Wire phase-kind name, for example agentic_replay.
    pub kind: String, // the wire phase kind, e.g. "agentic_replay"
}
/// Whether a phase warms the engine or contributes benchmark measurements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseRole {
    /// Prepare the engine without crediting profiling measurements.
    Warmup,
    /// Contribute measurements to the benchmark result.
    Profiling,
}

/// Counts of prompt tokens and corpus blocks by identity fidelity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IdentityMix {
    /// Tokens whose identities are authored or exactly projected.
    pub authored_tokens: u64,
    /// Tokens that preserve length but not cross-request prefix identity.
    pub length_only_tokens: u64,
    /// Corpus blocks with authored or exactly projected identity.
    pub authored_blocks: u64,
    /// Corpus blocks that preserve geometry but not authored identity.
    pub length_only_blocks: u64,
}

/// Revisions and seed that identify the prepared workload inputs.
#[derive(Clone, Debug)]
pub struct Provenance {
    /// AIPerf source revision used for preparation.
    pub aiperf_revision: String,
    /// Resolved revisions of the authored datasets.
    pub dataset_revisions: Vec<String>,
    /// Effective seed used for deterministic preparation.
    pub seed: u64,
}

// ---------- execution: a passive reactor (!Send) ----------

/// Holds the AIPerf reactor. The clock is `None` until `start`.
///
/// Structurally `!Send`: the reactor owns a `tokio::task::LocalSet`, body
/// futures with no `Send` bound, and `Rc` state shared with those tasks, so a
/// hosted run belongs to the thread that drives it. `PreparedWorkload` is the
/// opposite — preparation may cross threads, execution does not.
///
/// The negative bound is asserted in `lib.rs`. That is a contract guarantee,
/// not a side effect: if a refactor made this type `Send`, embedders could
/// start relying on it, and putting single-threaded ownership back later would
/// be a breaking change.
pub struct HostedWorkload {
    pub(crate) factory: Option<crate::hosted::reactor::BodyFactory>,
    pub(crate) reactor: Option<crate::hosted::reactor::Reactor>,
    pub(crate) disclosure: HostDisclosure,
    pub(crate) poison: Option<AbortCause>,
    report_stamp: evidence::ReportStamp,
    artifact_scope: Option<String>,
}
/// Scripted construction and inspection for cross-crate seam tests, which
/// compose native live-engine behavior with the hosted reactor.
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
impl HostedWorkload {
    pub fn scripted(
        factory: crate::hosted::reactor::BodyFactory,
        disclosure: HostDisclosure,
    ) -> Self {
        Self::from_body(factory, disclosure)
    }

    pub fn replace_body(&mut self, factory: crate::hosted::reactor::BodyFactory) {
        self.factory = Some(factory);
    }

    pub fn reactor(&self) -> Option<&crate::hosted::reactor::Reactor> {
        self.reactor.as_ref()
    }
}

impl HostedWorkload {
    pub(crate) fn from_body(
        factory: crate::hosted::reactor::BodyFactory,
        disclosure: HostDisclosure,
    ) -> Self {
        Self {
            factory: Some(factory),
            reactor: None,
            disclosure,
            poison: None,
            report_stamp: evidence::ReportStamp::default(),
            artifact_scope: None,
        }
    }

    /// This participant's artifact scope, relative to the authored
    /// `artifacts.dir`, when it has one.
    ///
    /// `None` for a participant of a preparation with no adaptive phase: such a
    /// run writes no controller artifacts. Otherwise the value is the relative
    /// directory the participant claims at `start`: `participant-<m>` for the
    /// authored preparation, or `fork-<a>/…/participant-<m>` for a fork. The
    /// ordinal is assigned when the host builds the participant, so concurrent
    /// builders receive distinct scopes but which one receives which ordinal
    /// depends on their order.
    pub fn artifact_scope(&self) -> Option<&str> {
        self.artifact_scope.as_deref()
    }
    fn poisoned<T>(&mut self, result: Result<T, EmbedError>) -> Result<T, EmbedError> {
        if let Err(error) = &result {
            self.poison = Some(match error {
                EmbedError::Contract(cause) => AbortCause::Contract(cause.clone()),
                _ => {
                    // Preserve the first failure, including its native source;
                    // Poisoned describes later calls, never the original cause.
                    let mut reason = error.to_string();
                    let mut source = std::error::Error::source(error);
                    while let Some(cause) = source {
                        reason.push_str(": ");
                        reason.push_str(&cause.to_string());
                        source = cause.source();
                    }
                    AbortCause::Participant(reason)
                }
            });
        }
        result
    }
    /// Create the follower clock at `now`, compose native result recording, and
    /// poll the workload to its first park. Any failure poisons this participant.
    pub fn start(
        &mut self,
        now: SimInstant,
        native_results: &'static dyn aiperf_core::model::metrics::observer_metadata::NativeReportObserverFactory,
        server_metrics: &'static dyn aiperf_core::model::metrics::NativeServerMetricsAccumulatorFactory,
    ) -> Result<StepOutput, EmbedError> {
        if self.poison.is_some() {
            return Err(ContractViolation::Poisoned.into());
        }
        let result = (|| {
            let factory = self.factory.take().ok_or(ContractViolation::StartedTwice)?;
            self.reactor = Some(crate::hosted::reactor::Reactor::start(
                now,
                factory,
                native_results,
                server_metrics,
            )?);
            self.reactor
                .as_mut()
                .ok_or(ContractViolation::NotStarted)?
                .step(StepInput {
                    now,
                    observations: &[],
                    halt: None,
                })
        })();
        self.poisoned(result)
    }
    /// Return the next parked clock deadline without advancing time.
    pub fn next_wakeup(&self) -> Result<Option<SimInstant>, EmbedError> {
        if self.poison.is_some() {
            return Err(ContractViolation::Poisoned.into());
        }
        let reactor = self.reactor.as_ref().ok_or(ContractViolation::NotStarted)?;
        Ok(reactor.clock.next_event_time().map(SimInstant::from_nanos))
    }
    /// Apply one ordered observation batch, halt, timers, and ready workload tasks.
    /// Cancels and submissions are returned separately; any error poisons the run.
    pub fn step(&mut self, input: StepInput<'_>) -> Result<StepOutput, EmbedError> {
        if self.poison.is_some() {
            return Err(ContractViolation::Poisoned.into());
        }
        let result = match self.reactor.as_mut() {
            Some(reactor) => reactor.step(input),
            None => Err(ContractViolation::NotStarted.into()),
        };
        self.poisoned(result)
    }
    /// True only after workload retirement, every logical request's legitimate
    /// client settlement, and reporting. Cancellation intent or a dropped waiter
    /// never settles outstanding host custody.
    pub fn is_finished(&self) -> bool {
        self.poison.is_none()
            && self.reactor.as_ref().is_some_and(|r| {
                let state = r.executor.state.borrow();
                r.done
                    && r.tasks_done
                    && state.live() == 0
                    && state.pending_reports == 0
                    && state.failure().is_none()
            })
    }
    /// Reconcile the independent engine digest before constructing a success report.
    /// An unfinished, poisoned, or mismatched run produces only a failed report.
    #[allow(
        clippy::result_large_err,
        reason = "the seam contract retains an owned failed report and both complete digests"
    )]
    pub fn finish(
        mut self,
        engine: EngineLedgerDigest,
        evidence: EngineEvidence,
    ) -> Result<WorkloadReport, FailedRun> {
        let failure = if let Some(cause) = self.poison.take() {
            Some(FailureCause::Aborted(cause))
        } else if self.reactor.is_none() {
            Some(FailureCause::Aborted(AbortCause::Contract(
                ContractViolation::NotStarted,
            )))
        } else if !self.is_finished() {
            Some(FailureCause::Unfinished {
                live: self
                    .reactor
                    .as_ref()
                    .map_or(0, |r| r.executor.state.borrow().live()),
            })
        } else {
            None
        };
        if let Some(cause) = failure {
            return Err(self.failed(cause, Some(evidence)));
        }
        // is_finished above establishes that the reactor exists and has no live
        // obligations. Still avoid a panic at a public boundary.
        let Some(reactor) = self.reactor.as_ref() else {
            return Err(self.failed(FailureCause::Unfinished { live: 0 }, Some(evidence)));
        };
        let state = reactor.executor.state.borrow();
        let mut builder = crate::hosted::LedgerDigestBuilder::new();
        let mut ledger = LedgerSummary {
            submitted: state.records.len() as u64,
            superseded_cancels: state.superseded_cancels,
            ..Default::default()
        };
        let mut rows = Vec::with_capacity(state.records.len());
        let mut results = ResultSummary::default();
        let mut slices: std::collections::BTreeMap<u32, (i64, i64)> = Default::default();
        for (id, record) in &state.records {
            if record.in_results
                && let (Some(lane), Some(end)) = (record.slice_lane, record.terminal_at())
            {
                // Slice membership/window remains logical handoff through
                // settlement, not an unreviewed shift to transport starts.
                let (start, end) = (
                    record.lifecycle.ready_at.as_nanos(),
                    end.as_nanos().max(record.lifecycle.ready_at.as_nanos()),
                );
                slices
                    .entry(lane)
                    .and_modify(|span| *span = (span.0.min(start), span.1.max(end)))
                    .or_insert((start, end));
            }
            if record.withdrawn {
                ledger.withdrawn += 1;
            }
            if record.lifecycle.transport_started_at.is_some() {
                ledger.transport_started += 1;
            }
            if record.lifecycle.engine_arrived_at.is_some() {
                ledger.engine_arrived += 1;
            }
            if record.client_terminal.is_some() {
                ledger.client_only += 1;
            }
            if record.in_results
                && let Some(status) = record.normalized_terminal
            {
                use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
                results.requests += 1;
                results.by_status[match status {
                    ReplayTerminalStatus::Completed => 0,
                    ReplayTerminalStatus::Rejected => 1,
                    ReplayTerminalStatus::Canceled => 2,
                    ReplayTerminalStatus::Failed => 3,
                }] += 1;
            }
            if let Some((status, end)) = record.terminal {
                // The map enforces unique request ids; the builder still checks
                // every terminal rather than treating counts as reconciliation.
                if let Err(cause) =
                    record_terminal_digest(&mut builder, *id, status, end, record.tokens.len())
                {
                    drop(state);
                    return Err(self.failed(cause.into_cause(), Some(evidence)));
                }
            }
            let (source, outcome) = if record.withdrawn {
                ("withdrawn", "Withdrawn")
            } else if let Some((status, _)) = record.terminal {
                ("engine", terminal_status_wire(status))
            } else if let Some((outcome, _)) = record.client_terminal {
                (
                    "client_only",
                    match outcome {
                        ClientOutcome::Canceled => "Canceled",
                        ClientOutcome::Failed => "Failed",
                    },
                )
            } else {
                ("unsettled", "Missing")
            };
            rows.push(serde_json::json!({
                "id": id.as_uuid_bytes(),
                "outcome": outcome,
                "settlement_source": source,
                "normalized_outcome": record.normalized_terminal.map(native_terminal_wire),
                "end_ns": record.terminal_at().map(SimInstant::as_nanos),
                "first_token_ns": record.first_token.map(SimInstant::as_nanos),
                "simulation_timing": record.lifecycle.diagnostics(record.first_token, record.last_token, record.terminal_at()),
                "output_tokens": record.tokens.len(), "in_results": record.in_results, "slice_lane": record.slice_lane,
                "metrics": record.native_row,
            }));
        }
        results.mean_slice = (!slices.is_empty()).then(|| {
            let total: i128 = slices
                .values()
                .map(|(start, end)| i128::from(end - start))
                .sum();
            SimDuration::from_nanos(i64::try_from(total / slices.len() as i128).unwrap_or(i64::MAX))
        });
        let aiperf = builder.finish();
        ledger.by_status = aiperf.by_status;
        if aiperf != engine {
            drop(state);
            return Err(self.failed(
                FailureCause::LedgerMismatch(LedgerMismatch { aiperf, engine }),
                Some(evidence),
            ));
        }
        let verdict = match state.halt.as_ref() {
            Some(HaltCause::VirtualTimeLimit { .. }) => RunVerdict::Truncated,
            Some(HaltCause::Host(_)) => RunVerdict::Halted,
            None => RunVerdict::Ok,
        };
        self.report_stamp.halt = match state.halt.as_ref() {
            Some(HaltCause::Host(label)) => Some(label.clone()),
            Some(HaltCause::VirtualTimeLimit { .. }) | None => None,
        };
        self.report_stamp.record_client_coverage(&state.records);
        let mut simulation = state.summary.clone();
        // Client attempts, including pre-engine outcomes, own native results.
        // The reconciled engine digest intentionally covers only its subset.
        if let Some(simulation) = &mut simulation {
            simulation.results = results;
        }
        drop(state);
        let server_metrics = reactor.executor.server_metrics.borrow().report();
        self.report_stamp.superseded_cancels = ledger.superseded_cancels;
        self.report_stamp.truncated = verdict == RunVerdict::Truncated;
        self.report_stamp.reconciliation = "matched";
        Ok(WorkloadReport {
            stamp: self.report_stamp,
            ledger,
            verdict,
            records: rows,
            disclosure: self.disclosure,
            evidence,
            simulation,
            server_metrics,
        })
    }
    fn failed(mut self, cause: FailureCause, evidence: Option<EngineEvidence>) -> FailedRun {
        if let Some(reactor) = &self.reactor {
            let state = reactor.executor.state.borrow();
            self.report_stamp.record_client_coverage(&state.records);
            self.report_stamp.superseded_cancels = state.superseded_cancels;
            self.report_stamp.truncated =
                matches!(state.halt, Some(HaltCause::VirtualTimeLimit { .. }));
            // A failed report must still say the host stopped the run.
            self.report_stamp.halt = match state.halt.as_ref() {
                Some(HaltCause::Host(label)) => Some(label.clone()),
                Some(HaltCause::VirtualTimeLimit { .. }) | None => None,
            };
        }
        self.report_stamp.aborted = matches!(cause, FailureCause::Aborted(_));
        self.report_stamp.reconciliation = if matches!(cause, FailureCause::LedgerMismatch(_)) {
            "failed: ledger mismatch"
        } else {
            "not completed"
        };
        let mut failed = failed_run(cause, evidence);
        failed.report.disclosure = Some(self.disclosure);
        failed.report.stamp = self.report_stamp;
        failed
    }
    /// Consume an abandoned workload, retaining disclosure and available evidence.
    pub fn abort(self, cause: AbortCause, evidence: Option<EngineEvidence>) -> FailedRun {
        self.failed(FailureCause::Aborted(cause), evidence)
    }
}

/// Longest host halt label the seam records and reports.
pub const MAX_HALT_LABEL_LEN: usize = 256;

/// One host-loop instant, its ordered engine observations, and an optional halt.
pub struct StepInput<'a> {
    /// Current host-loop instant.
    ///
    /// It must not regress, and it must not be later than the `next_wakeup`
    /// the previous step advertised: an AIPerf timer owns its own instant, so
    /// stepping past one is refused with
    /// [`ContractViolation::TimeOvershoot`] rather than waking it late.
    pub now: SimInstant,
    /// Lifecycle and engine facts in emission order, each stamped at or before
    /// now. Transport starts and send completions must be stamped exactly now
    /// and delivered in separate, same-kind feedback rounds before downstream
    /// facts. Explicit coincident milestones use multiple rounds at one instant.
    pub observations: &'a [Observation],
    /// Optional stop request applied before firing due timers.
    pub halt: Option<HaltCause>,
}

/// A host request to stop submissions and cancel outstanding work.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum HaltCause {
    /// AISim's virtual-time cutoff. AIPerf cancels every live id, submits
    /// nothing more, and marks the report Truncated.
    VirtualTimeLimit {
        /// The host-loop cutoff at which execution is truncated. It must equal
        /// [`StepInput::now`]; late and future cutoffs are refused before any
        /// observations are ingested.
        limit: SimInstant,
    },
    /// Signal or operator stop, with a bounded label.
    Host(String),
}

/// Effects emitted by one reactor step; the host applies cancels before submissions.
pub struct StepOutput {
    /// Cancels for ids submitted in earlier steps, in (deadline, registration)
    /// order. Applied by AISim as one batch, before `submits`.
    pub cancels: Vec<RequestId>,
    /// Submissions in emission order. Never contains an id in `cancels`.
    pub submits: Vec<SubmitRequest>,
    /// `None` or strictly later than `now` (the park guarantee).
    ///
    /// The host must not step past this instant. Running the next step later
    /// than it is refused with [`ContractViolation::TimeOvershoot`]; step to it
    /// first, then continue past it.
    pub next_wakeup: Option<SimInstant>,
    /// `true` when AIPerf's server-metrics schedule is due at `now`. AISim
    /// answers with one `EngineMetrics` observation stamped `now`, sampled
    /// after every engine effect at `now` and delivered in the next `step`.
    pub scrape: bool,
}

// ---------- identity and submissions ----------

/// Opaque to routing policy: equality and hash only. `as_str` exists so the
/// adapter can fill AISim's string session id stably; `std` hashing is not
/// stable across releases.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SessionKey(std::sync::Arc<str>);
impl SessionKey {
    /// Build a stable session identity from its authored text.
    pub fn new(value: impl Into<std::sync::Arc<str>>) -> Self {
        Self(value.into())
    }
    /// Borrow the stable identifier text without using platform-dependent hashing.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// A stable session identity and the request position within that session.
#[derive(Clone, Debug)]
pub struct SessionRef {
    /// Stable session-affinity identity.
    pub key: SessionKey,
    /// Zero-based request position within this session.
    pub position: u32,
}

/// The model a request targets. A run may author several; a graph node may
/// select a different endpoint.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModelKey(std::sync::Arc<str>);
impl ModelKey {
    /// Build a model identity from its server-facing name.
    pub fn new(value: impl Into<std::sync::Arc<str>>) -> Self {
        Self(value.into())
    }
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn new_for_test(value: &str) -> Self {
        Self::new(value)
    }
    /// Borrow the stable identifier text without using platform-dependent hashing.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// A tokenized request handed to the host at the instant of the step that returns it.
pub struct SubmitRequest {
    /// Unique AIPerf-minted identity for this request obligation.
    pub id: RequestId,
    /// Workload-owned logical handoff on the absolute host-loop timeline.
    /// Always the returning step's instant, not preparation, credit issuance,
    /// transport start, or engine arrival. The host reports those independently.
    pub ready_at: SimInstant,
    /// Model selected for this request.
    pub model: ModelKey,
    /// Exact input-token sequence and its provenance.
    pub prompt: PromptProgram,
    /// Maximum requested client-visible output-token count. A prewarm keeps
    /// this budget: `generate: false` suppresses inference, it does not restate
    /// the request's output geometry.
    pub max_output_tokens: u32,
    /// The workload suppressed inference for this request (authored
    /// `generate: false`), so it only establishes session state.
    ///
    /// The host must return zero `Token` observations and exactly one legitimate
    /// settlement: engine `Terminal` after arrival, or the applicable client-only
    /// settlement before it. AIPerf retains the obligation but excludes it from result
    /// counts and native metric aggregates. A host that cannot express
    /// suppression this way would otherwise simulate generated work the
    /// benchmark never asked for.
    pub is_prewarm: bool,
    /// Exact authored output ids; `Some` implies
    /// `max_output_tokens == plan.len()`.
    pub output_plan: Option<std::sync::Arc<[u32]>>,
    /// Non-text inputs as placeholder spans inside the prompt. AISim prices
    /// the encoder work; it never sees media bytes.
    pub media: std::sync::Arc<[MediaSpan]>,
    /// Session-affinity routing key and position.
    pub session: Option<SessionRef>,
    /// AIPerf's authored cache-salt identity. `None` means no salt.
    pub cache_salt: Option<std::sync::Arc<str>>,
    /// Authored routing and scheduling hints, preserved by AIPerf's loaders.
    /// AISim's placement policy decides whether to honour them; a hint the
    /// composition cannot honour is refused at engine build, using
    /// `PreparationSummary::hints`.
    pub hints: RequestHints,
}

/// All authored routing and scheduling hints that an engine composition must support.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct HintInventory {
    // Each map names the first authored coordinate, not a request identity.
    // Dispatch associates the authored coordinate with the real submission identity.
    /// `preferred_dp_rank`: checked against the aggregated stage, or the
    /// decode stage when disaggregated.
    pub preferred_ranks: std::collections::BTreeMap<u32, crate::hosted::HintAuthor>,
    /// The effective prefill rank, `preferred_prefill_dp_rank` falling back
    /// to `preferred_dp_rank` per request (the correlation AISim applies).
    pub effective_prefill_ranks: std::collections::BTreeMap<u32, crate::hosted::HintAuthor>,
    /// `kv_hints.source_dp_rank`: checked against the aggregated stage, or the
    /// prefill stage when disaggregated. Source-worker liveness is not checked
    /// before `start`; placement drops a hint whose source worker is gone, as
    /// AISim does today.
    pub kv_source_ranks: std::collections::BTreeMap<u32, crate::hosted::HintAuthor>,
    /// Number of prepared requests carrying a peer-fetch hint.
    pub kv_hint_requests: u64,
    /// All authored scheduling-priority values.
    pub priorities: std::collections::BTreeSet<i32>,
    /// All authored strict-priority values.
    pub strict_priorities: std::collections::BTreeSet<u32>,
    /// All authored placement-policy class names.
    pub policy_classes: std::collections::BTreeSet<std::sync::Arc<str>>,
}

/// The authored logical worker and attention-DP rank that hold a reusable prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvHint {
    /// Logical worker that holds the hinted prefix.
    pub source_worker: u32,
    /// Attention-DP rank that holds the hinted prefix.
    pub source_dp_rank: u32,
}

/// Authored placement and scheduling hints, preserved without inventing host policy.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct RequestHints {
    /// Preferred aggregate rank, or decode rank for disaggregated execution.
    pub preferred_dp_rank: Option<u32>,
    /// Preferred prefill rank; when absent the host falls back to preferred_dp_rank.
    pub preferred_prefill_dp_rank: Option<u32>,
    /// Authored peer-fetch hint: the logical worker and attention-DP rank that
    /// hold the prefix (AISim's `AuthoredKvHints`).
    pub kv_hints: Option<KvHint>,
    /// Authored scheduling priority, interpreted by the engine policy.
    pub priority: i32,
    /// Authored strict scheduling priority, interpreted by the engine policy.
    pub strict_priority: u32,
    /// Optional authored placement-policy class name.
    pub policy_class: Option<std::sync::Arc<str>>,
}

/// A non-text input represented by a prompt placeholder span and encoder geometry.
#[derive(Clone, Debug)]
pub struct MediaSpan {
    /// Media kind represented by this placeholder span.
    pub kind: MediaKind,
    /// Stable identity of this authored media input.
    pub identity: u64,
    /// First prompt-token index occupied by the placeholder.
    pub token_start: u32,
    /// Exclusive end of the prompt-token placeholder span.
    pub token_end: u32,
    /// Processor geometry AIPerf derived from the authored input. It maps 1:1
    /// onto AISim's `ImageSpec { encoder: EncoderShape, embedding_bytes }`
    /// (`ImageSpec` is defined in `aiperf_core::config::model::dataset`). AIPerf never infers it
    /// from media bytes; a format that cannot supply it is refused.
    pub encoder: EncoderGeometry,
    /// Processor-supplied embedding size in bytes.
    pub embedding_bytes: u64,
}

/// Processor-supplied sequence and token geometry used to price encoder work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderGeometry {
    /// Number of encoder sequences for this media input.
    pub sequences: u32,
    /// Number of patch tokens supplied to the encoder.
    pub patch_tokens: u32,
    /// Number of tokens processed by the encoder transformer.
    pub transformer_tokens: u32,
    /// Number of encoder output tokens.
    pub output_tokens: u32,
}

/// The kind of media represented by a prompt placeholder span.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MediaKind {
    /// An image input represented by encoder geometry and a prompt placeholder.
    Image,
}

/// The prompt is always token ids: AISim's engine consumes tokens, so tokens
/// are the only prompt representation that crosses. AIPerf owns every way a
/// prompt becomes tokens, including expansion of authored trace hash ids;
/// AISim never expands, hashes or re-tokenizes a prompt.
pub struct PromptProgram {
    /// Exact prompt-token ids consumed by the engine.
    pub ids: std::sync::Arc<[u32]>,
    /// Origin and identity fidelity of these token ids.
    pub provenance: PromptProvenance,
}

impl PromptProgram {
    /// The only part of this prompt that may key a cross-request KV or
    /// prefix cache: its leading
    /// [`authored_prefix_tokens`](PromptProvenance::authored_prefix_tokens).
    ///
    /// Tokens past it (a spliced engine reply, a placeholder, and any authored
    /// span after them) are session-local: two sessions with equal authored
    /// prefixes can differ there, so a cross-session cache key must never span
    /// them. AIPerf refuses a submission whose boundary exceeds its prompt, so
    /// for every submitted program this is exact. A hand-built program with an
    /// out-of-range boundary gets an empty prefix (no cross-request identity),
    /// never the whole prompt.
    pub fn authored_prefix(&self) -> &[u32] {
        self.ids
            .get(..self.provenance.authored_prefix_tokens as usize)
            .unwrap_or_default()
    }

    /// Whether every token of this prompt carries authored identity: the
    /// identity is `Authored` and the authored prefix spans the whole prompt.
    pub fn is_fully_authored(&self) -> bool {
        self.provenance.identity == PromptIdentity::Authored
            && self.provenance.authored_prefix_tokens as usize == self.ids.len()
    }
}

/// The origin and identity fidelity of a tokenized prompt.
#[derive(Clone, Debug)]
pub struct PromptProvenance {
    /// Fidelity class of the prompt's authored tokens. `Authored` makes a
    /// cross-request identity claim only for the leading
    /// [`authored_prefix_tokens`](Self::authored_prefix_tokens), never for the
    /// whole prompt.
    pub identity: PromptIdentity,
    /// Number of leading prompt tokens with authored identity, ending before
    /// the first placeholder or spliced engine-reply token. Later authored
    /// spans do not reopen the prefix. Bounded by the prompt length; zero for
    /// `LengthOnly` input. KV and prefix-cache identity uses only this prefix
    /// ([`PromptProgram::authored_prefix`]).
    pub authored_prefix_tokens: u32,
    /// How preparation produced the token sequence.
    pub source: PromptSource,
}

impl PromptProvenance {
    /// Provenance for a prompt whose `tokens` tokens are all authored.
    pub fn fully_authored(tokens: usize, source: PromptSource) -> Result<Self, EmbedError> {
        Ok(Self {
            identity: PromptIdentity::Authored,
            authored_prefix_tokens: u32::try_from(tokens).map_err(|_| {
                EmbedError::Lowering(Box::new(std::io::Error::other(format!(
                    "authored prompt of {tokens} tokens exceeds the u32 prompt-length bound"
                ))))
            })?,
            source,
        })
    }

    /// Provenance for a length-faithful prompt: no authored prefix.
    pub fn length_only(source: PromptSource) -> Self {
        Self {
            identity: PromptIdentity::LengthOnly,
            authored_prefix_tokens: 0,
            source,
        }
    }
}

/// Whether KV placement may treat the prompt's authored prefix as an identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptIdentity {
    /// Authored or exactly projected: the authored prefix is a real KV identity.
    Authored,
    /// Length-faithful only: never a cross-request prefix identity.
    LengthOnly,
}

/// The tokenizer, trace expansion, or generation process that produced prompt tokens.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum PromptSource {
    /// Tokens produced by resolving and applying an authored tokenizer.
    Tokenizer {
        /// Resolved tokenizer name.
        name: String,
        /// Pinned tokenizer revision, when the tokenizer has one.
        revision: Option<String>,
    },
    /// Tokens AIPerf expanded from authored trace hash ids: each hash id
    /// becomes the same fixed `block_tokens`-long token sequence wherever it
    /// appears, so equal hash prefixes give equal token prefixes and prefix
    /// identity survives.
    TraceHashIds {
        /// Trace format that authored the hash ids.
        format: String,
        /// Corpus block width used to expand each trace hash id.
        block_tokens: std::num::NonZeroU32,
    },
    /// Identities AIPerf synthesized (for example from recorded geometry).
    /// Always `LengthOnly`.
    Synthesized {
        /// Named length-faithful synthesis scheme.
        scheme: String,
    },
    /// Tokens generated deterministically from a seed.
    Synthetic {
        /// Seed used to generate the synthetic prompt.
        seed: u64,
    },
}

// Expansion of trace hash ids (normative):
// - AIPerf owns it. For each authored hash id at corpus block width
//   `block_tokens`, it emits one fixed token sequence derived only from
//   (identity namespace, hash id); the last block is truncated to the authored
//   input length. Equal ids give equal tokens; distinct ids give distinct
//   tokens within the namespace (collisions fail closed at preparation).
// - The corpus block width stays an AIPerf fact. The engine's KV block
//   width is AISim's and is applied by the engine to the tokens it receives.
// - AISim's own hash-id expansion (`ReplayRequestPayload::Deferred`) is not
//   used on this path.

// ---------- observations (AISim -> AIPerf) ----------

/// A host lifecycle or engine fact delivered in emission order.
///
/// Every request must have crossed the host handoff. Start and send facts must
/// be delivered at the current step instant in their own feedback rounds; they
/// can release workload work or arm a timer. Other facts may be earlier than
/// the step instant, but cannot precede their required lifecycle boundary.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum Observation {
    /// Actual client transport start, independent of source worker drop.
    TransportStarted {
        /// Previously handed-off request.
        id: RequestId,
        /// Absolute host instant; must equal the current step instant.
        at: SimInstant,
    },
    /// Request body finished sending. Configured cancellation is anchored here.
    RequestSent {
        /// Request whose transport has started.
        id: RequestId,
        /// Absolute host instant; must equal the current step instant.
        at: SimInstant,
    },
    /// The request entered engine custody, independently of send completion.
    EngineArrived {
        /// Request whose transport has started.
        id: RequestId,
        /// Actual arrival used by the terminal echo, on the absolute host clock.
        at: SimInstant,
    },
    /// Acknowledge AIPerf cancellation before transport ever started.
    /// No engine terminal or native transport-latency record is invented.
    WithdrawnBeforeDispatch {
        /// Canceled, handed-off request with no transport start.
        id: RequestId,
        /// Absolute acknowledgement instant, at or after the cancellation.
        at: SimInstant,
    },
    /// Settle an actual transport attempt that never entered engine custody.
    /// This is not an engine terminal and never contributes to its digest.
    TerminalBeforeEngine {
        /// Started request with no engine arrival.
        id: RequestId,
        /// Absolute client-visible settlement instant.
        at: SimInstant,
        /// Closed client classification, never engine diagnostic text.
        outcome: ClientOutcome,
    },
    /// One per engine scheduler admission, with prefix reuse at that admission.
    /// Requires engine arrival; it is neither worker drop nor transport start.
    Admitted {
        /// Identity of the request to which this engine fact belongs.
        id: RequestId,
        /// Engine event instant on the host-loop timeline.
        at: SimInstant,
        /// Prefix tokens reused at this scheduler admission.
        reused_tokens: u32,
    },
    /// Exactly one client-visible output token.
    /// `token_id` is the engine's output token identity: a KV identity for
    /// splicing into a later prompt, never decodable text (default engine
    /// ids are synthetic hashes).
    Token {
        /// Identity of the request to which this engine fact belongs.
        id: RequestId,
        /// Client-visible event instant on the host-loop timeline, after any
        /// serving-path cost the engine models between its own pass end and
        /// delivery (for example response detokenization).
        at: SimInstant,
        /// Output-token identity for later prompt splicing, not decodable text.
        token_id: u32,
    },
    /// The single final engine outcome that settles a request obligation.
    Terminal {
        /// Identity of the request to which this engine fact belongs.
        id: RequestId,
        /// Client-visible event instant on the host-loop timeline; see
        /// [`Observation::Token::at`] for what it may include.
        at: SimInstant,
        /// Final engine outcome for the request.
        status: TerminalStatus,
        /// Arrival and input-size facts used only for cross-checking.
        echo: TerminalEcho,
        /// Optional engine-reported cache usage.
        usage: Usage,
        /// Typed engine rejection cause, when supplied.
        cause: Option<RejectionCause>,
    },
    /// The answer to a `scrape`: the engine's metrics at `at`, in the metric
    /// names and labels a real engine of the same backend exposes (per worker
    /// and DP rank). AIPerf feeds them to its existing server-metrics
    /// accumulator exactly as a live scrape, tagged simulated. Client request
    /// counts come only from the reconciled ledger; backend counters remain
    /// separate engine-reported measurements. An `at` outside `[start, now]`
    /// is a host contract violation, never clamped to a phase boundary.
    EngineMetrics {
        /// Engine event instant on the host-loop timeline.
        at: SimInstant,
        /// Backend metric families sampled after all engine effects at this instant.
        families: Vec<MetricFamilyValue>,
    },
}

/// Client-only settlement after transport start but before engine arrival.
/// Diagnostics are selected by AIPerf from this closed classification; no host
/// text, engine usage, or rejection authority participates in native reporting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClientOutcome {
    /// Acknowledge an AIPerf cancellation. Configured cancellation normalizes to
    /// native Failed/499; workload cancellation remains native Canceled.
    Canceled,
    /// The transport attempt failed before the engine received the request.
    Failed,
}

/// Seam-owned mirror of AIPerf's Prometheus model; names no AIPerf type.
#[derive(Clone, Debug)]
pub struct MetricFamilyValue {
    /// Backend-native Prometheus metric-family name.
    pub name: String,
    /// Scalar or histogram interpretation of the family.
    pub kind: MetricKindValue,
    /// Samples with their per-worker and DP-rank labels.
    pub samples: Vec<MetricSampleValue>,
}
/// The Prometheus family kind that determines how samples are interpreted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetricKindValue {
    /// A cumulative scalar counter.
    Counter,
    /// An instantaneous scalar measurement.
    Gauge,
    /// A distribution represented by cumulative buckets, sum, and count.
    Histogram,
}
/// A labelled scalar or histogram sample from an engine metrics family.
#[derive(Clone, Debug)]
pub struct MetricSampleValue {
    /// Metric label names and values in stable key order.
    pub labels: std::collections::BTreeMap<String, String>,
    /// The scalar or histogram measurement for these labels.
    pub value: MetricValue,
}
/// The measured value of one scalar or histogram sample.
#[derive(Clone, Debug)]
pub enum MetricValue {
    /// The value of a counter or gauge sample.
    Scalar(f64),
    /// The bucket counts and aggregate values of a histogram sample.
    Histogram {
        /// Histogram upper bounds and their cumulative observation counts.
        buckets: Vec<(f64, u64)>,
        /// Sum of all observations in the histogram.
        sum: f64,
        /// Total number of histogram observations.
        count: u64,
    },
}

/// Opaque engine diagnostics. AIPerf never interprets it and writes it
/// verbatim as a separate artifact under *Engine evidence (not benchmark)*.
#[derive(Clone, Debug)]
pub struct EngineEvidence {
    /// Host-defined format label for the opaque diagnostics.
    pub format: String,
    /// Opaque diagnostics retained separately from benchmark measurements.
    pub body: serde_json::Value,
}

// Published artifact spellings are independent of diagnostic Debug output.
fn terminal_status_wire(status: TerminalStatus) -> &'static str {
    match status {
        TerminalStatus::Completed => "Completed",
        TerminalStatus::Rejected => "Rejected",
        TerminalStatus::Canceled => "Canceled",
        TerminalStatus::Failed => "Failed",
    }
}

fn native_terminal_wire(
    status: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus,
) -> &'static str {
    use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
    match status {
        ReplayTerminalStatus::Completed => "Completed",
        ReplayTerminalStatus::Rejected => "Rejected",
        ReplayTerminalStatus::Canceled => "Canceled",
        ReplayTerminalStatus::Failed => "Failed",
    }
}

/// Cross-check only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TerminalEcho {
    /// Actual engine arrival previously reported by `EngineArrived`, not the
    /// logical handoff or client transport start.
    pub arrival: SimInstant,
    /// Input-token count the engine recorded for cross-checking.
    pub input_tokens: u32,
}

/// Optional engine-reported token usage; absence is not a zero measurement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    /// Engine-reported cached-token count; None means not measured.
    pub cached_tokens: Option<u32>,
}

/// Seam-owned mirror of AISim's engine rejection causes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RejectionCause {
    /// The request exceeds the engine context window.
    ContextOverflow,
    /// The engine cannot allocate sufficient KV-cache capacity.
    KvCapacity,
}

// ---------- reports ----------

#[cfg(not(any(test, feature = "test-util")))]
#[path = "artifacts.rs"]
mod artifacts;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
#[path = "artifacts.rs"]
pub mod artifacts;
#[path = "evidence.rs"]
mod evidence;

/// A successfully published report bundle and separately disclosed cleanup work.
#[derive(Debug)]
pub struct ArtifactPublication {
    /// Published report/evidence files, excluding staging directories.
    pub paths: Vec<std::path::PathBuf>,
    /// Observed staging names whose cleanup was deferred. These are not artifact
    /// paths, identity leases, integrity guarantees, or authorization to unlink
    /// a later occupant. Inspect manually; do not automatically remove by name.
    pub cleanup_deferred: Vec<std::path::PathBuf>,
}

/// Constructible only by a successful `finish`.
pub struct WorkloadReport {
    stamp: evidence::ReportStamp,
    ledger: LedgerSummary,
    verdict: RunVerdict,
    records: Vec<serde_json::Value>,
    disclosure: HostDisclosure,
    evidence: EngineEvidence,
    simulation: Option<SimulationSummary>,
    server_metrics: serde_json::Value,
}

impl WorkloadReport {
    /// A successful report will start with the SIMULATED banner and disclosure.
    pub fn render_text(&self) -> String {
        let mut text = self.stamp.render_text(Some(&self.disclosure));
        text.push_str(run_verdict_wire(self.verdict));
        text.push('\n');
        text.push_str(&format!(
            "Logical requests: {}; withdrawn before transport: {}; transport attempts: {}; engine arrivals: {}; client-only settlements: {}\nPhysical engine terminal counts (Completed, Rejected, Canceled, Failed): {:?}\n",
            self.ledger.submitted, self.ledger.withdrawn, self.ledger.transport_started,
            self.ledger.engine_arrived, self.ledger.client_only, self.ledger.by_status,
        ));
        if let Some(simulation) = &self.simulation {
            text.push_str(&simulation.render_text());
        }
        text.push_str(&crate::hosted::server_metrics::render_text(
            &self.server_metrics,
        ));
        text
    }
    /// Render the reconciled benchmark as structured data.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "simulated": true, "verdict": run_verdict_wire(self.verdict),
            "host": { "label": self.disclosure.label, "facts": self.disclosure.facts },
            "ledger": {
                "submitted": self.ledger.submitted, "withdrawn": self.ledger.withdrawn,
                "transport_started": self.ledger.transport_started,
                "engine_arrived": self.ledger.engine_arrived, "client_only": self.ledger.client_only,
                "by_status": self.ledger.by_status, "superseded_cancels": self.ledger.superseded_cancels,
            },
            "records": self.records,
            "server_metrics": self.server_metrics,
            "simulation": self.simulation.as_ref().map(SimulationSummary::to_json),
            "stamp": self.stamp.to_json(),
            "deadline_tie_rule": evidence::DEADLINE_TIE_RULE,
        })
    }
    /// Publish `report.json`, `report.txt` and `engine-evidence.json` as one
    /// create-new directory. The parent must exist and the destination must not.
    /// A bundle exceeding 16 MiB is refused, never silently truncated. Evidence
    /// is retained verbatim as a JSON value, separately labelled, not measured.
    pub fn write_artifacts(
        &self,
        dir: &std::path::Path,
    ) -> Result<ArtifactPublication, EmbedError> {
        artifacts::publish(
            dir,
            false,
            self.to_json(),
            self.render_text(),
            Some(&self.evidence),
        )
    }
    /// Return the reconciled run verdict.
    pub fn verdict(&self) -> RunVerdict {
        self.verdict
    }
    /// Return the reconciled request counts.
    pub fn ledger(&self) -> LedgerSummary {
        self.ledger
    }
    /// Return scheduled-phase diagnostics, when the workload ran a scheduled family.
    pub fn simulation(&self) -> Option<&SimulationSummary> {
        self.simulation.as_ref()
    }
}

/// Diagnostics from a scheduled workload's phase execution.
///
/// These are simulation facts. They are not benchmark measurements, and the
/// adaptive correlation block is explicitly diagnostic.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SimulationSummary {
    /// Per-phase lifecycle and request counters in execution order.
    pub phases: Vec<PhaseOutcome>,
    /// Requests that contribute to benchmark results.
    pub results: ResultSummary,
    /// Adaptive controller outcome when `adaptive_scale` ran.
    pub adaptive: Option<AdaptiveOutcome>,
}

/// One executed phase's request counters and completion reason.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct PhaseOutcome {
    /// Authored phase name.
    pub name: String,
    /// Warmup or profiling role.
    pub role: PhaseRole,
    /// Whether the phase's metrics are absent from benchmark results.
    pub exclude_from_results: bool,
    /// Whether the phase handed off after sending instead of waiting for returns.
    pub seamless: bool,
    /// Requests this phase issued.
    pub requests_sent: u64,
    /// Requests that returned without cancellation.
    pub requests_completed: u64,
    /// Requests that returned as canceled.
    pub requests_cancelled: u64,
    /// Root sessions this phase started.
    pub sessions_started: u64,
    /// Returned requests that failed or were rejected.
    pub request_errors: u64,
    /// Sending stopped at the configured duration deadline.
    pub duration_expired: bool,
    /// Returns exceeded their grace deadline and were cancelled.
    pub grace_expired: bool,
    /// Terminal completion reason name, absent before the phase completed.
    pub completion_reason: Option<String>,
}

/// Terminal counts for the requests that contribute to benchmark results.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResultSummary {
    /// Number of settled transport attempts included in results, including
    /// client-only failures but not never-started withdrawals. For an AgentPerf
    /// v2 loop only slice requests contribute; other attempts remain exported.
    pub requests: u64,
    /// Normalized native outcomes in Completed, Rejected, Canceled, Failed
    /// order. Configured cancellation is Failed; workload cancellation Canceled.
    /// These counts are not the physical engine-only `LedgerSummary.by_status`.
    pub by_status: [u64; 4],
    /// For an AgentPerf v2 loop, the mean simulated span of the lanes'
    /// measured slices (first slice arrival to last slice terminal, per lane).
    /// Slices overlap without lining up, so loop rates divide by this window
    /// instead of the phase's span. `None` when no slice request terminated.
    pub mean_slice: Option<SimDuration>,
}

/// Final adaptive controller setting and its diagnostic correlation.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct AdaptiveOutcome {
    /// Controlled load variable name.
    pub control_variable: String,
    /// Controller terminal status name.
    pub status: String,
    /// Final effective control value, absent when no summary was produced.
    pub final_control_value: Option<f64>,
    /// Runtime and wall-clock origins retained for diagnostic correlation.
    /// The wall-clock origin is absent for a simulated run.
    pub correlation: CorrelationDiagnostic,
}

/// Diagnostic correlation origins corresponding to adaptive artifacts.
///
/// A simulated run has no wall-clock meaning: its runtime origin is retained
/// for diagnostics and its wall-clock origin is absent, matching the artifact's
/// lack of a UTC projection.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct CorrelationDiagnostic {
    /// Simulated-clock origin the correlation was anchored at.
    pub runtime_origin_ns: Option<i64>,
    /// Wall-clock epoch origin corresponding to the runtime origin, absent for
    /// a simulated run.
    pub wall_clock_origin_ns: Option<i64>,
    /// Always `true`; says the correlation is diagnostic, not measured.
    pub diagnostic: bool,
}

impl SimulationSummary {
    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            // The per-phase counters are the scheduler's own, not the ledger's.
            // They are reported as simulation diagnostics and labelled, so a
            // reader cannot mistake them for the reconciled `ledger.by_status`.
            "counters_source": "scheduler phase counters (not ledger-derived); results count normalized client outcomes; ledger.by_status reconciles physical engine terminals only",
            "phases": self.phases.iter().map(|phase| serde_json::json!({
                "name": &phase.name,
                "role": match phase.role { PhaseRole::Warmup => "warmup", PhaseRole::Profiling => "profiling" },
                "exclude_from_results": phase.exclude_from_results,
                "seamless": phase.seamless,
                "requests_sent": phase.requests_sent,
                "requests_completed": phase.requests_completed,
                "requests_cancelled": phase.requests_cancelled,
                "sessions_started": phase.sessions_started,
                "request_errors": phase.request_errors,
                "duration_expired": phase.duration_expired,
                "grace_expired": phase.grace_expired,
                "completion_reason": &phase.completion_reason,
            })).collect::<Vec<_>>(),
            "results": {
                "requests": self.results.requests,
                "by_status": self.results.by_status,
                "mean_slice_ns": self.results.mean_slice.map(SimDuration::as_nanos),
            },
            "adaptive": self.adaptive.as_ref().map(|adaptive| serde_json::json!({
                "control_variable": &adaptive.control_variable,
                "status": &adaptive.status,
                "final_control_value": adaptive.final_control_value,
                "correlation": {
                    "runtime_origin_ns": adaptive.correlation.runtime_origin_ns,
                    "wall_clock_origin_ns": adaptive.correlation.wall_clock_origin_ns,
                    "diagnostic": adaptive.correlation.diagnostic,
                    "label": "diagnostic",
                },
            })),
        })
    }
    fn render_text(&self) -> String {
        let mut text = String::from("Scheduled phases (simulation diagnostics):\n");
        for phase in &self.phases {
            text.push_str(&format!(
                "  {} [{:?}] sent={} completed={} cancelled={} errors={} duration_expired={} grace_expired={} reason={}\n",
                phase.name,
                phase.role,
                phase.requests_sent,
                phase.requests_completed,
                phase.requests_cancelled,
                phase.request_errors,
                phase.duration_expired,
                phase.grace_expired,
                phase.completion_reason.as_deref().unwrap_or("running"),
            ));
        }
        text.push_str(&format!(
            "Results: {} requests {:?}\n",
            self.results.requests, self.results.by_status
        ));
        if let Some(window) = self.results.mean_slice {
            text.push_str(&format!(
                "Loop: mean slice window {} ns (slice requests only)\n",
                window.as_nanos()
            ));
        }
        if let Some(adaptive) = &self.adaptive {
            text.push_str(&format!(
                "Adaptive: {} status={} final={:?} (correlation: diagnostic, not a measurement)\n",
                adaptive.control_variable, adaptive.status, adaptive.final_control_value,
            ));
        }
        text
    }
}

/// The reconciled benchmark outcome, distinct from a failed run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunVerdict {
    /// Execution finished and both terminal ledgers reconciled.
    Ok,
    /// Execution stopped at a virtual-time cutoff and the terminal ledgers reconciled.
    Truncated,
    /// The host stopped the run for its own reason (a signal or an operator
    /// stop) and the terminal ledgers reconciled.
    ///
    /// This is deliberately distinct from [`RunVerdict::Truncated`]: a virtual
    /// time limit is a property of the run, while a host stop is not, and a
    /// report that called the second the first would misstate why it ended.
    Halted,
}

fn run_verdict_wire(verdict: RunVerdict) -> &'static str {
    match verdict {
        RunVerdict::Ok => "Ok",
        RunVerdict::Truncated => "Truncated",
        RunVerdict::Halted => "Halted",
    }
}

/// Logical/client custody and independently reconciled physical engine counts.
/// At complete drain, `submitted == withdrawn + client_only + engine_arrived`
/// and `transport_started == client_only + engine_arrived`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LedgerSummary {
    /// Number of logical request obligations registered by AIPerf.
    pub submitted: u64,
    /// Obligations withdrawn without ever starting transport, either locally or
    /// by an explicit host acknowledgement after handoff.
    pub withdrawn: u64,
    /// Actual transport attempts, independent of whether the engine received them.
    pub transport_started: u64,
    /// Requests the host explicitly placed in engine custody.
    pub engine_arrived: u64,
    /// Started attempts settled before engine arrival.
    pub client_only: u64,
    /// Physical engine terminal counts in Completed, Rejected, Canceled, Failed
    /// order. Client-only outcomes and normalized native statuses are not included.
    pub by_status: [u64; 4],
    /// Cancellation intents superseded by an earlier non-canceled settlement:
    /// an engine Completed/Rejected/Failed terminal or a client-only failure.
    /// This logical-attempt count is not limited to the engine digest subset.
    pub superseded_cancels: u64,
}

/// A run that produced no valid benchmark result. Its report is always
/// written and always says why.
pub struct FailedRun {
    /// Typed reason that no valid benchmark result exists.
    pub cause: FailureCause,
    /// Stamped failed report retaining available engine evidence.
    pub report: FailedReport,
}

/// An explicitly failed simulation report that retains available engine evidence.
pub struct FailedReport {
    stamp: evidence::ReportStamp,
    reason: String,
    evidence: Option<EngineEvidence>,
    disclosure: Option<HostDisclosure>,
}

impl FailedReport {
    /// Render an explicitly failed simulation, never a benchmark result.
    /// Escape diagnostic controls so an abort reason cannot forge report lines.
    pub fn render_text(&self) -> String {
        let mut text = self.stamp.render_text(self.disclosure.as_ref());
        text.push_str(&format!(
            "FAILED: {}\nNo valid benchmark result.\n",
            self.reason.escape_debug()
        ));
        text
    }
    /// Engine diagnostics remain separately labelled and are not benchmark metrics.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "simulated": true,
            "verdict": "failed",
            "reason": self.reason,
            "stamp": self.stamp.to_json(),
            "host": self.disclosure.as_ref().map(|d| serde_json::json!({ "label": d.label, "facts": d.facts })),
        })
    }
    /// Publish only `failed-report.json`, `failed-report.txt` and, when
    /// supplied, `failed-engine-evidence.json`. No benchmark records escape.
    /// The parent must exist, the destination must be absent, and the complete
    /// bundle must fit within 16 MiB; publication never overwrites prior output.
    pub fn write_artifacts(
        &self,
        dir: &std::path::Path,
    ) -> Result<ArtifactPublication, EmbedError> {
        artifacts::publish(
            dir,
            true,
            self.to_json(),
            self.render_text(),
            self.evidence.as_ref(),
        )
    }
}

#[derive(Debug)]
enum TerminalDigestFailure {
    DeliveredTokenCountOverflow,
    DuplicateTerminal(RequestId),
}

impl TerminalDigestFailure {
    fn into_cause(self) -> FailureCause {
        match self {
            Self::DeliveredTokenCountOverflow => FailureCause::Aborted(AbortCause::Participant(
                "delivered output token count exceeds the ledger u32 range".into(),
            )),
            Self::DuplicateTerminal(id) => FailureCause::Aborted(AbortCause::Contract(
                ContractViolation::DuplicateTerminal(id),
            )),
        }
    }
}

// Keep the count conversion and digest insertion together so tests can probe
// the ledger boundary without allocating a token vector of that size.
fn record_terminal_digest(
    builder: &mut crate::hosted::LedgerDigestBuilder,
    id: RequestId,
    status: TerminalStatus,
    end: SimInstant,
    delivered_tokens: usize,
) -> Result<(), TerminalDigestFailure> {
    let delivered_tokens = u32::try_from(delivered_tokens)
        .map_err(|_| TerminalDigestFailure::DeliveredTokenCountOverflow)?;
    builder
        .record(id, status, end, delivered_tokens)
        .map_err(|_| TerminalDigestFailure::DuplicateTerminal(id))
}

#[cfg(test)]
mod report_tests {
    #[test]
    fn published_outcome_and_verdict_spellings_are_pinned() {
        for (status, expected) in [
            (TerminalStatus::Completed, "Completed"),
            (TerminalStatus::Rejected, "Rejected"),
            (TerminalStatus::Canceled, "Canceled"),
            (TerminalStatus::Failed, "Failed"),
        ] {
            assert_eq!(terminal_status_wire(status), expected);
        }
        for (verdict, expected) in [
            (RunVerdict::Ok, "Ok"),
            (RunVerdict::Truncated, "Truncated"),
            (RunVerdict::Halted, "Halted"),
        ] {
            assert_eq!(run_verdict_wire(verdict), expected);
        }
    }

    use super::*;

    #[test]
    fn delivered_token_count_preserves_the_full_ledger_range() {
        for count in [0, 1, u32::MAX as usize] {
            let mut builder = crate::hosted::LedgerDigestBuilder::new();
            record_terminal_digest(
                &mut builder,
                RequestId::from_uuid_bytes([1; 16]),
                TerminalStatus::Completed,
                SimInstant::from_nanos(1),
                count,
            )
            .unwrap();
            assert_eq!(builder.finish().output_tokens, count as u64);
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn delivered_token_count_overflow_refuses_before_digest_mutation() {
        for count in [u32::MAX as usize + 1, usize::MAX] {
            let mut builder = crate::hosted::LedgerDigestBuilder::new();
            let cause = record_terminal_digest(
                &mut builder,
                RequestId::from_uuid_bytes([1; 16]),
                TerminalStatus::Completed,
                SimInstant::from_nanos(1),
                count,
            )
            .unwrap_err();
            assert!(matches!(
                cause,
                TerminalDigestFailure::DeliveredTokenCountOverflow
            ));
            assert_eq!(
                builder.finish(),
                crate::hosted::LedgerDigestBuilder::new().finish()
            );
            let failed = failed_run(cause.into_cause(), None);
            assert!(
                failed
                    .report
                    .render_text()
                    .contains("No valid benchmark result.")
            );
            assert!(
                failed.report.to_json()["reason"]
                    .as_str()
                    .unwrap()
                    .contains("exceeds the ledger u32 range")
            );
        }
    }

    #[test]
    fn not_implemented_report_names_the_actual_operation() {
        for operation in ["finish", "prepare", "another_stage"] {
            let failed = failed_run(FailureCause::NotImplemented { operation }, None);
            let expected = format!("not implemented: {operation}");
            assert!(failed.report.render_text().contains(&expected));
            assert_eq!(failed.report.to_json()["reason"], expected);
        }
    }
}

fn failed_run(cause: FailureCause, evidence: Option<EngineEvidence>) -> FailedRun {
    let reason = match &cause {
        FailureCause::NotImplemented { operation } => format!("not implemented: {operation}"),
        FailureCause::Unfinished { .. } => "unfinished workload".to_owned(),
        FailureCause::LedgerMismatch(_) => "ledger mismatch".to_owned(),
        FailureCause::Aborted(AbortCause::Contract(cause)) => {
            format!("contract violation: {cause}")
        }
        FailureCause::Aborted(AbortCause::Participant(reason)) => {
            format!("participant failure: {reason}")
        }
        FailureCause::Aborted(AbortCause::Host(reason)) => format!("host abort: {reason}"),
    };
    FailedRun {
        cause,
        report: FailedReport {
            stamp: evidence::ReportStamp::default(),
            reason,
            evidence,
            disclosure: None,
        },
    }
}

/// Why execution did not produce a valid reconciled benchmark.
#[non_exhaustive]
#[derive(Debug)]
pub enum FailureCause {
    /// The named stage has not been implemented; no benchmark was produced.
    NotImplemented {
        /// Name of the staged operation that could not execute.
        operation: &'static str,
    },
    /// Execution was finalized with live request obligations.
    Unfinished {
        /// Number of request obligations still lacking a terminal.
        live: u64,
    },
    /// The independently computed terminal ledgers disagree.
    LedgerMismatch(LedgerMismatch),
    /// The workload was consumed without a valid benchmark result.
    Aborted(AbortCause),
}

/// Both independently computed digests retained when reconciliation fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LedgerMismatch {
    /// Digest computed from AIPerf-owned terminal records.
    pub aiperf: EngineLedgerDigest,
    /// Digest independently computed from engine-owned terminal records.
    pub engine: EngineLedgerDigest,
}

/// The contract, participant, or host reason for consuming an abandoned workload.
#[non_exhaustive]
#[derive(Debug)]
pub enum AbortCause {
    /// Execution violated the embedding lifecycle or observation contract.
    Contract(ContractViolation),
    /// AIPerf's participant failed while constructing or polling its workload.
    /// The diagnostic preserves the error chain without a length limit.
    Participant(String),
    /// The host explicitly abandoned execution with a diagnostic label.
    Host(String),
}

// ---------- errors ----------

/// A typed preparation or execution failure at the embedding boundary.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum EmbedError {
    /// The named stage has not been implemented yet.
    #[error("not implemented: {operation}")]
    NotImplemented {
        /// Name of the staged operation that could not execute.
        operation: &'static str,
    },
    /// The authored configuration could not be resolved.
    #[error("authoring")]
    Authoring(#[source] BoxError),
    /// A required dataset could not be acquired or prepared.
    #[error("dataset")]
    Dataset(#[source] BoxError),
    /// The authored workload could not be lowered into executable requests.
    #[error("lowering")]
    Lowering(#[source] BoxError),
    /// The running participant failed after lowering. Engine contract faults
    /// retain the distinct [`EmbedError::Contract`] classification instead.
    #[error("execution")]
    Execution(#[source] BoxError),
    /// A refused workload kind, format, field or combination, named exactly.
    #[error("unsupported {what}: {why}")]
    Unsupported {
        /// Exact workload kind, format, field, or combination being refused.
        what: String,
        /// Reason the named input cannot be supported.
        why: String,
    },
    /// A lifecycle or observation invariant was violated.
    #[error("contract: {0}")]
    Contract(#[from] ContractViolation),
    /// A network acquisition would send an ambient credential the host
    /// environment does not allow. Raised before lowering, before anything is
    /// sent; carries no credential material.
    #[error(
        "credential refused: {credential}: {detail}; allow it in \
         HostEnvironment::allowed_credentials, or prepare offline so nothing is sent"
    )]
    CredentialRefused {
        /// The refused source.
        credential: CredentialSource,
        /// The variable name, token-file path or redacted reference that
        /// selected the source, and the acquisition that would send it.
        detail: String,
    },
}

/// Any `ContractViolation` from `start` or `step` poisons the workload; only
/// `abort` remains.
#[non_exhaustive]
#[derive(Clone, Debug, thiserror::Error)]
pub enum ContractViolation {
    /// An operation requiring a started reactor was called before start.
    #[error("not started")]
    NotStarted,
    /// The host called start more than once.
    #[error("started twice")]
    StartedTwice,
    /// The host-loop instant moved backwards.
    #[error("time regressed from {from} to {to}")]
    TimeRegressed {
        /// The previous accepted host-loop instant.
        from: SimInstant,
        /// The regressed host-loop instant.
        to: SimInstant,
    },
    /// A host halt label was blank, longer than the seam's bound, or carried a
    /// control character.
    ///
    /// The label is written verbatim into the text report, so a newline would
    /// forge a report line rather than name the stop.
    #[error(
        "host halt label must be non-empty, at most {max} bytes, and free of control characters"
    )]
    HaltLabel {
        /// The longest accepted label, in bytes.
        max: usize,
    },
    /// A virtual cutoff must be applied at that exact host-loop instant.
    #[error("virtual cutoff {limit} differs from host instant {now}")]
    HaltCutoffMismatch {
        /// Requested virtual-time cutoff.
        limit: SimInstant,
        /// Current host-loop instant.
        now: SimInstant,
    },
    /// The host advanced past an AIPerf timer that was still pending.
    ///
    /// Advancing past it would wake the timer late and stamp the work it
    /// releases with the wrong instant, so the step is refused instead of
    /// silently collapsing every overdue deadline onto the host instant.
    #[error("host instant {now} advanced past the pending timer at {next}")]
    TimeOvershoot {
        /// The pending timer instant the host jumped over.
        next: SimInstant,
        /// The host-loop instant supplied for this step.
        now: SimInstant,
    },
    /// The host delivered an engine token or terminal at the instant an AIPerf
    /// timer was due, or in the same step as a halt at that instant (a halt is
    /// a deadline at its own instant). The deadline owns that instant: it must
    /// take effect before engine truth for the same instant is delivered, so a
    /// step carrying both is refused rather than letting the completion
    /// overwrite a deadline that fired first.
    #[error("engine {kind} for {id:?} at {at} ties an AIPerf deadline due at that instant")]
    DeadlineTie {
        /// Request whose engine event tied the deadline.
        id: RequestId,
        /// The tied instant.
        at: SimInstant,
        /// Which engine event tied it.
        kind: &'static str,
    },
    /// The engine reported work for a request AIPerf had already canceled or
    /// halted: a token or a non-`Canceled` terminal stamped at or after the
    /// cancel instant, or anything stamped after a halt.
    ///
    /// A cancel decided at `t` takes effect before engine work at `t` settles,
    /// and a halt at `h` ends every request at `h`, so accepting either would
    /// record a completion the deadline had already ruled out. Only a terminal
    /// stamped strictly before the cancel instant supersedes it.
    #[error("engine {kind} for {id:?} at {at} follows AIPerf's cancel at {canceled_at}")]
    PastCancellation {
        /// Request the engine reported on.
        id: RequestId,
        /// The observation's instant.
        at: SimInstant,
        /// When AIPerf canceled the request, or halted the run.
        canceled_at: SimInstant,
        /// Which engine event it was.
        kind: &'static str,
    },
    /// An engine observation was stamped later than the current step.
    #[error("observation for {id:?} at {at} is after now {now}")]
    FromFuture {
        /// Request whose engine observation violated the contract.
        id: RequestId,
        /// Observation instant that exceeds the current step instant.
        at: SimInstant,
        /// Current step instant, the latest permissible observation timestamp.
        now: SimInstant,
    },
    /// The host supplied a metrics timestamp outside the started run's timeline.
    /// The observation is refused without ingesting or clamping its snapshot.
    #[error(
        "engine metrics timestamp {at} is outside the started run (origin {origin}, now {now})"
    )]
    MetricsTimestampOutsideRun {
        /// Timestamp supplied by the host for the engine snapshot.
        at: SimInstant,
        /// Instant at which the host started this participant.
        origin: SimInstant,
        /// Current host-loop instant, the latest permissible snapshot timestamp.
        now: SimInstant,
    },
    /// An observation named an id that AIPerf never submitted.
    #[error("unknown request {0:?}")]
    UnknownRequest(RequestId),
    /// Known locally, but not yet returned to the host in a submission batch.
    #[error("request {0:?} has not crossed the host handoff")]
    BeforeHandoff(RequestId),
    /// A lifecycle fact conflicts with a required boundary or a prior fact.
    #[error("invalid client lifecycle for {id:?}: {rule}")]
    Lifecycle {
        /// Request whose lifecycle is contradictory.
        id: RequestId,
        /// AIPerf-owned, value-free rule name.
        rule: &'static str,
    },
    /// Start and send reactions must park before the host commits downstream
    /// facts. A round may contain independent starts, or independent sends,
    /// but cannot mix either kind with other observation kinds.
    #[error("{kind} for {id:?} at {at} requires its own parked feedback round")]
    FeedbackBoundary {
        /// Request whose feedback boundary was crossed by the batch.
        id: RequestId,
        /// The boundary instant.
        at: SimInstant,
        /// The milestone that enables workload reactions.
        kind: &'static str,
    },
    /// An observation arrived after the request had already settled.
    #[error("observation after terminal for {0:?}")]
    AfterTerminal(RequestId),
    /// The engine emitted more than one terminal for the same id.
    #[error("duplicate terminal for {0:?}")]
    DuplicateTerminal(RequestId),
    /// The engine reported cancellation without an AIPerf cancel.
    #[error("Canceled without an AIPerf cancel for {0:?}")]
    UnrequestedCancel(RequestId),
    /// An engine observation disagreed with the submitted request or with an
    /// earlier observation for the same request.
    #[error("echo mismatch for {id:?} in {field}")]
    EchoMismatch {
        /// Request whose engine observation violated the contract.
        id: RequestId,
        /// Name of the echoed request field, or the observation ordering rule,
        /// that disagreed.
        field: &'static str,
    },
    /// The workload prevented its follower clock from advancing.
    #[error("workload starved its clock at {0}")]
    ClockStarved(SimInstant),
    /// A reactor step failed to reach a parked state.
    #[error("workload did not park at {0}")]
    NotParked(SimInstant),
    /// The typed engine rejection and configured text policy disagree.
    #[error("control policy disagreement for {id:?}: typed={typed}, policy={policy}")]
    ControlPolicyDisagreement {
        /// Request whose typed and configured classifications differ.
        id: RequestId,
        /// Engine authority: whether the cause is context overflow.
        typed: bool,
        /// Classification returned by the configured control policy.
        policy: bool,
    },
    /// The engine contradicted itself: a terminal settled without a failure
    /// yet carried a rejection cause.
    ///
    /// This is the engine's contract fault, so it is reported as one; the
    /// contradictory facts are kept in the message so the failure is diagnosable
    /// without guessing which side disagreed.
    #[error("engine terminal contradiction: {status:?} with rejection cause {cause:?}")]
    InvalidTerminal {
        /// Request whose engine terminal contradicted itself.
        id: RequestId,
        /// The settlement status the engine reported.
        status: TerminalStatus,
        /// The rejection cause it reported alongside.
        cause: RejectionCause,
    },
    /// AIPerf's own report path failed while freezing an engine terminal.
    ///
    /// This is not the host's fault: the terminal was well-formed enough to be
    /// accepted, and the failure happened inside AIPerf's report lifecycle.
    #[error("internal report failure while freezing a terminal: {what}")]
    Internal {
        /// Which internal step failed.
        what: &'static str,
    },
    /// The workload already failed a contract check; only abort remains valid.
    #[error("poisoned")]
    Poisoned,
}

#[cfg(test)]
mod host_environment_tests {
    use super::HostEnvironment;

    /// The injected Hub authority can carry URL credentials; the public
    /// diagnostic formatter must keep the authority readable without them.
    #[test]
    fn host_environment_debug_redacts_endpoint_credentials() {
        let environment = HostEnvironment {
            hf_endpoint:
                "https://canary-user:canary-password@mirror.invalid/hub?token=canary-query&page=2"
                    .to_owned(),
            ..HostEnvironment::default()
        };
        let rendered = format!("{environment:?}");
        for secret in ["canary-user", "canary-password", "canary-query"] {
            assert!(
                !rendered.contains(secret),
                "Debug leaked {secret}: {rendered}"
            );
        }
        assert!(
            rendered.contains("mirror.invalid/hub") && rendered.contains("page=2"),
            "the non-secret authority stays diagnosable: {rendered}"
        );
    }
}
