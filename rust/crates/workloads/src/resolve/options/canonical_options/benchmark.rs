// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Benchmark-section canonical option declarations (the `benchmark` owner).
//!
//! One `canonical_options!` block declares every mechanical surface of each
//! canonical `benchmark` root key — the closed Config-v2 decoder fragment,
//! the generated Clap fragment, the descriptor inventory entry, and the
//! common-harness descriptor test cases. The `decode_surface;` header
//! registers the generated fragment into the Config-v2 decode-surface
//! registry so the option-surface parity gate's decode-tree walk sees the
//! canonical keys. The `benchmark` section also carries hand-owned keys
//! (`endpoint`, `dataset`, `agentxFast`, and more), so the section
//! routes through the two-stage `ConfigBenchmarkCapture` decode in
//! `crate::resolve::options::profile`, mirroring the endpoint and accuracy owners.
//!
//! This owner is the RootNode overlay shape's first registration: the
//! resolved `PartialConfig.replay_engine` and `PartialConfig.unsafe_override`
//! fields are `RootNode<T>` config/CLI replacement-root pairs, so the
//! generated YAML apply assigns the authored value into the field's `config`
//! slot and the CLI side constructs the plain-payload direct
//! `CanonicalOverlay` variant whose hand-written apply arm (in
//! `crate::resolve::options::canonical_plan`) assigns the `cli` slot. The generated omission
//! assertions compare through `serde_json::to_value`: omission materializes
//! the resolved wire default (`null` for the `resolve_optional`
//! `replay_engine`, `false` for `unsafe_override`), not a declared-type
//! scalar.
//!
//! `replay_engine` is declared as a plain `String` (not `Option<String>`):
//! the generated fragment field is `Option<String>`, so an explicit
//! `replayEngine: null` decodes to no authored value and the apply skips
//! the field — exactly the hand-written fold's `if let Some` skip — while
//! the CLI field stays `Option<String>` and the generated
//! `BenchmarkOp::ReplayEngine` payload is `String`.
//!
//! The coupled `scenario`, `trajectoryStartMinRatio`,
//! `trajectoryStartMaxRatio`, and `burstPhaseStarts` scalars migrate in this
//! wave. `scenario` is a plain RootNode leaf: its timing-mode side effect
//! feeds a cross-section phases mutation (`apply_scenario_timing_mode`)
//! that no per-leaf apply shape can honestly express, so the plan-level
//! passes keep their positions — reading the decoded fragment on the YAML
//! side and the generated CLI fragment on the argv side — while the CLI
//! unknown-name rejection becomes the declared CLI validator with its
//! verbatim message (the YAML side keeps compile-and-carry semantics; the
//! runtime coordinator owns the scenario locks). The trajectory/burst
//! scalars are derived-value leaves: an absent root key derives its value
//! from the phase items' agreed knob through the declared absence policy
//! (`grouped(PhaseAgenticKnobs::derive_run_knobs)` — the scalar grammar's
//! policy-reference form; the list items spell it `derived(...)`), evaluated
//! where the phase items lower; `merge_phase_knob`'s three-spelling conflict
//! policy keeps
//! its decode-time validation point reading the fragment fields, with the
//! conflict messages reproduced verbatim by construction. The CLI halves
//! construct the plain-payload direct variants through the generated
//! `overlays()`. The gated
//! `agentxFast` leaf stays hand-written: its standalone authoring trips the
//! scenario/accuracy gate, whose prerequisite is the full
//! inferencex-agentx-mvp recipe, so it needs a gate-aware harness.
//!
//! `ignore_trace_delays` is the run-level home of the `--ignore-trace-delays`
//! policy. It is YAML-only here (the CLI flag stays declared on the dataset
//! owner) and an operation leaf (`apply = manual`): the Config-v2 normalizer
//! merges it with the single dataset's hoisted `ignoreTraceDelays` spelling,
//! refuses a disagreement, and installs the run policy, so the generated
//! apply decodes and validates only.
//!
//! The `model`/`models` mutex pair migrates with the anchor-less `mutex`
//! group: `model` packs its single name into the shared `ModelItems`
//! overlay payload, and `model_names` authors the hand-owned `ConfigModels`
//! untagged union on the YAML side while its CLI flag collects a
//! comma-delimited `Vec<String>` (the `field =` override) packed into the
//! same payload — the cross-surface pair the `variant`/`pack`/`field` CLI
//! grammar was built for. The `--model auto` rejection becomes the declared
//! CLI validator (argument-validation time); the YAML side carries the
//! literal `auto` like any other model name. Both leaves are operation
//! leaves (`apply = manual` + `wire = derived`): the hand-written models
//! fold and the exactly-one ensure keep their decode-time validation points reading
//! the decoded fragment fields, and the mutex group's CLI half is the
//! generated `enforce_group_policies()` hand-called at the validation gate
//! position.
//!
//! `metadata` migrates as the first RootNode-owner section: `hardware` an
//! ordinary grouped member, `endpoint_placement` the fold-default member
//! whose declared default owns the `"unknown"` authoring contract — a present `metadata` section without the leaf materializes
//! `"unknown"` through the generated apply rather than through a wire-struct
//! serde default.
//!
//! `network_latency` and `content_server` migrate as the owner's first
//! whole-struct leaves: each authors one closed config struct
//! (`NetworkLatencyConfig` / `ContentServerConfig`) under a single root key.
//! A struct-typed leaf's valid-sample expectation has no scalar `parse`, so
//! both are operation leaves (`apply = manual` + `wire = derived`): the
//! generated fragment owns the closed decode and the alias routing, and the
//! hand-written folds in `crate::resolve::options::profile` keep the RootNode `config`-slot
//! assignments (the content-server fold's `contentDir` absolutization with
//! its verbatim error message included). Their CLI families migrate beside
//! them: the three `--network-latency-*` flags pack the shared
//! `NetworkLatency` overlay variants through the generated `overlays()` (the
//! four-rule interlock stays hand-written in `crate::resolve::options::profile` with its
//! verbatim messages), and the six `--content-server` / `--no-content-server`
//! / `--content-server-*` flags form the benchmark owner's first
//! fold-constructor family — the constructor reproduces the enablement
//! implication and the host/port/max-tracked-records overlays, the two
//! negation mutex ensures stay hand-written (fallible interlocks an
//! infallible constructor cannot own), and the dir knob's fallible
//! absolutization keeps its hand-written overlay push (the constructor reads
//! the dir only for the implication). The macro's own `negation` grammar is
//! deliberately unused for `--no-content-server`: it emits a clap-level
//! `conflicts_with` pair, which would replace the two verbatim hand-written
//! ensure messages with clap's parse-time conflict.

use aiperf_core::canonical_options;
use aiperf_core::config::model::content_server::ContentServerConfig;
use aiperf_core::config::model::models::ModelItem;
use aiperf_core::config::model::telemetry::NetworkLatencyConfig;
use aiperf_core::config::model::transport::{
    DryRunConfig, DryRunVirtualWorkerProfile, DryRunVirtualWorkersConfig, Transport,
    WebSocketTransportConfig,
};
use aiperf_core::registry::registry_id::normalize_ident;
use aiperf_macros::ConfigDecodeKeys;
use serde::Deserialize;

use crate::resolve::options::canonical_plan::{
    CanonicalOverlay, ContentServerOverlay, NetworkLatencyOverlay,
};
use aiperf_core::config::authoring::value::AuthoredValue;

/// Config-v2's `benchmark.tokenizer` authoring decode shape: every member is
/// optional at authoring and materializes the wire default
/// (`crate::resolve::options::canonical_plan::default_tokenizer`) when omitted. The strict wire
/// `aiperf_core::config::model::tokenizer::Tokenizer` requires the materialized
/// `revision`/`trust_remote_code`/`apply_chat_template` values (the
/// protocol-v2 typed-run shape) and stays the `config` slot's type.
#[derive(Clone, Debug, ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigTokenizer {
    /// Tokenizer identity (a HF model id, a path, or `"builtin"`).
    #[serde(default)]
    pub name: Option<String>,
    /// Model revision / git ref (materialization defaults `main`).
    #[serde(default)]
    pub revision: Option<String>,
    /// Whether remote tokenizer code may execute (defaulted off).
    #[serde(default, alias = "trustRemoteCode")]
    pub trust_remote_code: Option<bool>,
    /// Whether tokenization applies the chat template (defaulted off).
    #[serde(default, alias = "applyChatTemplate")]
    pub apply_chat_template: Option<bool>,
    /// Opt-in server-side tokenizer origin (e.g. `http://host:8000`).
    #[serde(default, alias = "serverUrl")]
    pub server_url: Option<String>,
}

/// Config-v2 `benchmark.transport` authoring decode shape: the wire
/// `Transport` is the strict protocol-v2 DTO (its dry-run virtual-workers
/// members require the resolved values there); the authoring grammar
/// defaults them (the schema's dry-run shape treats `enabled` as optional
/// and the profile multipliers default to 1), so the section decodes through
/// this mirror and materializes the wire value. The section stays leaf-homed
/// in the decode tree (the schema's transport children classify as
/// extensions and are acceptance-probed).
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ConfigTransport {
    /// Native HTTP/1.1 or HTTP/2 transport.
    Http,
    /// AWS SageMaker Runtime transport: HTTP with the SageMaker URL and
    /// header overlay.
    #[serde(rename = "sagemaker")]
    SageMaker,
    /// Native gRPC transport (KServe OIP / Riva).
    Grpc,
    /// Lightweight fake execution leaf: analytic-latency synthetic
    /// responses, zero network (fields flat on the transport).
    DryRun(Box<ConfigDryRunConfig>),
    /// Native persistent WebSocket transport.
    Websocket(WebSocketTransportConfig),
    /// Plugin-provided transport, identified by plugin-registered ID.
    Plugin {
        /// Plugin-registered transport ID (e.g. `"vendor_test_transport"`).
        #[serde(deserialize_with = "aiperf_core::config::plugin_id::deserialize_plugin_id")]
        id: String,
        /// Freeform parameters forwarded to the plugin transport factory.
        #[serde(default)]
        parameters: serde_json::Value,
    },
}

impl ConfigTransport {
    /// Materialize the strict wire value.
    pub fn into_transport(self) -> Transport {
        match self {
            Self::Http => Transport::Http,
            Self::SageMaker => Transport::SageMaker,
            Self::Grpc => Transport::Grpc,
            Self::DryRun(config) => Transport::DryRun(Box::new(config.into_wire())),
            Self::Websocket(config) => Transport::Websocket(config),
            Self::Plugin { id, parameters } => Transport::Plugin { id, parameters },
        }
    }
}

/// The `benchmark.transport.type: dry_run` authoring section: the wire
/// [`DryRunConfig`] with a tolerant virtual-workers block.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigDryRunConfig {
    /// Base time-to-first-token in milliseconds.
    #[serde(default)]
    ttft_ms: Option<f64>,
    /// Base inter-token latency in milliseconds.
    #[serde(default)]
    itl_ms: Option<f64>,
    /// Prefill cost per input token (ms): `TTFT += this · ISL`.
    #[serde(default)]
    ttft_per_isl_token_ms: Option<f64>,
    /// Super-linear prefill contention (ms per inflight²).
    #[serde(default)]
    ttft_concurrency_quad_ms: Option<f64>,
    /// Decode cost per output token (ms): `ITL += this · OSL`.
    #[serde(default)]
    itl_per_osl_token_ms: Option<f64>,
    /// Linear decode contention (ms per inflight).
    #[serde(default)]
    itl_concurrency_lin_ms: Option<f64>,
    /// Lognormal TTFT jitter coefficient of variation.
    #[serde(default)]
    ttft_jitter_cv: Option<f64>,
    /// Lognormal ITL jitter coefficient of variation.
    #[serde(default)]
    itl_jitter_cv: Option<f64>,
    /// Root seed for the per-request jitter draw.
    #[serde(default)]
    seed: Option<u64>,
    /// Latency model: `linear`, `aiconfigurator_polynomial`, or `recorded`.
    #[serde(default)]
    latency_model: Option<String>,
    /// KV-cache utilization for the polynomial decode curve.
    #[serde(default)]
    kv_utilization: Option<f64>,
    /// Clock driver: `sim` (default, deterministic virtual time) or `real`.
    #[serde(default)]
    clock: Option<String>,
    /// Optional single-reactor model of logical AIPerf worker placement.
    #[serde(default)]
    virtual_workers: Option<ConfigDryRunVirtualWorkersConfig>,
}

impl ConfigDryRunConfig {
    fn into_wire(self) -> DryRunConfig {
        DryRunConfig {
            ttft_ms: self.ttft_ms,
            itl_ms: self.itl_ms,
            ttft_per_isl_token_ms: self.ttft_per_isl_token_ms,
            ttft_concurrency_quad_ms: self.ttft_concurrency_quad_ms,
            itl_per_osl_token_ms: self.itl_per_osl_token_ms,
            itl_concurrency_lin_ms: self.itl_concurrency_lin_ms,
            ttft_jitter_cv: self.ttft_jitter_cv,
            itl_jitter_cv: self.itl_jitter_cv,
            seed: self.seed,
            latency_model: self.latency_model,
            kv_utilization: self.kv_utilization,
            clock: self.clock,
            virtual_workers: self
                .virtual_workers
                .map(ConfigDryRunVirtualWorkersConfig::into_wire),
        }
    }
}

/// The `virtual_workers` authoring section: the wire
/// [`DryRunVirtualWorkersConfig`] requires `enabled`; authoring defaults it
/// off (an authored block with only placement knobs keeps placement off until
/// `enabled: true`).
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfigDryRunVirtualWorkersConfig {
    /// Enable virtual worker placement (off by default).
    #[serde(default)]
    enabled: bool,
    /// Logical worker count; defaults to the authored runtime worker count.
    #[serde(default)]
    width: Option<usize>,
    /// Contention input: `global` (default) or `worker_local`.
    #[serde(default)]
    contention_scope: Option<String>,
    /// Optional per-worker analytic latency multipliers.
    #[serde(default)]
    profiles: Vec<ConfigDryRunVirtualWorkerProfile>,
}

impl ConfigDryRunVirtualWorkersConfig {
    fn into_wire(self) -> DryRunVirtualWorkersConfig {
        DryRunVirtualWorkersConfig {
            enabled: self.enabled,
            width: self.width,
            contention_scope: self.contention_scope,
            profiles: self
                .profiles
                .into_iter()
                .map(ConfigDryRunVirtualWorkerProfile::into_wire)
                .collect(),
        }
    }
}

/// One virtual worker's analytic latency multipliers: the wire
/// [`DryRunVirtualWorkerProfile`] requires both multipliers; authoring
/// defaults each to 1 (the runtime's no-op multiplier).
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfigDryRunVirtualWorkerProfile {
    /// Zero-based virtual worker index.
    worker: usize,
    /// TTFT multiplier applied after analytic latency calculation (default 1).
    #[serde(default = "one")]
    ttft_multiplier: f64,
    /// ITL multiplier applied after analytic latency calculation (default 1).
    #[serde(default = "one")]
    itl_multiplier: f64,
}

/// The default latency multiplier: no adjustment.
fn one() -> f64 {
    1.0
}

impl ConfigDryRunVirtualWorkerProfile {
    fn into_wire(self) -> DryRunVirtualWorkerProfile {
        DryRunVirtualWorkerProfile {
            worker: self.worker,
            ttft_multiplier: self.ttft_multiplier,
            itl_multiplier: self.itl_multiplier,
        }
    }
}

canonical_options! {
    owner = benchmark;
    options_root = crate::resolve::options;
    decode_surface = crate::resolve::options::option_surface;
    generated_cases(module = crate::resolve::options::generated_cases, feature = "test-util");
    fallible_overlays;

    // The model/models mutex pair: the CLI half is the generated
    // `enforce_group_policies()`, hand-called at the validation gate
    // position in plan construction; the YAML half stays the hand-written
    // exactly-one ensure at the document decode, which also rejects the
    // neither-authored case the pair-only group policy does not cover. The
    // cross-spelling refusal is a deliberate native product decision: Python
    // AIPerf binds all three spellings to one list field and merges them;
    // native requires exactly one.
    group(mutex = (
        model,
        model_names,
        "--model conflicts with --model-names",
        "Config-v2 requires exactly one of benchmark.model or benchmark.models"
    ));

    // The first RootNode-owner section: a present `metadata` section
    // materializes the wire struct's default through the resolved field's
    // `config` slot and applies each authored member.
    section(key = "metadata");

    // The GPU-telemetry section: a present `gpu_telemetry` section
    // materializes the wire `GpuTelemetryConfig` default onto the resolved
    // field's `config` slot, so an empty section (`gpu_telemetry: {}`)
    // yields `enabled = true` through the fold-default member — superseding
    // the hand store's `ConfigEnabled.default_true` grammar byte-identically.
    section(key = "gpu_telemetry");

    // Native logging configuration. The existing frontend CLI declaration is
    // lowered explicitly with the verbosity flags in the profile compiler; no
    // second logging option or execution path is introduced.
    section(key = "logging");

    /// Replay engine (wire `run.cfg.replay_engine`, authored as
    /// `replay_engine` with the camelCase alias `replayEngine`). `trajectory`
    /// is trajectory replay (the agentic replay engine); `graph` is the graph
    /// engine.
    /// Omission remains wire null and resolves per dataset format through
    /// `aiperf_core::config::model::replay_engine::ReplayEngine::resolve_for_run`
    /// (`weka_trace` defaults to trajectory unless a profiling `fixed_schedule`
    /// phase is authored, and `dag_jsonl` under `timing_mode: agentic_replay`
    /// defaults to trajectory; every other run defaults to graph).
    /// The literal `auto` is reserved on both authoring surfaces.
    #[option(
        cli(
            long = "replay-engine",
            help = "Replay engine: trajectory (trajectory replay: each lane enters a recorded session tree at a point in time, primes its history, replays and recycles; the agentic replay engine, default for weka_trace (except when a profiling `fixed_schedule` phase is authored, which resolves to graph) and for dag_jsonl under timing_mode agentic_replay) or graph (the graph engine: the dataset compiled to one graph plan; default for other runs)",
            heading = "Input",
            validate = validate_replay_engine_cli
        ),
        yaml(canonical = "replay_engine"),
        absence = default(default_replay_engine),
        validate = validate_replay_engine,
        auto = forbidden,
        samples(
            cli_valid = ["trajectory", "graph"],
            cli_invalid = ["bogus"],
            yaml_valid = ["trajectory", "graph"],
            yaml_invalid = ["bogus"],
        ),
    )]
    replay_engine: String;

    /// Single all-or-nothing bypass of the scenario safety locks (wire
    /// `run.cfg.unsafe_override`, authored as `unsafe_override` with the
    /// camelCase alias `unsafeOverride`). The CLI flag is a valueless
    /// switch. Absent resolves to `false` (the safety locks stay on).
    #[option(
        cli(
            long = "unsafe-override",
            help = "Bypass the scenario safety locks (single all-or-nothing override)",
            heading = "Advanced",
            shape = "switch"
        ),
        yaml(canonical = "unsafe_override"),
        absence = default(default_unsafe_override),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    unsafe_override: bool;

    /// Agentic scenario name (wire `run.cfg.scenario`, authored as
    /// `scenario`). The declared CLI validator rejects unknown names with the
    /// hand-written message verbatim; the YAML side compiles and carries
    /// unknown names to the wire (the runtime coordinator owns the scenario
    /// locks, and the plan-level timing-mode pass no-ops on them), so the
    /// literal `auto` authors like any other string on both surfaces.
    /// Absent resolves to the wire null (no scenario selected).
    #[option(
        cli(
            long = "scenario",
            help = "Lock all benchmark invariants for a named scenario ('agentx', 'inferencex-agentx-mvp', 'recorded-agent-default' or 'agentperf-v2'); conflicts fail at startup unless --unsafe-override is passed",
            heading = "Input",
            validate = validate_scenario_cli
        ),
        yaml(canonical = "scenario"),
        absence = default(default_scenario),
        validate = accept_any_authored_value,
        auto = literal,
        // Every registered scenario carries cross-field locks
        // (`inferencex-agentx-mvp` and `agentx` pin an agentic-replay dataset,
        // `recorded-agent-default` requires `endpoint.use_server_token_count`,
        // `agentperf-v2` pins an `agentperf_v2` or `dag_jsonl` dataset),
        // and the declaration's YAML grammar sample is deliberately an
        // unregistered name, so a standalone sweep coordinate cannot resolve
        // a valid run: the sweep harness stays excluded, and the
        // accept-anything grammar pin lives in the valid/invalid sample
        // tests.
        generated_tests(sweep = "every registered scenario locks companion fields, so a standalone sweep coordinate cannot resolve; the unknown-name grammar pin lives in the sample tests"),
        samples(
            cli_valid = ["recorded-agent-default"],
            cli_invalid = ["agentic_replay"],
            yaml_valid = ["agentic_replay"],
            yaml_invalid = ["42"],
        ),
    )]
    scenario: String;

    /// Lower bound of the trajectory-start window (wire
    /// `run.cfg.trajectory_start_min_ratio`, authored as
    /// `trajectory_start_min_ratio` with the camelCase alias
    /// `trajectoryStartMinRatio`). The root key is an ordinary generated
    /// leaf; when it is absent the value derives from the phase items'
    /// agreed knob through the declared policy (the hand-written
    /// `merge_phase_knob` three-spelling conflict policy keeps its
    /// decode-time validation point reading the fragment field). The CLI half
    /// constructs the plain-payload direct variant through the generated
    /// `overlays()`. Absent everywhere resolves to the wire null (an absent
    /// pair stays absent; one authored bound implies the other at
    /// materialization).
    #[option(
        cli(long = "trajectory-start-min-ratio", help = "AGENTIC_REPLAY only: lower bound on the random start position within each trajectory, as a fraction of the trace's total turn count", heading = "Input"),
        yaml(canonical = "trajectory_start_min_ratio"),
        absence = grouped(crate::resolve::options::canonical_options::phase::PhaseAgenticKnobs::derive_run_knobs),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            // `0.5` differs from the documented 0.25 default, so the routing
            // proof can observe an effect above an unauthored base; `0.25`
            // would resolve to the value the base already holds.
            cli_valid = ["0.5"],
            cli_invalid = [],
            yaml_valid = ["0.5"],
            yaml_invalid = ["bogus"],
        ),
    )]
    trajectory_start_min_ratio: f64;

    /// Upper bound of the trajectory-start window (wire
    /// `run.cfg.trajectory_start_max_ratio`, authored as
    /// `trajectory_start_max_ratio` with the camelCase alias
    /// `trajectoryStartMaxRatio`). A derived-absence leaf like the lower
    /// bound.
    #[option(
        cli(long = "trajectory-start-max-ratio", help = "AGENTIC_REPLAY only: upper bound on the random start position within each trajectory, as a fraction of the trace's total turn count", heading = "Input"),
        yaml(canonical = "trajectory_start_max_ratio"),
        absence = grouped(crate::resolve::options::canonical_options::phase::PhaseAgenticKnobs::derive_run_knobs),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            // `0.6` differs from the documented 0.75 default (and stays above
            // the lower bound's 0.5 sample), so the routing proof can observe
            // an effect above an unauthored base.
            cli_valid = ["0.6"],
            cli_invalid = [],
            yaml_valid = ["0.5"],
            yaml_invalid = ["bogus"],
        ),
    )]
    trajectory_start_max_ratio: f64;

    /// Start phases at the burst boundaries (wire
    /// `run.cfg.burst_phase_starts`, authored as `burst_phase_starts` with
    /// the camelCase alias `burstPhaseStarts`). The CLI flag is a valueless
    /// switch. A derived-absence leaf like the trajectory bounds (the hand
    /// merge keeps its decode-position conflict policy). Absent everywhere
    /// resolves to the wire null.
    #[option(
        cli(long = "burst-phase-starts", help = "AGENTIC_REPLAY and the AgentPerf v2 loop (either engine): collapse warmup-start and profiling-start dispatches into synchronized bursts instead of spreading them by recorded offsets", heading = "Input", shape = "switch"),
        yaml(canonical = "burst_phase_starts"),
        absence = grouped(crate::resolve::options::canonical_options::phase::PhaseAgenticKnobs::derive_run_knobs),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    burst_phase_starts: bool;

    /// Opt-in finite agentic replay: each selected root runs once at
    /// its recorded turn 0, no drained lane is recycled, and the phase ends
    /// after every selected tree drains. Explicit session/request/duration
    /// cutoffs are refused with finite replay. The CLI flag is a valueless
    /// switch; absent everywhere resolves to the wire null (default off).
    #[option(
        cli(long = "finite-replay", help = "AGENTIC_REPLAY only: run each selected root once at its recorded turn 0 and drain its descendants without recycling lanes; selects at most --concurrency roots, so raise concurrency to cover the dataset", heading = "Input", shape = "switch"),
        yaml(canonical = "finite_replay"),
        absence = grouped(crate::resolve::options::canonical_options::phase::PhaseAgenticKnobs::derive_run_knobs),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    finite_replay: bool;

    /// Ignore recorded trace pacing (wire `run.cfg.ignore_trace_delays`,
    /// authored as `ignore_trace_delays` with the camelCase alias
    /// `ignoreTraceDelays`). The run-level home: the single dataset's
    /// `ignoreTraceDelays` is hoisted here by the Config-v2 normalizer, and
    /// both spellings must agree when a document authors them together. The
    /// CLI flag stays declared on the dataset owner
    /// (`--ignore-trace-delays`), so this leaf is YAML-only. An operation
    /// leaf (`apply = manual`): the hand-written normalizer fold merges the
    /// root and dataset spellings and installs the run-level policy, so the
    /// generated apply validates and decodes only. Absent resolves to
    /// `false` (recorded pacing is preserved).
    #[option(
        yaml(canonical = "ignore_trace_delays", apply = manual),
        absence = default(default_ignore_trace_delays),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    ignore_trace_delays: bool;

    /// Benchmark model name shorthand (wire `run.cfg.models.items`,
    /// authored as `model`). One half of the mutex pair with `models`: the
    /// document decode requires exactly one of the two keys. The CLI flag
    /// packs the single name into the shared `ModelItems` overlay payload.
    /// An operation leaf: the YAML half decodes and validates only
    /// (`apply = manual`) so the hand-written models fold keeps its
    /// validation point reading the fragment field. Absent resolves to
    /// the wire null (the `models` half must author instead).
    ///
    /// `auto` is the reserved discovery spelling on both surfaces, and an
    /// absent model means the same thing: the run has no authored model, so
    /// the planner queries the endpoint's model listing and adopts the single
    /// model it serves. The spelling stays reserved rather than literal so a
    /// run can never benchmark a model named `auto` by accident.
    #[option(
        cli(
            long = "model",
            short = 'm',
            help = "Model name(s) to benchmark; a comma-separated list, repeatable (appends). Omitted or `auto` queries the endpoint's model listing and adopts the single served model",
            heading = "Endpoint",
            field = Vec<String>,
            value_delimiter = ',',
            variant = ModelItems,
            pack = pack_model_names
        ),
        yaml(canonical = "model", apply = manual),
        wire = derived,
        absence = default(default_model),
        validate = accept_any_authored_value,
        auto = literal,
        // `auto` is deliberately absent from the samples: it is a reserved
        // spelling whose meaning is resolved against the endpoint, so the
        // generated sample tests (which compile a profile offline) cannot
        // project it. The e2e suite pins its behavior instead.
        samples(
            cli_valid = ["gpt-4"],
            yaml_valid = ["gpt-4"],
            yaml_invalid = ["1"],
        ),
    )]
    model: String;

    /// Benchmark model list (wire `run.cfg.models`, authored as `models`):
    /// a single name, a name list, or a detailed models struct — the
    /// hand-owned `ConfigModels` untagged union stays the decode type. The
    /// CLI flag collects a comma-delimited name list (the `field =`
    /// override) packed into the same `ModelItems` overlay payload as
    /// `--model`. An operation leaf like `model`, sharing its reserved
    /// `auto` discovery spelling.
    #[option(
        cli(
            long = "model-names",
            help = "Model name(s) to benchmark; a comma-separated list, repeatable (appends) — same list surface as --model, including the `auto` discovery spelling",
            heading = "Endpoint",
            field = Vec<String>,
            value_delimiter = ',',
            variant = ModelItems,
            pack = pack_model_names
        ),
        yaml(canonical = "models", apply = manual),
        wire = derived,
        absence = default(default_model_names),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["gpt-4"],
            cli_invalid = [],
            yaml_valid = ["[\"gpt-4\", \"llama-3\"]"],
            yaml_invalid = ["1"],
        ),
    )]
    model_names: crate::resolve::options::config::shapes::ConfigModels;

    /// Global logging verbosity (wire `run.cfg.logging.level`). YAML accepts
    /// the Python enum case-insensitively and rejects null, non-strings and
    /// unknown members. The frontend CLI declaration remains `--log-level`;
    /// the profile compiler folds it with `--verbose`/`--extra-verbose`/`--vv`
    /// into the one resolved logging overlay above YAML.
    #[option(
        yaml(canonical = "logging.level", deserialize_with = decode_logging_level),
        absence = default(default_logging_level),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["debug", "INFO"],
            yaml_invalid = ["null", "1", "bogus"],
        ),
    )]
    logging_level: aiperf_core::config::logging::LogLevel;

    /// Free-form endpoint hardware description (wire
    /// `run.cfg.metadata.hardware`, authored as `metadata.hardware`). A
    /// member of the `metadata` section: a present section materializes the
    /// wire struct's default and the authored member assigns through the
    /// generated apply; an absent member stays the wire null.
    #[option(
        yaml(canonical = "metadata.hardware"),
        absence = grouped(metadata_section_default),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            yaml_valid = ["h100"],
            yaml_invalid = ["1"],
        ),
    )]
    metadata_hardware: Option<String>;

    /// Endpoint placement relative to recorded tool execution (wire
    /// `run.cfg.metadata.endpoint_placement`, authored as
    /// `metadata.endpoint_placement`). The fold-default member: a present
    /// `metadata` section without the leaf materializes the declared
    /// `"unknown"` default through the generated apply. The declaration owns
    /// this authoring default; an absent section stays the wire null. Wire
    /// validation accepts `co_located`/`remote`/`unknown` and rejects `"local"`.
    #[option(
        yaml(
            canonical = "metadata.endpoint_placement",
            omission_body = "  metadata:\n    hardware: h100\n"
        ),
        absence = default(default_metadata_endpoint_placement),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            yaml_valid = ["remote"],
            yaml_invalid = ["1", "local"],
        ),
    )]
    metadata_endpoint_placement: String;

    /// Network-latency calibration policy (wire `run.cfg.network_latency`,
    /// authored as `network_latency` with the camelCase alias
    /// `networkLatency`). The section decodes through
    /// [`decode_network_latency`]: a closed mapping whose every member
    /// defaults like the oracle's `NetworkLatencyConfig` (`enabled` false,
    /// `ping_interval` the probe default, `mean_ms` none), so an oracle
    /// `exclude_unset` dump such as `{enabled: false}` decodes. An operation leaf (`apply = manual`
    /// + `wire = derived`): a struct-typed leaf's valid-sample expectation
    /// has no scalar `parse`, so the generated YAML tests assert
    /// compile-success only and the hand-written fold in `crate::resolve::options::profile`
    /// keeps the RootNode `config`-slot assignment. Absent materializes the
    /// resolved default (the policy is disabled by default).
    #[option(
        yaml(
            canonical = "network_latency",
            deserialize_with = decode_network_latency,
            apply = manual
        ),
        wire = derived,
        absence = default(default_network_latency),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["{enabled: true, mean_ms: 0.7, ping_interval: 7}", "{enabled: false}"],
            yaml_invalid = ["1", "{enabled: true, bogus: 1}"],
        ),
        converter_authors = "network_latency.enabled",
    )]
    network_latency: NetworkLatencyConfig;

    /// RTT calibration probe flag (optional Boolean value), the CLI half of the
    /// `benchmark.network_latency` registry row: a bare
    /// `--network-latency-automatic` or an explicit true value measures the RTT
    /// at run start and clears a configured fixed mean. An explicit false value
    /// disables calibration without discarding the other configured fields. A
    /// CLI-only operation leaf: the authored Boolean packs into the shared
    /// `NetworkLatency` overlay's `Automatic` variant through the generated
    /// `overlays()`. The four-rule interlock with `--network-latency-mean`
    /// and `--network-latency-ping-interval` (the mutex, the two range rules,
    /// and the requires-automatic gate) stays hand-written in
    /// `crate::resolve::options::profile` at its validation point with its verbatim
    /// messages.
    #[option(
        cli(
            long = "network-latency-automatic",
            help = "Measure the endpoint round-trip time for network-adjusted latency metrics; bare or true clears a fixed mean, false disables calibration and preserves fixed settings",
            heading = "Advanced",
            shape = "optional_value",
            value_parser = crate::resolve::options::config::values::parse_cyclopts_bool,
            variant = NetworkLatency,
            pack = pack_network_latency_automatic,
        ),
        wire = derived,
        absence = default(default_network_latency),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(cli_valid = ["true", "false"], cli_invalid = ["bogus"]),
    )]
    network_latency_automatic: bool;

    /// Fixed mean RTT override in milliseconds (wire
    /// `run.cfg.network_latency.mean_ms` through the `NetworkLatency`
    /// overlay). A CLI-only operation leaf like `network_latency_automatic`;
    /// the non-negativity rule stays in the hand-written interlock.
    #[option(
        cli(
            long = "network-latency-mean",
            help = "Fixed mean round-trip network latency in milliseconds used for network-adjusted latency metrics",
            heading = "Advanced",
            variant = NetworkLatency,
            pack = pack_network_latency_mean,
        ),
        wire = derived,
        absence = default(default_network_latency),
        validate = validate_network_latency_mean,
        auto = forbidden,
        samples(cli_valid = ["0.7", "0"], cli_invalid = ["abc", "-1"]),
    )]
    network_latency_mean: f64;

    /// Probe ping interval in seconds (wire
    /// `run.cfg.network_latency.ping_interval` through the `NetworkLatency`
    /// overlay). A CLI-only operation leaf like `network_latency_automatic`;
    /// the positivity rule and the requires-automatic gate stay in the
    /// hand-written interlock.
    #[option(
        cli(
            long = "network-latency-ping-interval",
            help = "Seconds between RTT calibration probes; requires --network-latency-automatic",
            heading = "Advanced",
            variant = NetworkLatency,
            pack = pack_network_latency_ping_interval,
        ),
        wire = derived,
        absence = default(default_network_latency),
        validate = validate_network_latency_ping_interval,
        auto = forbidden,
        samples(cli_valid = ["7"], cli_invalid = ["abc", "0"]),
    )]
    network_latency_ping_interval: f64;

    /// Content-server sidecar policy (wire `run.cfg.content_server`,
    /// authored as `content_server` with the camelCase alias
    /// `contentServer`). The whole section decodes as one closed
    /// [`ContentServerConfig`] struct whose fields all carry serde defaults
    /// (a present section enables the sidecar unless it says otherwise). An
    /// operation leaf (`apply = manual` + `wire = derived`) like
    /// `network_latency`; the hand-written fold in `crate::resolve::options::profile` keeps the
    /// RootNode `config`-slot assignment and the `contentDir`
    /// absolutization with its verbatim error message ("failed to resolve
    /// contentServer.contentDir …"). Absent stays the wire null: an
    /// unconfigured run owns no content server.
    #[option(
        yaml(
            canonical = "content_server",
            apply = manual
        ),
        wire = derived,
        absence = default(default_content_server),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["{port: 8091}"],
            yaml_invalid = ["1"],
        ),
    )]
    content_server: content_server::CanonicalContentServerYaml;

    /// Content-server sidecar switch (the CLI half of the
    /// `benchmark.content_server` registry row): `--content-server` enables
    /// the run-owned content server. Fold-constructor primary: any presence
    /// among the switch, the `--no-content-server` negation, and the four
    /// `--content-server-*` knobs runs `content_server_cli_overlays`, which
    /// reproduces the hand-written overlay set (the disable, the any-knob
    /// enablement implication, and the host/port/max-tracked-records
    /// projections). The two negation mutex ensures and the dir knob's
    /// absolutization stay hand-written in `crate::resolve::options::profile` (see the block
    /// header).
    #[option(
        cli(
            long = "content-server",
            help = "Enable the run-owned content server that publishes generated media files over HTTP for the endpoint to fetch",
            heading = "Input",
            shape = "switch",
            construct = content_server_cli_overlays,
        ),
        absence = grouped(content_server_cli_overlays),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(),
    )]
    content_server_enabled: bool;

    /// Explicit content-server disable. Fold-constructor member of
    /// `content_server_enabled`: the constructor reads the flag and authors
    /// the `Enabled(false)` overlay; the two mutex ensures against the
    /// affirm switch and the knobs stay hand-written in `crate::resolve::options::profile`
    /// with their verbatim messages (the macro's clap-level `negation`
    /// grammar would replace them with a parse-time conflict).
    #[option(
        cli(long = "no-content-server", help = "Disable the run-owned content server", heading = "Input", shape = "switch"),
        cli_fold = content_server_enabled,
        absence = grouped(content_server_cli_overlays),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(),
    )]
    no_content_server: bool;

    /// Existing media directory for the content server. Fold-constructor
    /// member of `content_server_enabled`: the constructor reads the knob
    /// only for the enablement implication — the `Dir` overlay's fallible
    /// absolutization ("failed to resolve --content-server-dir …") stays
    /// hand-written in `crate::resolve::options::profile` and reads this fragment field.
    #[option(
        cli(long = "content-server-dir", help = "Existing directory of media files to publish; setting it activates file publishing", heading = "Input"),
        cli_fold = content_server_enabled,
        absence = grouped(content_server_cli_overlays),
        validate = accept_any_authored_value,
        auto = literal,
        samples(cli_valid = ["/tmp/media"], cli_invalid = []),
    )]
    content_server_dir: std::path::PathBuf;

    /// Content-server bind interface, loopback (`127.0.0.1`) by default
    /// (also the host embedded in generated media URLs). Fold-constructor member of `content_server_enabled` (see
    /// `no_content_server`).
    #[option(
        cli(long = "content-server-host", help = "Interface to bind (loopback by default); also the host embedded in generated media URLs, so set an address a remote inference server can reach", heading = "Input"),
        cli_fold = content_server_enabled,
        absence = grouped(content_server_cli_overlays),
        validate = accept_any_authored_value,
        auto = literal,
        samples(cli_valid = ["127.0.0.1"], cli_invalid = []),
    )]
    content_server_host: String;

    /// Content-server listener port. Fold-constructor member of
    /// `content_server_enabled` (see `no_content_server`).
    #[option(
        cli(long = "content-server-port", help = "Listener port for the content server", heading = "Input"),
        cli_fold = content_server_enabled,
        absence = grouped(content_server_cli_overlays),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(cli_valid = ["8091"], cli_invalid = ["abc"]),
    )]
    content_server_port: u16;

    /// Recent completed transfers the content server retains in memory.
    /// Fold-constructor member of `content_server_enabled` (see
    /// `no_content_server`).
    #[option(
        cli(long = "content-server-max-tracked-records", help = "Recent completed transfers retained in memory", heading = "Input"),
        cli_fold = content_server_enabled,
        absence = grouped(content_server_cli_overlays),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(cli_valid = ["5000"], cli_invalid = ["abc"]),
    )]
    content_server_max_tracked_records: usize;

    // The detect wave: the tokenizer group, the benchmark-level
    // transport pair, and the GPU-telemetry fold-default member migrate. The
    // tokenizer group is a YAML whole-struct operation leaf (`tokenizer`) plus
    // four CLI-only leaves; the hand CLI auto fold is preserved
    // byte-identically inside `pack_tokenizer_name`. The benchmark-level
    // transport is a YAML whole-struct operation leaf plus a validated CLI
    // leaf whose pack is validator-gated to `Transport::Http`. The
    // GPU-telemetry `enabled` member is the section's fold-default member;
    // the `--no-gpu-telemetry` switch is pack-on-switch (its pack yields
    // `Explicit(false)`), while `--gpu-telemetry` and its endpoint-URL-list
    // classifier stay hand-owned.

    /// Tokenizer configuration (wire `run.cfg.tokenizer`, authored as
    /// `benchmark.tokenizer`). A YAML whole-struct operation leaf decoding
    /// through [`ConfigTokenizer`] (the strict wire type requires the
    /// materialized values; the authoring grammar defaults them). The
    /// per-field replacement fold in `crate::resolve::options::profile` routes every authored
    /// field into the `PartialTokenizer` authored slots (never the typed
    /// config slot), so `tokenizer.name: auto` fires detection with evidence,
    /// consistent with the CLI token.
    #[option(
        yaml(canonical = "tokenizer", apply = manual),
        wire = derived,
        absence = default(crate::resolve::options::canonical_plan::default_tokenizer),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["{name: gpt2}"],
            yaml_invalid = ["42"],
        ),
        converter_authors = "tokenizer.",
    )]
    tokenizer: ConfigTokenizer;

    /// Tokenizer name (wire `run.cfg.tokenizer.name`, authored as
    /// `--tokenizer`). The pack owns the exact hand mapping into
    /// `AuthoredValue<Option<String>>`: the `auto` token authors provenance
    /// `Auto`, every other value wraps `Some(value)` in `Explicit`.
    #[option(
        cli(long = "tokenizer", help = "HuggingFace tokenizer identifier, local path, or `builtin` for token counting in prompts and responses (defaults to the primary model name; `auto` forces that derivation; a placeholder-looking model name keeps `builtin` with a warning)", heading = "Endpoint", pack = pack_tokenizer_name),
        wire = derived,
        absence = default(crate::resolve::options::canonical_plan::default_tokenizer),
        validate = accept_any_authored_value,
        auto = detect("tokenizer_name"),
        samples(cli_valid = ["gpt2"], cli_invalid = []),
    )]
    tokenizer_name: String;

    /// Tokenizer revision (wire `run.cfg.tokenizer.revision`, authored as
    /// `--tokenizer-revision`). A plain `String` payload; the CLI validator
    /// owns the verbatim non-empty rejection.
    #[option(
        cli(
            long = "tokenizer-revision",
            help = "Tokenizer version to load from HuggingFace Hub: a branch, tag, or full commit hash [default: main]",
            heading = "Endpoint",
            validate = validate_tokenizer_cli
        ),
        wire = derived,
        absence = default(crate::resolve::options::canonical_plan::default_tokenizer),
        validate = accept_any_authored_value,
        auto = literal,
        samples(cli_valid = ["main"], cli_invalid = [""]),
    )]
    tokenizer_revision: String;

    /// Trust-remote-code toggle (wire `run.cfg.tokenizer.trust_remote_code`,
    /// authored as `--tokenizer-trust-remote-code`). A pack-on-switch
    /// boolean: the switch authors `true`.
    #[option(
        cli(long = "tokenizer-trust-remote-code", help = "Allow execution of custom code from HuggingFace Hub tokenizer repositories; only enable for trusted repositories", heading = "Endpoint", shape = "switch"),
        wire = derived,
        absence = default(crate::resolve::options::canonical_plan::default_tokenizer),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(),
    )]
    tokenizer_trust_remote_code: bool;

    /// Chat-template toggle (wire `run.cfg.tokenizer.apply_chat_template`,
    /// authored as `--apply-chat-template`). A pack-on-switch boolean: the
    /// switch authors `true`.
    #[option(
        cli(
            long = "apply-chat-template",
            help = "Apply the tokenizer's chat template when counting input tokens",
            heading = "Endpoint",
            shape = "switch",
            variant = TokenizerApplyChatTemplate
        ),
        wire = derived,
        absence = default(crate::resolve::options::canonical_plan::default_tokenizer),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(),
    )]
    apply_chat_template: bool;

    /// Benchmark-level transport selection (wire `run.config.transport`,
    /// authored as `benchmark.transport`). A YAML whole-struct operation
    /// leaf decoding through [`ConfigTransport`] (the strict wire type's
    /// dry-run virtual-workers members require resolved values; the
    /// authoring grammar defaults them). The hand fold owns the dryRun
    /// contradiction and the `endpoint.transport` consistency check.
    #[option(
        yaml(canonical = "transport", apply = manual),
        wire = derived,
        absence = default(default_benchmark_transport),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["{type: http}"],
            yaml_invalid = ["42"],
        ),
    )]
    transport: ConfigTransport;

    /// Benchmark-level transport selection CLI half (`--transport`, with the
    /// `--transport-type` visible alias). The CLI validator accepts the two
    /// flag-authored transports, tolerating case and `-`/`_` spelling the way
    /// the base's registry enum does, and points gRPC users to Config v2. The
    /// pack is validator-gated, so it always yields one of those two
    /// transports.
    #[option(
        cli(
            long = "transport",
            help = "Transport protocol for API requests (`http` or `sagemaker`); when no transport is authored, a `grpc://`/`grpcs://`/`ws://`/`wss://` endpoint URL selects gRPC/WebSocket (docs/rust/tutorials/grpc-transport.md)",
            heading = "Endpoint",
            visible_aliases = ["transport-type"],
            validate = validate_transport_cli,
            variant = Transport,
            pack = pack_transport
        ),
        wire = derived,
        absence = default(default_benchmark_transport),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(cli_valid = ["http", "sagemaker", "HTTP", "SageMaker"], cli_invalid = ["grpc"]),
    )]
    transport_cli: String;

    /// GPU-telemetry collection toggle (wire
    /// `run.cfg.gpu_telemetry.enabled`, authored as
    /// `benchmark.gpu_telemetry.enabled`). The `gpu_telemetry` section's
    /// fold-default member: an empty section yields `enabled = true`,
    /// superseding `ConfigEnabled.default_true` byte-identically. The CLI
    /// side is the `--no-gpu-telemetry` pack-on-switch below.
    #[option(
        yaml(
            canonical = "gpu_telemetry.enabled",
            omission_body = "  gpu_telemetry: {}\n"
        ),
        absence = default(default_gpu_telemetry_enabled),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
        converter_authors = "gpu_telemetry.enabled",
    )]
    gpu_telemetry_enabled: bool;

    /// GPU-telemetry DCGM endpoint URLs (wire `run.cfg.gpu_telemetry.urls`,
    /// authored as `gpu_telemetry.urls`; the oracle's
    /// `GpuTelemetryConfig.urls`). The section is preserve-unknown in the
    /// CRD, so admission already retains the key — the decoder must accept
    /// it. YAML-only: the CLI surface is `--gpu-telemetry`. The engine owns
    /// the local-collector/URL conflict rejection
    /// (`gpu_telemetry.urls is not supported by the "pynvml" collector`).
    #[option(
        yaml(canonical = "gpu_telemetry.urls"),
        absence = default(default_gpu_telemetry_urls),
        validate = accept_any_authored_value,
        auto = literal,
        // A list-valued sweep coordinate stringifies into the artifact
        // directory label, which the static sweep's safe-path-component
        // validation rejects for URL values (the `/` characters split the
        // component): no safe sweep spelling exists for this option.
        generated_tests(sweep = "a list-valued coordinate's artifact-directory label carries the URL's path separators and fails the sweep's safe-path validation; no safe sweep spelling exists for this option"),
        samples(
            yaml_valid = ["[\"http://localhost:9400/metrics\"]"],
            yaml_invalid = ["42"],
        ),
    )]
    gpu_telemetry_urls: Vec<String>;

    /// GPU-telemetry collector backend id (wire
    /// `run.cfg.gpu_telemetry.collector`, authored as
    /// `gpu_telemetry.collector`; the oracle's `GpuTelemetryConfig.collector`
    /// plugin id).
    #[option(
        yaml(
            canonical = "gpu_telemetry.collector",
            deserialize_with = aiperf_core::config::model::normalized_enum::deserialize_normalized_string
        ),
        absence = default(default_gpu_telemetry_collector),
        validate = validate_gpu_telemetry_collector,
        auto = forbidden,
        samples(
            yaml_valid = ["dcgm"],
            yaml_invalid = ["bogus"],
        ),
    )]
    gpu_telemetry_collector: String;

    /// GPU-telemetry reporting mode (wire `run.cfg.gpu_telemetry.mode`,
    /// authored as `gpu_telemetry.mode`; the oracle's
    /// `GPUTelemetryMode` enum).
    #[option(
        yaml(
            canonical = "gpu_telemetry.mode",
            deserialize_with = aiperf_core::config::model::normalized_enum::deserialize_normalized_string
        ),
        absence = default(default_gpu_telemetry_mode),
        validate = validate_gpu_telemetry_mode,
        auto = forbidden,
        samples(
            yaml_valid = ["realtime_dashboard"],
            yaml_invalid = ["bogus"],
        ),
    )]
    gpu_telemetry_mode: String;

    /// Custom-metrics CSV path (wire `run.cfg.gpu_telemetry.metrics_file`,
    /// authored as `gpu_telemetry.metrics_file` / `metricsFile`; the
    /// oracle's `GpuTelemetryConfig.metrics_file`).
    #[option(
        yaml(canonical = "gpu_telemetry.metrics_file"),
        absence = default(default_gpu_telemetry_metrics_file),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            yaml_valid = ["metrics.csv"],
            yaml_invalid = ["1"],
        ),
    )]
    gpu_telemetry_metrics_file: Option<String>;

    /// GPU-telemetry disable switch (`--no-gpu-telemetry`, projecting the
    /// `GpuTelemetryEnabled` overlay). Pack-on-switch: the pack ignores the
    /// switch payload and authors `Explicit(false)`. The hand-owned
    /// `--gpu-telemetry` endpoint-URL-list classifier and the neg-mutex
    /// ensure stay in `crate::resolve::options::profile`.
    #[option(
        cli(
            long = "no-gpu-telemetry",
            help = "Disable GPU telemetry collection entirely",
            heading = "Telemetry",
            shape = "switch",
            variant = GpuTelemetryEnabled,
            pack = pack_no_gpu_telemetry
        ),
        wire = derived,
        absence = default(crate::resolve::options::canonical_plan::default_gpu_telemetry),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(),
    )]
    no_gpu_telemetry: bool;

    /// GPU telemetry sources (wire `run.cfg.gpu_telemetry` through the
    /// `GpuTelemetry` operation). A CLI-only parsing-contract option:
    /// `gpu_telemetry_cli_overlays` classifies each value as a DCGM endpoint
    /// URL, a local collector (`pynvml`/`amdsmi`), `dashboard`, or a `.csv`
    /// metrics file, and refuses it beside `--no-gpu-telemetry`. A bare
    /// `--gpu-telemetry` (no values) only enables collection, keeping the
    /// default or `--config`-authored sources.
    #[option(
        cli(
            long = "gpu-telemetry",
            help = "Collect GPU telemetry; values are DCGM endpoint URLs, a local collector (`pynvml`, `amdsmi`), `dashboard`, or a `.csv` metrics file. With no value, enable collection from the default DCGM endpoints, or from the sources a --config file sets",
            heading = "Telemetry",
            num_args = 0..,
            construct = gpu_telemetry_cli_overlays,
        ),
        path = "benchmark.gpu_telemetry",
        wire = derived,
        absence = default(default_cli_gpu_telemetry),
        validate = accept_any_authored_value,
        auto = literal,
        samples(cli_valid = ["pynvml"], cli_invalid = []),
    )]
    gpu_telemetry: Option<Vec<String>>;

    /// AGENTIC_REPLAY idle-gap cap (wire
    /// `run.cfg.system_idle_gap_cap_seconds`). A CLI-only plain option: its
    /// generated `BenchmarkOp` assigns the CLI slot. The per-phase spelling
    /// derives the run-level value through the declared policy.
    #[option(
        cli(
            long = "system-idle-gap-cap-seconds",
            help = "AGENTIC_REPLAY only: maximum time in seconds the replay may remain globally idle while future requests are scheduled",
            heading = "Input",
        ),
        absence = grouped(crate::resolve::options::canonical_options::phase::PhaseAgenticKnobs::derive_run_knobs),
        validate = validate_system_idle_gap_cap_seconds,
        auto = forbidden,
        samples(cli_valid = ["30", "0"], cli_invalid = ["abc", "-1"]),
    )]
    system_idle_gap_cap_seconds: f64;

    /// InferenceX's diagnostic AgentX policy (wire `run.cfg.agentx_fast`).
    /// A CLI-only plain option: its generated `BenchmarkOp` assigns the CLI
    /// slot.
    #[option(
        cli(
            long = "agentx-fast",
            help = "Use InferenceX's diagnostic AgentX policy: one cache-pressure warmup request per active lane and a 1,200-second profiling window",
            heading = "Advanced",
            shape = "switch",
        ),
        absence = default(default_agentx_fast),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(),
    )]
    agentx_fast: bool;

    /// Model selection policy (wire `run.cfg.models.strategy` through the
    /// `ModelStrategy` operation). A CLI-only parsing-contract option:
    /// `model_strategy_cli_overlays` maps the token and refuses any other.
    #[option(
        cli(
            long = "model-selection-strategy",
            help = "Policy for assigning a model to each prompt when multiple models are specified: round_robin, random, or weighted",
            heading = "Endpoint",
            construct = model_strategy_cli_overlays,
        ),
        wire = derived,
        absence = default(default_model_selection_strategy),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(cli_valid = ["random"], cli_invalid = ["fastest"]),
    )]
    model_selection_strategy: String;
}

/// Pack for `--tokenizer`: the exact hand mapping into
/// `AuthoredValue<Option<String>>` — the `auto` token authors provenance
/// `Auto`, every other value wraps `Some(value)` in `Explicit`. Preserved
/// byte-identically from the base CLI auto fold.
fn pack_tokenizer_name(value: String) -> AuthoredValue<Option<String>> {
    if value == "auto" {
        AuthoredValue::Auto
    } else {
        AuthoredValue::Explicit(Some(value))
    }
}

/// Per-option domain of the fixed RTT, shared by declaration validation and
/// the ordered validation pass. The finite conjunct closes the `>= 0.0`
/// acceptance of `+inf` (the wire requires finite numbers at serialization).
pub fn validate_network_latency_mean(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite() && *value >= 0.0,
        "--network-latency-mean must be finite and non-negative"
    );
    Ok(())
}

/// Per-option domain of the RTT calibration interval. The finite conjunct
/// closes the `> 0.0` acceptance of `+inf`.
pub fn validate_network_latency_ping_interval(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite() && *value > 0.0,
        "--network-latency-ping-interval must be finite and positive"
    );
    Ok(())
}

/// Per-option domain of the replay's system-wide idle-gap cap. The finite
/// conjunct closes the `>= 0.0` acceptance of `+inf`.
pub fn validate_system_idle_gap_cap_seconds(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite() && *value >= 0.0,
        "--system-idle-gap-cap-seconds must be non-negative"
    );
    Ok(())
}

/// Canonical validator for `--tokenizer-revision`: the revision must not be
/// empty (whitespace-only included), matching the base's verbatim message.
fn validate_tokenizer_cli(value: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        !value.trim().is_empty(),
        "--tokenizer-revision must not be empty"
    );
    Ok(())
}

/// Oracle-compatible normalization of a `--transport` value.
///
/// The base selects the transport through a registry-built
/// `ExtensibleStrEnum`, whose lookup lowercases the value and maps `-` to `_`
/// before matching (`_normalize_name`, pinned ai-dynamo/aiperf @ ea6756d1).
/// So `HTTP` and `SageMaker` select the same transports as their lowercase
/// spellings. [`normalize_ident`] is the repository's single owner of
/// that rule. The value set is unchanged; only the spelling tolerance is.
fn normalize_transport_cli(value: &str) -> String {
    normalize_ident(value)
}

/// Canonical validator for `--transport`: the shipped benchmark-level
/// transport selections are `http` and `sagemaker` (the SageMaker Runtime
/// overlay, normally derived from `--sagemaker-endpoint-name` rather than
/// set here). Spelling is normalized the way the base's registry enum does,
/// so case variants are accepted; the accepted set is exactly the base's.
fn validate_transport_cli(value: &str) -> anyhow::Result<()> {
    let normalized = normalize_transport_cli(value);
    anyhow::ensure!(
        normalized == "http" || normalized == "sagemaker",
        "--transport must be http or sagemaker; for gRPC use aiperf profile --config <file.yaml> with benchmark.transport.type: grpc and a grpc:// or grpcs:// endpoint URL, or pass that URL with no --transport and the scheme selects it; see docs/rust/tutorials/grpc-transport.md"
    );
    Ok(())
}

/// Pack for `--transport`: the CLI validator gates the value to the shipped
/// pair, so the pack maps the normalized spelling onto the matching
/// transport. Normalization must match the validator's, or an accepted case
/// variant would silently pack as HTTP.
fn pack_transport(value: String) -> AuthoredValue<Transport> {
    AuthoredValue::Explicit(match normalize_transport_cli(&value).as_str() {
        "sagemaker" => Transport::SageMaker,
        _ => Transport::Http,
    })
}

/// Pack for `--no-gpu-telemetry`: the switch's presence means "disable", so
/// the pack ignores the switch payload and authors `Explicit(false)`.
fn pack_no_gpu_telemetry(_: bool) -> AuthoredValue<bool> {
    AuthoredValue::Explicit(false)
}

/// Canonical default owner for the benchmark-level transport: absent
/// (native keeps transport selection unset unless authored or dry-run).
/// Shared by the `transport` and `transport_cli` leaves; referenced only by
/// the generated omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_benchmark_transport() -> Option<Transport> {
    None
}

/// Canonical default owner for the GPU-telemetry fold-default member:
/// `enabled = true` (an empty `gpu_telemetry` section enables collection,
/// matching `ConfigEnabled.default_true`). Production — the generated
/// fold-default apply calls it.
pub(crate) fn default_gpu_telemetry_enabled() -> bool {
    true
}

/// Canonical default owner for the GPU-telemetry URL list: no authored
/// endpoints. Must equal the resolved model's default
/// (`aiperf_core::config::model::telemetry`). Production — the generated
/// section apply fills an omitted leaf from it in a present section.
pub(crate) fn default_gpu_telemetry_urls() -> Vec<String> {
    Vec::new()
}

/// Canonical default owner for the GPU-telemetry collector id: `"dcgm"`.
/// Must equal the resolved model's default
/// (`aiperf_core::config::model::telemetry`). Production — the generated
/// section apply fills an omitted leaf from it in a present section.
pub(crate) fn default_gpu_telemetry_collector() -> String {
    "dcgm".to_owned()
}

/// Canonical default owner for the GPU-telemetry reporting mode:
/// `"summary"`. Must equal the resolved model's default
/// (`aiperf_core::config::model::telemetry`). Production — the generated
/// section apply fills an omitted leaf from it in a present section.
pub(crate) fn default_gpu_telemetry_mode() -> String {
    "summary".to_owned()
}

/// Canonical default owner for the GPU-telemetry custom-metrics CSV path:
/// none. Must equal the resolved model's default
/// (`aiperf_core::config::model::telemetry`). Production — the generated
/// section apply fills an omitted leaf from it in a present section.
pub(crate) fn default_gpu_telemetry_metrics_file() -> Option<String> {
    None
}

/// The oracle's `GPUTelemetryCollectorType` plugin ids the native runtime
/// implements; the wording mirrors the execution-input rejection
/// (`aiperf_workloads::input::execution_input`).
fn validate_gpu_telemetry_collector(value: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        matches!(value, "dcgm" | "pynvml" | "amdsmi"),
        "gpu_telemetry.collector {value:?} is not supported (the native runtime implements \"dcgm\", \"pynvml\", and \"amdsmi\")"
    );
    Ok(())
}

/// The oracle's `GPUTelemetryMode` value set; the wording mirrors the
/// execution-input rejection (`aiperf_workloads::input::execution_input`).
fn validate_gpu_telemetry_mode(value: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        matches!(value, "summary" | "realtime_dashboard"),
        "gpu_telemetry.mode {value:?} is unsupported (the native runtime implements \"summary\" and \"realtime_dashboard\")"
    );
    Ok(())
}

/// Canonical default owner for the replay engine profile: no profile
/// selected. Must equal the resolved model's materialized value for an
/// unauthored `replay_engine` (the wire null, cross-referenced on the field
/// in `aiperf_workloads::resolve::options::canonical_plan`). Referenced only by the generated
/// omission test — the materialized default owns the value.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_replay_engine() -> Option<String> {
    None
}

/// Canonical default owner for the unsafe override: the scenario safety
/// locks stay on. Must equal the resolved model's materialized value for an
/// unauthored `unsafe_override` (`false`, cross-referenced on the field in
/// `aiperf_workloads::resolve::options::canonical_plan`). Referenced only by the generated
/// omission test — the materialized default owns the value.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_unsafe_override() -> bool {
    false
}

/// Canonical default owner for the run-level `ignore_trace_delays` policy:
/// recorded pacing is preserved. Must equal the resolved model's materialized
/// value for an unauthored `ignore_trace_delays` (`false`, cross-referenced on
/// the field in `aiperf_workloads::resolve::options::canonical_plan`). Referenced only by
/// the generated omission test — the materialized default owns the value.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_ignore_trace_delays() -> bool {
    false
}

/// Canonical default owner for `--agentx-fast`: unset (the wire null; the
/// policy is off). Referenced only by the generated omission test.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_agentx_fast() -> Option<bool> {
    None
}

/// Canonical default owner for the scenario name: no scenario selected. Must
/// equal the resolved model's materialized value for an unauthored
/// `scenario` (the wire null from `resolve_optional`, cross-referenced on
/// the field in `aiperf_workloads::resolve::options::canonical_plan`). Referenced only by the
/// generated omission test — the materialized default owns the value.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_scenario() -> Option<String> {
    None
}

/// Canonical default owner for the model name: absent (the `models` half of
/// the mutex pair must author instead, or compilation fails the exactly-one
/// ensure). Referenced only by the generated omission test — a derived-wire
/// leaf has no wire field of its own.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_model() -> Option<String> {
    None
}

/// Canonical default owner for the model list: absent (see
/// [`default_model`]). Referenced only by the generated omission test.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_model_names() -> Option<crate::resolve::options::config::shapes::ConfigModels>
{
    None
}

/// Descriptor record of the `metadata` section's wire-struct default owner:
/// a present section materializes `Default::default()` through the resolved
/// field's `config` slot, and the `hardware` member's grouped absence policy
/// names this function. The descriptor stores the name only; generated code
/// never calls it.
pub(crate) fn metadata_section_default() -> aiperf_core::config::model::config::Metadata {
    aiperf_core::config::model::config::Metadata::default()
}

/// Canonical default owner for `metadata.endpoint_placement`: `"unknown"`.
/// The declaration owns the authoring contract, agreeing
/// with the wire `Metadata` serde default
/// (`aiperf_core::config::model::config`). The generated fold-default apply
/// calls it whenever a present `metadata` section omits the leaf.
pub(crate) fn default_metadata_endpoint_placement() -> String {
    "unknown".to_owned()
}

/// The `--model`/`--model-names` overlay pack: the name list becomes the
/// `ModelItems` payload, exactly the hand-written arm's construction. The
/// oracle's list parser trims every comma-split entry,
/// so entries trim here, `--model-names` included.
fn pack_model_names(names: Vec<String>) -> Vec<ModelItem> {
    names
        .into_iter()
        .map(|name| ModelItem {
            name: name.trim().to_owned(),
            weight: None,
            ..Default::default()
        })
        .collect()
}

/// The reserved model spelling that asks the endpoint what it serves.
///
/// Owned here because the option declarations below are what reserve it. It is
/// resolved against the endpoint's model listing by `resolve_discovered_model`
/// on the surfaces that can query an endpoint; every other surface refuses it
/// rather than benchmarking a model literally named `auto`.
pub const RESERVED_AUTO_MODEL: &str = "auto";

/// Canonical validator for the replay engine profile: the reserved `auto`
/// spelling first (so its rejection names the reservation, not the closed
/// set), then the closed set, at the canonical key.
fn validate_replay_engine(value: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        value != "auto",
        "benchmark.replay_engine does not support automatic detection"
    );
    anyhow::ensure!(
        matches!(value, "trajectory" | "graph"),
        "benchmark.replay_engine must be one of: trajectory, graph"
    );
    Ok(())
}

/// CLI-side validator for the replay engine profile: the same rules, naming
/// the flag. The hand-written closed-set message ("--replay-engine must be
/// one of: trajectory, graph") is preserved verbatim.
fn validate_replay_engine_cli(value: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        value != "auto",
        "--replay-engine does not support automatic detection"
    );
    anyhow::ensure!(
        matches!(value, "trajectory" | "graph"),
        "--replay-engine must be one of: trajectory, graph"
    );
    Ok(())
}

/// CLI-side validator for the scenario name: the catalog lookup, naming the
/// flag. The hand-written message ("--scenario names an unknown scenario
/// ...") is preserved verbatim. The YAML side deliberately carries no such
/// validator: unknown names compile and carry to the wire — the runtime
/// coordinator owns the scenario locks.
fn validate_scenario_cli(value: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        crate::agentx::scenario::get_scenario(value).is_some(),
        "--scenario names an unknown scenario {value:?}"
    );
    Ok(())
}

/// Shared canonical validator for options whose authored grammar carries no
/// constraint beyond each surface's own type decode: every value of the
/// declared type is accepted as authored.
fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
    Ok(())
}

/// Canonical default owner for native logging verbosity.
pub(crate) fn default_logging_level() -> aiperf_core::config::logging::LogLevel {
    aiperf_core::config::logging::LogLevel::Info
}

/// An omitted logging level takes its default; an explicit null is not a level.
fn decode_logging_level<'de, D>(
    deserializer: D,
) -> Result<Option<aiperf_core::config::logging::LogLevel>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    <aiperf_core::config::logging::LogLevel as serde::Deserialize>::deserialize(deserializer)
        .map(Some)
}

/// Resolved-absence expectation for the network-latency operation leaves:
/// an unconfigured run materializes the default policy (disabled, no fixed
/// mean, a one-second ping interval).
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_network_latency() -> NetworkLatencyConfig {
    NetworkLatencyConfig::default()
}

/// Config-v2 authoring shape of `network_latency`: the oracle defaults every
/// member, so an authored section names only what it overrides. The wire
/// [`NetworkLatencyConfig`] stays strict.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfigNetworkLatency {
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default, alias = "meanMs")]
    mean_ms: Option<f64>,
    #[serde(default, alias = "pingInterval")]
    ping_interval: Option<f64>,
}

/// Decode an authored `network_latency` section, filling each omitted
/// member from the wire default (`NetworkLatencyConfig::default`).
fn decode_network_latency<'de, D>(deserializer: D) -> Result<Option<NetworkLatencyConfig>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let authored = <Option<ConfigNetworkLatency> as serde::Deserialize>::deserialize(deserializer)?;
    authored
        .map(|authored| {
            let defaults = NetworkLatencyConfig::default();
            let policy = NetworkLatencyConfig {
                enabled: authored.enabled.unwrap_or(defaults.enabled),
                mean_ms: authored.mean_ms.or(defaults.mean_ms),
                ping_interval: authored.ping_interval.unwrap_or(defaults.ping_interval),
            };
            validate_network_latency_ping_interval(&policy.ping_interval)
                .map_err(serde::de::Error::custom)?;
            if let Some(mean) = policy.mean_ms {
                validate_network_latency_mean(&mean).map_err(serde::de::Error::custom)?;
            }
            Ok(policy)
        })
        .transpose()
}

/// Resolved-absence expectation for the content-server operation leaves: an
/// unconfigured run owns no content server, so the wire slot stays null.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_content_server() -> Option<ContentServerConfig> {
    None
}

/// Packs the authored `--network-latency-automatic` Boolean into the shared
/// network-latency overlay's automatic-calibration arm.
fn pack_network_latency_automatic(automatic: bool) -> NetworkLatencyOverlay {
    NetworkLatencyOverlay::Automatic(automatic)
}

/// Packs the authored `--network-latency-mean` value into the shared
/// network-latency overlay's fixed-mean arm.
fn pack_network_latency_mean(mean_ms: f64) -> NetworkLatencyOverlay {
    NetworkLatencyOverlay::MeanMs(mean_ms)
}

/// Packs the authored `--network-latency-ping-interval` value into the
/// shared network-latency overlay's ping-interval arm.
fn pack_network_latency_ping_interval(ping_interval: f64) -> NetworkLatencyOverlay {
    NetworkLatencyOverlay::PingInterval(ping_interval)
}

/// Fold constructor for the content-server CLI family: reproduces the
/// hand-written overlay set from the authored fragment fields.
///
/// The `--no-content-server` negation authors the disable; otherwise the
/// affirm switch or any knob authors the enable (the any-knob enablement
/// implication matches the `--server-metrics <urls>` convention). The
/// host/port/max-tracked-records knobs then project onto their overlay arms.
/// `--content-server-dir` is read only for the enablement implication: its
/// `Dir` overlay's fallible absolutization ("failed to resolve
/// --content-server-dir …") stays hand-written in `crate::resolve::options::profile`, as do
/// the two negation mutex ensures.
/// `--model-selection-strategy` constructor: `round_robin`, `random`, or
/// `weighted`.
fn model_strategy_cli_overlays(
    args: &CanonicalBenchmarkArgs,
) -> anyhow::Result<Vec<CanonicalOverlay>> {
    let Some(strategy) = args.model_selection_strategy.as_deref() else {
        return Ok(Vec::new());
    };
    let strategy = match aiperf_core::registry::registry_id::normalize_ident(strategy).as_str() {
        "round_robin" => aiperf_core::config::model::models::ModelStrategy::RoundRobin,
        "random" => aiperf_core::config::model::models::ModelStrategy::Random,
        "weighted" => aiperf_core::config::model::models::ModelStrategy::Weighted,
        _ => anyhow::bail!("--model-selection-strategy must be round_robin, random, or weighted"),
    };
    Ok(vec![CanonicalOverlay::ModelStrategy(strategy)])
}

/// Canonical default owner for `--model-selection-strategy`: unset (the
/// plan's round-robin default applies). Referenced only by the generated
/// omission test.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_model_selection_strategy() -> Option<String> {
    None
}

/// `--gpu-telemetry` constructor: the GPU-telemetry source classifier,
/// refused beside `--no-gpu-telemetry`.
fn gpu_telemetry_cli_overlays(
    args: &CanonicalBenchmarkArgs,
) -> anyhow::Result<Vec<CanonicalOverlay>> {
    anyhow::ensure!(
        !args.no_gpu_telemetry,
        "Cannot use both --no-gpu-telemetry and --gpu-telemetry together. Use only one or the other."
    );
    // A bare `--gpu-telemetry` is the oracle's `{"enabled": True}`: it turns
    // collection on and authors no source, so a `--config` section's collector,
    // URLs, mode and metrics file stand, and a CLI-only run uses the default
    // DCGM endpoints.
    if args.gpu_telemetry.as_ref().is_some_and(Vec::is_empty) {
        return Ok(vec![CanonicalOverlay::GpuTelemetryEnabled(
            AuthoredValue::Explicit(true),
        )]);
    }
    Ok(
        crate::resolve::options::config::values::gpu_telemetry_from_args(&args.gpu_telemetry)?
            .map(CanonicalOverlay::GpuTelemetry)
            .into_iter()
            .collect(),
    )
}

/// Canonical default owner for `--gpu-telemetry`: no CLI source. Referenced
/// only by the generated omission test.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_cli_gpu_telemetry() -> Option<Vec<String>> {
    None
}

fn content_server_cli_overlays(
    args: &CanonicalBenchmarkArgs,
) -> anyhow::Result<Vec<CanonicalOverlay>> {
    let knob_used = args.content_server_dir.is_some()
        || args.content_server_host.is_some()
        || args.content_server_port.is_some()
        || args.content_server_max_tracked_records.is_some();
    let mut overlays = Vec::new();
    if args.no_content_server {
        overlays.push(CanonicalOverlay::ContentServer(
            ContentServerOverlay::Enabled(false),
        ));
    } else if args.content_server || knob_used {
        // Any content-server knob implies enablement, matching the
        // `--server-metrics <urls>` convention.
        overlays.push(CanonicalOverlay::ContentServer(
            ContentServerOverlay::Enabled(true),
        ));
    }
    if let Some(host) = &args.content_server_host {
        overlays.push(CanonicalOverlay::ContentServer(ContentServerOverlay::Host(
            host.clone(),
        )));
    }
    if let Some(port) = args.content_server_port {
        overlays.push(CanonicalOverlay::ContentServer(ContentServerOverlay::Port(
            port,
        )));
    }
    if let Some(max_tracked_records) = args.content_server_max_tracked_records {
        overlays.push(CanonicalOverlay::ContentServer(
            ContentServerOverlay::MaxTrackedRecords(max_tracked_records),
        ));
    }
    Ok(overlays)
}

/// Whether `key` is an accepted Config-v2 spelling (canonical or alias) of
/// one of the benchmark owner's canonical option declarations.
///
/// Drives the two-stage decode split at the `benchmark` boundary
/// (`ConfigBenchmarkCapture::decode` in `crate::resolve::options::profile`): keyed off the
/// descriptor inventory, so it can never drift from the generated fragment's
/// serde surface. Nested member paths contribute their section root, while
/// their leaf-relative aliases are not accepted directly under benchmark.
pub fn is_canonical_yaml_key(key: &str) -> bool {
    BENCHMARK_CANONICAL_OPTIONS.iter().any(|descriptor| {
        descriptor.yaml.is_some_and(|yaml| {
            super::section_root(yaml.canonical) == key
                || (!yaml.canonical.contains('.') && yaml.aliases.contains(&key))
        })
    })
}

/// Every accepted Config-v2 spelling (canonical and alias) of the benchmark
/// owner's canonical option declarations, sorted and deduplicated.
///
/// Backs the display-side hint the benchmark section's unknown-key
/// rejection appends (`ConfigBenchmarkCapture::decode` in `crate::resolve::options::profile`):
/// serde's per-side `expected` list names only the hand-owned
/// fields, so the canonical keys (`model`, `models`, `tokenizer`, ...)
/// would otherwise never appear in the message. Keyed off the same
/// descriptor inventory as [`is_canonical_yaml_key`], so it cannot drift
/// from the generated fragment's serde surface. Member paths
/// (`metadata.hardware`) project to their top-level section key
/// (`metadata`): the hint lists keys authored directly under `benchmark:`,
/// and a dotted member path is not one.
pub fn canonical_yaml_spellings() -> Vec<&'static str> {
    super::canonical_yaml_spellings_of(BENCHMARK_CANONICAL_OPTIONS)
}

/// Content-server authoring fields, decoded independently of the strict wire DTO.
pub mod content_server {
    use aiperf_core::canonical_options;

    use super::accept_any_authored_value;

    canonical_options! {
        owner = content_server;
        options_root = crate::resolve::options;
        decode_surface = crate::resolve::options::option_surface;
        generated_cases(module = crate::resolve::options::generated_cases, feature = "test-util");

        /// Enable the optional content server; an empty section enables it.
        #[option(
            yaml(canonical = "enabled"),
            absence = default(default_enabled),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(yaml_valid = ["true"], yaml_invalid = ["bogus"]),
        )]
        enabled: bool;

        /// Bind interface and the host embedded in generated media URLs.
        #[option(
            yaml(canonical = "host"),
            absence = default(default_host),
            validate = accept_any_authored_value,
            auto = literal,
            samples(yaml_valid = ["127.0.0.1"], yaml_invalid = ["42"]),
        )]
        host: String;

        /// Listener port.
        #[option(
            yaml(canonical = "port"),
            absence = default(default_port),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(yaml_valid = ["8091"], yaml_invalid = ["bogus"]),
        )]
        port: u16;

        /// Media directory; the document decoder resolves it lexically.
        #[option(
            yaml(canonical = "content_dir"),
            absence = default(default_content_dir),
            validate = accept_any_authored_value,
            auto = literal,
            samples(yaml_valid = ["/tmp/media"], yaml_invalid = ["42"]),
        )]
        content_dir: Option<std::path::PathBuf>;

        /// Recent completed transfers retained in memory.
        #[option(
            yaml(canonical = "max_tracked_records"),
            absence = default(default_max_tracked_records),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(yaml_valid = ["5000"], yaml_invalid = ["bogus"]),
        )]
        max_tracked_records: usize;
    }

    /// Materialization base for a present content-server section.
    pub fn default_config() -> super::ContentServerConfig {
        super::ContentServerConfig {
            enabled: default_enabled(),
            host: default_host(),
            port: default_port(),
            content_dir: default_content_dir(),
            max_tracked_records: default_max_tracked_records(),
        }
    }

    pub(crate) fn default_enabled() -> bool {
        true
    }

    pub(crate) fn default_host() -> String {
        "127.0.0.1".to_owned()
    }

    pub(crate) fn default_port() -> u16 {
        8090
    }

    pub(crate) fn default_content_dir() -> Option<std::path::PathBuf> {
        None
    }

    pub(crate) fn default_max_tracked_records() -> usize {
        10000
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn canonical_yaml_spellings_projects_member_paths_to_section_keys() {
        let spellings = super::canonical_yaml_spellings();
        // `metadata.hardware` is a member of the `metadata` section; the
        // unknown-key hint lists keys authored directly under `benchmark:`,
        // so the section key appears, never the dotted member path.
        assert!(spellings.contains(&"metadata"));
        assert!(!spellings.contains(&"metadata.hardware"));
        for key in ["model", "models", "tokenizer", "logging"] {
            assert!(
                spellings.contains(&key),
                "{key} must be listed: {spellings:?}"
            );
        }
    }
    #[test]
    fn canonical_yaml_partition_accepts_group_roots_not_member_spellings() {
        for key in super::canonical_yaml_spellings() {
            assert!(super::is_canonical_yaml_key(key), "declared root {key}");
        }
        for key in [
            "logging.level",
            "level",
            "loging",
            "metadata.hardware",
            "hardware",
        ] {
            assert!(
                !super::is_canonical_yaml_key(key),
                "not a benchmark root: {key}"
            );
        }
    }

    #[test]
    fn logging_fragment_defaults_omission_but_refuses_explicit_null_level() {
        for value in [
            serde_json::json!({}),
            serde_json::json!({"logging": {}}),
            serde_json::json!({"logging": null}),
            serde_json::json!({"logging": {"level": "NoTiCe"}}),
        ] {
            assert!(serde_json::from_value::<super::CanonicalBenchmarkYaml>(value).is_ok());
        }
        for value in [
            serde_json::json!({"logging": {"level": null}}),
            serde_json::json!({"logging": {"bogus": true}}),
            serde_json::json!({"logging": {"level": "bogus"}}),
        ] {
            assert!(serde_json::from_value::<super::CanonicalBenchmarkYaml>(value).is_err());
        }
    }
}
