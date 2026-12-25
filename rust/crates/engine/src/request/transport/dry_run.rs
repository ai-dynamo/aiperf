// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Socket-free `dry_run` transport with analytic request timing.
//!
//! # Fabrication contract
//!
//! For one request with input length `ISL` and requested output length `OSL`,
//! given analytic `ttft_ms`/`itl_ms`, the fake dispatch begins at the request's
//! scheduled arrival and emits `OSL` synthetic output tokens spaced by `itl_ms`
//! after an initial `ttft_ms`. The shared backend registers arrival and metadata;
//! fabrication emits token/usage observations and freezes the original terminal.
//! The owned report tail records response metadata and terminal only when ready.
//! Downstream, TTFT = `first_token − start = ttft_ms`, ITL =
//! `itl_ms`, and `request_latency = ttft_ms + (OSL−1)·itl_ms`, all exact under a
//! zero-jitter model — which is what the end-to-end test asserts.
//!
//! # Clock modes
//!
//! The native driver reads
//! [`uses_virtual_clock`](crate::request::native_transport::NativeTransportExecution::uses_virtual_clock)
//! and drives the selected clock through [`aiperf_core::clock::Clock::drive`].
//!
//! - **`clock: sim`** (default) — a `SimClock` whose idle-pump driver
//!   fast-forwards virtual time to each next event on a single reactor. Arrival
//!   pacing, duration bounds, and fixed-schedule timestamps run in virtual time —
//!   a 10-minute run finishes at ~startup wall-speed, byte-deterministic.
//! - **`clock: real`** — a `RealClock` on the tokio reactor; the loadgen
//!   self-benchmark path (raw dispatch throughput). Arrival pacing /
//!   fixed-schedule / duration bounds wait in real wall-time.
//!
//! TTFT/ITL can scale with ISL, OSL, and live concurrency, with seeded
//! lognormal jitter. Zero scaling and jitter yield deterministic fixed latency.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use anyhow::{Result, ensure};
use async_trait::async_trait;
use bytes::Bytes;
use serde::Deserialize;

use aiperf_core::clock::dry_run::DryRunClock;
use aiperf_core::model::exchange::dispatch::ObservedUsage;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use uuid::Uuid;

use crate::kernel::run_requirements::ValidatedTransportConfig;
use crate::request::native_transport::NativeTransportExecution;
use aiperf_core::clock::Clock;
use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::config::model::workload_kind::workload_kind;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::RequestTrace;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::measure::TextResponse;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
#[cfg(test)]
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::model::metrics::ModelEndpoint;
use aiperf_core::model::metrics::observer_metadata::NativeResponseMetadata;
use aiperf_workloads::scheduling::centralized_router::CentralizedRouterAdapter;
use {
    crate::request::turn_execution::ExecutionBackendConfig,
    crate::request::turn_execution::RequestExecutorFactory,
    crate::request::turn_execution::WorkerOperationGuard,
    crate::request::turn_execution::WorkerSink,
    crate::request::turn_execution::local_backend::colocated_executor,
};
use {
    aiperf_core::request_execution::dispatch::DispatchResult,
    aiperf_core::request_execution::dispatch::MeasuredContext,
};
use {
    aiperf_core::request_execution::dispatch::Dispatcher,
    aiperf_core::request_execution::dispatch::OperationSettlement,
    aiperf_core::request_execution::dispatch::PayloadAbsenceReason,
    aiperf_core::request_execution::dispatch::PendingRequestReport,
    aiperf_core::request_execution::dispatch::RawRequestExchange,
    aiperf_core::request_execution::dispatch::ReportResponseCapture,
    aiperf_core::request_execution::dispatch::RequestReportError,
};
use {
    aiperf_core::request_execution::dispatch::PreparedTurn,
    aiperf_core::request_execution::dispatch::RequestExecutor,
};
use {aiperf_core::rng::ConfiguredRandomGenerator, aiperf_core::rng::RandomGenerator};

/// Default synthetic time-to-first-token (milliseconds).
const fn default_ttft_ms() -> f64 {
    10.0
}

/// Default synthetic inter-token latency (milliseconds).
const fn default_itl_ms() -> f64 {
    2.0
}

/// Default KV-cache utilization fed to the polynomial decode curve.
const fn default_kv_utilization() -> f64 {
    0.5
}

/// Which analytic latency curve the fake leaf uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DryRunLatencyModel {
    /// Linear model: `base + token terms + concurrency terms`.
    #[default]
    Linear,
    /// Dynamo `PerfModel::Polynomial`: TTFT from prefill tokens and ITL from
    /// KV-cache utilization.
    AiconfiguratorPolynomial,
    /// Reproduce the trace's pre-known recorded `api_time` per request as the
    /// total response latency (recorded TTFT split when available, else an even
    /// split). Used for timing-parity checking on the graph recorded path:
    /// when the fake latency equals the recorded api_time, the causal dispatch
    /// schedule reproduces the recorded warped timeline exactly. Falls back to the
    /// linear analytic model for any request lacking a recorded api_time.
    Recorded,
}

/// In-flight count used by analytic contention terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VirtualContentionScope {
    /// Count all requests executing on every virtual worker.
    #[default]
    Global,
    /// Count only requests assigned to the selected virtual worker.
    WorkerLocal,
}

/// Optional latency profile for one logical worker.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DryRunVirtualWorkerProfileV2 {
    /// Zero-based worker index.
    pub worker: usize,
    /// Multiplier applied to analytic TTFT.
    #[serde(default = "one")]
    pub ttft_multiplier: f64,
    /// Multiplier applied to analytic ITL.
    #[serde(default = "one")]
    pub itl_multiplier: f64,
}

/// Strict single-reactor virtual worker configuration.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DryRunVirtualWorkersConfigV2 {
    /// Enable logical worker placement.
    #[serde(default)]
    pub enabled: bool,
    /// Logical width; defaults to authored `runtime.workers`.
    #[serde(default)]
    pub width: Option<usize>,
    /// Scope of the contention input supplied to the analytic model.
    #[serde(default)]
    pub contention_scope: VirtualContentionScope,
    /// Optional per-worker latency multipliers.
    #[serde(default)]
    pub profiles: Vec<DryRunVirtualWorkerProfileV2>,
}

fn one() -> f64 {
    1.0
}

/// Strict validated config owned by the `dry_run` transport.
///
/// Per request:
///
/// ```text
/// ttft = (ttft_ms + ttft_per_isl_token_ms·ISL + ttft_concurrency_quad_ms·inflight²) · jitter(ttft_jitter_cv)
/// itl  = (itl_ms  + itl_per_osl_token_ms·OSL  + itl_concurrency_lin_ms·inflight)    · jitter(itl_jitter_cv)
/// ```
///
/// Every field has a serde default so `{"type":"dry_run"}` alone is valid; the
/// CLI projects concrete values so a run is fully specified. With the scaling and
/// jitter terms at their `0.0` defaults this reduces to fixed `ttft_ms`/`itl_ms`,
/// which keeps the metrics exactly predictable.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DryRunTransportConfigV2 {
    /// Base time-to-first-token in milliseconds (>= 0).
    #[serde(default = "default_ttft_ms")]
    pub ttft_ms: f64,
    /// Base inter-token latency in milliseconds (>= 0).
    #[serde(default = "default_itl_ms")]
    pub itl_ms: f64,
    /// Prefill cost scaling with prompt length: `TTFT += this · ISL_tokens`.
    #[serde(default)]
    pub ttft_per_isl_token_ms: f64,
    /// Super-linear prefill contention: `TTFT += this · inflight²`.
    #[serde(default)]
    pub ttft_concurrency_quad_ms: f64,
    /// Decode cost scaling with output length: `ITL += this · OSL_tokens`.
    #[serde(default)]
    pub itl_per_osl_token_ms: f64,
    /// Linear decode contention: `ITL += this · inflight`.
    #[serde(default)]
    pub itl_concurrency_lin_ms: f64,
    /// Lognormal TTFT jitter (stddev/mean). `0.0` (default) is deterministic.
    #[serde(default)]
    pub ttft_jitter_cv: f64,
    /// Lognormal ITL jitter (stddev/mean). `0.0` (default) is deterministic.
    #[serde(default)]
    pub itl_jitter_cv: f64,
    /// Root seed for the per-request jitter draw. Unused while both CVs are `0.0`.
    #[serde(default)]
    pub seed: u64,
    /// Analytic latency curve: `linear`, `aiconfigurator_polynomial`, or `recorded`.
    #[serde(default)]
    pub latency_model: DryRunLatencyModel,
    /// KV-cache utilization in `[0, 1]` feeding the polynomial decode curve. Only
    /// consulted by the `aiconfigurator_polynomial` model.
    #[serde(default = "default_kv_utilization")]
    pub kv_utilization: f64,
    /// Which clock drives the run (`sim` default, for deterministic virtual-time
    /// execution via `drive_sim`, or `real` for the wall-clock path).
    #[serde(default)]
    pub clock: DryRunClock,
    /// Optional deterministic logical-worker placement.
    #[serde(default)]
    pub virtual_workers: DryRunVirtualWorkersConfigV2,
}

impl DryRunTransportConfigV2 {
    /// Project the validated config into the `Copy` params carried into the
    /// [`DryRunNativeExecution`] binding.
    pub fn params(&self) -> DryRunParams {
        DryRunParams {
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
        }
    }
}

/// Analytic latency parameters carried by value into the execution leaf.
///
/// `Copy` so the [`DryRunNativeExecution`] binding can hold them and hand a fresh
/// [`FakeRequestExecutorFactory`] to each run without shared state.
#[derive(Debug, Clone, Copy)]
pub struct DryRunParams {
    /// Base time-to-first-token in milliseconds.
    pub ttft_ms: f64,
    /// Base inter-token latency in milliseconds.
    pub itl_ms: f64,
    /// Prefill cost per input token (ms).
    pub ttft_per_isl_token_ms: f64,
    /// Super-linear prefill contention coefficient (ms per inflight²).
    pub ttft_concurrency_quad_ms: f64,
    /// Decode cost per output token (ms).
    pub itl_per_osl_token_ms: f64,
    /// Linear decode contention coefficient (ms per inflight).
    pub itl_concurrency_lin_ms: f64,
    /// Lognormal TTFT jitter coefficient of variation.
    pub ttft_jitter_cv: f64,
    /// Lognormal ITL jitter coefficient of variation.
    pub itl_jitter_cv: f64,
    /// Root seed for the per-request jitter draw.
    pub seed: u64,
    /// Selected analytic latency curve.
    pub latency_model: DryRunLatencyModel,
    /// KV-cache utilization for the polynomial decode curve.
    pub kv_utilization: f64,
    /// Which clock drives the run (`sim` virtual-time vs `real` wall clock).
    /// Consulted by [`DryRunNativeExecution::uses_virtual_clock`] to select the
    /// driver at the native driver layer, and by
    /// [`DryRunNativeExecution::validate_run`] to refuse virtual workers under
    /// `clock: real`.
    pub clock: DryRunClock,
}

impl DryRunParams {
    /// Compute the effective `(ttft_ns, itl_ns)` for one request from the
    /// analytic model. `active_inflight` is the live in-flight count feeding the
    /// concurrency-contention terms; `ordinal` seeds the per-request jitter draw
    /// so the timing is reproducible across runs (independent of the random UUID).
    ///
    fn effective_latencies_ns(
        &self,
        isl: usize,
        osl: usize,
        active_inflight: usize,
        ordinal: u64,
    ) -> (i64, i64) {
        let active = active_inflight as f64;
        let (base_ttft_ms, base_itl_ms) = match self.latency_model {
            // `Recorded` uses per-request api_time in `fabricate`; a request that
            // lacks a recorded value falls through to the linear analytic model.
            DryRunLatencyModel::Linear | DryRunLatencyModel::Recorded => (
                self.ttft_ms
                    + self.ttft_per_isl_token_ms * isl as f64
                    + self.ttft_concurrency_quad_ms * active * active,
                self.itl_ms
                    + self.itl_per_osl_token_ms * osl as f64
                    + self.itl_concurrency_lin_ms * active,
            ),
            DryRunLatencyModel::AiconfiguratorPolynomial => (
                // The fake dispatcher has no batching scheduler: concurrent graph
                // requests are independent batches of one, so polynomial prefill
                // must use this request's ISL rather than multiplying by the
                // number of unrelated in-flight requests.
                aic_polynomial_prefill_ms(isl as f64),
                // Dynamo's polynomial decode curve is purely a function of KV
                // utilization; with no KV manager the configured `kv_utilization`
                // knob supplies it.
                aic_polynomial_decode_ms(self.kv_utilization),
            ),
        };
        let ttft_ms = base_ttft_ms
            * lognormal_jitter(
                &mut seeded_rng(self.seed, ordinal ^ 0x11),
                self.ttft_jitter_cv,
            );
        let itl_ms = base_itl_ms
            * lognormal_jitter(
                &mut seeded_rng(self.seed, ordinal ^ 0x22),
                self.itl_jitter_cv,
            );
        (ms_to_ns(ttft_ms), ms_to_ns(itl_ms))
    }
}

/// Split a recorded total `api_time` (nanoseconds) into `(ttft_ns, itl_ns)` for a
/// stream of `osl` output tokens so the fabricated request ends exactly at
/// `total_ns`. With a recorded `ttft_ns` the generated-token span carries the
/// remainder; without it the api_time is split evenly across the tokens. For
/// `osl <= 1` the whole api_time is the TTFT (`itl` is unused).
fn recorded_latencies_ns(total_ns: i64, ttft_ns: Option<i64>, osl: usize) -> (i64, i64) {
    let total = total_ns.max(0);
    if osl <= 1 {
        return (total, 0);
    }
    let steps = osl as i64 - 1;
    match ttft_ns {
        Some(ttft) => {
            let ttft = ttft.clamp(0, total);
            (ttft, (total - ttft) / steps)
        }
        None => {
            let per = total / osl as i64;
            (per, per)
        }
    }
}

/// `PerfModel::Polynomial` prefill curve in milliseconds.
fn aic_polynomial_prefill_ms(prefill_tokens: f64) -> f64 {
    if prefill_tokens <= 0.0 {
        return 0.0;
    }
    (4.209_989e-7 * prefill_tokens * prefill_tokens + 1.518_344e-2 * prefill_tokens + 1.650_142e1)
        .max(0.0)
}

/// `PerfModel::Polynomial` decode curve in milliseconds with a 1 ms floor.
fn aic_polynomial_decode_ms(active_perc: f64) -> f64 {
    (-25.74 * active_perc * active_perc + 54.01 * active_perc + 5.74).max(1.0)
}

/// Convert milliseconds to rounded, non-negative nanoseconds.
fn ms_to_ns(ms: f64) -> i64 {
    (ms * 1_000_000.0).max(0.0).round() as i64
}

/// Deterministic per-request RNG derived from a root seed and salt.
fn seeded_rng(seed: u64, salt: u64) -> ConfiguredRandomGenerator {
    ConfiguredRandomGenerator::from_seed_or_entropy(Some(
        seed ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15),
    ))
}

/// Mean-preserving lognormal jitter; non-positive `cv` yields `1.0`.
fn lognormal_jitter(rng: &mut ConfiguredRandomGenerator, cv: f64) -> f64 {
    if cv <= 0.0 {
        return 1.0;
    }
    let sigma = (1.0 + cv * cv).ln().sqrt();
    let u1 = rng.random().max(1e-12);
    let u2 = rng.random();
    let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
    (sigma * z - 0.5 * sigma * sigma).exp()
}

/// Build the `dry_run` native execution binding from its validated config.
///
/// The typed [`aiperf_core::config::model::transport::DryRunConfig`] carries authored
/// knobs, while [`DryRunTransportConfigV2`] is the validated shape whose
/// `validate` proved every latency coefficient finite and non-negative. The
/// selection match therefore hands the *validated* config here rather than
/// re-deriving params from the authored variant.
pub fn dry_run_native_execution(
    config: &dyn ValidatedTransportConfig,
) -> Result<Arc<dyn NativeTransportExecution>> {
    let config = crate::kernel::run_requirements::ValidatedTransportConfig::as_any(config)
        .downcast_ref::<DryRunTransportConfigV2>()
        .ok_or_else(|| anyhow::anyhow!("dry_run transport received a non-dry_run config"))?;
    Ok(Arc::new(DryRunNativeExecution {
        params: config.params(),
        virtual_workers: config.virtual_workers.clone(),
    }))
}

/// Build the actual validated native binding for an external execution proof.
#[cfg(feature = "test-util")]
pub fn dry_run_native_execution_for_probe(
    config: &dyn ValidatedTransportConfig,
) -> Result<Arc<dyn NativeTransportExecution>> {
    dry_run_native_execution(config)
}

/// Native execution binding for the built-in `dry_run` transport.
///
/// The fake leaf carries its analytic latency params by value and builds its own
/// [`FakeRequestExecutorFactory`] (scheduled) and `FakeDispatcher` (graph), so
/// `dry_run` needs no process-global execution factory and no per-transport
/// branch in the workloads — it is a transport like any other. Readiness is
/// skipped (no server).
#[derive(Debug)]
pub struct DryRunNativeExecution {
    pub params: DryRunParams,
    pub virtual_workers: DryRunVirtualWorkersConfigV2,
}

impl NativeTransportExecution for DryRunNativeExecution {
    fn executor_factory(&self) -> Arc<dyn RequestExecutorFactory> {
        Arc::new(FakeRequestExecutorFactory::with_virtual_workers(
            self.params,
            self.virtual_workers.clone(),
        ))
    }

    fn readiness_enabled(&self) -> bool {
        false
    }

    fn requires_endpoint_urls(&self) -> bool {
        // The fake leaf fabricates every outcome from the analytic model; a
        // dry run never opens a connection, so URL-less profiles are valid.
        false
    }

    fn uses_virtual_clock(&self) -> bool {
        self.params.clock.is_virtual()
    }

    #[allow(clippy::too_many_arguments)]
    fn build_graph_dispatcher(
        &self,
        clock: Rc<dyn Clock>,
        run_origin_ns: i64,
        _urls: &[String],
        model: &str,
        _token_accounting: Option<
            aiperf_core::request_execution::token_accounting::RecordTokenAccounting,
        >,
        _transport_policy: crate::request::turn_execution::ExecutionTransportPolicy,
        _content_server_base: Option<std::sync::Arc<str>>,
        _endpoints: Rc<aiperf_core::endpoints::PreparedEndpointTable>,
    ) -> Result<Rc<dyn aiperf_core::request_execution::dispatch::Dispatcher>> {
        Ok(Rc::new(FakeDispatcher::new(FakeFabricator::new(
            clock,
            model.to_string(),
            self.params,
            run_origin_ns,
        ))))
    }

    fn graph_transport_label(&self) -> &'static str {
        "dry_run"
    }

    fn virtual_worker_width(&self, authored_workers: usize) -> Option<usize> {
        self.virtual_workers
            .enabled
            .then(|| self.virtual_workers.width.unwrap_or(authored_workers))
    }

    fn validate_run(
        &self,
        run: &BenchmarkRun,
        _profiles: &crate::request::native_transport::EndpointProfileSet<'_>,
    ) -> Result<()> {
        if self.virtual_workers.enabled {
            ensure!(
                self.params.clock.is_virtual(),
                "dry_run virtual_workers require clock: sim"
            );
            let dispatch = aiperf_core::config::model::resolve_dispatch(&run.cfg);
            ensure!(
                dispatch != aiperf_core::config::model::DispatchMode::Independent,
                "dry_run virtual_workers do not yet support runtime.dispatch: independent"
            );
            ensure!(
                workload_kind(&run.cfg).workload_id() != "graph",
                "dry_run virtual_workers do not yet support graph workloads"
            );
        } else {
            ensure!(
                self.virtual_workers.contention_scope == VirtualContentionScope::Global,
                "dry_run virtual_workers.contention_scope requires enabled: true"
            );
        }
        // A dry run touches no server, so URL-scheme and readiness validation are
        // skipped; the fake leaf fabricates every outcome from the analytic model.
        Ok(())
    }

    fn run_metadata(&self) -> BTreeMap<String, String> {
        BTreeMap::from([("transport".to_owned(), "dry_run".to_owned())])
    }
}

/// Per-request recorded timing carried from a recorded trace into the fake leaf.
/// Both fields are `None` on non-recorded paths; only consulted under the
/// `recorded` latency model.
#[derive(Debug, Clone, Copy, Default)]
struct RecordedLatency {
    /// Recorded total response latency (api_time) in nanoseconds.
    api_time_ns: Option<i64>,
    /// Recorded time-to-first-token in nanoseconds, when the trace supplies it.
    ttft_ns: Option<i64>,
}

/// Execution-placement factory for the fake leaf.
///
/// Built inside `prepare_native_operation` from the run's [`DryRunParams`]; it
/// carries no process-global state, so a `dry_run` run needs no change to
/// [`crate::runtime::execution_factories::ExecutionFactories`].
#[derive(Debug, Clone)]
pub struct FakeRequestExecutorFactory {
    params: DryRunParams,
    virtual_workers: DryRunVirtualWorkersConfigV2,
}

impl FakeRequestExecutorFactory {
    /// Build a factory that fabricates outcomes from `params`.
    pub fn new(params: DryRunParams) -> Self {
        Self {
            params,
            virtual_workers: DryRunVirtualWorkersConfigV2::default(),
        }
    }

    fn with_virtual_workers(
        params: DryRunParams,
        virtual_workers: DryRunVirtualWorkersConfigV2,
    ) -> Self {
        Self {
            params,
            virtual_workers,
        }
    }
}

impl RequestExecutorFactory for FakeRequestExecutorFactory {
    fn build(&self, config: ExecutionBackendConfig) -> Result<Rc<dyn RequestExecutor>> {
        ensure!(
            config.workers > 0,
            "dry_run execution workers must be positive"
        );
        let placement = config
            .virtual_worker_width
            .map(|width| {
                ensure!(width > 0, "dry_run virtual worker width must be positive");
                for profile in &self.virtual_workers.profiles {
                    ensure!(
                        profile.worker < width,
                        "dry_run virtual worker profile {} is outside width {width}",
                        profile.worker
                    );
                }
                VirtualPlacement::new(
                    width,
                    self.virtual_workers.contention_scope,
                    &self.virtual_workers.profiles,
                )
            })
            .transpose()?;
        let clock = config.coordinator_clock.clone();
        let materializer = config
            .credit_materializer
            .as_ref()
            .map(|factory| factory.build_worker())
            .transpose()?;
        Ok(colocated_executor(
            FakeDispatcher {
                core: FakeFabricator::new(config.coordinator_clock, config.model, self.params, 0),
                placement,
                prepared: RefCell::new(BTreeMap::new()),
            },
            materializer,
            clock,
        ))
    }
}

/// Modeled worker placement for the dry-run transport.
///
/// Routing decisions come from the SAME
/// [`CentralizedRouterAdapter`] the real
/// [`crate::request::turn_execution::ThreadPerCoreExecutor`] uses, so a dry-run's
/// modeled placement and a live run's real placement are one policy with one
/// implementation.
///
/// What stays local is everything that is NOT a routing decision: `inflight`
/// models simulated per-worker queue depth (the analytic fabricator's
/// worker-local contention input), `profiles` holds each worker's TTFT/ITL
/// multipliers, and `assignment_index` is a per-request output field on the
/// record's metadata. None of those feed worker selection.
struct VirtualPlacement {
    contention_scope: VirtualContentionScope,
    /// Monotonic ordinal stamped onto each request's metadata. Output only;
    /// it does not participate in selection.
    assignment_index: Cell<u64>,
    /// Simulated in-flight depth per worker, for contention-scaled timing.
    /// Moves in lockstep with the router's own reservation for the same
    /// request (both are taken by [`VirtualAssignment`] and released when it
    /// drops), so it never drifts from the load selection actually sees.
    inflight: Vec<crate::request::turn_execution::WorkerLoad>,
    router: CentralizedRouterAdapter,
    profiles: Vec<(f64, f64)>,
    /// Each modeled worker's record identity, built once at construction.
    ///
    /// `RequestMetricMetadata::worker_id` is a shared handle precisely so a
    /// request clones it instead of formatting an id; formatting per assignment
    /// would allocate a fresh `String` for every request a dry run fabricates.
    labels: Vec<Arc<str>>,
}

impl VirtualPlacement {
    fn new(
        width: usize,
        contention_scope: VirtualContentionScope,
        profiles: &[DryRunVirtualWorkerProfileV2],
    ) -> Result<Self> {
        let mut multipliers = vec![(1.0, 1.0); width];
        for profile in profiles {
            multipliers[profile.worker] = (profile.ttft_multiplier, profile.itl_multiplier);
        }
        Ok(Self {
            contention_scope,
            assignment_index: Cell::new(0),
            inflight: (0..width)
                .map(|_| crate::request::turn_execution::WorkerLoad::default())
                .collect(),
            router: CentralizedRouterAdapter::new(width)?,
            profiles: multipliers,
            labels: (0..width)
                .map(|worker| Arc::<str>::from(format!("dry-run-{worker}")))
                .collect(),
        })
    }

    /// Route one modeled request and reserve its worker until the returned
    /// [`VirtualAssignment`] drops.
    ///
    /// A request with no usable correlation id routes under a synthetic,
    /// per-assignment identity forced to a final turn. That yields plain
    /// least-loaded selection with no sticky state for `correlation_id: None`
    /// while satisfying the router's non-empty-correlation contract, and it
    /// cannot leak a sticky root because a final turn with no prior binding
    /// creates none.
    fn assign(
        &self,
        uuid: Uuid,
        correlation_id: Option<&str>,
        is_final_turn: bool,
        parent_correlation_id: Option<&str>,
        is_spawn: bool,
    ) -> Result<VirtualAssignment<'_>> {
        let index = self.assignment_index.get();
        self.assignment_index.set(index.wrapping_add(1));

        let anonymous;
        let (correlation, is_final_turn, parent_correlation_id, is_spawn) = match correlation_id {
            Some(id) if !id.is_empty() => (id, is_final_turn, parent_correlation_id, is_spawn),
            _ => {
                anonymous = format!("dry-run-anonymous-{index}");
                (anonymous.as_str(), true, None, false)
            }
        };
        let worker = self.router.route(
            uuid,
            correlation,
            is_final_turn,
            false,
            parent_correlation_id,
            is_spawn,
        )?;
        Ok(VirtualAssignment::new(self, worker, uuid, index))
    }
}

/// RAII increment of a simulated in-flight depth counter.
///
/// Used both for a virtual worker's own slot (via [`VirtualAssignment`]) and
/// for [`FakeFabricator`]'s global concurrency counter.
struct VirtualInflightGuard<'a> {
    slot: &'a Cell<usize>,
}

impl<'a> VirtualInflightGuard<'a> {
    fn new(slot: &'a Cell<usize>) -> Self {
        slot.set(slot.get().saturating_add(1));
        Self { slot }
    }
}

impl Drop for VirtualInflightGuard<'_> {
    fn drop(&mut self) {
        self.slot.set(self.slot.get().saturating_sub(1));
    }
}

/// One modeled request's placement, holding both the router reservation and
/// the simulated in-flight slot for its worker until it drops.
///
/// Dropping is the dry-run's settlement point on every path (completion,
/// error, or a dropped future), which is what keeps the router's load equal
/// to the number of requests actually in flight.
struct VirtualAssignment<'a> {
    placement: &'a VirtualPlacement,
    worker: usize,
    uuid: Uuid,
    index: u64,
    _inflight: VirtualInflightGuard<'a>,
}

impl<'a> VirtualAssignment<'a> {
    fn new(placement: &'a VirtualPlacement, worker: usize, uuid: Uuid, index: u64) -> Self {
        Self {
            placement,
            worker,
            uuid,
            index,
            _inflight: VirtualInflightGuard::new(&placement.inflight[worker].inflight),
        }
    }

    /// Simulated in-flight depth on this request's worker, including this
    /// request itself.
    fn worker_inflight(&self) -> usize {
        self.placement.inflight[self.worker].inflight.get()
    }
}

impl Drop for VirtualAssignment<'_> {
    fn drop(&mut self) {
        // `_inflight` releases the simulated depth slot in its own `Drop`,
        // which runs after this body; the router reservation is released
        // here so both come back in the same step.
        if let Err(error) = self.placement.router.settle(self.worker, self.uuid) {
            tracing::debug!(
                worker = self.worker,
                uuid = %self.uuid,
                error = %error,
                "dry_run virtual placement failed to settle a modeled assignment"
            );
        }
    }
}

/// Shared analytic-fabrication core used by both the scheduled
/// [`FakeDispatcher`] and the graph [`FakeDispatcher`]. It computes each
/// request's `(ttft, itl)` from the analytic model, emits the fabricated token
/// stream + usage + terminal on the caller's observer, and builds the
/// backend-neutral [`DispatchResult`]. The two seams differ only in the observer
/// callbacks they own around this (arrival / metadata / record_response), so the
/// timing/token fabrication lives here exactly once.
struct FakeFabricator {
    clock: Rc<dyn Clock>,
    model: String,
    params: DryRunParams,
    origin_ns: Cell<i64>,
    inflight: Cell<usize>,
    ordinal: Cell<u64>,
}

struct FabricationRequest<'a> {
    observer: &'a dyn RequestObserver,
    uuid: Uuid,
    isl: u64,
    osl: usize,
    start_abs: i64,
    cancel_after_ns: Option<i64>,
    request_payload: Bytes,
    recorded: RecordedLatency,
    contention_override: Option<usize>,
    latency_multipliers: (f64, f64),
    on_first_token: &'a dyn Fn(i64),
}

impl FakeFabricator {
    fn new(clock: Rc<dyn Clock>, model: String, params: DryRunParams, origin_ns: i64) -> Self {
        Self {
            clock,
            model,
            params,
            origin_ns: Cell::new(origin_ns),
            inflight: Cell::new(0),
            ordinal: Cell::new(0),
        }
    }

    fn set_origin(&self, origin_ns: i64) {
        self.origin_ns.set(origin_ns);
    }

    /// Absolute-ns → relative-to-origin milliseconds (the unit `on_token` wants).
    fn rel_ns(&self, absolute_ns: i64) -> i64 {
        absolute_ns.saturating_sub(self.origin_ns.get())
    }

    /// Emit analytic token/usage observations and freeze the original operation
    /// result. Arrival registration and report completion stay with the caller.
    ///
    /// Under a virtual clock the fabrication *sleeps on the clock* between token
    /// emissions, so each dispatch consumes its analytic latency in virtual time.
    /// This is essential for the graph replay: the whole-trace runtime advances
    /// its timeline off dispatch completions, so an instant dispatch would leave
    /// the `drive_sim` pump with no scheduled event after the first node and the
    /// run would quiesce immediately. Under a real clock the timestamps are
    /// computed instantly (fast self-benchmark; the scheduler owns pacing).
    async fn fabricate(
        &self,
        request: FabricationRequest<'_>,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        let FabricationRequest {
            observer,
            uuid,
            isl,
            osl,
            start_abs,
            cancel_after_ns,
            request_payload,
            recorded,
            contention_override,
            latency_multipliers,
            on_first_token,
        } = request;
        if report.demand.raw_exchange {
            report.capture_exchange(RawRequestExchange {
                request_payload,
                record: RequestRecord::started(start_abs),
            })?;
        }
        report.native_response = Some(NativeResponseMetadata {
            start_ns: Some(start_abs),
            ..NativeResponseMetadata::default()
        });
        // The live in-flight count feeds the analytic concurrency terms; the
        // ordinal seeds the reproducible jitter draw.
        let _global_inflight_guard = VirtualInflightGuard::new(&self.inflight);
        let active_inflight = self.inflight.get();
        let ordinal = self.ordinal.get();
        self.ordinal.set(ordinal + 1);
        // Under the `recorded` model with a known api_time, reproduce that total
        // latency exactly; otherwise (or when the trace has no recorded value) fall
        // back to the analytic model.
        let recorded_total = (self.params.latency_model == DryRunLatencyModel::Recorded)
            .then_some(recorded.api_time_ns)
            .flatten();
        let (ttft_ns, itl_ns) = match recorded_total {
            Some(total) => recorded_latencies_ns(total, recorded.ttft_ns, osl),
            None => self.params.effective_latencies_ns(
                isl as usize,
                osl,
                contention_override.unwrap_or(active_inflight),
                ordinal,
            ),
        };
        let ttft_ns = (ttft_ns as f64 * latency_multipliers.0).round() as i64;
        let itl_ns = (itl_ns as f64 * latency_multipliers.1).round() as i64;
        let recv_start_abs = start_abs + ttft_ns;
        let token_abs = |index: usize| start_abs + ttft_ns + (index as i64) * itl_ns;
        // In recorded mode the total end is pinned to the recorded api_time so the
        // request latency is byte-exact even when integer token spacing rounds.
        let end_abs = if let Some(total) = recorded_total {
            start_abs + total.max(0)
        } else if osl > 0 {
            token_abs(osl - 1)
        } else {
            recv_start_abs
        };
        // The cancellation policy is armed after request send completion. A dry
        // run has no wire-send phase, so dispatch start is that boundary. Keep
        // an exactly-tied terminal response successful, as `race_cancel` does
        // for the real transport's response branch.
        let cancellation_abs = cancel_after_ns
            .map(|delay| start_abs.saturating_add(delay.max(0)))
            .filter(|deadline| *deadline < end_abs);
        let virtual_time = self.clock.is_virtual();
        for index in 0..osl {
            if cancellation_abs.is_some_and(|deadline| token_abs(index) > deadline) {
                break;
            }
            if virtual_time {
                // Advance virtual time to this token's fabricated arrival.
                let wait = token_abs(index) - self.clock.now_ns();
                if wait > 0 {
                    self.clock.clone().sleep(wait).await;
                }
            }
            let _ = report.mark_response_produced();
            let at_ns = self.rel_ns(token_abs(index));
            if index == 0 {
                on_first_token(ttft_ns);
            }
            // One fabricated frame is exactly one token here (unlike a real
            // transport's SSE/wire chunk, which may carry several), so this
            // is a transport-real per-frame count, not a classified guess —
            // `on_output_tokens` keeps the OSL fallback honest.
            observer.on_output_tokens(uuid, at_ns, 1);
            if let Some(exchange) = report.exchange_mut() {
                exchange
                    .record
                    .recv_start_ns
                    .get_or_insert(token_abs(index));
                exchange.record.responses.push(Response::Text(TextResponse {
                    perf_ns: token_abs(index),
                    text: SYNTHETIC_TOKEN.to_owned(),
                    body: Bytes::new(),
                    content_type: Some("text/event-stream".to_owned()),
                }));
            }
            if report.demand.response_capture {
                if let Some(response) = report.response_mut() {
                    response.flat_response_text.push_str(SYNTHETIC_TOKEN);
                    response
                        .model_response
                        .content
                        .get_or_insert_with(String::new)
                        .push_str(SYNTHETIC_TOKEN);
                } else {
                    if let Err(error) = report.capture_response(ReportResponseCapture {
                        flat_response_text: SYNTHETIC_TOKEN.to_owned(),
                        model_response: ModelResponseMetadata {
                            content: Some(SYNTHETIC_TOKEN.to_owned()),
                            ..ModelResponseMetadata::default()
                        },
                    }) {
                        report.latch_report_error(error);
                    }
                }
            }
        }
        if let Some(cancellation_abs) = cancellation_abs {
            if virtual_time {
                let wait = cancellation_abs - self.clock.now_ns();
                if wait > 0 {
                    self.clock.clone().sleep(wait).await;
                }
            }
            let cancel_after_ns = cancel_after_ns.unwrap_or_default().max(0);
            let error_message = format!(
                "Request cancelled {:.3}s after being sent",
                cancel_after_ns as f64 / 1_000_000_000.0,
            );
            let error = ErrorDetails::cancelled(error_message.clone());
            observer.on_usage(uuid, ObservedUsage::default());
            let mut record = take_fabricated_record(report, start_abs);
            record.end_ns = Some(cancellation_abs);
            record.error = Some(error);
            record.cancellation_ns = Some(cancellation_abs);
            let outcome = TurnDispatchOutcome {
                completion_error:
                    aiperf_core::model::exchange::measure::observe::CompletionError::from_record(
                        &record,
                    ),
                chat_capture: None,
                start_ns: start_abs,
                end_ns: cancellation_abs,
                last_content_ns: None,
                terminal: ReplayTerminalStatus::Canceled,
                response_text: String::new(),
                model_response: ModelResponseMetadata {
                    error_kind: Some("RequestCancellationError".to_string()),
                    error_message: Some(error_message),
                    ..ModelResponseMetadata::default()
                },
                prompt_tokens: None,
                completion_tokens: None,
                http: RequestTrace::default(),
            };
            if let Err(error) = self.capture_report(report, &outcome, record) {
                report.latch_report_error(error);
            }
            return Ok(DispatchResult {
                grpc_commit: None,
                provider_origin: None,
                outcome,
            });
        }
        if virtual_time {
            // An empty (osl == 0) or already-past request still consumes its
            // prefill time so the replay timeline never stalls.
            let wait = end_abs - self.clock.now_ns();
            if wait > 0 {
                self.clock.clone().sleep(wait).await;
            }
        }
        observer.on_usage(
            uuid,
            ObservedUsage {
                prompt_tokens: Some(isl as usize),
                completion_tokens: Some(osl),
                total_tokens: Some(isl as usize + osl),
                ..ObservedUsage::default()
            },
        );
        let response_text = synthetic_text(osl);
        let mut record = take_fabricated_record(report, start_abs);
        record.end_ns = Some(end_abs);
        record.recv_start_ns = Some(recv_start_abs);
        record.status = Some(200);
        let outcome = TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::from_record(
                    &record,
                ),
            chat_capture: None,
            start_ns: start_abs,
            end_ns: end_abs,
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Completed,
            response_text: response_text.clone(),
            model_response: ModelResponseMetadata {
                content: Some(response_text),
                finish_reason: Some("stop".to_string()),
                ..ModelResponseMetadata::default()
            },
            prompt_tokens: Some(isl),
            completion_tokens: Some(osl as u64),
            http: RequestTrace::default(),
        };
        if let Err(error) = self.capture_report(report, &outcome, record) {
            report.latch_report_error(error);
        }
        Ok(DispatchResult {
            grpc_commit: None,
            provider_origin: None,
            outcome,
        })
    }

    fn capture_report(
        &self,
        report: &mut PendingRequestReport,
        outcome: &TurnDispatchOutcome,
        record: RequestRecord,
    ) -> std::result::Result<(), RequestReportError> {
        let _ = report.freeze_settlement(OperationSettlement {
            terminal: outcome.terminal,
            at_ns: self.rel_ns(outcome.end_ns),
        });
        let _ = report.freeze_control(record.error.as_ref());
        report.error_details = record.error.clone();
        report.native_response = Some(NativeResponseMetadata {
            start_ns: Some(outcome.start_ns),
            end_ns: Some(outcome.end_ns),
            last_content_ns: outcome.last_content_ns,
            prompt_tokens: outcome.prompt_tokens,
            completion_tokens: outcome.completion_tokens,
            http: outcome.http,
            trace_data: None,
            cancellation_ns: record.cancellation_ns,
        });
        if report.demand.raw_exchange {
            match report.exchange_mut() {
                Some(exchange) => exchange.record = record,
                None => return Err(RequestReportError::MissingRequestedExchange),
            }
        }
        if report.demand.response_capture {
            if outcome.terminal == ReplayTerminalStatus::Completed {
                let captured = ReportResponseCapture {
                    flat_response_text: outcome.response_text.clone(),
                    model_response: outcome.model_response.clone(),
                };
                if let Some(response) = report.response_mut() {
                    *response = captured;
                } else {
                    report.capture_response(captured)?;
                }
            } else if let Some(response) = report.response_mut() {
                response.model_response.error_kind = outcome.model_response.error_kind.clone();
                response.model_response.error_message =
                    outcome.model_response.error_message.clone();
            } else {
                report.finalize_open_response_capture(PayloadAbsenceReason::NoResponseProduced)?;
            }
        }
        Ok(())
    }
}

fn take_fabricated_record(report: &mut PendingRequestReport, start_abs: i64) -> RequestRecord {
    match report.exchange_mut() {
        Some(exchange) => std::mem::take(&mut exchange.record),
        None => RequestRecord::started(start_abs),
    }
}

/// Socket-free dispatch shared by scheduled and graph execution. Scheduled
/// measurement and reporting belong to the same co-located backend as real I/O.
struct FakeDispatcher {
    core: FakeFabricator,
    placement: Option<VirtualPlacement>,
    prepared: RefCell<BTreeMap<Uuid, ScheduledFabrication>>,
}

struct ScheduledFabrication {
    start_abs: i64,
    isl: u64,
    osl: usize,
    contention_override: Option<usize>,
    multipliers: (f64, f64),
}

struct FakeOperationGuard<'a> {
    sink: &'a FakeDispatcher,
    uuid: Uuid,
    _assignment: Option<VirtualAssignment<'a>>,
}

impl WorkerOperationGuard for FakeOperationGuard<'_> {}

impl Drop for FakeOperationGuard<'_> {
    fn drop(&mut self) {
        self.sink.prepared.borrow_mut().remove(&self.uuid);
    }
}

impl FakeDispatcher {
    fn new(core: FakeFabricator) -> Self {
        Self {
            core,
            placement: None,
            prepared: RefCell::new(BTreeMap::new()),
        }
    }

    fn reconcile_attempt(
        &self,
        report: &mut PendingRequestReport,
        settlement: OperationSettlement,
    ) -> std::result::Result<(), aiperf_core::request_execution::dispatch::RequestReportError> {
        report.freeze_settlement(settlement)?;
        let producer_error = report.error_details.clone().or_else(|| {
            report
                .exchange_mut()
                .and_then(|exchange| exchange.record.error.clone())
        });
        if report.control.is_none()
            && report.native_response.is_some()
            && settlement.terminal == ReplayTerminalStatus::Canceled
        {
            report.freeze_control(producer_error.as_ref())?;
        }
        if report.error_details.is_none() {
            report.error_details = producer_error;
        }
        let end_ns = self.core.origin_ns.get().saturating_add(settlement.at_ns);
        if let Some(exchange) = report.exchange_mut() {
            exchange.record.end_ns.get_or_insert(end_ns);
            if settlement.terminal == ReplayTerminalStatus::Canceled {
                exchange.record.cancellation_ns.get_or_insert(end_ns);
            }
        }
        if let Some(metadata) = report.native_response.as_mut() {
            metadata.end_ns.get_or_insert(end_ns);
            if settlement.terminal == ReplayTerminalStatus::Canceled {
                metadata.cancellation_ns.get_or_insert(end_ns);
            }
        }
        Ok(())
    }
}

#[async_trait(?Send)]
impl WorkerSink for FakeDispatcher {
    fn set_run_origin(&self, origin_ns: i64) {
        self.core.set_origin(origin_ns);
    }
    fn clock(&self) -> &dyn Clock {
        self.core.clock.as_ref()
    }
    fn supports_response_streaming(&self) -> bool {
        false
    }
    fn inference_dimensions(&self, _turn: &TurnToSend) -> ModelEndpoint {
        ModelEndpoint {
            endpoint_url: None,
            model: Some(self.core.model.clone()),
        }
    }

    fn prepare_measurement<'a>(
        &'a self,
        turn: &mut PreparedTurn,
        context: &mut MeasuredContext,
    ) -> Result<Option<Box<dyn WorkerOperationGuard + 'a>>> {
        let uuid = turn.request.uuid;
        ensure!(
            !self.prepared.borrow().contains_key(&uuid),
            "duplicate dry_run operation identity"
        );
        let assignment = self
            .placement
            .as_ref()
            .map(|placement| {
                placement.assign(
                    uuid,
                    context.metadata.correlation_id.as_deref(),
                    turn.request.is_final_turn,
                    turn.parent_correlation_id.as_deref(),
                    turn.is_spawn,
                )
            })
            .transpose()?;
        let (contention_override, multipliers) = match (&self.placement, &assignment) {
            (Some(placement), Some(assignment)) => {
                context.metadata.worker_id = Some(placement.labels[assignment.worker].clone());
                context.metadata.worker_assignment_index = Some(assignment.index);
                (
                    (placement.contention_scope == VirtualContentionScope::WorkerLocal)
                        .then(|| assignment.worker_inflight()),
                    placement.profiles[assignment.worker],
                )
            }
            _ => (None, (1.0, 1.0)),
        };
        self.prepared.borrow_mut().insert(
            uuid,
            ScheduledFabrication {
                start_abs: self.core.origin_ns.get() + context.arrival_ns,
                isl: context.input_length as u64,
                osl: context.requested_output_length,
                contention_override,
                multipliers,
            },
        );
        Ok(Some(Box::new(FakeOperationGuard {
            sink: self,
            uuid,
            _assignment: assignment,
        })))
    }
}

#[async_trait(?Send)]
impl Dispatcher for FakeDispatcher {
    fn finalize_dispatch_report(
        &self,
        report: &mut PendingRequestReport,
        settlement: OperationSettlement,
    ) -> std::result::Result<(), RequestReportError> {
        let policy = report
            .data_policy
            .ok_or(RequestReportError::InvalidLifecycle)?;
        if !policy.retain_raw_exchange() || !policy.allow_content_diagnostics() {
            return Err(RequestReportError::InvalidLifecycle);
        }
        self.reconcile_attempt(report, settlement)?;
        let reason = if settlement.terminal == ReplayTerminalStatus::Canceled {
            PayloadAbsenceReason::CanceledWithoutPayload
        } else {
            PayloadAbsenceReason::NoResponseProduced
        };
        report.finalize_open_response_capture(reason)
    }

    async fn dispatch_collect(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        report.data_policy = Some(turn.data_policy);
        let aiperf_core::request_execution::dispatch::PreparedEndpointBinding::Prepared(reference) =
            &turn.endpoint;
        report.prepared_endpoint = Some(reference.clone());
        if !turn.data_policy.retain_raw_exchange() || !turn.data_policy.allow_content_diagnostics()
        {
            let _ = report.freeze_settlement(OperationSettlement {
                terminal: ReplayTerminalStatus::Failed,
                at_ns: self.core.rel_ns(self.core.clock.now_ns()),
            });
            let _ = report.freeze_control(None);
            let _ =
                report.prove_exchange_absent(PayloadAbsenceReason::PreparationFailedWithoutPayload);
            let _ =
                report.prove_response_absent(PayloadAbsenceReason::PreparationFailedWithoutPayload);
            anyhow::bail!(
                "dry_run ordinary dispatch does not support restricted transient content"
            );
        }
        report.begin_response_capture()?;
        let uuid = turn.request.uuid;
        // Graph admission has no scheduled context; its established clock/request
        // projection stays distinct from the scheduled arrival/placement hook.
        let prepared =
            self.prepared
                .borrow_mut()
                .remove(&uuid)
                .unwrap_or_else(|| ScheduledFabrication {
                    start_abs: self.core.clock.now_ns(),
                    isl: turn.request.input_length as u64,
                    osl: turn.request.max_output_tokens,
                    contention_override: None,
                    multipliers: (1.0, 1.0),
                });
        // The fabricated payload is read only by the raw-exchange capture in
        // `FakeFabricator::fabricate`, so materialize it only when one was
        // demanded. Otherwise the whole body was copied (a `Views` body) or
        // JSON-emitted (a `Plan`) per request and immediately dropped, because
        // `raw_exchange` is off by default.
        //
        // Skipping the call cannot hide a preparation failure for a body that
        // reached dispatch: `RequestBody::planned` rejects any plan that is not
        // store-free, which is exactly the precondition `materialize_standalone`
        // needs; `Wire` and `Views` project infallibly; and a `serde_json::Value`
        // cannot hold a non-finite float, so its emitter cannot fail. Only the
        // `WebSocket` arm is fallible, and a WebSocket body does not reach the
        // HTTP dispatch path — the strict-preparation test injects one directly.
        let request_payload = if report.demand.raw_exchange {
            match &turn.request.body {
                Some(body) => match body.to_wire() {
                    Ok(payload) => payload,
                    Err(error) => {
                        report.freeze_settlement(OperationSettlement {
                            terminal: ReplayTerminalStatus::Failed,
                            at_ns: self.core.rel_ns(self.core.clock.now_ns()),
                        })?;
                        report.freeze_control(None)?;
                        report.prove_exchange_absent(
                            PayloadAbsenceReason::PreparationFailedWithoutPayload,
                        )?;
                        report.prove_response_absent(
                            PayloadAbsenceReason::PreparationFailedWithoutPayload,
                        )?;
                        return Err(error.into());
                    }
                },
                None => Bytes::new(),
            }
        } else {
            Bytes::new()
        };
        self.core
            .fabricate(
                FabricationRequest {
                    observer,
                    uuid,
                    isl: prepared.isl,
                    osl: prepared.osl,
                    start_abs: prepared.start_abs,
                    cancel_after_ns: turn.request.cancel_after_ns,
                    request_payload,
                    recorded: RecordedLatency {
                        api_time_ns: turn.request.recorded_api_time_ns,
                        ttft_ns: turn.request.recorded_ttft_ns,
                    },
                    contention_override: prepared.contention_override,
                    latency_multipliers: prepared.multipliers,
                    on_first_token,
                },
                report,
            )
            .await
    }

    fn inference_dimensions(
        &self,
        _request: &aiperf_core::request_execution::dispatch::Request,
    ) -> ModelEndpoint {
        ModelEndpoint {
            endpoint_url: Some("dry_run://sim".to_string()),
            model: Some(self.core.model.clone()),
        }
    }

    fn supports_response_streaming(&self) -> bool {
        false
    }
}

/// One synthetic output-token surface form. Cosmetic: output-length metrics come
/// from the fabricated observer usage, not from parsing this text.
const SYNTHETIC_TOKEN: &str = "x";

/// Build the joined synthetic assistant text for `osl` tokens.
fn synthetic_text(osl: usize) -> String {
    SYNTHETIC_TOKEN.repeat(osl)
}

#[cfg(test)]
mod tests;
