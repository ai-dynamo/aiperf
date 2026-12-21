// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The per-trial request plane: one runtime-owned constructor for eval.
//!
//! An eval worker never composes runtime internals itself. It lowers its
//! authored endpoint profile through the run's standard validator and hands
//! the result to [`TrialRequestPlane::open`], which builds exactly the
//! composition `aiperf profile` uses: a `ConfiguredDispatcher` over the
//! endpoint profile's `RequestExecutor` with a per-trial `RunCapture`, under
//! a `ScheduledRuntime` built with no stop limits. Because the collector
//! buffers records until `finish`, one runtime per trial is what makes
//! per-trial records durable per trial.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use anyhow::Result;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::dispatch::identity::{IdentityKind, IdentityScope};
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_workloads::timing::StopConfig;
use {
    aiperf_core::endpoints::EndpointRegistry, aiperf_core::endpoints::PreparedEndpointTable,
    aiperf_core::endpoints::RawEndpointConfig,
};

use crate::kernel::native_measurement::{NativeMeasuredRuntime, native_measured_runtime};
use aiperf_core::endpoints::profile_validation::PreparedEndpointProfile;
use aiperf_core::request_execution::dispatch::RequestExecutor;
use aiperf_workloads::scheduled_phase::measurement::finish_native_at;
use aiperf_workloads::scheduling::scheduled::ScheduledRuntime;
use {
    crate::capture::execute::capture::ConfiguredDispatcher,
    crate::capture::execute::capture::RunCapture,
    crate::capture::execute::capture_service::CaptureService,
    crate::capture::execute::capture_service::CaptureServiceRequest,
    crate::capture::execute::capture_service::RunCapturePolicy,
};
use {
    crate::request::turn_execution::ExecutionBackendConfig,
    crate::request::turn_execution::ExecutionTransportPolicy,
    crate::request::turn_execution::HttpExecutionFactory,
    crate::request::turn_execution::RequestExecutorFactory,
    aiperf_core::endpoints::PreparedEndpointTableFactory,
};

use {
    crate::phase::agent::session_runner::AgentSessionRunner,
    crate::phase::agent::session_runner::SessionEnvelope,
};

/// Worker-local table factory over the profile's already-validated config.
/// The validator prepared once and retained the effective raw form; preparing
/// from it again is deterministic, so each worker rebuilds its own table (the
/// table is `Rc`-bound and cannot cross threads).
pub(super) struct TrialEndpointTableFactory {
    /// The profile's effective raw endpoint configuration.
    pub(super) config: RawEndpointConfig,
    /// The profile's canonical endpoint identity.
    pub(super) endpoint_id: aiperf_core::registry::registry_id::RegistryId,
}

impl PreparedEndpointTableFactory for TrialEndpointTableFactory {
    fn prepare_worker(&self) -> Result<PreparedEndpointTable> {
        let endpoint = EndpointRegistry::builtin()
            .map_err(|error| anyhow::anyhow!("building the endpoint registry: {error}"))?
            .prepare(&self.endpoint_id, self.config.clone())
            .map_err(|error| anyhow::anyhow!("preparing the trial endpoint: {error}"))?;
        let mut table = PreparedEndpointTable::new();
        table
            .push(endpoint)
            .map_err(|error| anyhow::anyhow!("registering the trial endpoint: {error}"))?;
        Ok(table)
    }
}

/// One trial's composed request plane and its retained finalize inputs.
///
/// The runtime is the public face (the session runner issues through it); the
/// capture and the backend stay retained so [`TrialRequestPlane::finish`]
/// can drain and finalize the trial's records after the runner returns.
pub struct TrialRequestPlane {
    runtime: Rc<ScheduledRuntime>,
    /// The runtime's native measurement, finalized into its report.
    native_metrics: Rc<aiperf_results::metrics::observer::NativeMetricsObserver>,
    #[cfg(feature = "test-util")]
    identity_scope: IdentityScope,
    capture: Rc<RunCapture>,
    execution_backend: Rc<dyn RequestExecutor>,
    dispatcher: Rc<ConfiguredDispatcher>,
    endpoint: PreparedEndpointReference,
    envelope: SessionEnvelope,
    clock: Rc<dyn Clock>,
    metrics_config: MetricsConfig,
}

impl TrialRequestPlane {
    /// Native eval has no client tokenizer. Counts and derived token metrics
    /// therefore use endpoint usage explicitly; absent usage stays absent.
    pub const TOKEN_SOURCE: &'static str = "server_reported";

    /// Compose one trial's request plane from its prepared endpoint profile and
    /// stable run identity. Opening claims `identity_scope` in its run-wide mint;
    /// a second plane on the same seed/phase/lane fails before any traffic.
    ///
    /// The runtime enforces no stop limits (`enforce_stop = false`): an eval
    /// trial's stops come from the agent's own limits and latches, never
    /// from phase bounds, which eval does not have.
    ///
    /// `raw_capture` is the trial's single raw-capture decision (the native
    /// eval capture lane): it sets `ExecutionTransportPolicy`
    /// `raw_capture` and `RunCapturePolicy::is_raw_enabled` together, exactly
    /// as the profile path sets both from `request.artifacts.raw_path.is_some()`
    /// (`compose_sidecars`). The two flags are one decision: the transport
    /// flag is what makes the sink take the request-payload handle and retain
    /// responses, and the capture flag is what retains the joined exchange, so
    /// setting only one would hand the artifact writer records with an empty
    /// payload or drop the exchange the transport retained.
    pub fn open(
        profile: &PreparedEndpointProfile,
        clock: Rc<dyn Clock>,
        raw_capture: bool,
        records: Option<Rc<dyn aiperf_results::records::writers::CompletedRecordSink>>,
        identity_scope: IdentityScope,
    ) -> Result<Self> {
        // Reserve this plane's coordinates before any session can exist. The
        // marker is internal custody, not an emitted request; it makes a second
        // plane on the same run/phase/lane fail at open rather than at its first
        // colliding request. Rebuilding this same plane reuses its scope without
        // claiming another marker.
        identity_scope
            .mint
            .borrow_mut()
            .mint(
                IdentityKind::Request,
                identity_scope.coordinate("eval-trial-plane-scope", 0, 0, 0, 0),
            )
            .map_err(|error| anyhow::anyhow!("duplicate eval trial identity scope: {error}"))?;
        let start_ns = clock.now_ns();
        let metrics = MetricsConfig {
            use_server_token_count: true,
            ..MetricsConfig::default()
        };
        let execution_backend = HttpExecutionFactory.build_with_http_client(
            ExecutionBackendConfig {
                workers: 1,
                coordinator_clock: clock.clone(),
                real_clock_anchor: RealClockAnchor::now(),
                base_urls: profile.profile.config.urls.clone(),
                model: profile.model.clone(),
                transport: ExecutionTransportPolicy {
                    raw_capture,
                    // The trial plane dispatches against the same prepared
                    // endpoint contract as the profile path: the validated
                    // profile's client carries the authored timeout, TLS
                    // verification, and connect-retry policy, and
                    // `HttpSinkBuilder` copies those policy fields over the
                    // client unconditionally, so they must be carried rather
                    // than defaulted.
                    ..ExecutionTransportPolicy::from_prepared_profile(&profile.profile)
                },
                prepared_endpoints: Some(Arc::new(TrialEndpointTableFactory {
                    config: profile.profile.config.clone(),
                    endpoint_id: profile.profile.endpoint_id.clone(),
                })),
                credit_materializer: None,
                worker_labels: None,
                virtual_worker_width: None,
                token_accounting: None,
                content_server_base: None,
            },
            profile.profile.client.clone(),
        )?;
        // Origin and measurement binding run before any dispatch, exactly as
        // the profile path's async block does.
        execution_backend.set_run_origin(start_ns)?;
        let prepared = CaptureService::build(CaptureServiceRequest {
            request_checkpoint: None,
            output_worker: None,
            selected_outputs: None,
            profile_contract:
                aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
            clock: clock.clone(),
            origin_ns: start_ns,
            metrics_config: metrics.clone(),
            policy: RunCapturePolicy {
                is_raw_enabled: raw_capture,
                needs_live_record: records.is_some(),
                needs_adaptive_record: false,
                is_exact_fold: false,
                // A classified context-overflow record stays in the trial's
                // records: it is verified and counted in the denominator.
                drops_agentic_overflow_records: false,
            },
            issuance: crate::kernel::distributed_hooks::issuance_authority_from_env(),
            phase_ordinal_bases: HashMap::new(),
            lane_paths: crate::kernel::output_worker::RecordLanePaths::default(),
            execution_backend: execution_backend.clone(),
            model: profile.model.clone(),
            worker_label: None,
            prefix_cache_lookup: None,
        })?;
        let dispatcher = prepared.dispatcher;
        let NativeMeasuredRuntime {
            runtime,
            native_metrics,
        } = native_measured_runtime(
            clock.clone(),
            start_ns,
            dispatcher.clone(),
            StopConfig::default(),
            false,
            metrics.clone(),
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );
        runtime
            .configure_identity_scope(identity_scope.clone())
            .map_err(|error| anyhow::anyhow!("configuring eval trial identity scope: {error:#}"))?;
        if let Some(records) = records {
            prepared.capture.configure_completion_records(records);
            // Completion rows request an authoritative ingest. Enroll its terminal
            // owner in the same READY join as every other scheduled consumer.
            runtime.add_record_processor(Rc::new(
                crate::capture::execute::capture::CapturePhaseProcessor {
                    capture: prepared.capture.clone(),
                    phase: aiperf_core::model::metrics::Phase::Profiling,
                    identity: aiperf_workloads::scheduling::phase_identity::PhaseIdentity {
                        phase_index: 0,
                        authored_phase_index: None,
                        phase_name: "eval".into(),
                        phase_kind: aiperf_workloads::timing::PhaseKind::Profiling,
                        profiling_index: None,
                    },
                    has_credit_timestamp: true,
                    fanout: None,
                },
            ));
        }
        // Model calls carry pre-built bodies (see `AuthoredTurn::request_headers`).
        let endpoints = EndpointRegistry::builtin()
            .map_err(|error| anyhow::anyhow!("building the endpoint registry: {error}"))?;
        let envelope = SessionEnvelope::from_endpoint_profile(
            &profile.profile,
            &endpoints,
            profile.model.clone(),
        )
        .map_err(|error| anyhow::anyhow!("resolving the trial endpoint headers: {error}"))?;
        Ok(Self {
            runtime,
            native_metrics,
            #[cfg(feature = "test-util")]
            identity_scope,
            capture: prepared.capture,
            execution_backend,
            dispatcher,
            endpoint: PreparedEndpointReference {
                key: EndpointKey::from_index(0),
                endpoint_id: profile.profile.endpoint_id.clone(),
            },
            envelope,
            clock,
            metrics_config: metrics,
        })
    }

    /// The trial's runtime; the session runner issues turns through it.
    pub fn runtime(&self) -> &Rc<ScheduledRuntime> {
        &self.runtime
    }

    /// Retain the validated upstream's backend policy after listener substitution.
    pub fn set_codex_instructions(&mut self, enabled: bool) {
        self.envelope.uses_codex_instructions = enabled;
    }

    /// The prepared endpoint reference every turn of the trial binds to.
    pub fn endpoint(&self) -> &PreparedEndpointReference {
        &self.endpoint
    }

    /// The trial's effective wire model.
    pub fn model(&self) -> &str {
        &self.dispatcher.model
    }

    /// Compose the trial's session runner over this plane.
    pub fn session_runner(
        &self,
        trajectories: Rc<crate::kernel::agent::trajectory::TrajectoryStore>,
    ) -> AgentSessionRunner {
        AgentSessionRunner::new(self, trajectories)
    }

    /// The plane's retained profile-side envelope facts (the session runner
    /// clones them at construction).
    pub fn session_envelope(&self) -> &SessionEnvelope {
        &self.envelope
    }

    /// The capture bound to the dispatcher (test seam for the composition
    /// claim: the dispatcher's capture is this plane's capture).
    #[cfg(test)]
    pub fn capture(&self) -> &Rc<RunCapture> {
        &self.capture
    }

    /// The dispatcher the runtime issues through (test seam for the
    /// composition claim).
    #[cfg(test)]
    pub fn dispatcher(&self) -> &Rc<ConfiguredDispatcher> {
        &self.dispatcher
    }

    /// Wrap the real capture terminal owner before dispatch in an integration fixture.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn gate_terminal_processor(
        &mut self,
        gate: impl FnOnce(
            Rc<dyn aiperf_core::model::exchange::dispatch::TurnRecordProcessor>,
        )
            -> Rc<dyn aiperf_core::model::exchange::dispatch::TurnRecordProcessor>,
    ) -> Result<()> {
        let measured = native_measured_runtime(
            self.clock.clone(),
            self.capture.origin_ns,
            self.dispatcher.clone(),
            StopConfig::default(),
            false,
            self.metrics_config.clone(),
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );
        self.runtime = measured.runtime;
        self.native_metrics = measured.native_metrics;
        self.runtime
            .configure_identity_scope(self.identity_scope.clone())
            .map_err(|error| {
                anyhow::anyhow!("reconfiguring eval trial identity scope: {error:#}")
            })?;
        self.runtime.add_record_processor(gate(Rc::new(
            crate::capture::execute::capture::CapturePhaseProcessor {
                capture: self.capture.clone(),
                phase: aiperf_core::model::metrics::Phase::Profiling,
                identity: aiperf_workloads::scheduling::phase_identity::PhaseIdentity {
                    phase_index: 0,
                    authored_phase_index: None,
                    phase_name: "eval".into(),
                    phase_kind: aiperf_workloads::timing::PhaseKind::Profiling,
                    profiling_index: None,
                },
                has_credit_timestamp: true,
                fanout: None,
            },
        )));
        Ok(())
    }

    /// Close the trial: freeze the runtime's report, drain the worker's
    /// records, finalize the capture into the trial's standard records, and
    /// shut the backend down. Returns the report and the finalized records.
    pub async fn finish(self, strategy: &str) -> Result<FinishedRequestPlane> {
        // Settlement wakes the session before detached terminal processors run.
        // Join their report ownership and retain errors before sealing the cohort.
        let terminal = self.runtime.finalize_terminal_processing().await;
        debug_assert!(!terminal.has_checked_invariant());
        let processed = terminal.ordinary_error.map_or(Ok(()), Err);
        let report = finish_native_at(
            &self.runtime,
            self.native_metrics.as_ref(),
            self.clock.now_ns(),
            strategy,
            None,
        );
        let issued_times = report
            .turns
            .iter()
            .map(|turn| (turn.uuid, turn.issued_offset_ns))
            .collect();
        // This final barrier includes transport cleanup and keeps both the
        // ready-report pump and bounded execution-credit consumer driving.
        let sealed = self.dispatcher.reports.seal_reports().await;
        let finalized = crate::kernel::shutdown::finish_with_shutdown(
            processed,
            sealed,
            "attempt report cohort",
        );
        let records = finalized.and_then(|()| {
            let drained = self.execution_backend.drain_records(self.clock.now_ns())?;
            self.capture.finish(&issued_times, drained)
        });
        let shutdown = self.execution_backend.shutdown().await;
        let records =
            crate::kernel::shutdown::finish_with_shutdown(records, shutdown, "trial backend")?;
        Ok(FinishedRequestPlane {
            report,
            records,
            metrics_config: self.metrics_config,
        })
    }
}

/// A closed trial's frozen report and finalized standard records.
pub struct FinishedRequestPlane {
    /// The runtime's scheduled-run report (its `session_retire_errors` mark a
    /// trial's record completeness).
    pub report: aiperf_workloads::scheduling::scheduled::ScheduledRunReport,
    /// The trial's finalized standard request records, in dispatch order.
    pub records: Vec<CapturedRecord>,
    /// The exact ingestion policy; row writers must not project these records
    /// under a different client/server token-accounting mode.
    pub metrics_config: MetricsConfig,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_scope() -> IdentityScope {
        IdentityScope {
            seed: 5,
            phase: "eval".to_owned(),
            lane: aiperf_core::dispatch::identity::absolute_lane(0, 0),
            mint: Default::default(),
        }
    }

    /// The profile the composition test opens (no dial at open).
    fn test_profile() -> PreparedEndpointProfile {
        test_profile_with_url("http://127.0.0.1:1/v1")
    }

    /// The profile fixture at one endpoint URL (no dial at open).
    fn test_profile_with_url(url: &str) -> PreparedEndpointProfile {
        let run = aiperf_core::config::model::BenchmarkRun {
            benchmark_id: "test".to_owned(),
            artifact_dir: std::path::PathBuf::new(),
            cfg: aiperf_core::config::model::BenchmarkConfig {
                endpoint: Some(
                    serde_json::from_value(serde_json::json!({
                        "type": "chat",
                        "urls": [url],
                        "url_strategy": "round_robin",
                        "streaming": true,
                        "use_legacy_max_tokens": false, "use_server_token_count": false,
                        "per_chunk_usage": false, "timeout_seconds": 21600.0,
                        "connection_reuse": "pooled", "ssl_verify": true,
                        "connection_limit": 2500, "keepalive_timeout": 300.0,
                        "download_video_content": false, "polling_interval_seconds": 0.1,
                        "extra": {}, "headers": {}, "http2": false,
                        "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
                        "wait_for_model_mode": "inference", "proxy_from_env": false
                    }))
                    .expect("the endpoint profile decodes"),
                ),
                ..Default::default()
            },
            cli_command: None,
            label: "test".to_owned(),
            random_seed: None,
            planned_replay_traces: Default::default(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: Default::default(),
        };
        let endpoints = EndpointRegistry::builtin().expect("builtin registry");
        let validated = aiperf_core::endpoints::profile_validation::validate_endpoint_profiles_v2(
            &run, &endpoints,
        )
        .expect("the loopback profile validates")
        .into_iter()
        .next()
        .expect("one validated profile");
        PreparedEndpointProfile {
            profile: validated,
            model: "mock".to_owned(),
        }
    }

    /// The composition claim: the trial runtime's
    /// dispatcher is the `ConfiguredDispatcher` this plane built, bound to the
    /// plane's own capture and execution backend — the same composition
    /// `aiperf profile` uses.
    #[test]
    fn open_composes_configured_dispatcher_over_the_profile_executor() {
        let clock: Rc<dyn Clock> = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
        let plane = TrialRequestPlane::open(&test_profile(), clock, false, None, identity_scope())
            .expect("open the plane");
        assert!(
            Rc::ptr_eq(plane.capture(), &plane.dispatcher().capture),
            "the dispatcher's capture is the plane's capture"
        );
        assert!(
            Rc::ptr_eq(
                &plane.dispatcher().execution_backend,
                &plane.execution_backend
            ),
            "the dispatcher's backend is the plane's backend"
        );
        assert_eq!(plane.dispatcher().model, "mock");
        assert!(plane.metrics_config.use_server_token_count);
        assert_eq!(TrialRequestPlane::TOKEN_SOURCE, "server_reported");
    }

    #[test]
    fn duplicate_trial_lane_fails_closed_before_traffic() {
        let scope = identity_scope();
        let clock: Rc<dyn Clock> = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
        let plane =
            TrialRequestPlane::open(&test_profile(), clock.clone(), false, None, scope.clone())
                .expect("open the first plane");
        assert_eq!(
            plane.runtime().identity_basis(),
            aiperf_workloads::multiturn::IdentityBasis::RunWide
        );
        let error = TrialRequestPlane::open(&test_profile(), clock, false, None, scope)
            .map(|_| ())
            .expect_err("a duplicate lane must not open another plane");
        assert!(
            format!("{error:#}").contains("duplicate eval trial identity scope"),
            "{error:#}"
        );
    }
}
