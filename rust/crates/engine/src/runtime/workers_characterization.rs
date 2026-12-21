// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure worker materialization and single-reactor pacing controls.

use crate::phase::execute::plan::{NativeStaticAccuracyPlan, NativeWorkloadPlanExtension};
use crate::runtime as worker_runtime;

use crate::request::turn_execution::RequestExecutorFactory;
use crate::runtime::extensions::AIPerfRegistry;
use aiperf_core::protocol::protocol_dto::PhaseSpec;
use serde_json::json;
use std::sync::Arc;
use {
    aiperf_workloads::input::dataset_builders::SyntheticDatasetBuildContext,
    aiperf_workloads::input::dataset_builders::build_synthetic_dataset,
};
#[path = "../../tests/runtime/support/worker_inputs.rs"]
mod worker_inputs;
use worker_inputs::*;

/// The prepared endpoint table factory the credit-materialization tests
/// resolve through, built exactly as `compose_sidecars` builds it.
fn prepared_table_factory(
    registry: &AIPerfRegistry,
) -> Arc<aiperf_workloads::input::endpoint_table::NativePreparedEndpointTableFactory> {
    Arc::new(
        aiperf_workloads::input::endpoint_table::NativePreparedEndpointTableFactory::new(
            registry.endpoints().clone(),
            endpoint_profile("http://127.0.0.1:1"),
        ),
    )
}

/// A worker rebuilding an identity-only credit must produce the SAME request
/// the issuer would have.
///
/// This is the invariant the whole thin-credit split rests on, and the one
/// that fails silently: a worker materializing from a differently-seeded or
/// differently-partitioned source would still emit valid requests, just with
/// the wrong prompts and the wrong ISL, and every summary metric would look
/// plausible. Compared byte-for-byte on the serialized body, plus the
/// derived length and model, against the issuer's own `build_first_turn`.
#[test]
fn a_worker_rebuilds_a_deferred_credit_byte_identically() {
    use aiperf_core::model::exchange::credit::CreditIdentity;
    use aiperf_workloads::multiturn::{
        ConversationSource, NativeDatasetConversationSource, WorkerMaterializationRecipe,
    };

    let registry = AIPerfRegistry::builtin().unwrap();
    let prepared = build_dataset(&registry, 8, 1);
    let endpoints = prepared_table_factory(&registry);

    let source = || {
        NativeDatasetConversationSource::sequential_with_prepared_resolver(
            prepared.full_view(),
            "mock-model",
            FIXED_OSL,
            endpoints.coordinator_resolver().unwrap(),
        )
        .unwrap()
        // Neither the issuer nor the worker may tokenize on the request
        // path: every reachable tokenizer is a tripwire.
        .with_response_tokenizer(Arc::new(
            aiperf_core::tokenizers::RequestPathTripwireTokenizer,
        ))
    };

    // The issuer's eager path, and a worker's replay of the same credit.
    let mut issuer = source();
    let materializer = WorkerMaterializationRecipe::from_resident_view(
        prepared.full_view(),
        "mock-model",
        Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
        Arc::new(aiperf_core::tokenizers::RequestPathTripwireTokenizer),
        FIXED_OSL,
    )
    .build(endpoints.coordinator_resolver().unwrap());

    for _ in 0..8 {
        let sampled = issuer.next(None).unwrap();
        let eager = sampled.build_first_turn(None, Default::default()).unwrap();
        let rebuilt = materializer
            .materialize(
                &CreditIdentity {
                    cache_bust: None,
                    conversation_id: eager.conversation_id.clone(),
                    x_correlation_id: eager.x_correlation_id.clone(),
                    turn_index: eager.turn_index,
                    num_turns: eager.num_turns,
                },
                uuid::Uuid::nil(),
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .expect("the worker can rebuild every credit the issuer can draw");
        assert_eq!(
            rebuilt.request_body, eager.request_body,
            "worker-rebuilt body differs from the issuer's for conversation {:?}",
            eager.conversation_id
        );
        assert_eq!(
            rebuilt.input_length, eager.input_length,
            "worker-rebuilt ISL differs for conversation {:?}",
            eager.conversation_id
        );
        assert_eq!(rebuilt.max_output_tokens, eager.max_output_tokens);
        assert_eq!(rebuilt.effective_model, eager.effective_model);
    }
}

/// The issuer's identity-only turn must carry the accounting facts admission
/// and arrival depend on, even though it carries no body.
///
/// If these came out zero the run would still complete and still report the
/// worker's ISL, but concurrency admission and the coordinator's arrival
/// facts would have been computed against nothing.
#[test]
fn a_deferred_turn_still_carries_its_scheduling_identity() {
    use aiperf_workloads::multiturn::{ConversationSource, NativeDatasetConversationSource};

    let registry = AIPerfRegistry::builtin().unwrap();
    let prepared = build_dataset(&registry, 4, 1);
    let endpoints = prepared_table_factory(&registry);
    let mut source = NativeDatasetConversationSource::sequential_with_prepared_resolver(
        prepared.full_view(),
        "mock-model",
        FIXED_OSL,
        endpoints.coordinator_resolver().unwrap(),
    )
    .unwrap();

    let sampled = source.next(None).unwrap();
    // Deferred FIRST: the assertion below is that this path leaves the
    // walking state unbuilt, which an earlier eager build would mask.
    let deferred = sampled
        .build_deferred_turn(0, None, Default::default())
        .unwrap();

    assert!(deferred.deferred_body, "the turn must be marked deferred");
    assert!(
        !sampled.has_walking_state(),
        "an identity-only credit must not build the conversation-walking state —              that state is the worker's job, and constructing it on the issuer is              exactly the per-request cost the deferred path exists to avoid"
    );
    // Materialization rebuilds the already-issued turn, not a second request.
    // Carry its UUID rather than claiming the coordinate again.
    let minted_before = source.identity_mint().unwrap().borrow().len();
    let eager = sampled
        .build_first_turn(
            None,
            aiperf_core::dispatch::turn::TurnBuildOptions {
                request_id: Some(deferred.uuid),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(deferred.uuid, eager.uuid);
    assert_eq!(
        source.identity_mint().unwrap().borrow().len(),
        minted_before
    );
    assert!(
        sampled.has_walking_state(),
        "materializing on the issuer must still build the walking state"
    );
    assert!(
        deferred.request_body.is_none(),
        "a deferred turn must not carry a body"
    );
    assert_eq!(deferred.conversation_id, eager.conversation_id);
    assert_eq!(deferred.x_correlation_id, eager.x_correlation_id);
    assert_eq!(deferred.turn_index, eager.turn_index);
    assert_eq!(deferred.num_turns, eager.num_turns);
    assert_eq!(
        deferred.input_length, eager.input_length,
        "authored ISL must match what materialization derives, or admission \
         and arrival accounting drift from the record"
    );
    assert_eq!(deferred.max_output_tokens, eager.max_output_tokens);
}

/// Exercise the production centralized pipeline at W=4 without real-clock
/// wakeup jitter. The dry-run executor stays on the issuer's reactor; this
/// proves the full-rate grid, not OS-thread placement.
#[test]
fn centralized_paces_full_rate_on_sim_clock() {
    use std::rc::Rc;

    use aiperf_core::clock::Clock;
    use aiperf_core::clock::RealClockAnchor;
    use aiperf_core::clock::SimClock;
    use aiperf_core::clock::drive_sim;

    use crate::request::transport::dry_run::{DryRunTransportConfigV2, FakeRequestExecutorFactory};
    use crate::request::turn_execution::ExecutionBackendConfig;
    use crate::runtime::execute::{
        entrypoints::execute_scheduled_native,
        sidecars::{BuiltinNativeSidecarResourceFactory, NativeSidecarResourceFactory},
    };
    use aiperf_core::request_execution::dispatch::RequestExecutor;

    const WORKERS: usize = 4;
    const REQUESTS: u64 = 40;
    const INTERVAL_NS: i64 = 20_000_000; // 50 requests/s, not 50/W or 50*W.

    struct SimulatedWorkers(FakeRequestExecutorFactory);

    impl RequestExecutorFactory for SimulatedWorkers {
        fn build(&self, config: ExecutionBackendConfig) -> anyhow::Result<Rc<dyn RequestExecutor>> {
            assert_eq!(config.workers, WORKERS, "exercise the unsliced W=4 issuer");
            assert!(config.coordinator_clock.is_virtual());
            self.0.build(config)
        }
    }

    let registry = AIPerfRegistry::builtin().unwrap();
    let artifact_dir = tempfile::tempdir().unwrap();
    let phase: PhaseSpec = serde_json::from_value(json!({
        "type": "constant",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": REQUESTS,
        "rate": 50.0,
    }))
    .unwrap();
    let spec = plan_with_dispatch(
        "http://127.0.0.1:1",
        artifact_dir.path(),
        WORKERS,
        build_dataset(&registry, REQUESTS as usize, 1),
        phase,
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    let params: DryRunTransportConfigV2 = serde_json::from_value(json!({
        "ttft_ms": 8.0, "itl_ms": 2.0,
        "ttft_jitter_cv": 0.0, "itl_jitter_cv": 0.0, "clock": "sim"
    }))
    .unwrap();
    let factory = Arc::new(SimulatedWorkers(FakeRequestExecutorFactory::new(
        params.params(),
    )));
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        // Enter below the public virtual-clock worker reduction so this
        // fixture really reaches run_centralized with four configured workers.
        let mut sidecars = BuiltinNativeSidecarResourceFactory
            .prepare(&spec, runtime_clock, RealClockAnchor::now(), &registry)
            .await
            .unwrap();
        // This entrypoint is below the run supervisor, so the fixture owns
        // the same virtual inline output worker that supervisor would install.
        let output = crate::kernel::output_worker::OutputWorker::start_for_clock(true).unwrap();
        sidecars.output_worker = Some(output.handle());
        let report = execute_scheduled_native(
            spec,
            None,
            &mut sidecars,
            factory,
            &registry,
            None,
            None,
            None,
        )
        .await;
        sidecars.output_worker = None;
        output.shutdown().await.unwrap();
        let report = report.expect("simulated centralized run must complete");
        assert_eq!(report_error_count(&report), 0, "{report:?}");
    });
    assert!(!outcome.deadlocked);
    let rows = read_records(artifact_dir.path());
    assert_eq!(rows.len(), REQUESTS as usize);
    let mut issued: Vec<i64> = rows
        .iter()
        .map(|row| {
            row["metadata"]["credit_issued_monotonic_ns"]
                .as_i64()
                .expect("record carries its virtual issuance timestamp")
        })
        .collect();
    issued.sort_unstable();
    let offsets: Vec<i64> = issued.iter().map(|ns| ns - issued[0]).collect();
    let expected: Vec<i64> = (0..REQUESTS).map(|n| n as i64 * INTERVAL_NS).collect();
    assert_eq!(offsets, expected, "one global 20ms tick per request at W=4");
}
