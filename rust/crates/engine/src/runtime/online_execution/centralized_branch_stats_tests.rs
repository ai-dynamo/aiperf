// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real centralized composition preserves a supported zero branch snapshot.

use std::rc::Rc;
use std::sync::{Arc, Mutex};

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::model::report::report_output::BranchStats;
use serde_json::json;

use crate::runtime::execute::{
    entrypoints::execute_scheduled_native,
    sidecars::{BuiltinNativeSidecarResourceFactory, NativeSidecarResourceFactory},
};
use aiperf_core::request_execution::dispatch::RequestExecutor;
use aiperf_workloads::lowering::GraphWorkloadConfigV2;
use {
    crate::request::transport::dry_run::DryRunTransportConfigV2,
    crate::request::transport::dry_run::FakeRequestExecutorFactory,
};
use {
    crate::request::turn_execution::ExecutionBackendConfig,
    crate::request::turn_execution::RequestExecutorFactory,
};
use {
    crate::runtime::online_execution::NativeOnlineTokenizerSourceResolver,
    crate::runtime::online_execution::lower_legacy_agentic,
};

// Observe construction width only; the genuine dry-run executor and all
// production capture/report processing remain untouched.
struct WidthProbe {
    inner: FakeRequestExecutorFactory,
    widths: Arc<Mutex<Vec<usize>>>,
}

impl RequestExecutorFactory for WidthProbe {
    fn build(&self, config: ExecutionBackendConfig) -> anyhow::Result<Rc<dyn RequestExecutor>> {
        self.widths.lock().unwrap().push(config.workers);
        self.inner.build(config)
    }
}

#[test]
fn actual_legacy_centralized_composition_preserves_some_zero_at_one_and_two_workers() {
    // This witness requires the canonical ledger's AgenticReplayWorkload
    // override. It is intentionally root-only: Some(all-zero counters) must not
    // collapse into unsupported None.
    for workers in [1, 2] {
        let directory = tempfile::tempdir().unwrap();
        let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
        run.artifact_dir = directory.path().join("artifacts");
        run.random_seed = Some(42);
        run.cfg
            .runtime
            .get_or_insert_with(Default::default)
            .dispatch = Some(aiperf_core::config::model::DispatchMode::Centralized);
        run.cfg.trajectory_start_min_ratio = Some(0.0);
        run.cfg.trajectory_start_max_ratio = Some(0.0);
        let context = crate::runtime::graph_cycle_fixtures::context();
        let mut workload: GraphWorkloadConfigV2 = serde_json::from_value(json!({
            "worker_count": workers,
            "replay_engine": "trajectory",
            "tokenizer": {"name": "builtin"},
            "system_idle_gap_cap_seconds": 0.01,
            "dataset": {
                "type": "file", "format": "weka_trace", "sampling": "sequential",
                "prompts": {"corpus": "sonnet"},
                "synthesis": {
                    "speedup_ratio": 1.0, "prefix_len_multiplier": 1.0,
                    "prefix_root_multiplier": 1, "prompt_len_multiplier": 1.0,
                    "output_len_multiplier": 1.0, "cache_bust_target": "first_turn_prefix"
                },
                "records": {
                    "id": "root-only", "models": ["model"], "block_size": 8,
                    "hash_id_scope": "local",
                    "requests": [
                        {"t": 0.0, "type": "n", "model": "model", "in": 16, "out": 2, "hash_ids": [1,2], "api_time": 0.001},
                        {"t": 0.01, "type": "n", "model": "model", "in": 24, "out": 2, "hash_ids": [1,2,3], "api_time": 0.001},
                        {"t": 0.02, "type": "n", "model": "model", "in": 32, "out": 2, "hash_ids": [1,2,3,4], "api_time": 0.001}
                    ]
                }
            },
            "phases": [{
                "seamless": false, "type": "concurrency", "name": "profiling",
                "kind": "profiling", "exclude_from_results": false,
                "concurrency": 1, "requests": 2, "duration": 0.1,
                "grace_period": 0.0, "warmup_requests_per_lane": 1
            }]
        }))
        .unwrap();
        if workers == 1 {
            workload.replay_engine = None;
        }
        assert!(super::selects_trajectory_weka_lowering(&run, &workload).unwrap());
        let lowered = lower_legacy_agentic(
            &run,
            context.lowering_context(),
            &workload,
            &NativeOnlineTokenizerSourceResolver::default(),
        )
        .unwrap();
        assert_eq!(lowered.authored_phase_indices, [None, Some(0)]);
        assert_eq!(lowered.workers, workers);
        let aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(profiles) =
            &lowered.endpoint;
        assert!(!profiles.is_empty());
        assert!(profiles.iter().all(|profile| {
            profile.client.sse_error_policy
                == aiperf_core::model::exchange::measure::SseErrorPolicy::NamedEventsOnly
        }));
        assert!(context.endpoint_profiles().all(|(_, profile)| {
            profile.client.sse_error_policy
                == aiperf_core::model::exchange::measure::SseErrorPolicy::StructuredEnvelopes
        }));
        let registry = context.product_registry_handle();
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let params: DryRunTransportConfigV2 = serde_json::from_value(json!({
            "ttft_ms": 1.0, "itl_ms": 1.0,
            "ttft_jitter_cv": 0.0, "itl_jitter_cv": 0.0, "clock": "sim"
        }))
        .unwrap();
        let widths = Arc::new(Mutex::new(Vec::new()));
        let factory = Arc::new(WidthProbe {
            inner: FakeRequestExecutorFactory::new(params.params()),
            widths: widths.clone(),
        });
        let outcome = drive_sim(clock, move |_| async move {
            let mut sidecars = BuiltinNativeSidecarResourceFactory
                .prepare(
                    &lowered,
                    runtime_clock,
                    RealClockAnchor::now(),
                    registry.as_ref(),
                )
                .await
                .unwrap();
            let output = crate::kernel::output_worker::OutputWorker::start_for_clock(true).unwrap();
            sidecars.output_worker = Some(output.handle());
            let report = execute_scheduled_native(
                lowered,
                None,
                &mut sidecars,
                factory,
                registry.as_ref(),
                None,
                None,
                None,
            )
            .await;
            sidecars.output_worker = None;
            output.shutdown().await.unwrap();
            let report = report.unwrap();
            assert_eq!(report.branch_stats, Some(BranchStats::default()));
            assert!(!report.summary.was_cancelled);
            assert_eq!(
                serde_json::to_value(&report).unwrap()["branch_stats"],
                serde_json::to_value(BranchStats::default()).unwrap()
            );
        });
        assert!(!outcome.deadlocked);
        assert_eq!(&*widths.lock().unwrap(), &[workers]);
        // workers2 enters compose's ShardedShared -> run_centralized -> one
        // execute_scheduled_pipeline; dry_run does not prove OS-thread placement.
    }
}
