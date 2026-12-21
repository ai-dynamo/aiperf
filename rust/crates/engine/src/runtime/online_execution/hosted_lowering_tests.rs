// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The hosted entry point delegates to live lowering, including its refusals.

use super::*;
use crate::phase::execute::plan::NativeWorkloadPlanExtension;
use aiperf_workloads::plan::{CanonicalDatasetPlan, CanonicalWorkloadPlan};

fn native_plan_for_snapshot(plan: CanonicalWorkloadPlan) -> NativeWorkloadPlan {
    let CanonicalWorkloadPlan {
        benchmark_id,
        random_seed,
        planned_replay_traces,
        workers,
        artifact_dir,
        models,
        endpoint,
        dataset,
        tokenizer,
        prepared_tokenizer,
        phases,
        authored_phase_indices,
        metrics,
        live_stats_interval,
        artifacts,
        export,
        sidecars,
        user_files,
        failure_policy,
        ignore_trace_delays,
        dispatch_mode,
        virtual_worker_width,
        scenario,
        requested_workers,
        worker_reduction_reasons,
        recorded_replay_provenance,
        live_sweeps,
        native: (),
    } = plan;
    let dataset = match dataset {
        CanonicalDatasetPlan::PreparedLinear(input) => NativeDatasetPlan::PreparedLinear(input),
        CanonicalDatasetPlan::Graph(input) => NativeDatasetPlan::Graph(input),
        CanonicalDatasetPlan::StaticAccuracy(()) | CanonicalDatasetPlan::Agent(_) => {
            panic!("hosted trajectory fixtures never contain native evaluator or agent plans")
        }
    };
    NativeWorkloadPlan {
        benchmark_id,
        random_seed,
        planned_replay_traces,
        workers,
        artifact_dir,
        models,
        endpoint,
        dataset,
        tokenizer,
        prepared_tokenizer,
        phases,
        authored_phase_indices,
        metrics,
        live_stats_interval,
        artifacts,
        export,
        sidecars,
        user_files,
        failure_policy,
        ignore_trace_delays,
        dispatch_mode,
        virtual_worker_width,
        scenario,
        requested_workers,
        worker_reduction_reasons,
        recorded_replay_provenance,
        live_sweeps,
        native: NativeWorkloadPlanExtension::default(),
    }
}

fn inputs() -> (BenchmarkRun, RunContext, GraphWorkloadConfigV2) {
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.random_seed = Some(42);
    run.cfg
        .runtime
        .get_or_insert_with(Default::default)
        .dispatch = Some(aiperf_core::config::model::DispatchMode::Centralized);
    run.cfg.trajectory_start_min_ratio = Some(0.0);
    run.cfg.trajectory_start_max_ratio = Some(0.0);
    let workload = serde_json::from_value(serde_json::json!({
        "worker_count": 1, "replay_engine": "trajectory", "tokenizer": {"name": "builtin"},
        "dataset": {
            "type": "file", "format": "weka_trace", "sampling": "sequential",
            "prompts": {"corpus": "sonnet"},
            "synthesis": {
                "speedup_ratio": 1.0, "prefix_len_multiplier": 1.0,
                "prefix_root_multiplier": 1, "prompt_len_multiplier": 1.0,
                "output_len_multiplier": 1.0, "cache_bust_target": "none"
            },
            "records": {"id": "root", "models": ["model"], "block_size": 8, "hash_id_scope": "local", "requests": [
                {"t": 0.0, "type": "n", "model": "model", "in": 16, "out": 1, "hash_ids": [1,2], "api_time": 0.001},
                {"t": 0.01, "type": "n", "model": "model", "in": 24, "out": 1, "hash_ids": [1,2,3], "api_time": 0.001}
            ]}
        },
        "phases": [{"type": "concurrency", "name": "profiling", "kind": "profiling", "exclude_from_results": false, "concurrency": 1, "duration": 0.025, "grace_period": 0.0, "seamless": false}]
    })).unwrap();
    (
        run,
        crate::runtime::graph_cycle_fixtures::context(),
        workload,
    )
}

#[test]
fn hosted_legacy_lowering_equals_live_plan() {
    let (run, context, workload) = inputs();
    let resolver = NativeOnlineTokenizerSourceResolver::default();
    let live =
        lower_legacy_agentic(&run, context.lowering_context(), &workload, &resolver).unwrap();
    let (hosted, _) =
        lower_hosted_trajectory(&run, context.lowering_context(), &workload, &resolver).unwrap();
    // Plans contain process-local handles, so compare the complete portable
    // dataset representation plus the exact executed phase sequence and identity.
    let hosted = native_plan_for_snapshot(hosted);
    let snapshot = |plan: &NativeWorkloadPlan| {
        crate::phase::precache::RuntimePreparedInputSnapshot::from_plan(plan)
            .unwrap()
            .encode()
            .unwrap()
    };
    assert_eq!(snapshot(&live), snapshot(&hosted));
    assert_eq!(live.phases.len(), hosted.phases.len());
    for (live, hosted) in live.phases.iter().zip(&hosted.phases) {
        assert_agentic_phase_equal(live, hosted);
    }
    assert_eq!(live.authored_phase_indices, hosted.authored_phase_indices);
    assert_eq!(live.benchmark_id, hosted.benchmark_id);
    assert_eq!(live.random_seed, hosted.random_seed);
    assert_eq!(live.workers, hosted.workers);
    assert_eq!(live.artifact_dir, hosted.artifact_dir);
    assert_eq!(
        std::mem::discriminant(&live.models.strategy),
        std::mem::discriminant(&hosted.models.strategy)
    );
    let models = |models: &aiperf_core::protocol::protocol_dto::ModelsSpec| {
        models
            .items
            .iter()
            .map(|item| (item.name.clone(), item.weight))
            .collect::<Vec<_>>()
    };
    assert_eq!(models(&live.models), models(&hosted.models));
    assert_eq!(live.tokenizer.name, hosted.tokenizer.name);
    assert_eq!(
        live.tokenizer.apply_chat_template,
        hosted.tokenizer.apply_chat_template
    );
    assert_eq!(live.tokenizer.server_url, hosted.tokenizer.server_url);
    assert_eq!(live.tokenizer.per_model, hosted.tokenizer.per_model);
}

/// Compare the complete lowered AgenticReplay policy without adding Serialize
/// to runtime DTOs. This fixture has no optional ramp/cancellation/controller.
fn assert_agentic_phase_equal(live: &PhaseSpec, hosted: &PhaseSpec) {
    use aiperf_core::protocol::protocol_dto::PhaseCommonSpec;
    let image = |phase: &PhaseSpec| {
        let PhaseSpec::AgenticReplay {
            common,
            start_min_ratio,
            start_max_ratio,
            idle_gap_cap_seconds,
            system_idle_gap_cap_seconds,
            burst_phase_starts,
            finite_replay,
            concurrency,
        } = phase
        else {
            panic!("legacy lowering must produce AgenticReplay");
        };
        // Exhaustive destructuring makes additions require an explicit choice
        // here rather than silently narrowing the equality claim.
        let PhaseCommonSpec {
            name,
            kind,
            exclude_from_results,
            requests,
            sessions,
            sessions_from_dataset,
            duration,
            prefill_concurrency,
            grace_period,
            seamless,
            concurrency_ramp,
            prefill_ramp,
            rate_ramp,
            cancellation,
            adaptive_scale,
            agentic_cache_warmup_duration,
            warmup_requests_per_lane,
            agentic_warmup_grace_period,
            failed_request_threshold,
            rate_series,
        } = common;
        assert!(!sessions_from_dataset);
        assert!(concurrency_ramp.is_none());
        assert!(prefill_ramp.is_none());
        assert!(rate_ramp.is_none());
        assert!(cancellation.is_none());
        assert!(adaptive_scale.is_none());
        assert!(rate_series.is_none());
        serde_json::json!({
            "name": name, "kind": kind.map(|role| match role {
                aiperf_core::protocol::protocol_dto::PhaseRoleSpec::Warmup => "warmup",
                aiperf_core::protocol::protocol_dto::PhaseRoleSpec::Profiling => "profiling",
            }),
            "exclude_from_results": exclude_from_results, "requests": requests,
            "sessions": sessions, "duration": duration, "prefill_concurrency": prefill_concurrency,
            "grace_period": grace_period, "seamless": seamless,
            "agentic_cache_warmup_duration": agentic_cache_warmup_duration,
            "warmup_requests_per_lane": warmup_requests_per_lane,
            "agentic_warmup_grace_period": agentic_warmup_grace_period,
            "failed_request_threshold": failed_request_threshold,
            "start_min_ratio": start_min_ratio, "start_max_ratio": start_max_ratio,
            "idle_gap_cap_seconds": idle_gap_cap_seconds,
            "system_idle_gap_cap_seconds": system_idle_gap_cap_seconds,
            "burst_phase_starts": burst_phase_starts, "finite_replay": finite_replay,
            "concurrency": concurrency,
        })
    };
    assert_eq!(image(live), image(hosted));
}

#[test]
fn hosted_legacy_lowerer_retains_fixed_schedule_refusal() {
    let (run, context, mut workload) = inputs();
    let resolver = NativeOnlineTokenizerSourceResolver::default();
    workload.phases[0] = PhaseSpec::FixedSchedule {
        common: workload.phases[0].common().clone(),
        auto_offset: true,
        start_offset: None,
        end_offset: None,
        concurrency: None,
    };
    let error = lower_hosted_trajectory(&run, context.lowering_context(), &workload, &resolver)
        .err()
        .unwrap();
    assert!(error.to_string().contains("fixed_schedule"), "{error:#}");
}
