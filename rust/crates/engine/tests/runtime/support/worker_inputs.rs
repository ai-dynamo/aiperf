// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original deterministic worker input builders and record readers.

use super::{
    NativeStaticAccuracyPlan, NativeWorkloadPlanExtension, SyntheticDatasetBuildContext,
    build_synthetic_dataset, worker_runtime,
};
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_core::endpoints::{PreparedEndpointTable, RawEndpointConfig};
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::protocol::{
    protocol_dto::{ArtifactSpec, MetricsSpec, ModelsSpec, PhaseSpec, TokenizerSpec},
    sidecar_input::{
        BuiltinRunnerSidecarInputAdapterResolver, PreparedSidecarInputs,
        SidecarInputAdapterResolver,
    },
};
use aiperf_core::registry::EndpointId;
use aiperf_core::rng::RngRoot;
use aiperf_workloads::plan::{CanonicalDatasetPlan, CanonicalSidecarPlan, CanonicalWorkloadPlan};
use aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan;
use serde_json::{Value, json};
use std::{io::Read, path::Path, sync::Arc};
use worker_runtime::extensions::AIPerfRegistry;

type NativeDatasetPlan = CanonicalDatasetPlan<NativeStaticAccuracyPlan>;
type NativeWorkloadPlan =
    CanonicalWorkloadPlan<NativeStaticAccuracyPlan, NativeWorkloadPlanExtension>;

pub(crate) const FIXED_ISL: u64 = 12;
pub(crate) const FIXED_OSL: usize = 6;

pub(crate) fn models() -> ModelsSpec {
    serde_json::from_value(json!({
        "strategy": "round_robin",
        "items": [{"name": "mock-model"}],
    }))
    .unwrap()
}

pub(crate) fn synthetic_spec(
    entries: usize,
    turns: usize,
) -> aiperf_workloads::input::dataset_input::SyntheticDatasetSpec {
    let mut spec = json!({
        "entries": entries,
        "random_seed": 7,
        "sampling": "sequential",
        "prompts": {
            "batch_size": 1,
            "sequence_distribution": [{
                "isl": {"value": FIXED_ISL as f64},
                "osl": {"value": FIXED_OSL as f64},
                "probability": 100.0,
            }],
        },
    });
    if turns > 1 {
        spec["turns"] = json!({"value": turns as f64});
        spec["turn_delay_ms"] = json!({"value": 0.0});
    }
    serde_json::from_value(spec).unwrap()
}

pub(crate) fn block_on_local<F: std::future::Future>(fut: F) -> F::Output {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, fut)
}

/// Mirror scheduled-run preparation: centralized credit workers rebuild
/// request bodies with the endpoint binding that lowered the resident data.
pub(crate) fn prepare_for_scheduled_execution(
    registry: &AIPerfRegistry,
    mut input: aiperf_workloads::input::dataset_input::PreparedDatasetInput,
) -> aiperf_workloads::input::dataset_input::PreparedDatasetInput {
    let endpoint_id = EndpointId::new("chat").unwrap();
    let endpoint = registry
        .endpoints()
        .prepare(
            &endpoint_id,
            RawEndpointConfig {
                streaming: true,
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let mut table = PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let binding = aiperf_workloads::input::dataset_input::integration_support::ResidentDatasetEndpointBindingProbe::new(
        Arc::new(table),
        aiperf_core::model::exchange::credit::PreparedEndpointReference { key, endpoint_id },
    );
    let resident = Arc::try_unwrap(input.dataset)
        .expect("characterization dataset must be unshared before resident preparation");
    input.dataset = aiperf_workloads::multiturn::prepare_resident_dataset(
        resident,
        binding.resolver().unwrap().as_ref(),
        "mock-model",
        &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    input.set_resident_endpoint_binding_for_probe(Some(binding));
    input
}

pub(crate) fn build_dataset(
    registry: &AIPerfRegistry,
    entries: usize,
    turns: usize,
) -> aiperf_workloads::input::dataset_input::PreparedDatasetInput {
    let spec = synthetic_spec(entries, turns);
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    let dataset = block_on_local(build_synthetic_dataset(
        &spec,
        SyntheticDatasetBuildContext {
            cancellation: None,
            dataset_formats: registry.dataset_formats(),
            models: &models(),
            rng_root: RngRoot::new(Some(7)),
            tokenizer: &tokenizer,
            rankings: false,
            media_generator_factory: Arc::new(
                aiperf_workloads::dataset::synthesis::generator::NativeSyntheticMediaGeneratorFactory::default(
                ),
            ),
            prompt_budget: Default::default(),
            requires_raw_token_ids: false,
            token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
            load_timing: None,
        },
    ))
    .unwrap();
    prepare_for_scheduled_execution(
        registry,
        aiperf_workloads::input::dataset_input::integration_support::PreparedDatasetInputProbeParts {
            dataset: Arc::new(dataset),
            resident_endpoint_binding: None,
            random_seed: Some(7),
            default_output_tokens: FIXED_OSL,
            skip_inputs_json: false,
            cache_bust_target: None,
            agentic_cache_bust_target: None,
            agentic_trees: std::sync::Arc::default(),
            agentic_lanes: std::sync::Arc::default(),
            warmup_handoff:
                aiperf_workloads::scheduling::agentic_tree::empty_warmup_handoff_carrier(),
            end_conversation_on_truncation: false,
        }
        .into_prepared_input(),
    )
}

pub(crate) fn empty_sidecars() -> PreparedSidecarInputs {
    BuiltinRunnerSidecarInputAdapterResolver::new()
        .prepare(&[])
        .unwrap()
}

pub(crate) fn endpoint_profile(base_url: &str) -> Arc<Vec<ValidatedEndpointProfileV2>> {
    Arc::new(vec![ValidatedEndpointProfileV2 {
        profile_id: "default".into(),
        endpoint_id: EndpointId::new("chat").unwrap(),
        config: RawEndpointConfig {
            urls: vec![base_url.to_string()],
            streaming: true,
            ..RawEndpointConfig::default()
        },
        connection_reuse: ConnectionReuseStrategy::Pooled,
        client: Default::default(),
        session_header: None,
    }])
}

pub(crate) fn plan_with_dispatch(
    base_url: &str,
    artifact_dir: &Path,
    workers: usize,
    dataset: aiperf_workloads::input::dataset_input::PreparedDatasetInput,
    phase: PhaseSpec,
    dispatch_mode: aiperf_core::config::model::DispatchMode,
) -> NativeWorkloadPlan {
    plan_parts_with_dispatch(
        base_url,
        artifact_dir,
        workers,
        dataset,
        phase,
        dispatch_mode,
    )
    .into_plan()
}

pub(crate) fn plan_parts_with_dispatch(
    base_url: &str,
    artifact_dir: &Path,
    workers: usize,
    dataset: aiperf_workloads::input::dataset_input::PreparedDatasetInput,
    phase: PhaseSpec,
    dispatch_mode: aiperf_core::config::model::DispatchMode,
) -> worker_runtime::execute::plan_inputs_for_probe::NativeWorkloadPlanParts {
    worker_runtime::execute::plan_inputs_for_probe::NativeWorkloadPlanParts {
        export: Default::default(),
        benchmark_id: "characterization".into(),
        random_seed: Some(7),
        planned_replay_traces: std::collections::BTreeSet::new(),
        workers,
        artifact_dir: artifact_dir.to_path_buf(),
        models: models(),
        endpoint: CanonicalEndpointPlan::Prepared(endpoint_profile(base_url)),
        dataset: NativeDatasetPlan::PreparedLinear(dataset),
        tokenizer: TokenizerSpec {
            name: "builtin".into(),
            apply_chat_template: false,
            server_url: None,
            per_model: Default::default(),
            identity: Default::default(),
            per_model_identity: Default::default(),
        },
        phases: vec![phase],
        authored_phase_indices: vec![Some(0)],
        metrics: MetricsSpec::default(),
        live_stats_interval: std::time::Duration::from_secs(30),
        artifacts: ArtifactSpec {
            records_path: Some("profile_export.jsonl".into()),
            ..ArtifactSpec::default()
        },
        sidecars: CanonicalSidecarPlan::Prepared(Arc::new(empty_sidecars())),
        user_files: Vec::new(),
        failure_policy: None,
        ignore_trace_delays: false,
        transport: None,
        dispatch_mode,
        virtual_worker_width: None,
        scenario: None,
        requested_workers: workers,
        worker_reduction_reasons: Vec::new(),
        recorded_replay_provenance: None,
        live_sweeps: true,
    }
}

pub(crate) fn report_error_count<T: serde::Serialize>(report: &T) -> usize {
    // Structural access avoids depending on the private report type.
    let value = serde_json::to_value(report).unwrap();
    value
        .get("errors")
        .and_then(Value::as_array)
        .map(|errors| {
            errors
                .iter()
                .filter_map(|error| error.get("count").and_then(Value::as_u64))
                .sum::<u64>() as usize
        })
        .unwrap_or(0)
}

pub(crate) fn read_records(artifact_dir: &Path) -> Vec<Value> {
    read_all_records(artifact_dir)
        .into_iter()
        .filter(|row| {
            row.get("metadata")
                .and_then(|m| m.get("benchmark_phase"))
                .map(|phase| phase != "warmup" && phase != "Warmup")
                .unwrap_or(true)
        })
        .collect()
}

pub(crate) fn read_all_records(artifact_dir: &Path) -> Vec<Value> {
    let path = artifact_dir.join("profile_export.jsonl");
    let mut contents = String::new();
    std::fs::File::open(&path)
        .unwrap_or_else(|error| panic!("opening {}: {error}", path.display()))
        .read_to_string(&mut contents)
        .unwrap();
    contents
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect()
}
