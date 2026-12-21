// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The controller half of distributed (centralized) agentic replay.
//!
//! Under controller-owned routing the controller runs the **unchanged**
//! single-process agentic driver — lane plan, root recycling, sampler draws,
//! warmup handoff, join gates and cross-lane phase-start alignment — over a
//! [`ScheduledRuntime`](aiperf_workloads::scheduling::scheduled::ScheduledRuntime) whose
//! credit placement routes every built turn through the caller's
//! [`TurnDispatcher`]. That dispatcher (owned by the distributed crate) turns
//! each turn into a node-level credit; worker groups rebuild and execute it and
//! own its records. Nothing here captures or exports a record.
//!
//! The phase plans are built by the very function the single-process run uses
//! ([`build_native_scheduled_phase_plan_with_source_factory`]), over the same
//! lowered plan, so the driver's scheduling decisions are the ones a
//! single-process run makes.

use std::rc::Rc;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};

use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::protocol::protocol_dto::PhaseSpec;
use aiperf_core::rng::RngRoot;
use aiperf_workloads::scheduled_phase::policy::phase_seamless_to_next;
use aiperf_workloads::scheduling::scheduled::TurnDispatcher;
use aiperf_workloads::timing::phase::PhaseObserver;

use crate::phase::execute::dataset_build::{
    PreparedNativeConversationSourceFactory, build_native_scheduled_phase_plan_with_source_factory,
    user_centric_phase_scope,
};
use crate::phase::execute::plan::{NativeDatasetPlan, NativeWorkloadPlan};

/// Everything the controller needs to drive a lowered agentic run.
///
/// Built once at admission from the same lowering the worker groups run, so
/// both sides compile the identical dataset and phase list. Holds the whole
/// compiled WEKA corpus for the life of the run: a controller of a distributed
/// agentic run needs memory sized for the corpus, plus its tokenizer.
pub struct ControllerAgenticInputs {
    /// The agentic lowering's plan (`lower_legacy_agentic`).
    pub plan: NativeWorkloadPlan,
    /// The product registry's dataset samplers, as the single-process path uses.
    pub samplers: aiperf_workloads::dataset::SamplerRegistry,
    /// The run's tokenizer, used by conversation sources for response counting.
    pub tokenizer: Arc<dyn TextTokenizer>,
}

impl std::fmt::Debug for ControllerAgenticInputs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ControllerAgenticInputs")
            .field("benchmark_id", &self.plan.benchmark_id)
            .field("phases", &self.plan.phases.len())
            .finish_non_exhaustive()
    }
}

impl ControllerAgenticInputs {
    /// The executed phase list: the synthesized warmup barrier plus the
    /// authored phases, in the order worker groups lower them.
    pub fn phases(&self) -> &[PhaseSpec] {
        &self.plan.phases
    }
}

/// Drive every lowered agentic phase on this (controller) thread, routing each
/// built turn through `dispatcher`, and notify `observer` of each phase's
/// lifecycle. Must run on a `LocalSet`. Each successor starts only after the
/// issuer acknowledges the prior phase's boundary and warmup barrier, keeping
/// its deadline from expiring while that phase's credits are still undispatched.
///
/// `dispatcher` must route credits
/// ([`TurnDispatcher::credit_transport`] returns `Some`): the driver's
/// single-issuer placement is the centralized credit placement.
pub async fn run_controller_agentic_phases(
    inputs: &ControllerAgenticInputs,
    clock: Rc<dyn Clock>,
    dispatcher: Rc<dyn TurnDispatcher>,
    observer: Rc<dyn PhaseObserver>,
    phase_acknowledged: tokio::sync::watch::Receiver<Option<u32>>,
) -> Result<()> {
    ensure!(
        dispatcher.credit_transport().is_some(),
        "controller agentic replay routes every turn as a credit, but the dispatcher has no \
         credit transport"
    );
    let plan = &inputs.plan;
    let NativeDatasetPlan::PreparedLinear(prepared) = &plan.dataset else {
        return Err(anyhow!(
            "controller agentic replay requires the prepared linear dataset of the legacy \
             agentic lowering"
        ));
    };
    // A loop plan runs here unchanged: this driver stamps each
    // node's loop-slice marks, which cross the credit wire to the executing
    // worker group, and retires lanes from the worker groups' returns.
    ensure!(
        !plan.phases.is_empty()
            && plan
                .phases
                .iter()
                .all(|phase| matches!(phase, PhaseSpec::AgenticReplay { .. })),
        "controller agentic replay requires a lowered phase list of agentic_replay phases"
    );
    let binding = prepared
        .resident_endpoint_binding
        .as_ref()
        .context("controller agentic replay requires the resident endpoint binding")?;
    let primary_model = plan
        .models
        .items
        .first()
        .map(|model| model.name.clone())
        .context("controller agentic replay requires at least one model")?;
    let view = prepared.full_view();
    let rng_root = RngRoot::new(plan.random_seed);
    let dataset_rng_root = prepared
        .random_seed
        .map_or(rng_root, |seed| RngRoot::new(Some(seed)));
    let source_factory = PreparedNativeConversationSourceFactory {
        endpoint_resolver: binding.resolver()?,
        samplers: &inputs.samplers,
        // The controller-built body never leaves this process, but its BLAKE3
        // digest does: every node credit carries it, and the worker group
        // refuses a rebuild whose body differs. The controller always builds
        // with the HTTP materializer, so a worker group materializing for
        // another transport (for example `WsRequestMaterializer`) would refuse
        // every node; admission (`plan_agentic_routing`) therefore admits only
        // the HTTP transport with the chat endpoint.
        materializer: Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
        defer_grpc_operations: false,
        ignore_trace_delays: false,
        end_conversation_on_truncation: prepared.end_conversation_on_truncation,
        cache_bust_media_uuids: prepared.cache_bust_media_uuids,
        worker_group_partition: None,
        whole_corpus_positions: false,
        run_sampler: aiperf_workloads::multiturn::RunScopedSampler::new(),
    };
    let shared = crate::phase::execute::plan::native_scheduled_resources(&plan.phases);
    let start_ns = clock.now_ns();
    let endpoint_names: Vec<String> = Vec::new();
    let mut plans = Vec::with_capacity(plan.phases.len());
    for (phase_index, phase) in plan.phases.iter().enumerate() {
        let built = build_native_scheduled_phase_plan_with_source_factory(
            phase_index,
            None,
            plan.authored_phase_indices
                .get(phase_index)
                .copied()
                .flatten(),
            phase,
            phase_seamless_to_next(&plan.phases, phase_index),
            &view,
            &primary_model,
            prepared.default_output_tokens,
            dataset_rng_root,
            rng_root,
            rng_root,
            &source_factory,
            inputs.tokenizer.clone(),
            clock.clone(),
            start_ns,
            &plan.benchmark_id,
            &plan.artifact_dir,
            &endpoint_names,
            &shared,
            None,
            aiperf_core::config::failure::OnFailure::scheduled_or_default(plan.failure_policy),
            prepared.agentic_cache_bust_target,
            None,
            prepared.agentic_trees.clone(),
            prepared.agentic_lanes.clone(),
            prepared.warmup_handoff.clone(),
            false,
            0,
            None,
            aiperf_core::model::distributed::ModuloWorkerGroupPartition::direct(),
            user_centric_phase_scope(&plan.phases, phase_index),
        )
        .with_context(|| format!("building controller agentic phase {phase_index}"))?;
        plans.push(
            built
                .with_credit_dispatch(true)
                // Records belong to the worker groups that execute the nodes;
                // this side keeps no measurement it would only discard.
                .with_performance_record_capture(false)
                .with_native_metric_record_dimensions(false)
                .with_timing_record_identities(false)
                .with_discarded_local_measurement(true),
        );
    }
    aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases_with_acknowledgement(
        plans,
        clock,
        dispatcher,
        observer,
        aiperf_results::metrics::native_report_observer_factory(),
        phase_acknowledged,
    )
    .await?;
    Ok(())
}
