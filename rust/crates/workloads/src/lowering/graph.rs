// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Time-free acquisition of admitted inline/local/cache graphs using native adapters.

use std::sync::Arc;

use crate::input::graph_input::{GraphInputContext, load_execution_graph_input};
use crate::input::local_tokenizer::load_spec_tokenizer_unmeasured;
use crate::input::prepared_source::dataset_input_for_preparation;
use crate::plan::CanonicalWorkloadPlan;
use aiperf_core::config::model::BenchmarkRun;
use anyhow::{Context, Result};

use crate::input::online_tokenizer::lower_workload_tokenizer;

use super::{
    GraphWorkloadConfigV2, LoweringContext, OnlineTokenizerSourceResolver, finish_graph_plan,
    graph_input_execution_policy,
};

/// Acquire admitted inline/local/cache graph input without an execution clock.
///
/// Public authoring admission must resolve verified cache files or refuse remote
/// acquisition before calling this lowerer. Network-backed descriptors are outside
/// its time-free contract, even if an injected adapter happens to accept them.
/// The same adapters and post-acquisition policy/assembly serve live execution.
/// Lazy sources remain recipes: their runtime generators are built by the hosted
/// graph body only after `start` supplies the follower clock. Tokenizer resolvers
/// and custom adapters must honor that same unmeasured preparation contract; use
/// [`crate::input::online_tokenizer::CachedOnlineTokenizerSourceResolver`] for cache-only resolution.
///
/// An AgentPerf v2 loop on the graph engine (`--replay-engine graph`) keeps
/// its loop: [`super::finish_graph_plan`] lays the `GraphLoopPlan` out over the
/// lowered roots exactly as live preparation does, and the plan carries it to
/// the hosted graph phase runtime.
pub fn lower_hosted_graph(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &GraphWorkloadConfigV2,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
) -> Result<CanonicalWorkloadPlan> {
    super::refuse_hosted_dag_agentic(run, workload)?;
    let endpoint = context.default_endpoint_profile()?;
    let requires_raw_ids = context
        .endpoints()
        .resolve_factory(&endpoint.endpoint_id)
        .context("resolving the default endpoint for graph input preparation")?
        .descriptor()
        .requires_raw_token_ids;
    let tokenizer = lower_workload_tokenizer(
        run,
        context.endpoints(),
        context.endpoint_profiles_slice(),
        &workload.tokenizer,
        tokenizers,
    )?;
    let prepared_tokenizer = load_spec_tokenizer_unmeasured(&tokenizer)?;
    let input = dataset_input_for_preparation(context.source_overrides(), run, &workload.dataset)?;
    let dataset_value = serde_json::from_str(input.get())
        .context("decoding graph dataset for runtime preparation")?;
    let policy = crate::input::graph_input::GraphInputExecutionPolicy {
        suppress_preparation_timing: true,
        ..graph_input_execution_policy(
            workload,
            requires_raw_ids,
            context.source_overrides().expected_recorded_corpus_digest(),
        )?
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("creating hosted graph acquisition runtime")?;
    let local = tokio::task::LocalSet::new();
    let prepared = local
        .block_on(
            &runtime,
            load_execution_graph_input(
                context.graph_inputs(),
                &input,
                &GraphInputContext {
                    tokenizer: prepared_tokenizer.as_ref(),
                    run_random_seed: run.random_seed,
                    load_timing: None,
                },
                endpoint.endpoint_id.as_str(),
                policy,
                None,
            ),
        )
        .context("loading direct authored graph input")?;
    let reuse_prepared_tokenizer = tokenizer.server_url.is_none();
    let mut plan = finish_graph_plan(run, context, workload, prepared, tokenizer, dataset_value)?;
    // The local vocabulary prepares graph content, but a server-side spec must
    // still select the server tokenizer for execution-time accounting.
    if reuse_prepared_tokenizer {
        plan.prepared_tokenizer = Some(Arc::clone(&prepared_tokenizer));
    }
    Ok(plan)
}
