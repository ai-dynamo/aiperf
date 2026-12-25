// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cumulative token programs with per-window envelope metadata.

use std::collections::BTreeSet;
use std::sync::Arc;

use aiperf_core::endpoints::{PreparedRequest, TokenContextPolicy};
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::body_plan::BodyPlan;

use super::*;
use crate::dataset::request::token_ids_handle;
use crate::dataset::runtime_dataset::TurnEndpointLookup;

pub(super) fn compile(
    dataset: &Dataset,
    endpoints: &(impl TurnEndpointLookup + ?Sized),
    model: &str,
    builder: &mut ProgramBuilder,
    store: &mut LayeredSegmentBuilder,
    specs: &mut SpecCompiler,
) -> Result<Vec<(usize, usize, ProgramRequest)>> {
    let mut requests = Vec::new();
    if dataset.metadata.token_context_policy != TokenContextPolicy::CumulativeCaptured {
        return Ok(requests);
    }
    for (position, conversation) in dataset.conversations.iter().enumerate() {
        if dataset.context_mode(conversation) != ConversationContextMode::DeltasWithoutResponses
            || conversation.dag.is_some()
        {
            continue;
        }
        let bindings = conversation
            .turns
            .iter()
            .map(|turn| turn.endpoint.as_deref())
            .collect::<BTreeSet<_>>();
        for binding in bindings {
            let Some(endpoint) = endpoints.endpoint_for(binding).filter(|endpoint| {
                matches!(
                    endpoint.descriptor().id,
                    "sglang_generate" | "sglang_runtime_v1_generate"
                )
            }) else {
                continue;
            };
            let mut compiler = ContextCompiler::new(
                builder,
                ProgramId::EMPTY,
                ConversationContextMode::DeltasWithoutResponses,
            )?;
            let mut extra = serde_json::Map::new();
            let mut limit = None;
            let mut tokens = 0_u64;
            let system = resolve_prompt(store, conversation.system)?.map(Arc::<str>::from);
            let user = resolve_prompt(store, conversation.user_context)?;
            for (index, turn) in conversation.turns.iter().enumerate() {
                if raw_body_handle(turn, store)?.is_some()
                    || token_ids_handle(turn, store)?.is_none()
                {
                    break;
                }
                let Some(count) = turn.input_tokens else {
                    break;
                };
                if turn.reset_context {
                    extra.clear();
                    limit = None;
                    tokens = 0;
                }
                let mut resolved =
                    crate::dataset::request::resolve_turn_for_preparation(store, turn, false)?;
                if let Some(values) = resolved.extra_body.take() {
                    extra.extend(values);
                }
                limit = resolved.max_tokens.or(limit);
                resolved.max_tokens = limit;
                resolved.extra_body = (!extra.is_empty()).then(|| extra.clone());
                let request = PreparedRequest::new(
                    model,
                    std::slice::from_ref(&resolved),
                    system.clone(),
                    user.as_deref(),
                    CreditPhase::Profiling,
                    None,
                    None,
                    Some(conversation.session_id.as_str()),
                );
                let Ok(mut envelope) = endpoint.format_payload(&request) else {
                    break;
                };
                let Ok(wire) = envelope.take_token_array("input_ids") else {
                    break;
                };
                let handle = store.intern_raw(wire)?;
                tokens = tokens.checked_add(count).ok_or_else(|| {
                    DatasetError::Validation("linear token count overflow".into())
                })?;
                let total = tokens
                    .checked_add(
                        crate::dataset::request::selected_tool_tokens(
                            conversation,
                            index,
                            dataset.context_mode(conversation),
                        )
                        .unwrap_or_default(),
                    )
                    .ok_or_else(|| {
                        DatasetError::Validation("linear token count overflow".into())
                    })?;
                let program = compiler.push(
                    builder,
                    store,
                    &CompiledTurn {
                        wires: &[PromptItem::TokenIds(ByteView::new(store, handle)?)],
                        reset: turn.reset_context,
                        tokens: total,
                        images: 0,
                    },
                )?;
                let lineage = compiler.lineage();
                if turn.endpoint.as_deref() != binding {
                    continue;
                }
                let BodyPlan::Fields(fields) = &envelope else {
                    continue;
                };
                let Some(field) = fields
                    .fields()
                    .iter()
                    .position(|(name, _)| name.as_ref() == "input_ids")
                else {
                    continue;
                };
                let policy = specs.bind(endpoint, model);
                let limits = super::OutputLimitBinding::new(endpoint, limit, Some(&extra));
                let (spec, bindings) =
                    specs.intern(Arc::new(envelope), "input_ids", limits, store, policy)?;
                requests.push((
                    position,
                    index,
                    ProgramRequest {
                        plan: RequestPlan::Program { program, spec },
                        bindings,
                        lineage: Some(lineage),
                        reply_first: lineage.first_turn(),
                        reply_count: index - lineage.first_turn(),
                        field,
                        live_results: None,
                        // Token arrays carry no message-array turn boundary.
                        current_turn_boundary: None,
                    },
                ));
            }
        }
    }
    Ok(requests)
}
