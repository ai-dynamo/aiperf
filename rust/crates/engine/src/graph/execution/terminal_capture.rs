// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Graph report capture and publication after original operation settlement.
//!
//! Continuation text remains in the dispatch outcome. Ordinary execution replies
//! do not await this reporting path; required evidence stays causal in the native
//! node owner. Selected-output authority is checked before retaining flat text,
//! and selected capture precedes publication of the complete native record.

use super::*;
use {
    aiperf_core::request_execution::dispatch::ProviderDispatchOrigin,
    aiperf_core::request_execution::dispatch::ReadyRequestReport,
};

/// Count-free timing and classification retained for late replay measurements.
#[derive(Clone, Copy)]
pub(super) struct GraphResponseFacts {
    pub(super) start_ns: i64,
    pub(super) end_ns: i64,
    pub(super) terminal: ReplayTerminalStatus,
    pub(super) provider_origin: Option<ProviderDispatchOrigin>,
}

/// Dispatch facts retained until the terminal capture has consumed its outcome.
pub(super) struct GraphTerminalContext<'a> {
    pub(super) node_id: &'a str,
    pub(super) node: &'a LlmNode,
    pub(super) context: &'a GraphDispatchContext,
    pub(super) uuid: Uuid,
    pub(super) issue: Option<GraphNodeIssueAssociation>,
    pub(super) selected_text_authorized: bool,
    pub(super) max_output_tokens: usize,
    pub(super) input_tokens: Option<u64>,
}

impl EngineGraphSink {
    /// Publish a reconciled failed report without another operation return.
    pub(super) fn finish_failed_report(
        &self,
        terminal: GraphTerminalContext<'_>,
        mut report: ReadyRequestReport,
        ordinal: u64,
    ) -> Result<()> {
        let GraphTerminalContext {
            node_id,
            context,
            uuid,
            issue,
            selected_text_authorized,
            ..
        } = terminal;
        let emits_profile_events = context.trace_subphase == TraceSubphase::Profiling;
        tracing::debug!(
            failure_stage = "transport_dispatch",
            "graph request dispatch failed"
        );
        let mut ingest = report
            .ingest
            .take()
            .ok_or_else(|| anyhow!("graph failed report is missing its authoritative ingest"))?;
        ingest.request_index = usize::try_from(ordinal).ok();
        if emits_profile_events {
            let mut record = CapturedRecord {
                uuid,
                x_correlation_id: ingest.correlation_id.clone(),
                output: report.response.as_ref().map_or_else(
                    CapturedModelOutput::default,
                    |response| {
                        let mut output = CapturedModelOutput::from_parts(
                            &response.flat_response_text,
                            response.model_response.reasoning.as_deref(),
                        )
                        .with_output_token_ids(response.model_response.output_token_ids.as_deref());
                        if self.selected_outputs.is_some() && selected_text_authorized {
                            output.retain_selected_response_text(&response.flat_response_text);
                        }
                        output
                    },
                ),
                raw: report.exchange.take().map(|exchange| CapturedHttpExchange {
                    request_payload: exchange.request_payload,
                    record: exchange.record,
                }),
                ingest,
            };
            // A failed dispatch can retain an authorized partial response.
            // Selected and native output consume the same genuine terminal
            // report, never a fabricated-success fallback. Restricted turns
            // revoke selected publication instead of upgrading retention.
            if let Some(selected) = &self.selected_outputs {
                if selected_text_authorized {
                    selected.submit(&mut record).map_err(|rejected| {
                        anyhow!(
                            "selected outputs rejected a failed terminal record: {}",
                            rejected.failure
                        )
                    })?;
                } else {
                    selected.abort();
                }
            }
            self.events.emit(GraphExecutionEvent::Record {
                trace_id: self.trace_id.clone(),
                record: Box::new(record),
                node_id: Some(node_id.to_owned()),
                issue,
                provider_origin: None,
            })?;
        }
        self.did_drain_terminal_record(emits_profile_events);
        Ok(())
    }

    /// Publish only a fully reconciled report. Continuation and operation facts
    /// have independent owners and never wait for this ordinary fanout.
    pub(super) fn finish_response_report(
        &self,
        terminal: GraphTerminalContext<'_>,
        outcome: GraphResponseFacts,
        mut report: ReadyRequestReport,
        ordinal: u64,
    ) -> Result<()> {
        let GraphTerminalContext {
            node_id,
            node,
            context,
            uuid,
            issue,
            selected_text_authorized,
            max_output_tokens,
            input_tokens,
        } = terminal;
        let emits_profile_events = context.trace_subphase == TraceSubphase::Profiling;
        let provider_origin = outcome.provider_origin;
        let mut ingest = report
            .ingest
            .take()
            .ok_or_else(|| anyhow!("graph response report is missing its authoritative ingest"))?;
        ingest.request_index = usize::try_from(ordinal).ok();
        // A completed graph reply cannot use generic proven-absence allowance.
        let response = report.response.take();
        ensure!(
            outcome.terminal != ReplayTerminalStatus::Completed || response.is_some(),
            "completed graph response report lacks the required original response capture"
        );
        // A classified context overflow on a WARMUP-phase node is a
        // workload/window mismatch, not a sick pool (the oracle's sanctioned
        // `_handle_warmup_failure` narrowing: issue ai-dynamo/aiperf#1288,
        // upstream fix ai-dynamo/aiperf#1289). Record it
        // on the records-side skip path (it lands in
        // `warmup_metrics.context_overflow_count`) and complete the trace below
        // instead of failing it. Only a response-carrying `Failed` terminal
        // qualifies: cancelled turns map to `Cancelled` before this point, and
        // a transport failure with no server body keeps the fail-fast abort.
        // Classification comes from producer-frozen control, before redaction;
        // the authoritative report already owns reconciled error details.
        let is_warmup_overflow_termination = self.phase == Phase::Warmup
            && outcome.terminal == ReplayTerminalStatus::Failed
            && report.control.context_overflow;
        if is_warmup_overflow_termination {
            ingest.context_overflow = true;
            ingest.context_overflow_skip = true;
            tracing::warn!(
                trace_id = %self.trace_id,
                node_id = %node_id,
                "context overflow on warmup trace; recording it and terminating \
                 the trajectory instead of aborting the run (counted in \
                 warmup_metrics.context_overflow_count)"
            );
        }
        // A request-only replay call retains its complete live reply so its
        // artifacts compare the live and recorded assistant messages.
        let retains_replay_reply = node
            .metadata
            .contains_key(aiperf_core::model::graph::input::REQUEST_REPLAY_NODE_METADATA);
        let mut record = CapturedRecord {
            uuid,
            x_correlation_id: ingest.correlation_id.clone(),
            output: response
                .as_ref()
                .map_or_else(CapturedModelOutput::default, |response| {
                    let mut output = CapturedModelOutput::from_parts(
                        &response.flat_response_text,
                        response.model_response.reasoning.as_deref(),
                    )
                    .with_output_token_ids(response.model_response.output_token_ids.as_deref());
                    if retains_replay_reply {
                        output.replay_reply = Some(Box::new(
                            aiperf_core::model::metrics::captured::CapturedReplayReply {
                                assistant_message: response
                                    .model_response
                                    .assistant_message
                                    .clone(),
                                finish_reason: response.model_response.finish_reason.clone(),
                                response_id: response.model_response.response_id.clone(),
                                content_text: response.model_response.content.clone(),
                            },
                        ));
                    }
                    output
                }),
            raw: report.exchange.take().map(|exchange| CapturedHttpExchange {
                request_payload: exchange.request_payload,
                record: exchange.record,
            }),
            ingest,
        };
        // Selected outputs consume the ORIGINAL interleaved flat text at this
        // terminal join. The authorized flat copy is retained and handed to
        // this worker's spool here, before native retention, event fanout, or
        // the phase join can clone the completed capture. The per-turn data
        // policy (not the endpoint selector) is the content authority; a
        // restricted turn under an active capture revokes publication instead
        // of retaining text, matching the scheduled pipeline's per-turn
        // authority gate. The spool's own phase gate skips non-profiling
        // rows; warmup and error terminals still consume here so no selected
        // text lingers on the retained record.
        if let Some(selected) = &self.selected_outputs {
            if !selected_text_authorized {
                selected.abort();
                return Err(anyhow!(
                    "selected outputs response-content retention was not authorized for graph request {uuid}"
                ));
            }
            if let Some(response) = &response {
                record
                    .output
                    .retain_selected_response_text(&response.flat_response_text);
            }
            selected.submit(&mut record).map_err(|rejected| {
                anyhow!(
                    "selected outputs rejected a terminal record: {}",
                    rejected.failure
                )
            })?;
        }
        // Accumulate loader-stamped prefix-cache blocks for every
        // successful terminal call under its actual lifecycle subphase. Absent
        // metadata contributes nothing (never a coerced zero miss), and the
        // profiling-only measurement vec cannot see warmup blocks.
        let prefix_hit_blocks =
            metadata_u64(node, "theoretical_prefix_cache_hit_blocks").map(|value| value as i64);
        let prefix_total_blocks =
            metadata_u64(node, "theoretical_prefix_cache_total_blocks").map(|value| value as i64);
        // Warmup diagnostics ride the terminal supplement, never the measured
        // `replay_calls` partition (the whole-system replay record retains
        // them under warmup metadata).
        if context.trace_subphase == TraceSubphase::Warmup
            && self
                .replay_warmup_ordinal
                .get()
                .is_none_or(|previous| ordinal > previous)
        {
            self.replay_warmup_ordinal.set(Some(ordinal));
            *self.replay_warmup.borrow_mut() = Some(
                aiperf_workloads::graph::supplement::TraceWarmupMeasurement {
                    duration_ms: (outcome.end_ns - outcome.start_ns).max(0) as f64 / 1_000_000.0,
                    ttft_ms: record.ingest.first_token_ns.map(|first| {
                        first.saturating_sub(record.ingest.start_ns).max(0) as f64 / 1_000_000.0
                    }),
                    observed_isl: record.ingest.tokens.input,
                    observed_osl: record.ingest.tokens.output_sequence_length(),
                },
            );
        }
        if emits_profile_events {
            let call_index =
                usize::try_from(ordinal).context("graph profiling ordinal exceeds usize")?;
            self.replay_calls.borrow_mut().push(TraceCallMeasurement {
                trace_id: self.trace_id.clone(),
                call_index,
                raw_end_to_end_ms: (outcome.end_ns - outcome.start_ns).max(0) as f64 / 1_000_000.0,
                raw_inference_ms: (outcome.end_ns - outcome.start_ns).max(0) as f64 / 1_000_000.0,
                raw_generation_ms: record
                    .ingest
                    .first_token_ns
                    .map(|first| {
                        record.ingest.end_ns.saturating_sub(first).max(0) as f64 / 1_000_000.0
                    })
                    .unwrap_or_default(),
                ttft_ms: record.ingest.first_token_ns.map(|first| {
                    first.saturating_sub(record.ingest.start_ns).max(0) as f64 / 1_000_000.0
                }),
                stream_total_ms: Some(
                    (outcome.end_ns - outcome.start_ns).max(0) as f64 / 1_000_000.0,
                ),
                // Absent stays absent: no server usage means no measured count.
                observed_isl: record.ingest.tokens.input,
                // Reasoning-inclusive total, the same unit as `target_osl`;
                // `tokens.output` is the reasoning-excluded visible count.
                observed_osl: record.ingest.tokens.output_sequence_length(),
                target_osl: max_output_tokens as u64,
                recorded_prompt_isl: input_tokens,
                // One entry per content-bearing wire frame, which is what an SSE
                // event count means. A token-ID chunk carrying k ids is one
                // frame, not k.
                sse_event_count: record.ingest.token_frame_count as u64,
                has_meaningful_output: record.output.response_text.is_some()
                    || record.output.reasoning_text.is_some(),
                has_done: matches!(outcome.terminal, ReplayTerminalStatus::Completed),
                has_required_usage: record.ingest.usage.completion_tokens.unwrap_or_default() > 0,
                theoretical_prefix_cache_hit_blocks: prefix_hit_blocks,
                theoretical_prefix_cache_total_blocks: prefix_total_blocks,
            });
        }
        // Model-call terminal capture lives in `graph_execution/node_task.rs`'s
        // reserve/complete path, not in this publication path.
        if context.trace_subphase == TraceSubphase::Profiling {
            self.events.emit(GraphExecutionEvent::Record {
                trace_id: self.trace_id.clone(),
                record: Box::new(record),
                node_id: Some(node_id.to_owned()),
                issue,
                provider_origin,
            })?;
        }
        self.did_drain_terminal_record(emits_profile_events);
        Ok(())
    }
}

#[cfg(test)]
#[path = "terminal_capture_tests.rs"]
mod tests;
