// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure reconciliation of HTTP capture after the wire future's lifetime ends.

use super::*;
use {
    aiperf_core::request_execution::dispatch::DeferredNativeObservations,
    aiperf_core::request_execution::dispatch::NativeTokenObservation,
    aiperf_core::request_execution::dispatch::PayloadAbsenceReason,
    aiperf_core::request_execution::dispatch::RequestReportError,
};
use {
    aiperf_core::request_execution::reduce::absorb_echoed_token_ids,
    aiperf_core::request_execution::reduce::absorb_endpoint_metrics,
    aiperf_core::request_execution::reduce::absorb_response_data,
    aiperf_core::request_execution::reduce::capture_first_content_chunk_usage,
};

impl TransportSink {
    /// Reconcile only surviving producer facts; never dispatch, count, or observe.
    pub(crate) fn finalize_http_report(
        &self,
        report: &mut PendingRequestReport,
        settlement: OperationSettlement,
    ) -> std::result::Result<(), RequestReportError> {
        let reason = if settlement.terminal == ReplayTerminalStatus::Canceled {
            PayloadAbsenceReason::CanceledWithoutPayload
        } else {
            PayloadAbsenceReason::NoResponseProduced
        };
        let raw_omitted = report.raw_omitted();
        if report.settlement.is_some()
            && report.control.is_some()
            && report.native_response.is_some()
            && report.response_projection.is_none()
        {
            if raw_omitted && let Some(exchange) = report.exchange_mut() {
                exchange.record.raw_omitted_due_to_resource_limit = true;
                exchange.request_payload = Bytes::new();
                exchange.record.responses.clear();
                exchange.record.trailing_wire_only_responses = 0;
            }
            return report.finalize_open_response_capture(reason);
        }
        let policy = report
            .data_policy
            .ok_or(RequestReportError::InvalidLifecycle)?;
        let endpoint = report.prepared_endpoint.clone();
        let wants_response = report.demand.response_capture;
        let recover_native = report.can_stage_native_observations();
        let needs_response_inputs = recover_native
            || wants_response
            || matches!(report.counts, RequestTokenCounts::Pending(_));
        let prepared_single_choice = report.prepared_single_choice();
        let prepared_input_tokens = report.prepared_input_tokens();
        let diagnostic = report.error_details.clone();
        let mut produced = false;
        let mut capture = None;
        let mut failure = None;
        let mut native_unavailable = false;
        let mut observations = DeferredNativeObservations::default();
        observations.endpoint_metrics.num_images = report.prepared_num_images();
        let mut last_content_ns = None;
        let has_body_bytes = matches!(report.exchange(), ReportPayload::Captured(exchange)
            if exchange.record.trace.as_ref().is_some_and(|trace| trace.response_bytes_total > 0));
        let projected = match report.response_projection.take() {
            Some(aiperf_core::request_execution::dispatch::PendingResponseProjection::Ready(
                value,
            )) => Some(value),
            Some(aiperf_core::request_execution::dispatch::PendingResponseProjection::Parsing(
                parser,
            )) if has_body_bytes => match parser.finish() {
                Ok(value) => Some(value),
                Err(_) => {
                    failure = Some(RequestReportError::InvalidLifecycle);
                    native_unavailable = true;
                    None
                }
            },
            _ => None,
        };
        // A folded stream kept no frames; recover its partial reduction before
        // the exchange borrow so a cancelled operation still reports the
        // content, usage, and token counts it actually observed.
        let folded = report
            .partial_reduction
            .take()
            .and_then(|slot| slot.into_any().downcast::<ReduceState>().ok())
            .map(|state| *state)
            .filter(|state| state.frame_count > 0);
        let facts = if let Some(exchange) = report.exchange_mut() {
            let record = &mut exchange.record;
            if let Some(folded) = folded.as_ref() {
                // A dropped fold never reached the post-response reduction, so
                // publish the frame evidence it did observe on the record.
                record.folded_response_count = folded.frame_count;
                record.folded_last_response_ns = folded.last_frame_ns;
            }
            let request_only_cancellation = settlement.terminal == ReplayTerminalStatus::Canceled
                && record.end_ns.is_none()
                && record.status.is_none()
                && record.responses.is_empty()
                && !exchange.request_payload.is_empty()
                && record.error.is_none()
                && diagnostic.is_none();
            // A poll trial can finish before its overall operation is canceled.
            let end_ns = if settlement.terminal == ReplayTerminalStatus::Canceled {
                self.start_ns.get().saturating_add(settlement.at_ns)
            } else {
                record
                    .end_ns
                    .unwrap_or_else(|| self.start_ns.get().saturating_add(settlement.at_ns))
            };
            record.end_ns = Some(end_ns);
            if record.error.is_none() && settlement.terminal != ReplayTerminalStatus::Completed {
                record.error = Some(if let Some(error) = diagnostic.as_ref() {
                    error.clone()
                } else if settlement.terminal == ReplayTerminalStatus::Canceled {
                    record.cancellation_ns = Some(end_ns);
                    ErrorDetails::cancelled("HTTP operation cancelled")
                } else {
                    ErrorDetails::other("HTTP operation failed before response reduction completed")
                });
            }
            let original_error = record.error.clone();
            // Text export is independent of inference parsing and HTTP status.
            normalize_retained_text(record);
            let inference = match record.inference_responses() {
                Some(responses) => responses,
                None => {
                    failure.get_or_insert(RequestReportError::InvalidLifecycle);
                    native_unavailable = true;
                    &[]
                }
            };
            let mut response = ReportResponseCapture {
                flat_response_text: String::new(),
                model_response: ModelResponseMetadata::default(),
            };
            if needs_response_inputs
                && record
                    .status
                    .is_some_and(|status| (200..300).contains(&status))
            {
                if let Some(folded) = folded.as_ref() {
                    // The fold already emitted its token observations to the
                    // observer as the frames arrived, so only the response
                    // capture and usage need reconciling from its state.
                    //
                    // `parsed_any` is the faithful proxy for the retained
                    // branch's `produced`: the retained frame chain drops
                    // `[DONE]` and data-less frames before it sets `produced`,
                    // while `frame_count` counts every frame the fold absorbed,
                    // including those. A cancel after only a `[DONE]` or a
                    // keepalive must not mark a response produced.
                    produced = folded.parsed_any;
                    // A malformed recognized chat frame is a parser failure on
                    // both planes. The retained branch records
                    // `InvalidLifecycle` and withholds the capture; the fold
                    // records the same fact in `parse_failed`, so reconcile it
                    // here or the raw-retention setting would change failure
                    // and partial-response availability for the same canceled
                    // stream. Usage and text from the frames that did parse are
                    // still published, as they are on the retained path.
                    if folded.parse_failed {
                        failure.get_or_insert(RequestReportError::InvalidLifecycle);
                    }
                    response.flat_response_text = folded.response_text.clone();
                    response.model_response = folded.model_response.clone();
                    observations.usage = folded.observed_usage;
                    last_content_ns = folded.last_content_ns;
                    if prepared_single_choice == Some(true)
                        && folded.spec_decode_payload_count == 1
                        && let Some(payload) = folded.spec_decode_stats.clone()
                    {
                        let completion_tokens = folded
                            .observed_usage
                            .completion_tokens
                            .and_then(|value| u64::try_from(value).ok());
                        let acceptance = match detect_spec_decode_engine(&payload) {
                            Ok(Some(SpecDecodeEngine::Vllm)) => {
                                parse_vllm_spec_decode_stats(payload, completion_tokens).ok()
                            }
                            Ok(Some(SpecDecodeEngine::TensorRtLlm)) => {
                                parse_trtllm_spec_decode_stats(payload, completion_tokens).ok()
                            }
                            Ok(Some(SpecDecodeEngine::Sglang)) => {
                                parse_sglang_spec_decode_stats(payload, completion_tokens).ok()
                            }
                            _ => None,
                        };
                        if let Some(acceptance) = acceptance {
                            if acceptance.num_spec_steps == 0 {
                                observations.spec_decode_zero_step = true;
                            } else {
                                observations.spec_decode_acceptance = Some(acceptance);
                            }
                        }
                    }
                    if produced && failure.is_none() && policy.retain_raw_exchange() {
                        capture = Some(response);
                    }
                } else {
                    let adapter = endpoint.as_ref().and_then(|reference| {
                        self.prepared_endpoints
                            .as_ref()
                            .and_then(|table| table.get_shared(reference.key).ok())
                            .filter(|endpoint| {
                                endpoint.descriptor().id == reference.endpoint_id.as_str()
                            })
                            .map(WorkerPreparedEndpointAdapter)
                    });
                    let binding = adapter.as_ref().map(|endpoint| {
                        MetadataHttpEndpointBinding::from_prepared(
                            endpoint.0.as_ref(),
                            &self.base_urls,
                            &self.model,
                        )
                        .with_prefer_default_base_urls(self.prefer_default_base_urls)
                    });
                    let has_projection = projected.is_some();
                    let projected_at_ns = inference
                        .iter()
                        .find_map(|frame| {
                            if let Response::Text(response) = frame {
                                Some(response.perf_ns)
                            } else {
                                None
                            }
                        })
                        .or_else(|| {
                            record
                                .trace
                                .as_ref()
                                .and_then(|trace| trace.response_receive_end_ns)
                        });
                    let projected_response = projected.and_then(|value| {
                        if record.trailing_wire_only_responses != 0 {
                            failure.get_or_insert(RequestReportError::InvalidLifecycle);
                            native_unavailable = true;
                            return None;
                        }
                        let Some(at_ns) = projected_at_ns else {
                            failure.get_or_insert(RequestReportError::InvalidLifecycle);
                            native_unavailable = true;
                            return None;
                        };
                        Some((
                            at_ns,
                            ServerResponse::from_json(
                                u64::try_from(at_ns).unwrap_or_default(),
                                value,
                            ),
                        ))
                    });
                    let frames = projected_response.into_iter().map(|(at_ns, value)| (at_ns, Some(value)))
                    .chain(inference.iter().filter(|frame| {
                        !has_projection && !matches!(frame, Response::Sse(message) if message.is_done() || message.data().is_none())
                    }).map(|frame| (frame.perf_ns(), binding.as_ref().and_then(|binding| binding.decode_response(frame)))));
                    let mut dedup = ResponsesTextDedup::default();
                    let mut sglang_output_prefix = Vec::new();
                    let mut messages_usage = serde_json::Map::new();
                    let mut spec_decode_stats = None;
                    let mut spec_decode_payload_count = 0;
                    for (at_ns, decoded) in frames {
                        produced = true;
                        let (Some(endpoint_adapter), Some(decoded)) = (adapter.as_ref(), decoded)
                        else {
                            failure.get_or_insert(RequestReportError::InvalidLifecycle);
                            native_unavailable = true;
                            continue;
                        };
                        let endpoint = endpoint_adapter.0.as_ref();
                        if let Some(value) = &decoded.json {
                            absorb_wire_response_metadata(
                                value,
                                endpoint.descriptor().id,
                                &mut response.model_response,
                            );
                            if endpoint.descriptor().id == "responses" {
                                absorb_responses_replay_metadata(
                                    value,
                                    &mut response.model_response,
                                );
                            }
                            if matches!(endpoint.descriptor().id, "chat" | "completions")
                                && let Some(stats) = extract_spec_decode_stats(value)
                                && stats.as_object().is_some_and(|object| !object.is_empty())
                            {
                                spec_decode_payload_count += 1;
                                spec_decode_stats = Some(stats.clone());
                            }
                        }
                        let suppress_done = endpoint.descriptor().id == "responses"
                            && decoded
                                .json
                                .as_ref()
                                .is_some_and(|value| dedup.suppress_done_text(value));
                        let parsed = if suppress_done {
                            Ok(Some(ParsedResponse {
                                perf_ns: decoded.perf_ns,
                                data: Some(
                                    aiperf_core::model::exchange::endpoint_models::ResponseData::Text {
                                        text: String::new(),
                                    },
                                ),
                                ..Default::default()
                            }))
                        } else {
                            parse_endpoint_response(endpoint_adapter, &decoded)
                        };
                        let mut parsed = match parsed {
                            Ok(Some(parsed)) => parsed,
                            Ok(None) => continue,
                            Err(_) => {
                                failure.get_or_insert(RequestReportError::InvalidLifecycle);
                                continue;
                            }
                        };
                        if endpoint.descriptor().id == "sglang_generate"
                            && let Some(
                                aiperf_core::model::exchange::endpoint_models::ResponseData::TokenIds {
                                    token_ids,
                                },
                            ) = parsed.data.take()
                        {
                            match normalize_ids(
                            endpoint.stream_output_mode(),
                            &mut sglang_output_prefix,
                            token_ids,
                        ) {
                            Ok(token_ids) => parsed.data = Some(
                                aiperf_core::model::exchange::endpoint_models::ResponseData::TokenIds {
                                    token_ids,
                                },
                            ),
                            Err(_) => {
                                failure.get_or_insert(RequestReportError::InvalidLifecycle);
                                native_unavailable = true;
                                break;
                            }
                        }
                        }
                        if endpoint.descriptor().id == "messages"
                            && let Some(usage) = parsed.usage.as_ref()
                        {
                            parsed.usage = Some(
                                aiperf_core::endpoints::MessagesEndpoint
                                    .accumulate_stream_usage(&mut messages_usage, usage),
                            );
                        }
                        capture_first_content_chunk_usage(
                            &parsed,
                            endpoint_adapter.captures_first_content_chunk_usage(),
                            &mut observations.usage,
                        );
                        absorb_usage(&parsed, &mut observations.usage);
                        absorb_echoed_token_ids(
                            &parsed,
                            &mut response.model_response,
                            &mut observations.usage,
                        );
                        let mut frame_kind = FrameKind::Null;
                        if let Some(data) = &parsed.data {
                            absorb_endpoint_metrics(data, &mut observations.endpoint_metrics);
                            response.flat_response_text.push_str(&absorb_response_data(
                                data,
                                &mut response.model_response,
                            ));
                            frame_kind = data.classify();
                            if recover_native
                                && endpoint.descriptor().produces_tokens
                                && !has_projection
                                && frame_kind == FrameKind::TokenEmission
                            {
                                let at_ns = self.relative_ns(at_ns);
                                let token =
                                if let aiperf_core::model::exchange::endpoint_models::ResponseData::TokenIds {
                                    token_ids,
                                } = data
                                {
                                    NativeTokenObservation::OutputTokens {
                                        at_ns,
                                        tokens: token_ids.len() as u64,
                                    }
                                } else {
                                    NativeTokenObservation::Classified {
                                        at_ns,
                                        kind: token_kind(data),
                                    }
                                };
                                observations.tokens.push(token);
                            }
                        } else if parsed
                            .output_token_ids
                            .as_ref()
                            .is_some_and(|ids| !ids.is_empty())
                        {
                            frame_kind = FrameKind::TokenEmission;
                        }
                        if http_content_frame_kind(endpoint.descriptor().id, &parsed, frame_kind)
                            != FrameKind::Null
                        {
                            last_content_ns = Some(at_ns);
                        }
                        if recover_native
                            && suppress_done
                            && endpoint.descriptor().produces_tokens
                            && !has_projection
                        {
                            observations
                                .tokens
                                .push(NativeTokenObservation::EmptyContent {
                                    at_ns: self.relative_ns(at_ns),
                                });
                        }
                    }
                    if let Some(endpoint) = adapter.as_ref()
                        && endpoint.descriptor().requires_raw_token_ids
                        && !endpoint.use_server_token_count()
                    {
                        if observations.usage.prompt_tokens.is_none() {
                            observations.usage.prompt_tokens =
                                prepared_input_tokens.filter(|tokens| *tokens > 0);
                        }
                        if observations.usage.completion_tokens.is_none() {
                            observations.usage.completion_tokens = response
                                .model_response
                                .output_token_ids
                                .as_ref()
                                .map(Vec::len);
                        }
                        if observations.usage.total_tokens.is_none() {
                            observations.usage.total_tokens = observations
                                .usage
                                .prompt_tokens
                                .zip(observations.usage.completion_tokens)
                                .and_then(|(prompt, completion)| prompt.checked_add(completion));
                        }
                    }
                    if prepared_single_choice == Some(true)
                        && spec_decode_payload_count == 1
                        && let Some(payload) = spec_decode_stats
                    {
                        let completion_tokens = observations
                            .usage
                            .completion_tokens
                            .and_then(|value| u64::try_from(value).ok());
                        let acceptance = match detect_spec_decode_engine(&payload) {
                            Ok(Some(SpecDecodeEngine::Vllm)) => {
                                parse_vllm_spec_decode_stats(payload, completion_tokens).ok()
                            }
                            Ok(Some(SpecDecodeEngine::TensorRtLlm)) => {
                                parse_trtllm_spec_decode_stats(payload, completion_tokens).ok()
                            }
                            Ok(Some(SpecDecodeEngine::Sglang)) => {
                                parse_sglang_spec_decode_stats(payload, completion_tokens).ok()
                            }
                            _ => None,
                        };
                        if let Some(acceptance) = acceptance {
                            if acceptance.num_spec_steps == 0 {
                                observations.spec_decode_zero_step = true;
                            } else {
                                observations.spec_decode_acceptance = Some(acceptance);
                            }
                        }
                    }
                    if produced && failure.is_none() && policy.retain_raw_exchange() {
                        capture = Some(response);
                    }
                }
            }
            if recover_native && let Some(value) = record.response_headers.get(ORCA_LOAD_HEADER) {
                observations.load_report = parse_orca_load_report(value)
                    .ok()
                    .map(|load| redact_load_report(load, &record.secret_values));
            }
            enforce_turn_data_policy(
                policy,
                &mut exchange.request_payload,
                record,
                &mut ModelResponseMetadata::default(),
            );
            if raw_omitted {
                record.raw_omitted_due_to_resource_limit = true;
                exchange.request_payload = Bytes::new();
                record.responses.clear();
                record.trailing_wire_only_responses = 0;
            }
            let error = record
                .error
                .clone()
                .map(|error| error.redact_secrets(&record.secret_values).into_redacted());
            // Operation settlement is not a completed wire exchange. Keep the
            // request-only raw capture incomplete so the raw writer projects its
            // retention-aware cancellation; native diagnostics remain unchanged.
            record.error = if request_only_cancellation {
                None
            } else {
                error.clone()
            };
            let error = diagnostic
                .clone()
                .or(error)
                .map(|error| error.redact_secrets(&record.secret_values).into_redacted());
            record.cleanup_error = record
                .cleanup_error
                .take()
                .map(|error| error.redact_secrets(&record.secret_values).into_redacted());
            for value in record
                .request_headers
                .values_mut()
                .chain(record.response_headers.values_mut())
            {
                *value = record.secret_values.redact_text(value);
            }
            let native = NativeResponseMetadata {
                start_ns: Some(record.start_ns),
                end_ns: Some(end_ns),
                last_content_ns,
                prompt_tokens: observations
                    .usage
                    .prompt_tokens
                    .and_then(|value| u64::try_from(value).ok()),
                completion_tokens: observations
                    .usage
                    .completion_tokens
                    .and_then(|value| u64::try_from(value).ok()),
                http: http_trace(record),
                trace_data: self
                    .trace_export
                    .then(|| rich_trace(record, policy))
                    .flatten(),
                cancellation_ns: record.cancellation_ns,
            };
            if request_only_cancellation {
                record.end_ns = None;
            }
            Some((original_error, error, native, end_ns))
        } else {
            None
        };
        if let Some((original_error, error, native, end_ns)) = facts {
            if report.control.is_none() {
                let _ = report.freeze_control(original_error.as_ref());
            }
            report.error_details = error;
            report.native_response = Some(native);
            let _ = report.freeze_settlement(OperationSettlement {
                terminal: settlement.terminal,
                at_ns: self.relative_ns(end_ns),
            });
        } else {
            let _ =
                report.prove_exchange_absent(PayloadAbsenceReason::PreparationFailedWithoutPayload);
            let error = report.error_details.clone();
            let _ = report.freeze_control(error.as_ref());
        }
        if recover_native {
            if native_unavailable {
                failure.get_or_insert(report.reject_native_observations());
            } else if let Err(error) = report.stage_native_observations(observations) {
                failure.get_or_insert(error);
            }
        }
        if produced {
            let _ = report.mark_response_produced();
        }
        if let Some(mut capture) = capture {
            if let RequestTokenCounts::Pending(counts) = &mut report.counts
                && let Err(error) = counts.set_response(&capture.model_response)
            {
                failure.get_or_insert(RequestReportError::TokenCounts(error));
            }
            if let ReportPayload::Captured(exchange) = report.exchange() {
                let secrets = &exchange.record.secret_values;
                capture.flat_response_text = secrets.redact_text(&capture.flat_response_text);
                capture.model_response.content = capture
                    .model_response
                    .content
                    .take()
                    .map(|text| secrets.redact_text(&text));
                capture.model_response.reasoning = capture
                    .model_response
                    .reasoning
                    .take()
                    .map(|text| secrets.redact_text(&text));
                capture.model_response.error_message = capture
                    .model_response
                    .error_message
                    .take()
                    .map(|text| secrets.redact_text(&text));
            }
            if wants_response {
                let _ = report.capture_response(capture);
            }
        }
        if !policy.retain_raw_exchange() && matches!(report.counts, RequestTokenCounts::Pending(_))
        {
            report.counts = RequestTokenCounts::NotRequested;
            failure.get_or_insert(RequestReportError::InvalidLifecycle);
        }
        if let Some(error) = failure {
            report.latch_report_error(error);
        }
        report.finalize_open_response_capture(reason)
    }
}
