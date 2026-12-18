// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang runtime.v1 gRPC target.
//!
//! Serves the generation and health methods AIPerf's native client dials
//! (`aiperf_core::endpoints::sglang::runtime_v1_*`). It routes by gRPC method path over
//! the shared hyper h2c stack and reuses [`crate::grpc::ProstCodec`]. The wire
//! contract is guaranteed by construction: every request/response message is the
//! exact prost struct the runner encodes/decodes
//! (`aiperf_core::grpc_protocols::sglang`), and those structs are field-exact with
//! upstream `sgl-project/sglang` main. Method paths come from the protocol
//! crate's descriptors, so they cannot drift.
//!
//! Supported methods:
//!   * `HealthCheck` (unary)
//!   * `Generate` (server-streaming token IDs)
//!   * `TextGenerate` (server-streaming text)
//!
//! Streams mirror the upstream frontend's framing: one frame per generated
//! token carrying `finished = false`, then the final token's frame carrying
//! `finished = true` and a `meta_info` subset (id, prompt/completion counts,
//! finish reason; upstream JSON-encodes every meta_info value, the mock sends
//! them plain). Whether frames
//! carry cumulative prefixes or single-token deltas follows
//! `--sglang-incremental-streaming-output`, like the HTTP SGLang route.

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use futures::Stream;
use tonic::body::Body;
use tonic::server::Grpc;
use tonic::{Request, Response, Status};

use aiperf_core::grpc_protocols::sglang::{
    GENERATE_METHOD, GenerateRequest, GenerateResponse, HEALTH_CHECK_METHOD, HealthCheckRequest,
    HealthCheckResponse, TEXT_GENERATE_METHOD, TextGenerateRequest, TextGenerateResponse,
};

use crate::grpc::{ProstCodec, generated_tokens, synth_chat};
use crate::handlers::{RequestCtx, make_request_id, token_native_usage};
use crate::latency::LatencySimulator;
use crate::metrics::LLMLatencyInfo;
use crate::state::AppState;
use crate::tokens::{GenRequest, generate_output_token_ids};

/// SGLang runtime.v1 service method paths, taken from the protocol crate's
/// descriptors so they cannot drift from the client.
const SGLANG_HEALTH_CHECK: &str = HEALTH_CHECK_METHOD.path();
const SGLANG_GENERATE: &str = GENERATE_METHOD.path();
const SGLANG_TEXT_GENERATE: &str = TEXT_GENERATE_METHOD.path();

/// Model name reported by the mock SGLang frontend.
const SGLANG_MODEL: &str = "mock-sglang";

type SglangStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;

/// `meta_info` map in the upstream shape: per-frame completion count, finish
/// reason on the terminal frame only.
fn sglang_meta_info(
    request_id: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
    finish_reason: Option<&'static str>,
) -> HashMap<String, String> {
    let mut meta = HashMap::from([
        ("id".to_string(), request_id.to_string()),
        ("prompt_tokens".to_string(), prompt_tokens.to_string()),
        (
            "completion_tokens".to_string(),
            completion_tokens.to_string(),
        ),
    ]);
    if let Some(reason) = finish_reason {
        meta.insert("finish_reason".to_string(), reason.to_string());
    }
    meta
}

/// True when `path` names a SGLang runtime.v1 method this module serves.
///
/// Used by [`crate::grpc::route`] before the KServe match; the dialects' method
/// paths are disjoint (`/sglang.runtime.v1.*` vs `/inference.*`).
pub fn is_sglang_path(path: &str) -> bool {
    matches!(
        path,
        SGLANG_HEALTH_CHECK | SGLANG_GENERATE | SGLANG_TEXT_GENERATE
    )
}

/// Route one SGLang gRPC request to its handler by method path. The caller has
/// already confirmed `path` is a SGLang method via [`is_sglang_path`]; an
/// unknown path here still yields a gRPC `Unimplemented` response.
pub async fn route_sglang(
    path: &str,
    state: Arc<AppState>,
    req: http::Request<hyper::body::Incoming>,
) -> http::Response<Body> {
    match path {
        SGLANG_HEALTH_CHECK => {
            let service = tower::service_fn(move |r: Request<HealthCheckRequest>| {
                let state = state.clone();
                async move { health_check(state, r).await }
            });
            Grpc::new(ProstCodec::<HealthCheckRequest, HealthCheckResponse>::default())
                .unary(service, req)
                .await
        }
        SGLANG_GENERATE => {
            let service = tower::service_fn(move |r: Request<GenerateRequest>| {
                let state = state.clone();
                async move { generate(state, r).await }
            });
            Grpc::new(ProstCodec::<GenerateRequest, GenerateResponse>::default())
                .server_streaming(service, req)
                .await
        }
        SGLANG_TEXT_GENERATE => {
            let service = tower::service_fn(move |r: Request<TextGenerateRequest>| {
                let state = state.clone();
                async move { text_generate(state, r).await }
            });
            Grpc::new(ProstCodec::<TextGenerateRequest, TextGenerateResponse>::default())
                .server_streaming(service, req)
                .await
        }
        other => Status::unimplemented(format!("unknown gRPC method: {other}")).into_http(),
    }
}

async fn health_check(
    _state: Arc<AppState>,
    _request: Request<HealthCheckRequest>,
) -> Result<Response<HealthCheckResponse>, Status> {
    Ok(Response::new(HealthCheckResponse { healthy: true }))
}

async fn generate(
    state: Arc<AppState>,
    request: Request<GenerateRequest>,
) -> Result<Response<SglangStream<GenerateResponse>>, Status> {
    if state.inject_error() {
        return Err(Status::internal("Simulated error"));
    }
    let request = request.into_inner();
    let request_id = request.rid.unwrap_or_else(|| make_request_id("sglang"));
    let input_ids = request
        .input_ids
        .iter()
        .map(|id| {
            u32::try_from(*id)
                .map_err(|_| Status::invalid_argument("input_ids must be non-negative"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let isl = input_ids.len();
    let sampling = request.sampling_params.unwrap_or_default();
    let max_tokens = sampling
        .max_new_tokens
        .and_then(|n| usize::try_from(n).ok());
    let min_tokens = sampling
        .min_new_tokens
        .and_then(|n| usize::try_from(n).ok());
    let ignore_eos = sampling.ignore_eos.unwrap_or(false);
    let (output_ids, finish_reason) =
        generate_output_token_ids(&input_ids, max_tokens, min_tokens, ignore_eos);
    let output_ids = output_ids
        .into_iter()
        .map(|id| {
            i32::try_from(id).map_err(|_| Status::internal("generated token id out of range"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let osl = output_ids.len();
    let is_incremental = state.config.sglang_incremental_streaming_output;

    state.recorder.init_model_config(SGLANG_MODEL);
    let active_inflight = (state.recorder.inflight_count().max(0) as usize) + 1;
    let latency_sim = LatencySimulator::new(
        state.clock_anchor,
        &state.config,
        isl,
        osl,
        active_inflight,
        state.scheduler.clone(),
        &request_id,
        0,
    );

    let stream = async_stream::stream! {
        let start = Instant::now();
        let labeled = state.recorder.labeled(SGLANG_GENERATE, SGLANG_MODEL);
        state.recorder.record_streaming_start(&labeled);
        state.recorder.record_request_start(SGLANG_GENERATE, SGLANG_MODEL);
        state.recorder.record_llm_inflight_start(SGLANG_MODEL);

        let mut first_emit: Option<Instant> = None;
        let mut last_emit: Option<Instant> = None;
        for (index, _token_id) in output_ids.iter().enumerate() {
            let emit_at = latency_sim.wait_for_index(index).await;
            if first_emit.is_none() {
                first_emit = Some(emit_at);
                state
                    .recorder
                    .record_ttft_fast(&labeled, emit_at.duration_since(start).as_secs_f64());
            } else if let Some(last) = last_emit {
                state
                    .recorder
                    .record_itl_fast(&labeled, emit_at.duration_since(last).as_secs_f64());
            }
            last_emit = Some(emit_at);
            state.recorder.record_streamed_token_fast(&labeled);
            let last = index + 1 == osl;
            yield Ok(GenerateResponse {
                output_ids: if is_incremental {
                    output_ids[index..=index].to_vec()
                } else {
                    output_ids[..=index].to_vec()
                },
                meta_info: sglang_meta_info(
                    &request_id,
                    isl,
                    index + 1,
                    last.then_some(finish_reason),
                ),
                finished: last,
                text: None,
            });
        }

        if output_ids.is_empty() {
            yield Ok(GenerateResponse {
                output_ids: Vec::new(),
                meta_info: sglang_meta_info(&request_id, isl, 0, Some(finish_reason)),
                finished: true,
                text: None,
            });
        }

        let latency = start.elapsed();
        let prefill = first_emit
            .map(|instant| instant.duration_since(start))
            .unwrap_or_default();
        let info = LLMLatencyInfo {
            e2e: latency,
            prefill,
            decode: latency.saturating_sub(prefill),
        };
        state.recorder.record_llm_success(
            SGLANG_GENERATE,
            SGLANG_MODEL,
            latency.as_secs_f64(),
            &token_native_usage(isl, osl),
            &info,
        );
        state.recorder.record_llm_inflight_end(SGLANG_MODEL);
        state.recorder.record_request_end(SGLANG_GENERATE);
    };

    Ok(Response::new(Box::pin(stream)))
}

async fn text_generate(
    state: Arc<AppState>,
    request: Request<TextGenerateRequest>,
) -> Result<Response<SglangStream<TextGenerateResponse>>, Status> {
    if state.inject_error() {
        return Err(Status::internal("Simulated error"));
    }
    let request = request.into_inner();
    let max_tokens = request
        .sampling_params
        .as_ref()
        .and_then(|sampling| sampling.max_new_tokens)
        .and_then(|n| usize::try_from(n).ok());
    let request_id = request.rid.unwrap_or_else(|| make_request_id("sglang"));
    let prompt = request.text;
    let is_incremental = state.config.sglang_incremental_streaming_output;

    let stream = async_stream::stream! {
        let start = Instant::now();
        state.recorder.init_model_config(SGLANG_MODEL);
        let chat = synth_chat(SGLANG_MODEL, &prompt, max_tokens);
        let req_gen = GenRequest::Chat(&chat);
        let ctx = RequestCtx::build_with_id(
            request_id.clone(),
            &req_gen,
            SGLANG_TEXT_GENERATE,
            start,
            &state,
        );
        let labeled = state.recorder.labeled(SGLANG_TEXT_GENERATE, &ctx.model);
        state.recorder.record_streaming_start(&labeled);
        state.recorder.record_request_start(SGLANG_TEXT_GENERATE, &ctx.model);
        state.recorder.record_llm_inflight_start(&ctx.model);

        let isl = ctx.tokenized.prompt_token_count;
        let finish_reason = ctx.tokenized.finish_reason;
        let tokens = generated_tokens(&ctx.tokenized);
        let osl = tokens.len();
        let mut prefix = String::new();
        let mut first_emit: Option<Instant> = None;
        let mut last_emit: Option<Instant> = None;
        for (index, token) in tokens.iter().enumerate() {
            let emit_at = ctx.latency_sim.wait_for_index(index).await;
            if first_emit.is_none() {
                first_emit = Some(emit_at);
                state
                    .recorder
                    .record_ttft_fast(&labeled, emit_at.duration_since(start).as_secs_f64());
            } else if let Some(last) = last_emit {
                state
                    .recorder
                    .record_itl_fast(&labeled, emit_at.duration_since(last).as_secs_f64());
            }
            last_emit = Some(emit_at);
            state.recorder.record_streamed_token_fast(&labeled);
            prefix.push_str(token);
            let last = index + 1 == osl;
            yield Ok(TextGenerateResponse {
                text: if is_incremental { (*token).to_owned() } else { prefix.clone() },
                meta_info: sglang_meta_info(
                    &request_id,
                    isl,
                    index + 1,
                    last.then_some(finish_reason),
                ),
                finished: last,
            });
        }

        if tokens.is_empty() {
            yield Ok(TextGenerateResponse {
                text: String::new(),
                meta_info: sglang_meta_info(&request_id, isl, 0, Some(finish_reason)),
                finished: true,
            });
        }

        let latency = start.elapsed();
        let prefill = first_emit
            .map(|instant| instant.duration_since(start))
            .unwrap_or_default();
        let info = LLMLatencyInfo {
            e2e: latency,
            prefill,
            decode: latency.saturating_sub(prefill),
        };
        state.recorder.record_llm_success(
            SGLANG_TEXT_GENERATE,
            &ctx.model,
            latency.as_secs_f64(),
            &token_native_usage(isl, osl),
            &info,
        );
        state.recorder.record_llm_inflight_end(&ctx.model);
        state.recorder.record_request_end(SGLANG_TEXT_GENERATE);
    };

    Ok(Response::new(Box::pin(stream)))
}
