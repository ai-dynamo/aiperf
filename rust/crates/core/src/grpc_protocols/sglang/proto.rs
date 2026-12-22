// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prost DTOs for the SGLang runtime.v1 generation and health-check RPCs.
//!
//! Every message mirrored here is field-exact with the public
//! `proto/sglang/runtime/v1/sglang.proto` on the upstream `sgl-project/sglang`
//! `main` branch at revision `b45a36531c3673048aeaf35322c3df7f18edd038`
//! (SHA-256 in [`crate::grpc_protocols::sglang::UPSTREAM_PROTO_SHA256`]): the mirrored fields
//! match upstream by number, type and presence, so the wire encoding is
//! byte-identical for every message and field AIPerf dials.
//! Messages and RPCs AIPerf does not dial are intentionally absent. These
//! definitions are checked in so consumers do not need `protoc` at build time;
//! `tests/sglang_protocol.rs` pins their field numbers and wire bytes.

/// Disaggregated prefill/decode rendezvous parameters.
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct DisaggregatedParams {
    /// Hostname of the bootstrap rendezvous service.
    #[prost(string, tag = "1")]
    pub bootstrap_host: String,
    /// Port of the bootstrap rendezvous service.
    #[prost(int32, tag = "2")]
    pub bootstrap_port: i32,
    /// Rendezvous room identifier.
    #[prost(int64, tag = "3")]
    pub bootstrap_room: i64,
}

/// Versioned KV-hint envelope forwarded from a trusted orchestrator.
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct KvHintsEnvelope {
    /// KV-hint protocol version.
    #[prost(string, tag = "1")]
    pub protocol_version: String,
    /// Producer-assigned message identifier.
    #[prost(string, tag = "2")]
    pub message_id: String,
    /// Ordered actions carried by this envelope.
    #[prost(message, repeated, tag = "3")]
    pub actions: Vec<KvHintAction>,
}

/// One action inside a [`KvHintsEnvelope`].
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct KvHintAction {
    /// Producer-assigned action identifier.
    #[prost(string, tag = "1")]
    pub action_id: String,
    /// Action kind validated by the component that implements it.
    #[prost(string, tag = "2")]
    pub action_type: String,
    /// Version of the action kind's contract.
    #[prost(string, tag = "3")]
    pub action_version: String,
    /// Action-specific payload.
    #[prost(message, optional, tag = "4")]
    pub payload: Option<prost_types::Struct>,
}

/// Restricts guided decoding to one of a set of literal values.
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct ChoiceConstraint {
    /// Allowed literal values.
    #[prost(string, repeated, tag = "1")]
    pub values: Vec<String>,
}

/// One guided-decoding constraint.
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct GuidedDecoding {
    /// Selected constraint representation.
    #[prost(oneof = "guided_decoding::Constraint", tags = "1, 2, 3, 4, 5")]
    pub constraint: Option<guided_decoding::Constraint>,
}

/// Constraint variants supported by SGLang guided decoding.
pub mod guided_decoding {
    /// One guided-decoding constraint representation.
    #[derive(Clone, PartialEq, ::prost::Oneof)]
    pub enum Constraint {
        /// JSON Schema constraint.
        #[prost(string, tag = "1")]
        JsonSchema(String),
        /// Regular-expression constraint.
        #[prost(string, tag = "2")]
        Regex(String),
        /// EBNF grammar constraint.
        #[prost(string, tag = "3")]
        Ebnf(String),
        /// Literal-choice constraint.
        #[prost(message, tag = "4")]
        Choice(super::ChoiceConstraint),
        /// Structural-tag constraint.
        #[prost(string, tag = "5")]
        StructuralTag(String),
    }
}

/// Sampling controls accepted by SGLang generation RPCs.
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct SamplingParams {
    /// Temperature.
    #[prost(float, optional, tag = "1")]
    pub temperature: Option<f32>,
    /// Nucleus sampling probability.
    #[prost(float, optional, tag = "2")]
    pub top_p: Option<f32>,
    /// Maximum number of candidate tokens.
    #[prost(int32, optional, tag = "3")]
    pub top_k: Option<i32>,
    /// Minimum sampling probability.
    #[prost(float, optional, tag = "4")]
    pub min_p: Option<f32>,
    /// Frequency penalty.
    #[prost(float, optional, tag = "5")]
    pub frequency_penalty: Option<f32>,
    /// Presence penalty.
    #[prost(float, optional, tag = "6")]
    pub presence_penalty: Option<f32>,
    /// Repetition penalty.
    #[prost(float, optional, tag = "7")]
    pub repetition_penalty: Option<f32>,
    /// Maximum number of newly generated tokens.
    #[prost(int32, optional, tag = "8")]
    pub max_new_tokens: Option<i32>,
    /// Minimum number of newly generated tokens.
    #[prost(int32, optional, tag = "9")]
    pub min_new_tokens: Option<i32>,
    /// Strings that stop generation.
    #[prost(string, repeated, tag = "10")]
    pub stop: Vec<String>,
    /// Token IDs that stop generation.
    #[prost(int32, repeated, tag = "11")]
    pub stop_token_ids: Vec<i32>,
    /// Whether to ignore the model EOS token.
    #[prost(bool, optional, tag = "12")]
    pub ignore_eos: Option<bool>,
    /// Number of returned sequences.
    #[prost(int32, optional, tag = "13")]
    pub n: Option<i32>,
    /// JSON Schema guided-decoding string.
    #[prost(string, optional, tag = "14")]
    pub json_schema: Option<String>,
    /// Regular-expression guided-decoding string.
    #[prost(string, optional, tag = "15")]
    pub regex: Option<String>,
    /// Random seed.
    #[prost(int64, optional, tag = "16")]
    pub seed: Option<i64>,
    /// Structured guided-decoding configuration.
    #[prost(message, optional, tag = "17")]
    pub guided_decoding: Option<GuidedDecoding>,
}

/// Token-ID generation request.
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct GenerateRequest {
    /// Prompt token IDs.
    #[prost(int32, repeated, tag = "1")]
    pub input_ids: Vec<i32>,
    /// Sampling controls.
    #[prost(message, optional, tag = "2")]
    pub sampling_params: Option<SamplingParams>,
    /// Whether the server should stream responses.
    #[prost(bool, optional, tag = "3")]
    pub stream: Option<bool>,
    /// Whether log probabilities are requested.
    #[prost(bool, optional, tag = "4")]
    pub return_logprob: Option<bool>,
    /// Number of log-probability alternatives.
    #[prost(int32, optional, tag = "5")]
    pub top_logprobs_num: Option<i32>,
    /// Prompt offset at which log probabilities begin.
    #[prost(int32, optional, tag = "6")]
    pub logprob_start_len: Option<i32>,
    /// Request identifier.
    #[prost(string, optional, tag = "7")]
    pub rid: Option<String>,
    /// LoRA adapter path.
    #[prost(string, optional, tag = "8")]
    pub lora_path: Option<String>,
    /// Routing key.
    #[prost(string, optional, tag = "9")]
    pub routing_key: Option<String>,
    /// Routed data-parallel rank.
    #[prost(int32, optional, tag = "10")]
    pub routed_dp_rank: Option<i32>,
    /// Trace headers.
    #[prost(map = "string, string", tag = "11")]
    pub trace_headers: std::collections::HashMap<String, String>,
    /// Session identifier.
    #[prost(string, optional, tag = "12")]
    pub session_id: Option<String>,
    /// Disaggregated prefill/decode parameters.
    #[prost(message, optional, tag = "13")]
    pub disaggregated_params: Option<DisaggregatedParams>,
    /// Request priority.
    #[prost(int32, optional, tag = "14")]
    pub priority: Option<i32>,
    /// Whether reasoning is required.
    #[prost(bool, optional, tag = "15")]
    pub require_reasoning: Option<bool>,
    /// Maximum thinking-token budget.
    #[prost(uint32, optional, tag = "16")]
    pub max_thinking_tokens: Option<u32>,
    /// Versioned KV-hint envelope forwarded from a trusted orchestrator.
    #[prost(message, optional, tag = "17")]
    pub kv_hints: Option<KvHintsEnvelope>,
    /// Whether the response carries generated text alongside token IDs.
    #[prost(bool, optional, tag = "18")]
    pub return_text: Option<bool>,
    /// Multimodal image inputs.
    #[prost(string, repeated, tag = "19")]
    pub image_data: Vec<String>,
    /// Multimodal video inputs.
    #[prost(string, repeated, tag = "20")]
    pub video_data: Vec<String>,
    /// Multimodal audio inputs.
    #[prost(string, repeated, tag = "21")]
    pub audio_data: Vec<String>,
}

/// Token-ID generation response chunk.
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct GenerateResponse {
    /// Generated token IDs.
    #[prost(int32, repeated, tag = "1")]
    pub output_ids: Vec<i32>,
    /// Server metadata.
    #[prost(map = "string, string", tag = "2")]
    pub meta_info: std::collections::HashMap<String, String>,
    /// Whether generation is complete.
    #[prost(bool, tag = "3")]
    pub finished: bool,
    /// Generated text, set only when the request asked for it.
    #[prost(string, optional, tag = "4")]
    pub text: Option<String>,
}

/// Text generation request.
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct TextGenerateRequest {
    /// Prompt text.
    #[prost(string, tag = "1")]
    pub text: String,
    /// Sampling controls.
    #[prost(message, optional, tag = "2")]
    pub sampling_params: Option<SamplingParams>,
    /// Whether the server should stream responses.
    #[prost(bool, optional, tag = "3")]
    pub stream: Option<bool>,
    /// Whether log probabilities are requested.
    #[prost(bool, optional, tag = "4")]
    pub return_logprob: Option<bool>,
    /// Number of log-probability alternatives.
    #[prost(int32, optional, tag = "5")]
    pub top_logprobs_num: Option<i32>,
    /// Prompt offset at which log probabilities begin.
    #[prost(int32, optional, tag = "6")]
    pub logprob_start_len: Option<i32>,
    /// Whether log-probability entries include text.
    #[prost(bool, optional, tag = "7")]
    pub return_text_in_logprobs: Option<bool>,
    /// Request identifier.
    #[prost(string, optional, tag = "8")]
    pub rid: Option<String>,
    /// LoRA adapter path.
    #[prost(string, optional, tag = "9")]
    pub lora_path: Option<String>,
    /// Routing key.
    #[prost(string, optional, tag = "10")]
    pub routing_key: Option<String>,
    /// Routed data-parallel rank.
    #[prost(int32, optional, tag = "11")]
    pub routed_dp_rank: Option<i32>,
    /// Trace headers.
    #[prost(map = "string, string", tag = "12")]
    pub trace_headers: std::collections::HashMap<String, String>,
    /// Session identifier.
    #[prost(string, optional, tag = "13")]
    pub session_id: Option<String>,
    /// Disaggregated prefill/decode parameters.
    #[prost(message, optional, tag = "14")]
    pub disaggregated_params: Option<DisaggregatedParams>,
    /// Request priority.
    #[prost(int32, optional, tag = "15")]
    pub priority: Option<i32>,
    /// Whether reasoning is required.
    #[prost(bool, optional, tag = "16")]
    pub require_reasoning: Option<bool>,
    /// Maximum thinking-token budget.
    #[prost(uint32, optional, tag = "17")]
    pub max_thinking_tokens: Option<u32>,
    /// Versioned KV-hint envelope forwarded from a trusted orchestrator.
    #[prost(message, optional, tag = "18")]
    pub kv_hints: Option<KvHintsEnvelope>,
}

/// Text generation response chunk.
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct TextGenerateResponse {
    /// Generated text.
    #[prost(string, tag = "1")]
    pub text: String,
    /// Server metadata.
    #[prost(map = "string, string", tag = "2")]
    pub meta_info: std::collections::HashMap<String, String>,
    /// Whether generation is complete.
    #[prost(bool, tag = "3")]
    pub finished: bool,
}

/// Empty health-check request.
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct HealthCheckRequest {}

/// Health-check response.
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct HealthCheckResponse {
    /// Whether the runtime is healthy.
    #[prost(bool, tag = "1")]
    pub healthy: bool,
}
