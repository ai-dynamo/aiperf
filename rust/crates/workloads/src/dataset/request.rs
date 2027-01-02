// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stateful conversation reconstruction and endpoint request materialization.
//!
//! `message_array_without_responses` prefix-diffs successive authored snapshots
//! and interleaves each captured live reply.

use aiperf_core::cpython_compat::repr::value_is_truthy;
use aiperf_core::model::exchange::headers::HeaderList;
use aiperf_core::segment_store::program::emission::ProgramEmission;
use aiperf_core::segment_store::program::{ProgramCursor, PromptCounts, SpliceKey, SpliceSource};
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::num::NonZeroU32;
use std::sync::{Arc, OnceLock};

use aiperf_core::endpoints::models::{Media, ModelEndpoint, RequestInfo, Turn as EndpointTurn};
use aiperf_core::endpoints::{
    ChatEmbeddingsEndpoint, ChatEndpoint, CohereRankingsEndpoint, CompletionsEndpoint,
    EmbeddingsEndpoint, Endpoint, EndpointType, HfTeiRankingsEndpoint, HuggingFaceGenerateEndpoint,
    ImageEditEndpoint, ImageGenerationEndpoint, ImageRetrievalEndpoint, MessagesEndpoint,
    NimEmbeddingsEndpoint, NimRankingsEndpoint, PreparedEndpoint, PreparedRequest, RawEndpoint,
    ResponsesEndpoint, SolidoRagEndpoint, TemplateEndpoint, VideoGenerationEndpoint,
    extract_emitted_call_ids, extract_tool_result_call_ids,
};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::CurrentTurnBoundary;
use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::registry_id::normalize_ident;
use bytes::Bytes;
use serde_json::{Map, Value};

use crate::dataset::dataset::{Dataset, ResidentDatasetView};
use crate::dataset::error::{DatasetError, Result};
use crate::dataset::loader::{RAW_VALUE_KEY, ValidatedSkip, raw_value_map};
use crate::dataset::model::{
    AccuracyAssociation, Conversation, ConversationContextMode, MediaKind, ModelId, SessionId, Turn,
};
use crate::dataset::program_bindings::{
    RESULT_SOURCE_TAG, SESSION_VALUE_SOURCE_TAG, SOURCE_TAG_MASK,
};
use aiperf_core::segment_store::body_plan::{BodyPlan, JsonBodyMaterializer, RequestBody};
use aiperf_core::segment_store::materialize::message_wire;
use aiperf_core::segment_store::{ContentKind, ContentMetadata, SegmentStore};
use smallvec::SmallVec;

pub mod cache_bust;
pub(crate) mod context;
pub(crate) mod live_results;
#[cfg(test)]
mod output_limit_tests;
mod recorded_window;

use context::{ContextRoot, ContextRoots, ReplyContext};

/// One fully built dispatch request and its media-free accounting metadata.
#[derive(Clone, PartialEq)]
pub struct MaterializedRequest {
    /// The request body crossing to the transport. Raw payloads retain their
    /// authored bytes exactly unless explicit dispatch overrides were supplied.
    pub body: RequestBody,
    /// Per-turn headers, after validating every value as a string.
    pub headers: HeaderList,
    /// Per-turn URL query parameters.
    pub parameters: aiperf_core::model::exchange::query::QueryParams,
    /// Authored endpoint/dialect override, when present.
    pub endpoint: Option<String>,
    /// Resolved endpoint path after endpoint configuration and capability metadata.
    pub endpoint_path: Option<String>,
    /// Effective model name.
    pub model: String,
    /// Requested output-token cap.
    pub max_tokens: Option<u32>,
    /// Effective response streaming mode.
    pub streaming: bool,
    /// Precomputed input-token count including selected history and captured replies.
    ///
    /// `None` when the composed turn did not establish a client token count
    /// (opaque raw request bodies that are not token-native).
    pub input_tokens: Option<u64>,
    /// Segment handle for exact raw token IDs, retained for token-native
    /// backends that bypass the serialized HTTP body.
    pub raw_token_ids: Option<Handle>,
    /// Audio duration used by ASR metrics.
    pub audio_duration_seconds: Option<f64>,
    /// Exact wire image evidence owned by the selected program or complete
    /// envelope. `None` remains unknown here and is derived by the consumer;
    /// unsupported formatters and opaque bodies never acquire invented counts.
    pub image_count: Option<u32>,
    /// Exact choice count established by the final body plan, including overrides.
    /// Opaque or unreadable fields remain unknown for transport-side fallback.
    pub num_choices: Option<u64>,
    /// Opaque evaluator association propagated without positional matching.
    pub accuracy: Option<AccuracyAssociation>,
    /// Zero-based authored turn index.
    pub turn_index: usize,
    /// Whether this is the final authored turn.
    pub is_final_turn: bool,
    /// `generate` field from the authored extra_body, for Responses API prewarm.
    pub generate: Option<bool>,
    /// How many trailing items of the endpoint's message array belong to the
    /// current (last authored) turn, plus the merge details a continuation
    /// rewrite must undo. A continuation rewrite keeps exactly that tail.
    pub current_turn_boundary: Option<CurrentTurnBoundary>,
}

impl fmt::Debug for MaterializedRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let body = match &self.body {
            RequestBody::Wire(bytes) => format!("wire({} bytes)", bytes.len()),
            RequestBody::Views(body) => format!("views({} bytes)", bytes::Buf::remaining(body)),
            RequestBody::Plan(_) => "plan".to_owned(),
            RequestBody::WebSocket(plan) => {
                format!("websocket({} messages)", plan.messages().len())
            }
            RequestBody::Value(_) => "value".to_owned(),
        };
        formatter
            .debug_struct("MaterializedRequest")
            .field("body", &body)
            .field("header_names", &self.headers.keys().collect::<Vec<_>>())
            .field(
                "parameter_names",
                &self.parameters.keys().collect::<Vec<_>>(),
            )
            .field("endpoint", &self.endpoint.as_deref().map(|_| "<redacted>"))
            .field(
                "endpoint_path",
                &self.endpoint_path.as_deref().map(|_| "<redacted>"),
            )
            .field("model", &self.model)
            .field("max_tokens", &self.max_tokens)
            .field("streaming", &self.streaming)
            .field("input_tokens", &self.input_tokens)
            .field("raw_token_ids", &self.raw_token_ids)
            .field("audio_duration_seconds", &self.audio_duration_seconds)
            .field("image_count", &self.image_count)
            .field("accuracy", &self.accuracy.as_ref().map(|_| "<redacted>"))
            .field("turn_index", &self.turn_index)
            .field("is_final_turn", &self.is_final_turn)
            .field("generate", &self.generate)
            .field("current_turn_boundary", &self.current_turn_boundary)
            .finish()
    }
}

#[cfg(test)]
mod debug_tests {
    use super::*;

    #[test]
    fn materialized_debug_hides_endpoint_header_and_parameter_values() {
        let request = MaterializedRequest {
            body: RequestBody::Wire(Bytes::from_static(b"body")),
            headers: HeaderList::from([("X-Tenant", "fake-canary")]),
            parameters: aiperf_core::model::exchange::query::QueryParams::from([(
                "benign",
                "fake-canary",
            )]),
            endpoint: Some("https://example.test/fake-canary".into()),
            endpoint_path: Some("https://example.test/fake-canary".into()),
            model: "model".into(),
            max_tokens: None,
            streaming: false,
            input_tokens: None,
            raw_token_ids: None,
            audio_duration_seconds: None,
            image_count: None,
            num_choices: None,
            accuracy: Some(AccuracyAssociation {
                correlation_id: "fake-canary".into(),
                task: std::sync::Arc::from("task"),
            }),
            turn_index: 0,
            is_final_turn: true,
            generate: None,
            current_turn_boundary: None,
        };
        let debug = format!("{request:?}");
        assert!(!debug.contains("fake-canary"), "{debug}");
        assert!(debug.contains("X-Tenant"), "{debug}");
        assert!(debug.contains("benign"), "{debug}");
        assert!(debug.contains("<redacted>"), "{debug}");
    }
}

/// One byte-native gRPC request materialized with its request-bound decoder.
#[derive(Debug)]
pub struct MaterializedGrpcRequest {
    /// Transport-neutral turn fields retained for scheduling and measurement.
    pub request: MaterializedRequest,
    /// Endpoint-owned protobuf request and response sequence.
    pub operation: aiperf_core::endpoints::PreparedGrpcOperation,
}

/// Endpoint-independent request-materialization extension point.
pub trait RequestMaterializer: Send + Sync {
    /// Build the current session turn through `endpoint` and apply explicit
    /// dispatch overrides after authored/endpoint fields.
    fn materialize(
        &self,
        session: &ConversationSession,
        endpoint: &dyn Endpoint,
        model_endpoint: &ModelEndpoint,
        phase: CreditPhase,
        overrides: &Overrides,
    ) -> Result<MaterializedRequest>;

    /// Build the current turn directly through a worker-local prepared
    /// endpoint binding. The endpoint owns all normalized configuration;
    /// callers provide the primary model and per-dispatch overrides. An optional
    /// output limit binds an existing prepared numeric slot without mutating the
    /// authored turn; unsupported or overridden slots fail closed.
    fn materialize_prepared(
        &self,
        session: &ConversationSession,
        endpoint: &dyn PreparedEndpoint,
        primary_model_name: &str,
        phase: CreditPhase,
        overrides: &Overrides,
        output_token_limit: Option<NonZeroU32>,
    ) -> Result<MaterializedRequest>;
}

/// Lookup seam for authored per-turn endpoint/dialect overrides.
pub trait EndpointResolver: Send + Sync {
    /// Resolve an optional authored endpoint name, falling back to the registry default.
    fn resolve(&self, name: Option<&str>) -> Result<Arc<dyn Endpoint>>;
    /// Resolve the typed endpoint selected by run configuration when a dataset
    /// turn has no authored name override.
    fn resolve_type(
        &self,
        endpoint_type: aiperf_core::endpoints::EndpointType,
    ) -> Result<Arc<dyn Endpoint>>;
}

/// Extensible name-to-endpoint registry containing built-in
/// `crate::dataset::endpoints` implementations and statically linked extensions.
#[derive(Clone)]
pub struct BuiltinEndpointResolver {
    default_name: String,
    endpoints: HashMap<String, Arc<dyn Endpoint>>,
    endpoint_types: HashMap<aiperf_core::endpoints::EndpointType, Arc<dyn Endpoint>>,
}

impl std::fmt::Debug for BuiltinEndpointResolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut names = self.endpoints.keys().collect::<Vec<_>>();
        names.sort();
        f.debug_struct("BuiltinEndpointResolver")
            .field("default_name", &self.default_name)
            .field("names", &names)
            .finish()
    }
}

impl BuiltinEndpointResolver {
    /// Construct the registry with Chat Completions as its default.
    #[expect(
        clippy::expect_used,
        reason = "invariant: the built-in endpoint names registered here are distinct literals"
    )]
    pub fn chat_default() -> Self {
        let mut resolver = Self {
            default_name: "chat".into(),
            endpoints: HashMap::new(),
            endpoint_types: HashMap::new(),
        };
        resolver
            .register("chat", ChatEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
            .register("chat_completions", ChatEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
            .register("completions", CompletionsEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
            .register("responses", ResponsesEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
            .register("messages", MessagesEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
            .register("embeddings", EmbeddingsEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
            .register("chat_embeddings", ChatEmbeddingsEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
            .register("nim_embeddings", NimEmbeddingsEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
            .register("cohere_rankings", CohereRankingsEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
            .register("hf_tei_rankings", HfTeiRankingsEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
            .register("nim_rankings", NimRankingsEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
            .register("huggingface_generate", HuggingFaceGenerateEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
            .register("image_generation", ImageGenerationEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
            .register("image_edit", ImageEditEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
            .register("video_generation", VideoGenerationEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
            .register("image_retrieval", ImageRetrievalEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
            .register("solido_rag", SolidoRagEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
            .register("raw", RawEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
            .register("template", TemplateEndpoint)
            .expect("built-in endpoint names are unique");
        resolver
    }

    /// Select the fallback endpoint name after verifying it is registered.
    pub fn with_default(mut self, name: &str) -> Result<Self> {
        self.set_default(name)?;
        Ok(self)
    }

    /// Change the fallback endpoint after verifying it is registered.
    pub fn set_default(&mut self, name: &str) -> Result<()> {
        let normalized = normalize_endpoint_name(name);
        if !self.endpoints.contains_key(&normalized) {
            return Err(DatasetError::Validation(format!(
                "default endpoint {name:?} is not registered"
            )));
        }
        self.default_name = normalized;
        Ok(())
    }

    /// Register one endpoint implementation, rejecting duplicate normalized names.
    pub fn register(
        &mut self,
        name: impl Into<String>,
        endpoint: impl Endpoint + 'static,
    ) -> Result<()> {
        let authored = name.into();
        let normalized = normalize_endpoint_name(&authored);
        if normalized.is_empty() {
            return Err(DatasetError::Validation(
                "endpoint registration name cannot be empty".into(),
            ));
        }
        if self.endpoints.contains_key(&normalized) {
            return Err(DatasetError::Validation(format!(
                "duplicate endpoint registration {authored:?}"
            )));
        }
        let endpoint_type =
            EndpointType::from_canonical_id(endpoint.descriptor().id).ok_or_else(|| {
                DatasetError::Validation(format!(
                    "endpoint registration {:?} needs an explicit protocol-v1 type",
                    endpoint.descriptor().id
                ))
            })?;
        let endpoint: Arc<dyn Endpoint> = Arc::new(endpoint);
        self.endpoint_types
            .entry(endpoint_type)
            .or_insert_with(|| endpoint.clone());
        self.endpoints.insert(normalized, endpoint);
        Ok(())
    }
}

impl Default for BuiltinEndpointResolver {
    fn default() -> Self {
        Self::chat_default()
    }
}

impl EndpointResolver for BuiltinEndpointResolver {
    fn resolve(&self, name: Option<&str>) -> Result<Arc<dyn Endpoint>> {
        let normalized = name
            .map(normalize_endpoint_name)
            .unwrap_or_else(|| self.default_name.clone());
        self.endpoints.get(&normalized).cloned().ok_or_else(|| {
            let mut available = self.endpoints.keys().cloned().collect::<Vec<_>>();
            available.sort();
            DatasetError::Validation(format!(
                "unknown dataset endpoint {normalized:?}; registered endpoints: {}",
                available.join(", ")
            ))
        })
    }

    fn resolve_type(
        &self,
        endpoint_type: aiperf_core::endpoints::EndpointType,
    ) -> Result<Arc<dyn Endpoint>> {
        self.endpoint_types
            .get(&endpoint_type)
            .cloned()
            .ok_or_else(|| {
                DatasetError::Validation(format!(
                    "endpoint type {endpoint_type:?} is not registered"
                ))
            })
    }
}

fn normalize_endpoint_name(name: &str) -> String {
    normalize_ident(name).replace('/', "_")
}

/// Native materializer backed by `crate::dataset::endpoints` formatters.
#[derive(Debug, Clone, Copy, Default)]
pub struct EndpointRequestMaterializer;

/// Build one handle-free WebSocket operation while its segment store is available.
#[derive(Debug, Clone, Copy, Default)]
pub struct WsRequestMaterializer;

/// Select a complete prebuilt body via [`Turn::body`] and its segment domain.
/// A `raw`-domain `body[0]` is dispatched byte-for-byte without endpoint
/// formatting; a `message`- or
/// `token-ids`-domain body falls through to the formatter / token-native path.
pub(crate) fn raw_body_handle<S: SegmentStore + ?Sized>(
    current: &Turn,
    store: &S,
) -> Result<Option<Handle>> {
    match current.body.first() {
        Some(&handle) if store.required_node(handle)?.kind() == ContentKind::Raw => {
            Ok(Some(handle))
        }
        _ => Ok(None),
    }
}

/// The token-native handle carried in [`Turn::body`], if any. A turn holds at most one `TokenIds`
/// segment; when a raw body coexists (`[raw, token]`) the raw body wins
/// dispatch and this handle stays reachable for token-count validation and
/// token-native backends.
pub(crate) fn token_ids_handle<S: SegmentStore + ?Sized>(
    current: &Turn,
    store: &S,
) -> Result<Option<Handle>> {
    for &handle in &current.body {
        if store.required_node(handle)?.kind() == ContentKind::TokenIds {
            return Ok(Some(handle));
        }
    }
    Ok(None)
}

/// The ordered `Message`-domain handles carried in [`Turn::body`].
pub(crate) fn body_message_handles<S: SegmentStore + ?Sized>(
    current: &Turn,
    store: &S,
) -> Result<SmallVec<[Handle; 1]>> {
    let mut handles = SmallVec::new();
    for &handle in &current.body {
        if store.required_node(handle)?.kind() == ContentKind::Message {
            handles.push(handle);
        }
    }
    Ok(handles)
}

struct SessionProgramSource<'a>(&'a ConversationSession, bool);
impl SessionProgramSource<'_> {
    fn reply(&self, key: SpliceKey) -> Option<&CapturedReply> {
        if key.0 & SOURCE_TAG_MASK != 0 {
            return None;
        }
        // Admission validates a contiguous ordinal window; preserve the exact
        // check here so a missing source never aliases another reply.
        let index =
            (key.0 as usize).checked_sub(self.0.reply_context.replies.first()?.after_turn)?;
        self.0
            .reply_context
            .replies
            .get(index)
            .filter(|reply| reply.after_turn == key.0 as usize)
    }
}
impl SpliceSource for SessionProgramSource<'_> {
    fn wires(&self, key: SpliceKey) -> &[Bytes] {
        self.reply(key)
            .and_then(|reply| {
                if self.1 {
                    reply.token_wire.as_ref().map(std::slice::from_ref)
                } else {
                    reply.turn.lowered.as_deref()
                }
            })
            .unwrap_or_default()
    }
    fn counts(&self, key: SpliceKey) -> PromptCounts {
        self.reply(key)
            .map(|reply| PromptCounts {
                tokens: reply.tokens,
                images: reply.images.unwrap_or_default(),
                ..PromptCounts::default()
            })
            .unwrap_or_default()
    }
    fn hole_values(&self, key: SpliceKey) -> &[Bytes] {
        if key.0 & SOURCE_TAG_MASK == SESSION_VALUE_SOURCE_TAG {
            return self
                .0
                .session_values
                .get(&key)
                .map(std::slice::from_ref)
                .unwrap_or_default();
        }
        let reply = if key.0 & SOURCE_TAG_MASK == RESULT_SOURCE_TAG {
            self.0
                .result_bindings
                .get((key.0 & !SOURCE_TAG_MASK) as usize)
                .and_then(OnceLock::get)
                .and_then(|index| self.0.reply_context.replies.get(*index))
        } else {
            self.reply(key)
        };
        reply
            .map(|reply| reply.live_id_wires.as_slice())
            .unwrap_or_default()
    }
}

impl RequestMaterializer for EndpointRequestMaterializer {
    fn materialize(
        &self,
        session: &ConversationSession,
        endpoint: &dyn Endpoint,
        model_endpoint: &ModelEndpoint,
        phase: CreditPhase,
        overrides: &Overrides,
    ) -> Result<MaterializedRequest> {
        let (conversation, current, turn_index) = session.current()?;
        session.validate_live_endpoint(endpoint.descriptor().id, conversation)?;
        session.validate_reply_representations_for(endpoint.descriptor().id)?;
        session.record_materialized_representation(endpoint.descriptor().id);
        let store = session.view.segments().as_ref();
        if current.message_program.is_some() {
            return Err(DatasetError::Validation(
                "source message programs require prepared endpoint binding".into(),
            ));
        }
        let (body, effective) = if let Some(raw) = raw_body_handle(current, store)? {
            (
                JsonBodyMaterializer::materialize(&BodyPlan::raw(raw), store, overrides)?,
                EffectiveRequest {
                    model: effective_model(current, &model_endpoint.primary_model_name, overrides)?,
                    max_tokens: effective_max_tokens(current, overrides)?,
                    streaming: effective_streaming(
                        current,
                        model_endpoint.endpoint.streaming,
                        endpoint.descriptor().supports_streaming,
                        overrides,
                    )?,
                },
            )
        } else {
            let streaming = effective_streaming(
                current,
                model_endpoint.endpoint.streaming,
                endpoint.descriptor().supports_streaming,
                overrides,
            )?;
            let mut effective_model_endpoint = model_endpoint.clone();
            effective_model_endpoint.endpoint.streaming = streaming;
            // The `Endpoint` path resolves every turn's composed media. The
            // prepared dispatch path uses the narrower spliced resolution.
            let turns = session.resolve_history(store, false, false)?;
            let request_info = RequestInfo {
                model_endpoint: effective_model_endpoint,
                turns,
                system_message: resolve_prompt(store, conversation.system)?,
                user_context_message: resolve_prompt(store, conversation.user_context)?,
                credit_phase: phase,
                x_request_id: None,
                x_correlation_id: None,
                conversation_id: Some(session.conversation_id().as_str().to_string()),
            };
            let mut plan = endpoint.format_payload(&request_info)?;
            let (effective, stream_fix) = effective_from_plan(
                &plan,
                current,
                &model_endpoint.primary_model_name,
                model_endpoint.endpoint.streaming,
                endpoint.descriptor().supports_streaming,
                overrides,
            )?;
            apply_dispatch_mutations(&mut plan, overrides, stream_fix);
            (plan.materialize_standalone()?, effective)
        };

        let endpoint_path = model_endpoint.endpoint.path.clone().or_else(|| {
            if effective.streaming {
                endpoint.descriptor().streaming_path
            } else {
                None
            }
            .or(endpoint.descriptor().endpoint_path)
            .map(str::to_string)
        });
        let mut headers = endpoint.format_headers(&model_endpoint.endpoint)?;
        let extra_headers =
            raw_string_dict::<HeaderList>(store, current.extra_headers, "extra_headers")?;
        aiperf_core::endpoints::url_auth::refuse_authored_authorization_over_url_credentials(
            &extra_headers,
            &model_endpoint.endpoint.urls,
        )?;
        headers.extend(extra_headers);
        Ok(MaterializedRequest {
            body: RequestBody::wire(body),
            headers,
            parameters: raw_string_dict(store, current.request_parameters, "request_parameters")?,
            endpoint: current.endpoint.clone(),
            endpoint_path,
            model: effective.model,
            max_tokens: effective.max_tokens,
            streaming: effective.streaming,
            input_tokens: session.request_tokens(store)?,
            raw_token_ids: None,
            audio_duration_seconds: current.audio_duration_seconds,
            // This structural path has no admitted compiled image evidence;
            // the consumer derives the count from the body it actually sends.
            image_count: None,
            num_choices: None,
            accuracy: conversation.accuracy.clone(),
            turn_index,
            is_final_turn: turn_index + 1 == conversation.turns.len(),
            generate: turn_generate(store, current)?,
            current_turn_boundary: None,
        })
    }

    fn materialize_prepared(
        &self,
        session: &ConversationSession,
        endpoint: &dyn PreparedEndpoint,
        primary_model_name: &str,
        phase: CreditPhase,
        overrides: &Overrides,
        output_token_limit: Option<NonZeroU32>,
    ) -> Result<MaterializedRequest> {
        let (conversation, current, turn_index) = session.current()?;
        session.validate_live_endpoint(endpoint.descriptor().id, conversation)?;
        session.validate_reply_representations(endpoint)?;
        session.record_materialized_representation(endpoint.descriptor().id);
        let store = session.view.segments().as_ref();
        let configured_streaming = endpoint.config().streaming();
        let supports_streaming = endpoint.descriptor().supports_streaming;
        let programs = session.view.request_programs();
        let prepared = programs.and_then(|programs| {
            if phase == CreditPhase::Warmup {
                programs.warmup(session.resident_position, turn_index)
            } else {
                programs.profile(session.resident_position, turn_index)
            }
        });
        let raw = match prepared.map(|request| request.plan) {
            Some(aiperf_core::segment_store::program::RequestPlan::RawBody(handle)) => Some(handle),
            _ => raw_body_handle(current, store)?,
        };
        if raw.is_some() && output_token_limit.is_some() {
            return Err(DatasetError::Validation(
                "raw request body has no prepared numeric output slot".into(),
            ));
        }
        let mut evaluated_counts = None;
        let mut prepared_images = None;
        let mut prepared_num_choices = None;
        let mut needs_media_suffix = false;
        // Where the endpoint's current turn begins in its message array, when
        // it recorded that provenance. `None` for raw bodies and dialects with
        // no message-array turn structure.
        let mut current_turn_boundary = None;
        let (body, effective) = if let Some(raw) = raw {
            (
                RequestBody::wire(JsonBodyMaterializer::materialize(
                    &BodyPlan::raw(raw),
                    store,
                    overrides,
                )?),
                EffectiveRequest {
                    model: effective_model(current, primary_model_name, overrides)?,
                    max_tokens: effective_max_tokens(current, overrides)?,
                    streaming: effective_streaming(
                        current,
                        configured_streaming,
                        supports_streaming,
                        overrides,
                    )?,
                },
            )
        } else {
            // Programs and complete envelopes share interned request specs.
            // Dynamic replies must satisfy the compiled splice contract; other
            // reply shapes retain the independent structural formatter path.
            let program = prepared
                .filter(|request| {
                    programs.is_some_and(|programs| {
                        programs.matches(request.plan, endpoint, primary_model_name)
                    })
                })
                .filter(|program| session.program_replies_match(program, endpoint, phase));
            if current.message_program.is_some() && program.is_none() {
                return Err(DatasetError::Validation(
                    "source message program has no matching prepared endpoint binding".into(),
                ));
            }
            if program.is_none() && output_token_limit.is_some() {
                return Err(DatasetError::Validation(
                    "numeric output binding requires a matching prepared request".into(),
                ));
            }
            if program.is_some() && !conversation.has_live_delta_rows {
                // Recorded tool results keep authored IDs, unlike live rows.
                // Compilation must not bypass their captured-call validation.
                session.validate_tool_result_call_ids()?;
            }
            if let Some(specs) = program.and_then(|program| program.live_results.as_deref()) {
                session.bind_program_results(specs, turn_index)?;
            }
            tracing::trace!(
                target: "aiperf_credit_timeline",
                conversation = session.resident_position,
                turn_index,
                cache_hit = program.is_some(),
                "body plan lookup"
            );
            let mut plan = if let Some(program) = program {
                let spec = match program.plan {
                    aiperf_core::segment_store::program::RequestPlan::Program { spec, .. }
                    | aiperf_core::segment_store::program::RequestPlan::Envelope { spec } => spec,
                    aiperf_core::segment_store::program::RequestPlan::RawBody(_) => {
                        return Err(DatasetError::Validation(
                            "raw dispatch body reached envelope preparation".into(),
                        ));
                    }
                };
                let programs = programs.ok_or_else(|| {
                    DatasetError::Validation("dispatch program table is missing".into())
                })?;
                if matches!(
                    program.plan,
                    aiperf_core::segment_store::program::RequestPlan::Envelope { .. }
                ) {
                    prepared_images = programs.envelope_images(spec);
                }
                #[cfg(test)]
                CACHE_HITS.with(|count| count.set(count.get() + 1));
                // The shared envelope is de-duplicated across turns, so it
                // cannot carry one turn's boundary. Read it off the per-turn
                // cached request instead.
                current_turn_boundary = program.current_turn_boundary.clone();
                Arc::clone(programs.envelope(spec)?)
            } else {
                let (turns, system_message, user_context_message) =
                    session.request_projection(store, endpoint, phase)?;
                let request = PreparedRequest::new(
                    primary_model_name,
                    &turns,
                    system_message.as_deref().map(Into::into),
                    user_context_message.as_deref(),
                    phase,
                    None,
                    None,
                    Some(session.conversation_id().as_str()),
                );
                let plan = endpoint.format_payload(&request)?;
                prepared_images = endpoint.prepared_image_count(&request);
                Arc::new(plan)
            };
            #[cfg(test)]
            if program.is_some_and(|program| {
                program.reply_count != 0
                    && !matches!(plan.as_ref(), BodyPlan::Fields(fields)
                        if fields.fields().get(program.field).is_some_and(|(name, _)|
                            overrides.fields().contains_key(name.as_ref())))
            }) {
                SPLICED_DISPATCHES.with(|count| count.set(count.get() + 1));
            }
            let marker_active = session
                .cache_bust
                .as_ref()
                .is_some_and(|marker| marker.text_for_phase(phase).is_some());
            if program.is_some() && (marker_active || session.cache_bust_media_digest.is_some()) {
                if marker_active {
                    // Keep prepared admission and numeric bindings, but select the
                    // marker's authored carrier before endpoint lowering loses it.
                    let (turns, system, user) =
                        session.request_projection(store, endpoint, phase)?;
                    let marked = PreparedRequest::new(
                        primary_model_name,
                        &turns,
                        system.as_deref().map(Into::into),
                        user.as_deref(),
                        phase,
                        None,
                        None,
                        Some(session.conversation_id().as_str()),
                    );
                    let mut marked_plan = endpoint.format_payload(&marked)?;
                    if let BodyPlan::Fields(fields) = plan.as_ref() {
                        for (name, value) in fields.fields() {
                            if matches!(
                                value,
                                aiperf_core::segment_store::body_plan::FieldValue::OutputTokenLimit
                            ) {
                                marked_plan.reserve_output_token_limit(name)?;
                            }
                        }
                    }
                    prepared_images = endpoint.prepared_image_count(&marked);
                    plan = Arc::new(marked_plan);
                } else if let Some(digest) = session.cache_bust_media_digest.as_deref() {
                    // Agentic replay's compiled marker already carries the RID
                    // scalar. Rewrite only its media UUIDs, never that marker.
                    let mut marked_plan = (*plan).clone();
                    cache_bust::suffix_body_plan_media_uuids(&mut marked_plan, store, digest)?;
                    plan = Arc::new(marked_plan);
                }
            }
            let (mut effective, stream_fix) = effective_from_plan(
                &plan,
                current,
                primary_model_name,
                configured_streaming,
                supports_streaming,
                overrides,
            )?;
            // Copy the shared plan only for a dispatch that actually writes it.
            // The scheduled path dispatches with neither an override nor a stream
            // correction, so its normal case never copies.
            if !overrides.is_empty() || stream_fix.is_some() {
                apply_dispatch_mutations(Arc::make_mut(&mut plan), overrides, stream_fix);
            }
            let mut bindings = program.map(|program| program.bindings).unwrap_or_default();
            let has_output_slot = matches!(plan.as_ref(), BodyPlan::Fields(fields) if fields.fields().iter().any(|(_, value)| matches!(value, aiperf_core::segment_store::body_plan::FieldValue::OutputTokenLimit)));
            if output_token_limit.is_none() && has_output_slot {
                // The slot may hold a dialect default the turn never authored
                // (Messages' `max_tokens`); report the bound value it sends.
                effective.max_tokens =
                    effective_output_limit(&plan, current, overrides, bindings.output_token_limit)?;
            }
            if let Some(limit) = output_token_limit {
                if has_output_slot {
                    bindings.output_token_limit = Some(limit.get());
                    effective.max_tokens =
                        effective_output_limit(&plan, current, overrides, Some(limit.get()))?;
                } else {
                    // Authored extras merge after the invocation-only typed cap.
                    // Only a prepared, unchanged extra-owned literal can survive
                    // without a numeric slot; dispatch overrides cannot erase one.
                    let has_output_override = OUTPUT_TOKEN_FIELDS
                        .iter()
                        .any(|field| overrides.fields().contains_key(*field));
                    let has_fixed_extra_limit = !has_output_override
                        && program.zip(programs).is_some_and(|(request, programs)| {
                            programs.has_fixed_extra_output_limit(request.plan, &plan)
                        });
                    // A turn that authored no cap anywhere compiles no slot and sends no cap
                    // (a dialect default such as Messages' `max_tokens` compiles a slot and
                    // never reaches here). An invocation limit (the agentic one-token primer)
                    // then adds the dialect's active generation field, as the oracle's
                    // `max_tokens_override` sets the last turn's `max_tokens` before formatting.
                    // Any authored or overriding cap field keeps the fail-closed
                    // refusal.
                    let uncapped_field = endpoint.output_token_field().filter(|_| {
                        current.max_tokens.is_none()
                            && !has_output_override
                            && OUTPUT_TOKEN_FIELDS
                                .iter()
                                .all(|field| !plan.has_field(field))
                    });
                    if let Some(field) = uncapped_field {
                        Arc::make_mut(&mut plan).set_literal(field, Value::from(limit.get()));
                        effective.max_tokens = Some(limit.get());
                    } else if !has_fixed_extra_limit {
                        return Err(DatasetError::Validation(
                            "request has no surviving prepared numeric output slot".into(),
                        ));
                    }
                }
            }
            // The final plan already owns `n` and any batched prompt shape.
            // Preserve that scalar before lowering to byte views: rediscovering
            // it at dispatch would parse the complete growing conversation.
            prepared_num_choices = plan.num_choices();
            let has_prompt_slot = program.is_some_and(|program| matches!(plan.as_ref(), BodyPlan::Fields(fields) if fields.fields().get(program.field).is_some_and(|(_, value)| matches!(value, aiperf_core::segment_store::body_plan::FieldValue::Reserved))));
            needs_media_suffix = has_prompt_slot;
            let body = if let Some(program) = program
                && let aiperf_core::segment_store::program::RequestPlan::Program {
                    program: id, ..
                } = program.plan
                && let Some(programs) = programs
                && has_prompt_slot
            {
                let mut cursor = session.program_cursor.borrow_mut();
                let source =
                    SessionProgramSource(session, endpoint.descriptor().requires_raw_token_ids);
                let mut emission =
                    ProgramEmission::new(&programs.arena, id, store, &source, &mut cursor);
                let mut sink = aiperf_core::segment_store::program::body::VectoredBodySink::new(
                    session.store_pin.clone(),
                );
                aiperf_core::segment_store::body_plan::emit_program_to_sink(
                    &plan,
                    store,
                    &mut emission,
                    &bindings,
                    &mut sink,
                )?;
                evaluated_counts = Some(emission.counts()?);
                RequestBody::views(sink.finish()?)?
            } else {
                if program.is_some() {
                    Arc::make_mut(&mut plan).bind_request(&bindings)?;
                }
                RequestBody::wire(plan.materialize_standalone()?)
            };
            // The body is materialized to bytes here, so the endpoint's
            // current-turn boundary is read off the plan now; it cannot be
            // recovered from the flattened message array later. A cached
            // program's own boundary, recorded per turn, takes precedence over
            // the shared envelope's absent one.
            current_turn_boundary =
                current_turn_boundary.or_else(|| plan.current_turn_boundary().cloned());
            (body, effective)
        };
        let body = if raw.is_none()
            && needs_media_suffix
            && let Some(digest) = session.cache_bust_media_digest.as_deref()
        {
            // Reserved program slots are filled during emission, so cover the
            // completed bytes as well as every precompiled carrier above.
            let bytes = body.to_wire()?;
            let mut content: serde_json::Value = serde_json::from_slice(&bytes)?;
            if cache_bust::suffix_json_body_media_uuids(&mut content, digest) {
                RequestBody::wire(serde_json::to_vec(&content)?.into())
            } else {
                body
            }
        } else {
            body
        };

        let endpoint_path = endpoint.config().as_raw().path.clone().or_else(|| {
            if effective.streaming {
                endpoint.descriptor().streaming_path
            } else {
                None
            }
            .or(endpoint.descriptor().endpoint_path)
            .map(str::to_string)
        });
        let mut headers = endpoint.headers().clone();
        let extra_headers =
            raw_string_dict::<HeaderList>(store, current.extra_headers, "extra_headers")?;
        aiperf_core::endpoints::url_auth::refuse_authored_authorization_over_url_credentials(
            &extra_headers,
            &endpoint.config().as_raw().urls,
        )?;
        headers.extend(extra_headers);
        Ok(MaterializedRequest {
            body,
            headers,
            parameters: raw_string_dict(store, current.request_parameters, "request_parameters")?,
            endpoint: current.endpoint.clone(),
            endpoint_path,
            model: effective.model,
            max_tokens: effective.max_tokens,
            streaming: effective.streaming,
            input_tokens: if raw.is_some() {
                current.input_tokens
            } else {
                match evaluated_counts {
                    Some(counts) => Some(counts.tokens),
                    None => session.request_tokens(store)?,
                }
            },
            raw_token_ids: if endpoint.descriptor().requires_raw_token_ids {
                token_ids_handle(current, store)?
            } else {
                None
            },
            audio_duration_seconds: current.audio_duration_seconds,
            // Reuse the measured program accounting instead of rewalking authored
            // history. Replaced content remains unknown until its body is parsed.
            image_count: if overrides_replace_items(overrides) {
                None
            } else {
                evaluated_counts
                    // Token-native request metadata preserves the endpoint's
                    // existing known/unknown image-count selection policy.
                    .filter(|_| !endpoint.descriptor().requires_raw_token_ids)
                    .map(|counts| counts.images)
                    .or(prepared_images)
            },
            num_choices: prepared_num_choices,
            accuracy: conversation.accuracy.clone(),
            turn_index,
            is_final_turn: turn_index + 1 == conversation.turns.len(),
            generate: match session.resolved_generate_for(turn_index) {
                Some(generate) => generate,
                None => turn_generate(store, current)?,
            },
            current_turn_boundary,
        })
    }
}

impl RequestMaterializer for WsRequestMaterializer {
    fn materialize(
        &self,
        _session: &ConversationSession,
        _endpoint: &dyn Endpoint,
        _model_endpoint: &ModelEndpoint,
        _phase: CreditPhase,
        _overrides: &Overrides,
    ) -> Result<MaterializedRequest> {
        Err(DatasetError::Validation(
            "WebSocket execution requires a prepared endpoint binding".to_owned(),
        ))
    }

    fn materialize_prepared(
        &self,
        session: &ConversationSession,
        endpoint: &dyn PreparedEndpoint,
        primary_model_name: &str,
        phase: CreditPhase,
        overrides: &Overrides,
        output_token_limit: Option<NonZeroU32>,
    ) -> Result<MaterializedRequest> {
        session.validate_reply_representations(endpoint)?;
        session.record_materialized_representation(endpoint.descriptor().id);
        if output_token_limit.is_some() {
            return Err(DatasetError::Validation(
                "WebSocket materialization does not support a numeric output binding".into(),
            ));
        }
        materialize_websocket_prepared(session, endpoint, primary_model_name, phase, overrides)
    }
}

fn materialize_websocket_prepared(
    session: &ConversationSession,
    endpoint: &dyn PreparedEndpoint,
    primary_model_name: &str,
    phase: CreditPhase,
    overrides: &Overrides,
) -> Result<MaterializedRequest> {
    let (conversation, current, turn_index) = session.current()?;
    session.validate_live_endpoint(endpoint.descriptor().id, conversation)?;
    let store = session.view.segments().as_ref();
    if raw_body_handle(current, store)?.is_some() {
        return Err(DatasetError::Validation(
            "WebSocket request materialization does not accept opaque raw request bodies"
                .to_owned(),
        ));
    }
    let (turns, system_message, user_context_message) =
        session.request_projection(store, endpoint, phase)?;
    let request = PreparedRequest::new(
        primary_model_name,
        &turns,
        system_message.as_deref().map(Into::into),
        user_context_message.as_deref(),
        phase,
        None,
        None,
        Some(session.conversation_id().as_str()),
    );
    let plan = endpoint.format_payload(&request)?;
    let (effective, _) = effective_from_plan(
        &plan,
        current,
        primary_model_name,
        endpoint.config().streaming(),
        endpoint.descriptor().supports_streaming,
        overrides,
    )?;
    let operation = endpoint.prepare_ws_operation(&request, &plan, store, overrides)?;
    let mut headers = endpoint.headers().clone();
    headers.extend(raw_string_dict::<HeaderList>(
        store,
        current.extra_headers,
        "extra_headers",
    )?);
    Ok(MaterializedRequest {
        body: RequestBody::WebSocket(Arc::new(operation)),
        headers,
        parameters: raw_string_dict(store, current.request_parameters, "request_parameters")?,
        endpoint: current.endpoint.clone(),
        endpoint_path: endpoint
            .config()
            .as_raw()
            .path
            .clone()
            .or_else(|| endpoint.descriptor().endpoint_path.map(str::to_string)),
        model: effective.model,
        max_tokens: effective.max_tokens,
        streaming: effective.streaming,
        input_tokens: session.request_tokens(store)?,
        raw_token_ids: None,
        audio_duration_seconds: current.audio_duration_seconds,
        image_count: session.compiled_image_evidence(
            endpoint,
            primary_model_name,
            phase,
            overrides,
        ),
        num_choices: None,
        accuracy: conversation.accuracy.clone(),
        turn_index,
        is_final_turn: turn_index + 1 == conversation.turns.len(),
        generate: match session.resolved_generate_for(turn_index) {
            Some(generate) => generate,
            None => turn_generate(store, current)?,
        },
        current_turn_boundary: None,
    })
}

/// Request materializer for simulator backends that consume stored trace hash
/// identities or exact raw token IDs instead of wire bytes.
///
/// Turns without a trace identity or an endpoint-required raw-token handle
/// delegate to [`EndpointRequestMaterializer`] unchanged. Native turns retain endpoint,
/// model, header, and query metadata but skip message reconstruction, endpoint
/// payload formatting, and JSON serialization. A caller must pair this
/// materializer with a dispatch adapter that resolves the stored handle; the
/// empty body is not a valid HTTP request.
#[derive(Debug, Clone, Copy, Default)]
pub struct TraceHashAwareRequestMaterializer;

impl RequestMaterializer for TraceHashAwareRequestMaterializer {
    fn materialize(
        &self,
        session: &ConversationSession,
        endpoint: &dyn Endpoint,
        model_endpoint: &ModelEndpoint,
        phase: CreditPhase,
        overrides: &Overrides,
    ) -> Result<MaterializedRequest> {
        let (conversation, current, turn_index) = session.current()?;
        session.validate_live_endpoint(endpoint.descriptor().id, conversation)?;
        if current.trace_hash_ids.is_none() {
            return EndpointRequestMaterializer.materialize(
                session,
                endpoint,
                model_endpoint,
                phase,
                overrides,
            );
        }
        let store = session.view.segments().as_ref();
        let effective = EffectiveRequest {
            model: effective_model(current, &model_endpoint.primary_model_name, overrides)?,
            max_tokens: effective_max_tokens(current, overrides)?,
            streaming: effective_streaming(
                current,
                model_endpoint.endpoint.streaming,
                endpoint.descriptor().supports_streaming,
                overrides,
            )?,
        };
        let endpoint_path = model_endpoint.endpoint.path.clone().or_else(|| {
            if effective.streaming {
                endpoint.descriptor().streaming_path
            } else {
                None
            }
            .or(endpoint.descriptor().endpoint_path)
            .map(str::to_string)
        });
        let mut headers = endpoint.format_headers(&model_endpoint.endpoint)?;
        let extra_headers =
            raw_string_dict::<HeaderList>(store, current.extra_headers, "extra_headers")?;
        aiperf_core::endpoints::url_auth::refuse_authored_authorization_over_url_credentials(
            &extra_headers,
            &model_endpoint.endpoint.urls,
        )?;
        headers.extend(extra_headers);
        Ok(MaterializedRequest {
            body: RequestBody::wire(Bytes::new()),
            headers,
            parameters: raw_string_dict(store, current.request_parameters, "request_parameters")?,
            endpoint: current.endpoint.clone(),
            endpoint_path,
            model: effective.model,
            max_tokens: effective.max_tokens,
            streaming: effective.streaming,
            input_tokens: session.request_tokens(store)?,
            raw_token_ids: None,
            audio_duration_seconds: current.audio_duration_seconds,
            // The dispatched body is empty here, so only a first turn's authored
            // content is describable; later turns parse.
            image_count: raw_body_handle(current, store)
                .ok()
                .flatten()
                .is_none()
                .then(|| trace_identity_image_count(current, turn_index, store))
                .flatten(),
            num_choices: None,
            accuracy: conversation.accuracy.clone(),
            turn_index,
            is_final_turn: turn_index + 1 == conversation.turns.len(),
            generate: turn_generate(store, current)?,
            current_turn_boundary: None,
        })
    }

    fn materialize_prepared(
        &self,
        session: &ConversationSession,
        endpoint: &dyn PreparedEndpoint,
        primary_model_name: &str,
        phase: CreditPhase,
        overrides: &Overrides,
        output_token_limit: Option<NonZeroU32>,
    ) -> Result<MaterializedRequest> {
        let (conversation, current, turn_index) = session.current()?;
        session.validate_live_endpoint(endpoint.descriptor().id, conversation)?;
        let store = session.view.segments().as_ref();
        let has_native_raw_tokens = endpoint.descriptor().requires_raw_token_ids
            && token_ids_handle(current, store)?.is_some();
        if current.trace_hash_ids.is_none() && !has_native_raw_tokens {
            return EndpointRequestMaterializer.materialize_prepared(
                session,
                endpoint,
                primary_model_name,
                phase,
                overrides,
                output_token_limit,
            );
        }
        if output_token_limit.is_some() {
            return Err(DatasetError::Validation(
                "trace-only materialization does not support a numeric output binding".into(),
            ));
        }
        let effective = EffectiveRequest {
            model: effective_model(current, primary_model_name, overrides)?,
            max_tokens: effective_max_tokens(current, overrides)?,
            streaming: effective_streaming(
                current,
                endpoint.config().streaming(),
                endpoint.descriptor().supports_streaming,
                overrides,
            )?,
        };
        let endpoint_path = endpoint.config().as_raw().path.clone().or_else(|| {
            if effective.streaming {
                endpoint.descriptor().streaming_path
            } else {
                None
            }
            .or(endpoint.descriptor().endpoint_path)
            .map(str::to_string)
        });
        let mut headers = endpoint.headers().clone();
        let extra_headers =
            raw_string_dict::<HeaderList>(store, current.extra_headers, "extra_headers")?;
        aiperf_core::endpoints::url_auth::refuse_authored_authorization_over_url_credentials(
            &extra_headers,
            &endpoint.config().as_raw().urls,
        )?;
        headers.extend(extra_headers);
        Ok(MaterializedRequest {
            body: RequestBody::wire(Bytes::new()),
            headers,
            parameters: raw_string_dict(store, current.request_parameters, "request_parameters")?,
            endpoint: current.endpoint.clone(),
            endpoint_path,
            model: effective.model,
            max_tokens: effective.max_tokens,
            streaming: effective.streaming,
            input_tokens: session.request_tokens(store)?,
            raw_token_ids: if endpoint.descriptor().requires_raw_token_ids {
                token_ids_handle(current, store)?
            } else {
                None
            },
            audio_duration_seconds: current.audio_duration_seconds,
            // The dispatched body is empty here, so only a first turn's authored
            // content is describable; later turns parse.
            image_count: raw_body_handle(current, store)
                .ok()
                .flatten()
                .is_none()
                .then(|| trace_identity_image_count(current, turn_index, store))
                .flatten(),
            num_choices: None,
            accuracy: conversation.accuracy.clone(),
            turn_index,
            is_final_turn: turn_index + 1 == conversation.turns.len(),
            generate: turn_generate(store, current)?,
            current_turn_boundary: None,
        })
    }
}

struct EffectiveRequest {
    model: String,
    max_tokens: Option<u32>,
    streaming: bool,
}

/// Read effective model/max-tokens/streaming for one dispatch without touching
/// the plan, and report the `stream` literal the plan must be corrected to when
/// the endpoint cannot stream (`None` when no correction applies).
///
/// This reads the plan as it *would* look once [`BodyPlan::merge_overrides`] has
/// folded `overrides` in — see [`merged_literal`] — because the plan literal, not
/// the override, is what the dispatched body carries. Reading before the merge
/// rather than after keeps an unmutated plan shareable, so a dispatch with no
/// override and no stream correction copies nothing.
fn effective_from_plan(
    plan: &BodyPlan,
    turn: &Turn,
    primary_model_name: &str,
    configured_streaming: bool,
    supports_streaming: bool,
    overrides: &Overrides,
) -> Result<(EffectiveRequest, Option<bool>)> {
    let model = match merged_literal(plan, overrides, "model") {
        Some(Value::String(model)) => model.clone(),
        Some(_) => {
            return Err(DatasetError::Validation(
                "effective request model must be a string".into(),
            ));
        }
        None => effective_model(turn, primary_model_name, overrides)?,
    };
    let max_tokens = effective_output_limit(plan, turn, overrides, None)?;
    // The oracle reads the merged `stream` with Python truthiness
    // (`if payload.get("stream"):`) and sends the authored literal unchanged,
    // so a non-boolean value is not a validation error: it decides streaming
    // by its truthiness and stays in the dispatched body.
    let requested_streaming = match merged_literal(plan, overrides, "stream") {
        Some(value) => value_is_truthy(value),
        None => effective_streaming(turn, configured_streaming, supports_streaming, overrides)?,
    };
    let streaming = requested_streaming && supports_streaming;
    let stream_fix = (requested_streaming != streaming).then_some(streaming);
    Ok((
        EffectiveRequest {
            model,
            max_tokens,
            streaming,
        },
        stream_fix,
    ))
}

/// Every top-level generation-cap field a request body may carry, in the
/// order effective-limit resolution reads them. Preparation and dispatch share
/// this one list.
pub(crate) const OUTPUT_TOKEN_FIELDS: [&str; 3] =
    ["max_tokens", "max_completion_tokens", "max_output_tokens"];

fn effective_output_limit(
    plan: &BodyPlan,
    turn: &Turn,
    overrides: &Overrides,
    bound_limit: Option<u32>,
) -> Result<Option<u32>> {
    let mut max_tokens = effective_max_tokens(turn, overrides)?;
    for field in OUTPUT_TOKEN_FIELDS {
        if let Some(value) = merged_literal(plan, overrides, field) {
            max_tokens = Some(positive_u32(value, field)?);
        } else if matches!(plan, BodyPlan::Fields(fields) if fields.fields().iter().any(|(name, value)| name.as_ref() == field && matches!(value, aiperf_core::segment_store::body_plan::FieldValue::OutputTokenLimit)))
        {
            max_tokens = bound_limit.or(turn.max_tokens);
        }
    }
    Ok(max_tokens)
}

/// What [`BodyPlan::literal_field`] would return *after*
/// [`BodyPlan::merge_overrides`] folded `overrides` into the plan.
///
/// `merge_overrides` writes every override name as a top-level literal and
/// touches no other field, so the post-merge literal for a name is the override
/// when the override set carries it and the plan's own literal otherwise. On a
/// non-`Fields` plan the merge is a no-op and `literal_field` is always `None`,
/// so the override is invisible here exactly as it is post-merge — a raw or
/// prebuilt body applies its overrides as a spliced tail instead. The match is
/// exhaustive so a new variant has to restate its answer rather than inherit a
/// wrong one.
fn merged_literal<'a>(
    plan: &'a BodyPlan,
    overrides: &'a Overrides,
    name: &str,
) -> Option<&'a Value> {
    match plan {
        BodyPlan::Fields(_) => overrides
            .fields()
            .get(name)
            .or_else(|| plan.literal_field(name)),
        BodyPlan::Raw(_) | BodyPlan::Prebuilt(_) => None,
    }
}

/// Fold this dispatch's overrides and stream correction into the plan, in the
/// order [`effective_from_plan`] read them: overrides first (in place for a name
/// the plan already declares, appended otherwise), then the stream correction
/// overwriting whatever `stream` ended up as.
///
/// A no-op exactly when `overrides` is empty and `stream_fix` is `None`, which
/// is what lets a shared plan skip its copy on that dispatch.
fn apply_dispatch_mutations(plan: &mut BodyPlan, overrides: &Overrides, stream_fix: Option<bool>) {
    plan.merge_overrides(overrides);
    if let Some(streaming) = stream_fix {
        plan.set_literal("stream", Value::Bool(streaming));
    }
}

/// Give a gRPC endpoint the one remaining override representation after finalizing
/// the transport-neutral body plan. Named-field plans carry their final request
/// semantics in the plan itself; whole-body plans retain their append-tail form.
fn grpc_endpoint_overrides(
    plan: &mut BodyPlan,
    overrides: &Overrides,
    stream_fix: Option<bool>,
) -> Overrides {
    match plan {
        BodyPlan::Fields(_) => {
            apply_dispatch_mutations(plan, overrides, stream_fix);
            Overrides::new()
        }
        BodyPlan::Raw(_) | BodyPlan::Prebuilt(_) => {
            let mut adjusted = overrides.clone();
            if let Some(streaming) = stream_fix {
                adjusted.set_stream(streaming);
            }
            adjusted
        }
    }
}

/// The model this dispatch reports and, on paths whose body plan carries no
/// `model` field, sends.
///
/// An authored empty-string turn model means "no override" — the same rule the
/// endpoint layer applies when it builds the wire payload
/// (`aiperf_core::endpoints`' `effective_model`). The two owners must agree, or a
/// gRPC dialect whose model travels outside the body plan would report an empty
/// dimension while sending the primary model. A per-dispatch `model` override is
/// explicit and wins verbatim, including when it is empty.
fn effective_model(turn: &Turn, primary_model_name: &str, overrides: &Overrides) -> Result<String> {
    match overrides.fields().get("model") {
        Some(Value::String(model)) => Ok(model.clone()),
        Some(_) => Err(DatasetError::Validation(
            "request override model must be a string".into(),
        )),
        None => Ok(turn
            .model
            .as_ref()
            .map(ModelId::as_str)
            .filter(|model| !model.is_empty())
            .unwrap_or(primary_model_name)
            .to_string()),
    }
}

fn effective_max_tokens(turn: &Turn, overrides: &Overrides) -> Result<Option<u32>> {
    let mut effective = turn.max_tokens;
    for field in OUTPUT_TOKEN_FIELDS {
        let Some(value) = overrides.fields().get(field) else {
            continue;
        };
        effective = Some(positive_u32(value, field)?);
    }
    Ok(effective)
}

fn positive_u32(value: &Value, field: &str) -> Result<u32> {
    value
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .filter(|value| *value > 0)
        .ok_or_else(|| {
            DatasetError::Validation(format!("effective request {field} must be a positive u32"))
        })
}

fn effective_streaming(
    turn: &Turn,
    configured_streaming: bool,
    supports_streaming: bool,
    overrides: &Overrides,
) -> Result<bool> {
    // Python truthiness, matching the oracle's `if payload.get("stream"):`;
    // a non-boolean override decides streaming by truthiness rather than
    // being rejected.
    let requested = match overrides.fields().get("stream") {
        Some(value) => value_is_truthy(value),
        None => turn.streaming.unwrap_or(configured_streaming),
    };
    Ok(requested && supports_streaming)
}

#[derive(Debug, Clone, PartialEq)]
struct LiveToolCall {
    id: String,
    name: Option<String>,
}

/// Ownership of a captured reply's wire shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplyProvenance {
    /// Dialect-neutral typed content any destination formatter renders.
    Neutral,
    /// Raw or lowered items owned by one message representation.
    Representation(aiperf_core::endpoints::MessageRepresentation),
    /// Dialect-shaped items from an endpoint without a message representation.
    Opaque,
}

#[derive(Debug, Clone, PartialEq)]
struct CapturedReply {
    after_turn: usize,
    turn: EndpointTurn,
    tokens: u64,
    images: Option<u32>,
    /// Wire ownership of a dialect-shaped reply; `Neutral` content is rendered
    /// by whichever formatter consumes it.
    provenance: ReplyProvenance,
    live_calls: Vec<LiveToolCall>,
    /// Fully quoted JSON IDs, encoded before the captured raw metadata is retired.
    live_id_wires: Vec<Bytes>,
    /// Nonempty token-array interior encoded once at capture.
    token_wire: Option<Bytes>,
    token_ids_fit_i32: bool,
}

fn live_chat_calls(messages: &[Value], turn: usize) -> Result<Vec<LiveToolCall>> {
    let mut calls = Vec::new();
    let mut seen = HashSet::new();
    for message in messages.iter().filter_map(Value::as_object) {
        let Some(raw_calls) = message.get("tool_calls") else {
            continue;
        };
        let Some(raw_calls) = raw_calls.as_array() else {
            return Err(DatasetError::ToolCallDivergence {
                turn,
                reason: "captured Chat tool_calls must be an array",
            });
        };
        for call in raw_calls {
            let Some(id) = call
                .get("id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
            else {
                return Err(DatasetError::ToolCallDivergence {
                    turn,
                    reason: "captured Chat tool call has a missing or empty id",
                });
            };
            if !seen.insert(id) {
                return Err(DatasetError::ToolCallDivergence {
                    turn,
                    reason: "captured Chat tool call IDs are duplicated",
                });
            }
            calls.push(LiveToolCall {
                id: id.to_owned(),
                name: call
                    .get("function")
                    .and_then(|function| function.get("name"))
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned),
            });
        }
    }
    Ok(calls)
}

#[derive(Clone)]
struct LiveTurnAttrs {
    tools: Option<Vec<Value>>,
    extra_body: Option<Map<String, Value>>,
}

/// Endpoint representation recorded by the last materialization.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MaterializedRepresentation {
    /// No dispatch has materialized in this session.
    Unknown,
    /// The last materialized endpoint's message representation, if any.
    Endpoint(Option<aiperf_core::endpoints::MessageRepresentation>),
}

/// An immutable, explicitly pinned view of one request's live reply bindings.
/// Pins keep superseded contexts replayable; dropping the last pin reclaims them.
#[derive(Clone)]
pub struct ConversationContextSnapshot {
    session: ConversationSession,
}

impl std::fmt::Debug for ConversationContextSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let program = match self.session.reply_context.root {
            ContextRoot::Compiled(lineage) => Some(lineage.root()),
            ContextRoot::Authored(_) => None,
        };
        f.debug_struct("ConversationContextSnapshot")
            .field("root", &self.session.reply_context.root)
            .field("program", &program)
            .field("turn", &self.session.current_turn)
            .finish_non_exhaustive()
    }
}

impl ConversationContextSnapshot {
    /// Re-materialize the pinned request without consulting another session's bindings.
    pub fn materialize_prepared(
        &self,
        materializer: &dyn RequestMaterializer,
        endpoint: &dyn PreparedEndpoint,
        primary_model_name: &str,
        phase: CreditPhase,
        overrides: &Overrides,
        output_token_limit: Option<NonZeroU32>,
    ) -> Result<MaterializedRequest> {
        self.session.materialize_prepared(
            materializer,
            endpoint,
            primary_model_name,
            phase,
            overrides,
            output_token_limit,
        )
    }
}

/// Per-runtime-session state over one immutable, reusable dataset conversation.
///
/// Live Mooncake sessions also memoize the authored wires they reformat after
/// a tool result; other sessions continue borrowing the shared segment store.
#[derive(Clone)]
pub struct ConversationSession {
    view: ResidentDatasetView,
    resident_position: usize,
    conversation_id: SessionId,
    context_mode: ConversationContextMode,
    current_turn: Option<usize>,
    materialized_representation: std::cell::Cell<MaterializedRepresentation>,
    reply_context: Arc<ReplyContext>,
    program_cursor: RefCell<ProgramCursor>,
    store_pin: aiperf_core::segment_store::program::body::StorePin,
    /// Last authored result before each row, populated only for live Mooncake.
    prior_result_turn: Vec<Option<usize>>,
    /// Validated once over all authored live rows; non-Chat tool remapping is
    /// unsupported even when the tool-bearing row occurs later in the session.
    has_live_tool_metadata: bool,
    /// Session-local lowered authored turns, filled on first uncached dispatch.
    live_turns: Vec<OnceLock<EndpointTurn>>,
    /// Heavy Chat attributes retained separately from history wire clones.
    live_attrs: Vec<OnceLock<LiveTurnAttrs>>,
    /// Authored result row to captured batch, validated once before emission.
    result_bindings: Vec<OnceLock<usize>>,
    /// Immutable per-realization scalar values, separate from captured replies.
    session_values: BTreeMap<SpliceKey, Bytes>,
    cache_bust: Option<aiperf_core::model::exchange::cache_bust::CacheBustMarker>,
    /// Optional media-UUID suffix digest from the source's cache-bust policy.
    cache_bust_media_digest: Option<String>,
    /// Authored `generate` flag of the turn the last projection resolved, keyed
    /// by turn index.
    ///
    /// The dispatch projection resolves the current turn anyway, so re-reading
    /// that turn's `extra_body` handle in the materializer would parse the same
    /// JSON object a second time per request. The index key keeps a value
    /// recorded for an earlier turn from being reused, and a turn's authored
    /// flag is immutable, so a recorded value is never stale.
    projected_generate: RefCell<Option<(usize, Option<bool>)>>,
}

impl std::fmt::Debug for ConversationSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConversationSession")
            .field("conversation_id", &self.conversation_id)
            .field("context_mode", &self.context_mode)
            .field("current_turn", &self.current_turn)
            .field("captured_replies", &self.reply_context.replies.len())
            .finish()
    }
}

impl ConversationSession {
    /// Bind a new runtime session to one authored conversation in a full resident view.
    pub fn new(dataset: Arc<Dataset>, conversation_id: SessionId) -> Result<Self> {
        Self::from_view(ResidentDatasetView::full(dataset), conversation_id)
    }

    /// Bind a new runtime session to a conversation selected by `view`.
    pub fn from_view(view: ResidentDatasetView, conversation_id: SessionId) -> Result<Self> {
        let resident_position = view
            .position_for_session(&conversation_id)
            .ok_or_else(|| DatasetError::UnknownSession(conversation_id.to_string()))?;
        let context_mode = view.context_mode_at(resident_position).ok_or_else(|| {
            DatasetError::Validation(format!(
                "resident dataset position {resident_position} disappeared from its selected view"
            ))
        })?;
        let mut has_live_tool_metadata = false;
        let prior_result_turn = if let Some(conversation) = view
            .conversation_at(resident_position)
            .filter(|conversation| conversation.has_live_delta_rows)
        {
            let mut prior = None;
            let mut positions = Vec::with_capacity(conversation.turns.len());
            for (index, turn) in conversation.turns.iter().enumerate() {
                positions.push(prior);
                let (has_tools, has_results) =
                    live_turn_tool_metadata(view.segments().as_ref(), turn)?;
                has_live_tool_metadata |= has_tools;
                if has_results {
                    prior = Some(index);
                }
            }
            positions
        } else {
            Vec::new()
        };
        let live_turns = std::iter::repeat_with(OnceLock::new)
            .take(prior_result_turn.len())
            .collect();
        let live_attrs = std::iter::repeat_with(OnceLock::new)
            .take(prior_result_turn.len())
            .collect();
        let result_bindings = std::iter::repeat_with(OnceLock::new)
            .take(prior_result_turn.len())
            .collect();
        let mut program_cursor = ProgramCursor::default();
        if let Some(programs) = view.request_programs() {
            program_cursor.prepare(&programs.arena);
        }
        let store_pin =
            aiperf_core::segment_store::program::body::StorePin::new(view.segments().clone());
        Ok(Self {
            view,
            program_cursor: RefCell::new(program_cursor),
            store_pin,
            resident_position,
            conversation_id,
            context_mode,
            current_turn: None,
            materialized_representation: std::cell::Cell::new(MaterializedRepresentation::Unknown),
            reply_context: Arc::new(ReplyContext::new(ContextRoot::Authored(0))),
            prior_result_turn,
            has_live_tool_metadata,
            live_turns,
            live_attrs,
            result_bindings,
            session_values: BTreeMap::new(),
            cache_bust: None,
            cache_bust_media_digest: None,
            projected_generate: RefCell::new(None),
        })
    }

    fn context_roots(&self) -> &ContextRoots {
        self.view.context_roots(self.resident_position)
    }

    /// Bind the source-resolved marker for this dispatch, including authoritative absence.
    /// Authored input exports never apply this runtime-only value.
    pub fn bind_cache_bust(
        &mut self,
        marker: Option<aiperf_core::model::exchange::cache_bust::CacheBustMarker>,
    ) {
        self.cache_bust = marker;
    }

    /// Bind the media-UUID suffix digest for this dispatch, or disable it.
    /// Authored input exports never apply this runtime-only value.
    pub fn bind_cache_bust_media_digest(&mut self, digest: Option<String>) {
        self.cache_bust_media_digest = digest;
    }

    fn validate_live_endpoint(&self, endpoint_id: &str, conversation: &Conversation) -> Result<()> {
        if endpoint_id == "responses" && self.context_roots().has_replacements() {
            return Err(DatasetError::Validation(
                "Responses reset_context replay is unsupported: server-side previous_response_id chaining can retain discarded history (including echoed store); use the chat endpoint".into(),
            ));
        }
        if conversation.has_live_delta_rows
            && endpoint_id != "chat"
            && !(endpoint_id == "responses" && !self.has_live_tool_metadata)
        {
            return Err(DatasetError::ToolCallDivergence {
                turn: self.current_turn.unwrap_or(0),
                reason: "Mooncake live tool-call remap supports Chat only",
            });
        }
        Ok(())
    }

    /// Install an immutable scalar before selecting the first request.
    /// Repeating an identical binding is safe across phase handoff.
    pub fn bind_session_value(&mut self, key: SpliceKey, value: Bytes) -> Result<()> {
        let policy = self
            .view
            .session_text_value(self.resident_position, key)
            .ok_or_else(|| DatasetError::Validation("session scalar key is not declared".into()))?;
        policy.validate(&value)?;
        if let Some(existing) = self.session_values.get(&key) {
            return if existing == &value {
                Ok(())
            } else {
                Err(DatasetError::Validation(
                    "session scalar cannot be rebound".into(),
                ))
            };
        }
        if self.current_turn.is_some() {
            return Err(DatasetError::Validation(
                "session scalar must be bound before selecting a turn".into(),
            ));
        }
        self.session_values.insert(key, value);
        Ok(())
    }

    /// Authored conversation identifier.
    pub fn conversation_id(&self) -> &SessionId {
        &self.conversation_id
    }

    /// Effective conversation context mode.
    pub const fn context_mode(&self) -> ConversationContextMode {
        self.context_mode
    }

    /// Current turn index, if any turn has been advanced to.
    pub fn current_turn(&self) -> Option<usize> {
        self.current_turn
    }

    /// The authored `generate` flag the dispatch projection already resolved for
    /// `turn_index`, or `None` when no projection has resolved that turn — in
    /// which case the caller must read the turn's `extra_body` handle itself.
    fn resolved_generate_for(&self, turn_index: usize) -> Option<Option<bool>> {
        self.projected_generate
            .borrow()
            .as_ref()
            .filter(|(index, _)| *index == turn_index)
            .map(|(_, generate)| *generate)
    }

    /// Pin the selected request for replay after subsequent context selections.
    ///
    /// This explicit cold path copies session-local memo tables and shares reply
    /// wires and store pins. Ordinary dispatch does not create snapshots. Later
    /// captures copy bindings only while a snapshot still shares their owner.
    pub fn pin_context(&self) -> Result<ConversationContextSnapshot> {
        self.current()?;
        Ok(ConversationContextSnapshot {
            session: self.clone(),
        })
    }

    /// Authored endpoint override on the current turn, if any.
    pub fn endpoint_override(&self) -> Result<Option<&str>> {
        let (_, turn, _) = self.current()?;
        Ok(turn.endpoint.as_deref())
    }

    /// Advance sequentially and select the turn's authored context window.
    /// Reply bindings retain their original compiled representation within that
    /// window; existing bodies retain their wires.
    pub fn advance_to(&mut self, turn_index: usize) -> Result<&Turn> {
        let conversation = self
            .view
            .conversation_at(self.resident_position)
            .ok_or_else(|| DatasetError::UnknownSession(self.conversation_id.to_string()))?;
        let expected = self.current_turn.map_or(0, |current| current + 1);
        if turn_index != expected {
            return Err(DatasetError::Validation(format!(
                "conversation {:?} expected turn {expected}, got {turn_index}",
                self.conversation_id.as_str()
            )));
        }
        let turn = conversation.turns.get(turn_index).ok_or_else(|| {
            DatasetError::Validation(format!(
                "turn {turn_index} is out of range for conversation {:?} with {} turns",
                self.conversation_id.as_str(),
                conversation.turns.len()
            ))
        })?;
        let lineage = self
            .view
            .request_programs()
            .and_then(|programs| programs.profile(self.resident_position, turn_index))
            .and_then(|request| request.lineage());
        let root = self.context_roots().select(turn_index, lineage);
        ReplyContext::select_window(&mut self.reply_context, root, self.current_turn.is_none());
        self.current_turn = Some(turn_index);
        Ok(turn)
    }

    /// Jump-resume to an arbitrary authored turn, reconstructing the recorded
    /// retained context through `turn_index` directly from the dataset, starting
    /// at the most recent reset in delta modes.
    ///
    /// Unlike [`advance_to`](Self::advance_to), which enforces strictly sequential
    /// `current + 1` stepping, this seeks straight to `turn_index` so a lane can
    /// resume at a runtime-determined frontier without replaying every prior turn's
    /// dispatch. It is only faithful for context modes whose materialized context is
    /// self-contained in the recorded conversation DTO
    /// ([`MessageArrayWithResponses`](ConversationContextMode::MessageArrayWithResponses)
    /// and [`DeltasWithResponses`](ConversationContextMode::DeltasWithResponses),
    /// where `resolve_history` reads the recorded turns
    /// directly). Modes that splice live captured replies
    /// ([`should_capture_response`](Self::should_capture_response) is `true`) cannot
    /// reconstruct a non-zero turn's context without those replies, so a jump past
    /// turn 0 fails closed. Seeking to turn 0 is always permitted; when the
    /// session is already in that authored window, selecting it does not rewind
    /// captured replies.
    pub fn seek_to(&mut self, turn_index: usize) -> Result<&Turn> {
        let conversation = self
            .view
            .conversation_at(self.resident_position)
            .ok_or_else(|| DatasetError::UnknownSession(self.conversation_id.to_string()))?;
        let turn = conversation.turns.get(turn_index).ok_or_else(|| {
            DatasetError::Validation(format!(
                "turn {turn_index} is out of range for conversation {:?} with {} turns",
                self.conversation_id.as_str(),
                conversation.turns.len()
            ))
        })?;
        if turn_index > 0 && self.should_capture_response() {
            return Err(DatasetError::Validation(format!(
                "context mode {:?} reconstructs context from live captured replies; \
                 jump-resume to turn {turn_index} for conversation {:?} is unsupported",
                self.context_mode,
                self.conversation_id.as_str()
            )));
        }
        let lineage = self
            .view
            .request_programs()
            .and_then(|programs| programs.profile(self.resident_position, turn_index))
            .and_then(|request| request.lineage());
        let root = self.context_roots().select(turn_index, lineage);
        ReplyContext::select_window(&mut self.reply_context, root, self.current_turn.is_none());
        self.current_turn = Some(turn_index);
        Ok(turn)
    }

    /// Whether a successful response must be retained for later context.
    pub const fn should_capture_response(&self) -> bool {
        matches!(
            self.context_mode,
            ConversationContextMode::DeltasWithoutResponses
                | ConversationContextMode::MessageArrayWithoutResponses
        )
    }

    /// Store one endpoint-normalized assistant turn after the current request.
    /// `tokens` should be the server's authoritative completion count when
    /// available, so later request accounting needs no hot-path tokenization.
    ///
    /// `images` is the number of wire image parts this reply adds to later turns'
    /// bodies (see [`reply_image_count`]); `None` means it could not be
    /// established, which makes every later turn's count unknown so dispatch
    /// falls back to parsing.
    ///
    /// A reply the caller already lowered (`turn.lowered` is set) is retained as
    /// those wires alone: every later turn splices them verbatim, so the reply's
    /// composed media would only be deep-cloned once per later dispatch and then
    /// discarded by the formatter. Dropping it here bounds a session's retained
    /// reply state to the bytes it actually sends.
    ///
    /// A lowered or raw reply is attributed to the representation of the
    /// session's last materialized endpoint, so a later dispatch under another
    /// representation fails closed. A synthetic capture that never materialized
    /// (`MaterializedRepresentation::Unknown`) records no representation and
    /// trusts the caller's dialect-neutral typed content; a caller holding a
    /// dialect-shaped item in an explicitly selected representation should use
    /// [`capture_response_in`](Self::capture_response_in).
    pub fn capture_response(
        &mut self,
        turn: EndpointTurn,
        tokens: u64,
        images: Option<u32>,
    ) -> Result<()> {
        // A dispatch always materializes first, so the endpoint that produced a
        // dialect-shaped reply is known even when the caller passes no explicit
        // provenance. A synthetic capture with no materialization keeps the
        // documented caller-asserted neutral contract.
        let provenance = if turn.lowered.is_some() || turn.raw_messages.is_some() {
            match self.materialized_representation.get() {
                MaterializedRepresentation::Unknown => ReplyProvenance::Neutral,
                MaterializedRepresentation::Endpoint(Some(representation)) => {
                    ReplyProvenance::Representation(representation)
                }
                MaterializedRepresentation::Endpoint(None) => ReplyProvenance::Opaque,
            }
        } else {
            ReplyProvenance::Neutral
        };
        self.capture_response_in(turn, tokens, images, provenance)
    }

    /// Capture a reply the producing endpoint rendered in `representation`.
    ///
    /// A dialect-shaped reply (lowered wires or raw foreign items) records its
    /// provenance so dispatch under a different representation fails closed
    /// instead of splicing incompatible items. Dialect-neutral typed content
    /// passes [`ReplyProvenance::Neutral`] and is rendered by whichever
    /// formatter consumes it.
    pub fn capture_response_in(
        &mut self,
        mut turn: EndpointTurn,
        tokens: u64,
        images: Option<u32>,
        provenance: ReplyProvenance,
    ) -> Result<()> {
        if !self.should_capture_response() {
            return Err(DatasetError::Validation(format!(
                "context mode {:?} does not accept live assistant responses",
                self.context_mode
            )));
        }
        let after_turn = self.current_turn.ok_or_else(|| {
            DatasetError::Validation("cannot capture a response before advancing a turn".into())
        })?;
        if self
            .reply_context
            .replies
            .last()
            .is_some_and(|reply| reply.after_turn >= after_turn)
        {
            return Err(DatasetError::Validation(format!(
                "conversation {:?} already captured a response for turn {after_turn}",
                self.conversation_id.as_str()
            )));
        }
        let is_live_mooncake = !self.live_turns.is_empty();
        let live_calls = if is_live_mooncake {
            live_chat_calls(turn.raw_messages.as_deref().unwrap_or_default(), after_turn)?
        } else {
            Vec::new()
        };
        let live_id_wires = live_calls
            .iter()
            .map(|call| serde_json::to_vec(&call.id).map(Bytes::from))
            .collect::<serde_json::Result<Vec<_>>>()?;
        let token_ids_fit_i32 = turn
            .raw_token_ids
            .as_ref()
            .is_some_and(|ids| ids.iter().all(|id| i32::try_from(*id).is_ok()));
        let token_wire = turn
            .raw_token_ids
            .as_ref()
            .filter(|ids| !ids.is_empty())
            .map(|ids| {
                serde_json::to_vec(ids).map(|wire| {
                    let wire = Bytes::from(wire.into_boxed_slice());
                    wire.slice(1..wire.len() - 1)
                })
            })
            .transpose()?;
        let context = Arc::make_mut(&mut self.reply_context);
        context.reply_images = context
            .reply_images
            .zip(images)
            .and_then(|(total, added)| total.checked_add(added));
        // The generic guard needs emitted IDs after a lowered reply drops raw
        // messages. Mooncake live remapping uses the ordered descriptors instead.
        let emitted_call_ids = if is_live_mooncake {
            Vec::new()
        } else {
            turn.raw_messages
                .as_deref()
                .map(extract_emitted_call_ids)
                .unwrap_or_default()
        };
        // Dropping the composed content is sound only because nothing downstream
        // can read it back, which rests on two invariants held elsewhere. Both
        // are load-bearing and neither is enforced by a type:
        //
        // 1. No lowerable dialect's formatter inspects a reply's content. Every
        //    dialect `ShapeLowerer` can lower splices `lowered` verbatim
        //    (`rendered_turn_messages`, `endpoints/implementation.rs`), and every dialect that
        //    does read `texts`/`role`/`raw_messages` directly either rejects
        //    multiple turns or selects `first()`/`last()` — neither of which a
        //    captured reply can ever be. A new lowerable id whose formatter
        //    inspects content makes this silent data loss.
        // 2. Prelowered replies must stay in their capture dialect. The stock
        //    `PreparedEndpointTableResolver::single` admits only that endpoint's
        //    id and aliases (`multiturn.rs`). A resolver that can switch
        //    representations reports it, and the consumer then captures
        //    dialect-neutral content or records the producing representation via
        //    `capture_response_in`; dispatch under another representation fails
        //    closed instead of splicing incompatible items.
        if turn.lowered.is_some() {
            turn.texts.clear();
            turn.images.clear();
            turn.audios.clear();
            turn.videos.clear();
            turn.raw_messages = None;
            turn.role = None;
        }
        context.emitted_call_ids.extend(emitted_call_ids);
        context.replies.push(CapturedReply {
            after_turn,
            turn,
            tokens,
            images,
            provenance,
            live_calls,
            live_id_wires,
            token_wire,
            token_ids_fit_i32,
        });
        Ok(())
    }

    /// Record the endpoint representation used by this materialization so a
    /// later capture can attribute a dialect-shaped reply without a caller hint.
    fn record_materialized_representation(&self, endpoint_id: &str) {
        self.materialized_representation
            .set(MaterializedRepresentation::Endpoint(
                aiperf_core::endpoints::MessageRepresentation::for_descriptor_id(endpoint_id),
            ));
    }

    /// Fail closed when a dialect-shaped captured reply would be spliced into a
    /// different wire representation. Dialect-neutral replies are rendered by
    /// the destination formatter and carry no representation.
    fn validate_reply_representations(&self, endpoint: &dyn PreparedEndpoint) -> Result<()> {
        self.validate_reply_representations_for(endpoint.descriptor().id)
    }

    fn validate_reply_representations_for(&self, endpoint_id: &str) -> Result<()> {
        let destination =
            aiperf_core::endpoints::MessageRepresentation::for_descriptor_id(endpoint_id);
        for reply in &self.reply_context.replies {
            // `None` when the reply is compatible with the destination.
            let incompatible: Option<String> = match reply.provenance {
                ReplyProvenance::Neutral => None,
                ReplyProvenance::Representation(captured) => {
                    (Some(captured) != destination).then(|| format!("{captured:?}"))
                }
                ReplyProvenance::Opaque => destination
                    .is_some()
                    .then(|| "an endpoint without a message representation".into()),
            };
            if let Some(captured) = incompatible {
                return Err(DatasetError::Validation(format!(
                    "captured reply after turn {} was produced as {captured} and cannot be \
                     replayed under {destination:?}; cross-representation structured replies \
                     are unsupported",
                    reply.after_turn
                )));
            }
        }
        Ok(())
    }

    fn live_result_batch(&self, index: usize, count: usize) -> Result<usize> {
        let divergence = |reason| DatasetError::ToolCallDivergence {
            turn: index,
            reason,
        };
        let Some((position, batch)) = self
            .reply_context
            .replies
            .iter()
            .enumerate()
            .rev()
            .find(|(_, reply)| reply.after_turn < index && !reply.live_calls.is_empty())
        else {
            return Err(divergence("no preceding captured Chat tool-call batch"));
        };
        if count != batch.live_calls.len() {
            return Err(divergence(
                "authored result count differs from captured call count",
            ));
        }
        if self
            .prior_result_turn
            .get(index)
            .copied()
            .flatten()
            .is_some_and(|prior| prior > batch.after_turn)
        {
            return Err(divergence(
                "captured call batch already has authored results",
            ));
        }
        Ok(position)
    }

    fn bind_program_results(
        &self,
        specs: &[Vec<live_results::LiveResultSpec>],
        current: usize,
    ) -> Result<()> {
        // A caller can capture/advance without materializing intervening rows.
        // Validate every historical result referenced by this delta program.
        for (index, specs) in specs
            .iter()
            .enumerate()
            .take(current + 1)
            .skip(self.reply_context.root.first_turn())
        {
            if specs.is_empty() {
                continue;
            }
            let binding = self.result_bindings.get(index).ok_or_else(|| {
                DatasetError::Validation("live result binding slot is missing".into())
            })?;
            if binding.get().is_some() {
                continue;
            }
            let batch = self.live_result_batch(index, specs.len())?;
            live_results::validate_specs(specs, &self.reply_context.replies[batch].live_calls)
                .map_err(|reason| DatasetError::ToolCallDivergence {
                    turn: index,
                    reason,
                })?;
            let _ = binding.set(batch);
        }
        Ok(())
    }

    fn remap_live_tool_results(&self, turn: &mut EndpointTurn, index: usize) -> Result<()> {
        // The first row is an authored history snapshot, not a live delta.
        if index == 0 {
            return Ok(());
        }
        let Some(messages) = turn.raw_messages.as_mut() else {
            return Ok(());
        };
        let result_count = messages
            .iter()
            .filter_map(Value::as_object)
            .filter(|message| is_tool_result_item(message))
            .count();
        if result_count == 0 {
            return Ok(());
        }
        let divergence = |reason| DatasetError::ToolCallDivergence {
            turn: index,
            reason,
        };
        let batch = &self.reply_context.replies[self.live_result_batch(index, result_count)?];
        live_results::validate_specs(&live_results::compile_specs(messages), &batch.live_calls)
            .map_err(divergence)?;
        for (message, call) in messages
            .iter_mut()
            .filter_map(Value::as_object_mut)
            .filter(|message| is_tool_result_item(message))
            .zip(&batch.live_calls)
        {
            message.insert("tool_call_id".into(), Value::String(call.id.clone()));
        }
        Ok(())
    }

    /// Validate that every tool-result `call_id` in the current authored turn
    /// matches a `call_id` some captured assistant reply emitted.
    ///
    /// Matched against every reply in the selected context window, not just the
    /// immediately preceding one. A `MessageArrayWithoutResponses` turn carries
    /// a cumulative snapshot, so its array repeats earlier tool results whose
    /// ids came from earlier replies; a model may also answer a call several
    /// turns after it made it. Selecting another window excludes the old
    /// window's captured ids. Narrowing to `index - 1` would reject valid
    /// same-window history.
    ///
    /// Returns `Ok(())` when the current turn has no tool-result items, when no
    /// reply has been captured yet and authored IDs are well-formed, or when
    /// every ID matches; returns a typed `Validation` error for malformed or
    /// unknown `call_id`(s) otherwise.
    pub fn validate_tool_result_call_ids(&self) -> Result<()> {
        let (_, turn, index) = self.current()?;
        let parsed;
        let results = match self
            .view
            .request_programs()
            .and_then(|programs| programs.recorded_results(self.resident_position, index))
        {
            Some(results) => results,
            None => {
                parsed = RecordedToolResults::compile(self.view.segments().as_ref(), turn)?;
                &parsed
            }
        };
        if let Some(field) = results.invalid_field {
            return Err(DatasetError::Validation(format!(
                "tool-result turn {index} in conversation {:?} has a missing or invalid {field}",
                self.conversation_id.as_str()
            )));
        }
        let tool_call_ids = &results.ids;
        if tool_call_ids.is_empty() {
            return Ok(());
        }
        if self.reply_context.replies.is_empty() {
            // Nothing has been captured to match against, so there is no live
            // contract to violate; the authored dataset owns its correctness.
            return Ok(());
        }
        let emitted_ids = &self.reply_context.emitted_call_ids;
        if tool_call_ids
            .iter()
            .any(|id| !emitted_ids.contains(id.as_str()))
        {
            let names: Vec<&str> = tool_call_ids
                .iter()
                .filter(|id| !emitted_ids.contains(id.as_str()))
                .map(String::as_str)
                .collect();
            return Err(DatasetError::Validation(format!(
                "tool-result turn {index} in conversation {:?} references \
                 unknown call_id(s): {} — the captured assistant turns emitted: {}",
                self.conversation_id.as_str(),
                names.join(", "),
                if emitted_ids.is_empty() {
                    "(none)".to_string()
                } else {
                    let mut ids: Vec<&str> = emitted_ids.iter().map(String::as_str).collect();
                    ids.sort();
                    ids.join(", ")
                }
            )));
        }
        Ok(())
    }

    /// Bind this dispatch's captured replies to the splice positions a cached
    /// continuation plan reserved for them, answering whether the cached plan
    /// describes this dispatch at all.
    ///
    /// The plan fixes every field but the message array — model, generation cap,
    /// tools, system block, extra-body tail — so reusing it is only sound when
    /// the replies contribute nothing beyond wires at the recorded positions.
    /// Each condition below is a way that could stop holding, and each answers
    /// `false` so the turn reformats live rather than dispatching a body that
    /// silently disagrees with its history:
    ///
    /// - a plan with no reserved positions paired with a session that captured
    ///   replies (or the reverse) is describing a different turn shape;
    /// - a reply captured after some turn other than the one its position was
    ///   measured for would land in the wrong place;
    /// - an unlowered reply has no wires to splice at all;
    /// - a reply carrying a model, cap, tools, system block, or extra body would
    ///   change a field the plan already fixed.
    ///
    /// `groups` is left empty on a `false` answer.
    fn program_replies_match(
        &self,
        program: &crate::dataset::runtime_dataset::request_programs::ProgramRequest,
        endpoint: &dyn PreparedEndpoint,
        phase: CreditPhase,
    ) -> bool {
        let root_matches = program.lineage().is_none_or(|lineage| {
            if self.reply_context.root == ContextRoot::Compiled(lineage) {
                return true;
            }
            // Only registered, reply-free warmup variants may differ from the
            // selected profiling lineage. Recorded programs register every cursor;
            // ordinary conversations register only their first-turn variant.
            phase == CreditPhase::Warmup
                && program.reply_count == 0
                && self.reply_context.replies.is_empty()
                && self.current_turn.is_some_and(|current| {
                    let recorded = self
                        .view
                        .conversation_at(self.resident_position)
                        .and_then(|conversation| conversation.turns.get(current))
                        .is_some_and(|turn| turn.message_program.is_some());
                    (current == 0 || recorded)
                        && lineage.first_turn() <= current
                        && self.view.request_programs().is_some_and(|programs| {
                            programs
                                .warmup(self.resident_position, current)
                                .and_then(|warmup| warmup.lineage())
                                == Some(lineage)
                                && self.reply_context.root
                                    == self.context_roots().select(
                                        current,
                                        programs
                                            .profile(self.resident_position, current)
                                            .and_then(|profile| profile.lineage()),
                                    )
                        })
                })
        });
        root_matches
            && program.reply_count == self.reply_context.replies.len()
            && self
                .reply_context
                .replies
                .iter()
                .enumerate()
                .all(|(index, reply)| {
                    reply.after_turn == program.reply_first + index
                        && if endpoint.descriptor().requires_raw_token_ids {
                            reply.token_wire.is_some()
                                && (endpoint.descriptor().id != "sglang_runtime_v1_generate"
                                    || reply.token_ids_fit_i32)
                                && reply.turn.max_tokens.is_none()
                                && reply.turn.extra_body.is_none()
                        } else {
                            reply.images.is_some()
                                && reply.turn.lowered.is_some()
                                && reply_splices_only_wires(&reply.turn)
                        }
                })
    }

    /// Image evidence is owned by the admitted program or complete envelope,
    /// never by an independently keyed authored-turn cache.
    fn compiled_image_evidence(
        &self,
        endpoint: &dyn PreparedEndpoint,
        model: &str,
        phase: CreditPhase,
        overrides: &Overrides,
    ) -> Option<u32> {
        if overrides_replace_items(overrides) {
            return None;
        }
        let current = self.current_turn?;
        let programs = self.view.request_programs()?;
        let request = if phase == CreditPhase::Warmup {
            programs.warmup(self.resident_position, current)?
        } else {
            programs.profile(self.resident_position, current)?
        };
        if !programs.matches(request.plan, endpoint, model)
            || !self.program_replies_match(request, endpoint, phase)
        {
            return None;
        }
        match request.plan {
            aiperf_core::segment_store::program::RequestPlan::Program { program, .. } => {
                let mut images = programs.arena.node(program).ok()?.counts.images;
                for reply in &self.reply_context.replies {
                    images = images.checked_add(reply.images?)?;
                }
                Some(images)
            }
            aiperf_core::segment_store::program::RequestPlan::Envelope { spec } => {
                programs.envelope_images(spec)
            }
            aiperf_core::segment_store::program::RequestPlan::RawBody(_) => None,
        }
    }

    /// Materialize the current request through an injected implementation.
    pub fn materialize(
        &self,
        materializer: &dyn RequestMaterializer,
        endpoint: &dyn Endpoint,
        model_endpoint: &ModelEndpoint,
        phase: CreditPhase,
        overrides: &Overrides,
    ) -> Result<MaterializedRequest> {
        self.record_materialized_representation(endpoint.descriptor().id);
        materializer.materialize(self, endpoint, model_endpoint, phase, overrides)
    }

    /// Materialize the current request through a prepared endpoint binding.
    pub fn materialize_prepared(
        &self,
        materializer: &dyn RequestMaterializer,
        endpoint: &dyn PreparedEndpoint,
        primary_model_name: &str,
        phase: CreditPhase,
        overrides: &Overrides,
        output_token_limit: Option<NonZeroU32>,
    ) -> Result<MaterializedRequest> {
        self.validate_reply_representations(endpoint)?;
        self.record_materialized_representation(endpoint.descriptor().id);
        materializer.materialize_prepared(
            self,
            endpoint,
            primary_model_name,
            phase,
            overrides,
            output_token_limit,
        )
    }

    /// Format only the current authored turn for the Python-compatible
    /// `inputs.json` projection. Unlike dispatch, this does not include earlier
    /// authored turns or captured replies in a live-response context mode.
    pub fn materialize_authored_input_prepared(
        &self,
        endpoint: &dyn PreparedEndpoint,
        primary_model_name: &str,
    ) -> Result<RequestBody> {
        let (conversation, current, turn_index) = self.current()?;
        let store = self.view.segments().as_ref();
        if let Some(programs) = self.view.request_programs()
            && programs.matches_authored(
                self.resident_position,
                turn_index,
                endpoint,
                primary_model_name,
            )
            && let Some(body) = programs.materialize(
                self.resident_position,
                turn_index,
                store,
                &mut self.program_cursor.borrow_mut(),
            )?
        {
            return Ok(RequestBody::wire(body));
        }
        if current.message_program.is_some() {
            return Err(DatasetError::Validation(
                "source message program has no matching authored export binding".into(),
            ));
        }
        if let Some(raw) = raw_body_handle(current, store)? {
            let body =
                JsonBodyMaterializer::materialize(&BodyPlan::raw(raw), store, &Overrides::new())?;
            return Ok(RequestBody::wire(body));
        }
        let plan = {
            let turn = resolve_turn(store, current)?;
            let system_message = resolve_prompt(store, conversation.system)?;
            let user_context_message = resolve_prompt(store, conversation.user_context)?;
            let request = PreparedRequest::new(
                primary_model_name,
                std::slice::from_ref(&turn),
                system_message.as_deref().map(Into::into),
                user_context_message.as_deref(),
                CreditPhase::Profiling,
                None,
                None,
                Some(self.conversation_id.as_str()),
            );
            endpoint.format_payload(&request)?
        };
        Ok(RequestBody::wire(plan.materialize_standalone()?))
    }

    /// Materialize one byte-native gRPC request while the prepared request,
    /// body plan, segment store, overrides, and authoritative UUID coexist.
    pub fn materialize_prepared_grpc(
        &self,
        endpoint: &dyn PreparedEndpoint,
        primary_model_name: &str,
        phase: CreditPhase,
        overrides: &Overrides,
        request_id: uuid::Uuid,
        capture: aiperf_core::endpoints::RawCapturePolicy,
    ) -> Result<MaterializedGrpcRequest> {
        let (conversation, current, turn_index) = self.current()?;
        self.validate_reply_representations(endpoint)?;
        self.record_materialized_representation(endpoint.descriptor().id);
        self.validate_live_endpoint(endpoint.descriptor().id, conversation)?;
        let store = self.view.segments().as_ref();
        let (turns, system_message, user_context_message) =
            self.request_projection(store, endpoint, phase)?;
        let request_id_text = request_id.to_string();
        let request = PreparedRequest::new(
            primary_model_name,
            &turns,
            system_message.as_deref().map(Into::into),
            user_context_message.as_deref(),
            phase,
            Some(request_id_text.as_str()),
            Some(self.conversation_id().as_str()),
            Some(self.conversation_id().as_str()),
        );
        let mut plan = match raw_body_handle(current, store)? {
            Some(raw) => BodyPlan::raw(raw),
            None => endpoint.format_payload(&request)?,
        };
        let (effective, stream_fix) = effective_from_plan(
            &plan,
            current,
            primary_model_name,
            endpoint.config().streaming(),
            endpoint.descriptor().supports_streaming,
            overrides,
        )?;
        let endpoint_overrides = grpc_endpoint_overrides(&mut plan, overrides, stream_fix);
        let operation = endpoint.prepare_grpc_operation(
            &request,
            &plan,
            store,
            &endpoint_overrides,
            request_id,
            capture,
        )?;
        let endpoint_path = endpoint.config().as_raw().path.clone().or_else(|| {
            if effective.streaming {
                endpoint.descriptor().streaming_path
            } else {
                None
            }
            .or(endpoint.descriptor().endpoint_path)
            .map(str::to_string)
        });
        let mut headers = endpoint.headers().clone();
        let extra_headers =
            raw_string_dict::<HeaderList>(store, current.extra_headers, "extra_headers")?;
        aiperf_core::endpoints::url_auth::refuse_authored_authorization_over_url_credentials(
            &extra_headers,
            &endpoint.config().as_raw().urls,
        )?;
        headers.extend(extra_headers);
        Ok(MaterializedGrpcRequest {
            request: MaterializedRequest {
                body: RequestBody::wire(Bytes::new()),
                headers,
                parameters: raw_string_dict(
                    store,
                    current.request_parameters,
                    "request_parameters",
                )?,
                endpoint: current.endpoint.clone(),
                endpoint_path,
                model: effective.model,
                max_tokens: effective.max_tokens,
                streaming: effective.streaming,
                input_tokens: self.request_tokens(store)?,
                raw_token_ids: if endpoint.descriptor().requires_raw_token_ids {
                    token_ids_handle(current, store)?
                } else {
                    None
                },
                audio_duration_seconds: current.audio_duration_seconds,
                image_count: self.compiled_image_evidence(
                    endpoint,
                    primary_model_name,
                    phase,
                    overrides,
                ),
                num_choices: None,
                accuracy: conversation.accuracy.clone(),
                turn_index,
                is_final_turn: turn_index + 1 == conversation.turns.len(),
                generate: match self.resolved_generate_for(turn_index) {
                    Some(generate) => generate,
                    None => turn_generate(store, current)?,
                },
                current_turn_boundary: None,
            },
            operation,
        })
    }

    fn current(&self) -> Result<(&Conversation, &Turn, usize)> {
        let conversation = self
            .view
            .conversation_at(self.resident_position)
            .ok_or_else(|| DatasetError::UnknownSession(self.conversation_id.to_string()))?;
        let turn_index = self.current_turn.ok_or_else(|| {
            DatasetError::Validation("cannot materialize before advancing a turn".into())
        })?;
        let turn = conversation.turns.get(turn_index).ok_or_else(|| {
            DatasetError::Validation(format!(
                "current turn {turn_index} is outside conversation {}",
                self.conversation_id
            ))
        })?;
        Ok((conversation, turn, turn_index))
    }

    fn request_projection(
        &self,
        store: &dyn SegmentStore,
        endpoint: &dyn PreparedEndpoint,
        phase: CreditPhase,
    ) -> Result<(Vec<EndpointTurn>, Option<String>, Option<String>)> {
        let (conversation, _, _) = self.current()?;
        let marker = self
            .cache_bust
            .as_ref()
            .filter(|marker| marker.text_for_phase(phase).is_some());
        let media_digest = self.cache_bust_media_digest.as_deref();
        let preserve_source = marker.is_some() || media_digest.is_some();
        let mut turns = self.resolve_history(
            store,
            marker.is_none() && media_digest.is_none() && splices_lowered_wires(endpoint, phase),
            preserve_source,
        )?;
        let mut system = resolve_prompt(store, conversation.system)?;
        if let Some(digest) = media_digest {
            cache_bust::suffix_media_uuids(&mut turns, digest)?;
        }
        if let Some(marker) = marker {
            cache_bust::apply(&mut turns, &mut system, marker, phase)?;
        }
        Ok((
            turns,
            system,
            resolve_prompt(store, conversation.user_context)?,
        ))
    }

    /// Assemble selected history; marked projections retain authored carrier shapes.
    fn resolve_history(
        &self,
        store: &dyn SegmentStore,
        spliced: bool,
        preserve_source: bool,
    ) -> Result<Vec<EndpointTurn>> {
        let (conversation, current_turn, current) = self.current()?;
        if !conversation.has_live_delta_rows || current == 0 {
            self.validate_tool_result_call_ids()?;
        }
        if preserve_source && let Some(root) = current_turn.message_program {
            let mut resolved = resolve_turn(store, current_turn)?;
            resolved.raw_messages = Some(recorded_window::source_messages(
                store,
                self.view.programs(),
                root,
            )?);
            resolved.lowered = None;
            if self.context_mode == ConversationContextMode::DeltasWithResponses {
                inherit_reset_attrs(store, conversation, current, &mut resolved)?;
            }
            self.projected_generate
                .replace(Some((current, resolved.generate)));
            return Ok(vec![resolved]);
        }
        let resolve = |turn: &Turn, index: usize| -> Result<EndpointTurn> {
            if conversation.has_live_delta_rows
                && !preserve_source
                && !(index == 0 && !spliced)
                && let Some(cached) = self.live_turns.get(index).and_then(OnceLock::get)
            {
                return Ok(cached.clone());
            }
            let mut resolved = if spliced {
                resolve_turn_inner(store, turn, true, false, None)?
            } else {
                resolve_turn(store, turn)?
            };
            if conversation.has_live_delta_rows {
                self.remap_live_tool_results(&mut resolved, index)?;
                // Warmup re-renders the first row to merge a host system prompt;
                // keep its authored values on that path instead of the wire memo.
                if preserve_source || (index == 0 && !spliced) {
                    return Ok(resolved);
                }
                if let Some(messages) = &resolved.raw_messages {
                    if index == 0
                        && messages
                            .first()
                            .and_then(|message| message.get("role"))
                            .and_then(Value::as_str)
                            == Some("system")
                    {
                        resolved.role = Some("system".into());
                    }
                    resolved.lowered = Some(
                        messages
                            .iter()
                            .map(|message| serde_json::to_vec(message).map(Bytes::from))
                            .collect::<serde_json::Result<_>>()?,
                    );
                    resolved.raw_messages = None;
                }
                if let Some(slot) = self.live_attrs.get(index) {
                    let _ = slot.set(LiveTurnAttrs {
                        tools: resolved.raw_tools.take(),
                        extra_body: resolved.extra_body.take(),
                    });
                }
                if let Some(slot) = self.live_turns.get(index) {
                    let _ = slot.set(resolved.clone());
                }
            }
            Ok(resolved)
        };
        let selection = self.view.selection(self.resident_position).ok_or_else(|| {
            DatasetError::Validation("resident context selection is missing".into())
        })?;
        let entry = selection.entry(current)?;
        let first = if entry.inherit_attrs {
            self.reply_context.root.first_turn()
        } else {
            entry.first
        };
        let mut out = Vec::new();
        let mut replies = self.reply_context.replies.iter().peekable();
        for index in first..=current {
            let resolved = resolve(&conversation.turns[index], index)?;
            if index == current {
                // Recorded for the materializer, which would otherwise re-parse
                // this same turn's `extra_body` handle for its `generate` flag.
                self.projected_generate
                    .replace(Some((current, resolved.generate)));
            }
            if entry.split_snapshot {
                let snapshot = split_snapshot(resolved);
                let skip = selection.snapshot_offset(index, spliced).ok_or_else(|| {
                    DatasetError::Validation(format!(
                        "conversation {:?} turn {index} is not a prefix-extending message-array snapshot",
                        conversation.session_id.as_str()
                    ))
                })?;
                let mut pieces = snapshot.into_iter().skip(skip).collect::<Vec<_>>();
                if index == current {
                    // Mark the current turn's authored extension so the
                    // Responses formatter covers every item of it in the
                    // current-turn tail. Prior turns stay unmarked; a captured
                    // reply ends the trailing run either way.
                    for piece in &mut pieces {
                        piece.split_piece = true;
                    }
                }
                out.extend(pieces);
                if index < current {
                    let reply = replies.next_if(|reply| reply.after_turn == index).ok_or_else(|| {
                        DatasetError::Validation(format!(
                            "conversation {:?} is missing the live response after snapshot turn {index}",
                            conversation.session_id.as_str()
                        ))
                    })?;
                    out.push(reply.turn.clone());
                }
            } else {
                out.push(resolved);
                if entry.capture_replies
                    && let Some(reply) = replies.next_if(|reply| reply.after_turn == index)
                {
                    out.push(reply.turn.clone());
                }
            }
        }
        if entry.inherit_attrs
            && let Some(first) = out.first_mut()
        {
            inherit_reset_attrs(
                store,
                conversation,
                self.reply_context.root.first_turn(),
                first,
            )?;
        }
        if entry.inherit_attrs
            && entry.capture_replies
            && conversation.has_live_delta_rows
            && let Some(last) = out.last_mut()
        {
            if let Some(tools) = self.live_attrs[..=current]
                .iter()
                .rev()
                .filter_map(OnceLock::get)
                .find_map(|attrs| attrs.tools.as_ref())
            {
                last.raw_tools = Some(tools.clone());
            }
            if let Some(extra) = self
                .live_attrs
                .get(current)
                .and_then(OnceLock::get)
                .and_then(|attrs| attrs.extra_body.as_ref())
            {
                last.extra_body = Some(extra.clone());
            }
        }
        Ok(out)
    }

    fn request_tokens(&self, store: &dyn SegmentStore) -> Result<Option<u64>> {
        let (conversation, current_turn, current) = self.current()?;
        if current_turn.message_program.is_some() {
            let tools = selected_tool_tokens(conversation, current, self.context_mode())
                .unwrap_or_default();
            return current_turn
                .input_tokens
                .map(|count| checked_add(count, tools))
                .transpose();
        }
        if raw_body_handle(current_turn, store)?.is_some()
            || (token_ids_handle(current_turn, store)?.is_some()
                && self.view.token_context_policy()
                    != aiperf_core::endpoints::TokenContextPolicy::CumulativeCaptured)
        {
            return Ok(current_turn.input_tokens);
        }
        let selection = self.view.selection(self.resident_position).ok_or_else(|| {
            DatasetError::Validation("resident context selection is missing".into())
        })?;
        let mut count = selection.tokens(self.reply_context.root.first_turn(), current)?;
        if selection.entry(current)?.capture_replies {
            for reply in self
                .reply_context
                .replies
                .iter()
                .filter(|reply| reply.after_turn < current)
            {
                count = checked_add(count, reply.tokens)?;
            }
        }
        Ok(Some(count))
    }
}

/// Reset affects messages, not the backward lookup of conversation attributes.
pub(crate) fn inherit_reset_attrs(
    store: &dyn SegmentStore,
    conversation: &Conversation,
    start: usize,
    first: &mut EndpointTurn,
) -> Result<()> {
    if start == 0 {
        return Ok(());
    }
    let prefix = &conversation.turns[..start];
    if first.raw_tools.is_none() {
        first.raw_tools = raw_array(
            store,
            prefix.iter().rev().find_map(|turn| turn.tools),
            "tools",
        )?;
    }
    if first.raw_system.is_none() {
        first.raw_system = raw_array(
            store,
            prefix.iter().rev().find_map(|turn| turn.raw_system),
            "raw_system",
        )?;
    }
    Ok(())
}

pub(crate) fn selected_tool_tokens(
    conversation: &Conversation,
    current: usize,
    mode: ConversationContextMode,
) -> Option<u64> {
    let turns = match mode {
        ConversationContextMode::MessageArrayWithResponses
        | ConversationContextMode::MessageArrayWithoutResponses => {
            &conversation.turns[current..=current]
        }
        ConversationContextMode::DeltasWithResponses
        | ConversationContextMode::DeltasWithoutResponses => &conversation.turns[..=current],
    };
    turns
        .iter()
        .rev()
        .find(|turn| turn.tools.is_some())
        .map(|turn| turn.tool_tokens)
}

fn checked_add(left: u64, right: u64) -> Result<u64> {
    left.checked_add(right)
        .ok_or_else(|| DatasetError::Validation("request input token count overflowed u64".into()))
}

pub(crate) fn split_snapshot(mut turn: EndpointTurn) -> Vec<EndpointTurn> {
    match turn.raw_messages.take() {
        Some(messages) if !messages.is_empty() => messages
            .into_iter()
            .map(|message| EndpointTurn {
                raw_messages: Some(vec![message]),
                ..EndpointTurn::default()
            })
            .collect(),
        _ => vec![turn],
    }
}

#[cfg(test)]
thread_local! {
    /// Dispatches on this thread that evaluated a continuation program's
    /// captured reply splices.
    ///
    /// Declining the cache is always *safe* — the turn reformats live and the
    /// body is identical — which is exactly why the byte-identity matrix cannot
    /// see it: a build that declined every splice would compare a live body
    /// against a live body and pass. Without an observable count the entire
    /// measured saving could regress to zero with every gate green.
    ///
    /// Thread-local rather than a global counter so concurrently running tests
    /// cannot perturb each other's reading.
    pub(crate) static SPLICED_DISPATCHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };

    /// Dispatches on this thread that materialized through a precomputed plan
    /// instead of formatting the turn live.
    ///
    /// The same blind spot as [`SPLICED_DISPATCHES`], one level up and wider: a
    /// hit on turn 0, on a `*WithResponses` mode, or on a dialect that splices
    /// nothing carries no splice, so the splice counter cannot see it, and
    /// declining the cache reformats to identical bytes. The cache is what moves
    /// `format_payload` out of the timed loop for the input-array dialects —
    /// embeddings, rankings, image retrieval, where a single body inlines a whole
    /// image batch as data URLs — so a build that declined every hit would give
    /// the entire saving back with every byte assertion still passing.
    pub(crate) static CACHE_HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(any(test, feature = "test-util"))]
thread_local! {
    /// Composed content handles resolved on this thread during dispatch.
    #[doc(hidden)]
    pub static COMPOSED_CONTENT_RESOLUTIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };

    /// Present `extra_body` handles decoded on this thread by [`raw_object`].
    ///
    /// This field-scoped probe excludes headers and request parameters. It pins
    /// reuse within the fixed request-compilation pass, not the separate warmup,
    /// delta, snapshot, message or generate-inspection pipelines.
    #[doc(hidden)]
    pub static RAW_EXTRA_BODY_DECODES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Whether a captured reply contributes nothing to the body but its own message
/// wires — the precondition for splicing it into a cached plan, whose other
/// fields were fixed without it.
///
/// The media, role, and raw-message fields are already cleared by
/// [`ConversationSession::capture_response`] for a lowered reply and are checked
/// anyway: this is the one place the assumption is load-bearing, and a reply
/// reaching here by some future path must not depend on that clearing.
fn reply_splices_only_wires(reply: &EndpointTurn) -> bool {
    reply.model.is_none()
        && reply.role.is_none()
        && reply.max_tokens.is_none()
        && reply.raw_tools.is_none()
        && reply.raw_system.is_none()
        && reply.extra_body.is_none()
        && reply.raw_payload.is_none()
        && reply.raw_token_ids.is_none()
        && reply.raw_messages.is_none()
        && reply.texts.is_empty()
        && reply.images.is_empty()
        && reply.audios.is_empty()
        && reply.videos.is_empty()
}

/// Whether this dispatch renders its message array by splicing lowered wires,
/// making a turn's composed media unreachable from the formatter.
///
/// The dialect half is the endpoint's own
/// [`PreparedEndpoint::splices_lowered_wires`] answer rather than a list of ids
/// kept here, so a new dialect declares its own capability where it is defined
/// instead of being silently omitted from an enumeration in another module.
/// `lowerable_dialects_declare_that_they_splice_lowered_wires` pins that answer
/// against [`ShapeLowerer`], which compiles those message wires.
///
/// Warmup is excluded: it re-renders the first turn from its media so the system
/// prompt can be folded into that message.
fn splices_lowered_wires(endpoint: &dyn PreparedEndpoint, phase: CreditPhase) -> bool {
    phase != CreditPhase::Warmup && endpoint.splices_lowered_wires()
}

/// Resolve one authored dataset turn into the endpoint-facing turn, including
/// its composed media content.
pub fn resolve_turn(store: &dyn SegmentStore, turn: &Turn) -> Result<EndpointTurn> {
    resolve_turn_inner(store, turn, false, false, None)
}

/// Resolve transient endpoint input while an admission-time overlay is unsealed.
pub fn resolve_turn_for_preparation(
    store: &dyn SegmentStore,
    turn: &Turn,
    skip_lowered_content: bool,
) -> Result<EndpointTurn> {
    resolve_turn_inner(store, turn, skip_lowered_content, true, None)
}

/// Resolve a canonical recorded request's complete immutable source window.
///
/// Unlike [`resolve_turn_for_preparation`], this follows `message_program`
/// prefixes, including recorded assistant history, rather than resolving only
/// the current turn's fields. The logical window root and authored counts must
/// agree with the reachable source. Dynamic splices and other fragment kinds
/// fail instead of being mistaken for an authored full prompt. Ordinary turns
/// without source programs retain their existing per-turn resolution.
///
/// This projection is session-neutral: runtime cache-bust patches and live
/// replies are not part of the recorded source. Dataset validation remains the
/// authority for conversation-wide window coordinates and context modes.
/// `context_mode` is the effective dataset/conversation selection; under
/// `deltas_with_responses`, absent tools and `raw_system` inherit from the
/// latest earlier turn just as live reset-attribute projection does.
pub fn resolve_full_turn_for_preparation(
    store: &dyn SegmentStore,
    programs: &aiperf_core::segment_store::program::ProgramArena,
    conversation: &Conversation,
    turn_index: usize,
    context_mode: ConversationContextMode,
) -> Result<EndpointTurn> {
    let turn = conversation.turns.get(turn_index).ok_or_else(|| {
        DatasetError::Validation(format!(
            "conversation turn index {turn_index} is out of range"
        ))
    })?;
    let mut resolved = resolve_turn_for_preparation(store, turn, false)?;
    if let Some(root) = turn.message_program {
        recorded_window::validate_window(programs, turn)?;
        resolved.raw_messages = Some(recorded_window::source_messages(store, programs, root)?);
        resolved.lowered = None;
    }
    if context_mode == ConversationContextMode::DeltasWithResponses {
        inherit_reset_attrs(store, conversation, turn_index, &mut resolved)?;
    }
    Ok(resolved)
}

/// The position, in the message array [`resolve_full_turn_for_preparation`]
/// resolves for `turn`, of the message its intrinsic `message_patch` marks, or
/// `None` when the turn carries no patch.
///
/// A token-only host that renders the unpatched preparation window splices a
/// session's cache-bust marker at this position, where live projection
/// inserts it.
pub fn message_patch_position(
    store: &dyn SegmentStore,
    programs: &aiperf_core::segment_store::program::ProgramArena,
    turn: &Turn,
) -> Result<Option<usize>> {
    let (Some(patch), Some(root)) = (turn.message_patch, turn.message_program) else {
        return Ok(None);
    };
    recorded_window::message_position(store, programs, root, patch.target).map(Some)
}

/// Resolve one turn of a recorded snapshot, reusing the previous turn's
/// decoded message prefix.
///
/// A `MessageArrayWithResponses` conversation stores the whole conversation
/// prefix in every turn's `raw_messages`, so resolving each turn decodes the
/// same messages again. Consecutive turns' stored arrays are byte prefixes of
/// one another; [`SnapshotMessagePrefix`] retains the previous turn's decoded
/// messages and only the appended tail is decoded.
///
/// The prefix is per conversation: pass a fresh `None` when a conversation
/// starts, and leave it in place across that conversation's turns.
pub(crate) fn resolve_turn_for_snapshot(
    store: &dyn SegmentStore,
    turn: &Turn,
    prefix: &mut Option<SnapshotMessagePrefix>,
) -> Result<EndpointTurn> {
    resolve_turn_inner(store, turn, true, true, Some(prefix))
}

/// The decoded message array of a snapshot turn, carried to the next turn.
///
/// The stored bytes are retained so the next turn can prove, with a byte
/// comparison, that its array extends this one before reusing the decoded
/// messages. A conversation that does not extend the prefix falls back to a
/// full decode, so the reuse never changes the resolved messages.
pub(crate) struct SnapshotMessagePrefix {
    /// The previous turn's complete `raw_messages` bytes.
    bytes: Bytes,
    /// The previous turn's decoded messages.
    messages: Vec<Value>,
}

impl SnapshotMessagePrefix {
    /// Decode `bytes` as the next turn's message array, reusing this prefix
    /// when the stored bytes extend it.
    ///
    /// Returns the decoded messages and the bytes, which become the next
    /// prefix. The prefix keeps its own copy of the messages; the caller owns
    /// the returned array.
    fn decode(
        self,
        store: &dyn SegmentStore,
        handle: Handle,
        bytes: Bytes,
    ) -> Result<(Vec<Value>, Bytes)> {
        if let Some(delta) = self.extending_tail(&bytes) {
            let mut messages = self.messages;
            messages.extend(delta);
            return Ok((messages, bytes));
        }
        let messages = message_array(store, handle)?;
        Ok((messages, bytes))
    }

    /// The messages `bytes` appends after this prefix, when it extends it.
    ///
    /// `None` means the arrays are not in a prefix relationship (or the
    /// boundary is not an element boundary) and the caller must decode the
    /// whole array. The comparison is on stored bytes, so a producer that
    /// serializes the same messages differently simply takes the full path.
    fn extending_tail(&self, bytes: &[u8]) -> Option<Vec<Value>> {
        if bytes.len() < self.bytes.len() || !self.bytes.ends_with(b"]") {
            return None;
        }
        // Drop the closing bracket: the next turn's array repeats these bytes
        // and then appends `,<item>…]` (or closes immediately).
        let head = &self.bytes[..self.bytes.len() - 1];
        if !bytes.starts_with(head) {
            return None;
        }
        let tail = &bytes[head.len()..];
        if tail == b"]" {
            return Some(Vec::new());
        }
        let rest = tail.strip_prefix(b",")?;
        // `rest` is `<item>…]`; bracket it to decode only the appended items.
        // A tail that does not decode is not proven to be an extension, so the
        // caller takes the full path and reports the array's own error.
        let mut framed = Vec::with_capacity(rest.len() + 1);
        framed.push(b'[');
        framed.extend_from_slice(rest);
        serde_json::from_slice(&framed).ok()
    }
}

/// Decode a stored `raw_messages` array, validating its payload kind.
fn message_array(store: &dyn SegmentStore, handle: Handle) -> Result<Vec<Value>> {
    match raw_value(store, handle, "raw_messages")? {
        Value::Array(messages) => Ok(messages),
        _ => Err(DatasetError::Validation(format!(
            "raw_messages handle {handle} must contain a JSON array"
        ))),
    }
}

fn preparation_wire(store: &dyn SegmentStore, handle: Handle) -> Result<Bytes> {
    let node = store.required_node(handle)?;
    if !matches!(
        node.kind(),
        ContentKind::Message | ContentKind::Raw | ContentKind::TokenIds
    ) {
        return Err(DatasetError::PayloadKind {
            handle,
            expected: "message, raw, or token-ids",
            actual: node.kind_name(),
        });
    }
    let view = store.view(handle)?;
    match store.shared(view) {
        Ok(wire) => Ok(wire),
        Err(aiperf_core::segment_store::error::SegmentError::UnsealedChunk(_)) => {
            use aiperf_core::model::exchange::endpoint::SegmentReader;
            aiperf_core::segment_store::segment::SegmentStoreReader::for_preparation(store)
                .wire(handle)
                .ok_or_else(|| {
                    DatasetError::InvalidWire(format!("handle {handle} has no preparation wire"))
                })
        }
        Err(error) => Err(error.into()),
    }
}

fn resolve_turn_inner(
    store: &dyn SegmentStore,
    turn: &Turn,
    skip_lowered_content: bool,
    preparation_copy: bool,
    prefix: Option<&mut Option<SnapshotMessagePrefix>>,
) -> Result<EndpointTurn> {
    // Lowered content uses stored message wires; authored message arrays continue
    // through raw_messages. Validation guarantees the representations do not coexist.
    // The flag marks wires lowered by this binary's composition; the content
    // fallback treats content-plus-lowered handles as lowered content on the
    // wire path, while
    // content-free unflagged handles stay on the snapshot parse-and-diff path.
    let message_handles = body_message_handles(turn, store)?;
    let lowered_content =
        (turn.body_is_lowered || !turn.content.is_empty()) && !message_handles.is_empty();
    let mut raw_messages = Vec::new();
    let mut has_raw_messages = false;
    let mut lowered: Option<SmallVec<[Bytes; 1]>> = None;
    if lowered_content {
        let mut wires: SmallVec<[Bytes; 1]> = SmallVec::with_capacity(message_handles.len());
        for handle in &message_handles {
            wires.push(if preparation_copy {
                preparation_wire(store, *handle)?
            } else {
                message_wire(store, *handle)?
            });
        }
        lowered = Some(wires);
    } else {
        for handle in &message_handles {
            raw_messages.push(raw_value(store, *handle, "message")?);
        }
    }
    if let Some(handle) = turn.raw_messages {
        has_raw_messages = true;
        let messages = match prefix {
            // The snapshot path retains the previous turn's decoded prefix and
            // decodes only the messages this turn appends. A turn that carries
            // per-message body handles or lowered wires is not a pure snapshot
            // array, so the chain breaks and the next turn decodes in full.
            Some(slot) if message_handles.is_empty() && !lowered_content => {
                let view = store.view(handle)?;
                match store.shared(view) {
                    Ok(bytes) => {
                        let (messages, bytes) = match slot.take() {
                            Some(previous) => previous.decode(store, handle, bytes)?,
                            None => (message_array(store, handle)?, bytes),
                        };
                        *slot = Some(SnapshotMessagePrefix {
                            bytes,
                            messages: messages.clone(),
                        });
                        messages
                    }
                    Err(_) => {
                        // An unsealed chunk cannot be pinned for the next turn.
                        *slot = None;
                        message_array(store, handle)?
                    }
                }
            }
            Some(slot) => {
                *slot = None;
                message_array(store, handle)?
            }
            None => message_array(store, handle)?,
        };
        raw_messages.extend(messages);
    } else if let Some(slot) = prefix {
        // A turn without an authored array breaks the prefix chain.
        *slot = None;
    }

    let mut resolved = EndpointTurn {
        model: turn.model.as_ref().map(|model| model.as_str().to_string()),
        role: turn.role.as_ref().map(|role| role.as_str().to_string()),
        max_tokens: turn.max_tokens,
        raw_messages: (has_raw_messages || !raw_messages.is_empty()).then_some(raw_messages),
        raw_tools: raw_array(store, turn.tools, "tools")?,
        raw_system: raw_array(store, turn.raw_system, "raw_system")?,
        extra_body: raw_object(store, turn.extra_body, "extra_body")?,
        raw_token_ids: raw_token_ids(store, token_ids_handle(turn, store)?)?,
        raw_token_ids_wire: raw_token_ids_wire(
            store,
            token_ids_handle(turn, store)?,
            preparation_copy,
        )?,
        lowered,
        lowered_from_text: turn.lowered_from_text,
        ..EndpointTurn::default()
    };
    resolved.generate = resolved
        .extra_body
        .as_ref()
        .and_then(|body| body.get("generate"))
        .and_then(|v| v.as_bool());
    if skip_lowered_content && resolved.lowered.is_some() {
        // `role` shares the media's fate: the only reader is
        // `render_turn_message`, which a spliced turn never reaches, and the
        // role is already baked into the lowered wire.
        resolved.role = None;
        return Ok(resolved);
    }
    for group in &turn.content {
        let contents = group
            .handles
            .iter()
            .map(|handle| {
                #[cfg(any(test, feature = "test-util"))]
                COMPOSED_CONTENT_RESOLUTIONS.with(|count| count.set(count.get() + 1));
                content_string(store, *handle, group.kind)
            })
            .collect::<Result<Vec<_>>>()?;
        let media = Media {
            name: group.name.to_string(),
            contents,
            uuids: group.uuids.to_vec(),
        };
        match group.kind {
            MediaKind::Text => resolved.texts.push(media),
            MediaKind::Image => resolved.images.push(media),
            MediaKind::Audio => resolved.audios.push(media),
            MediaKind::Video => resolved.videos.push(media),
        }
    }
    Ok(resolved)
}

/// Authored image count for the first trace-identity request. These simulator
/// paths send no JSON body, so only explicit composed media establishes a count;
/// opaque message/body representations and later history remain unknown.
fn trace_identity_image_count(
    current: &Turn,
    turn_index: usize,
    store: &dyn SegmentStore,
) -> Option<u32> {
    if turn_index != 0 || current.raw_messages.is_some() {
        return None;
    }
    for &handle in &current.body {
        if store.required_node(handle).ok()?.kind() != ContentKind::TokenIds {
            return None;
        }
    }
    current
        .content
        .iter()
        .filter(|group| group.kind == MediaKind::Image)
        .try_fold(0_u32, |count, group| {
            count.checked_add(u32::try_from(group.handles.len()).ok()?)
        })
}

/// Exact number of wire image parts one captured assistant reply contributes, or
/// `None` when it cannot be established.
///
/// A reply is spliced into the same `messages`/`input` array as an authored turn
/// and the extractor counts image parts in every item regardless of role, so a
/// reply whose content is an array of parts must be inspected rather than assumed
/// empty. It is already a decoded `Value` tree, so the common assistant shape
/// (`content` is a string) resolves without touching the extractor at all.
pub fn reply_image_count(reply: &EndpointTurn, endpoint: &dyn PreparedEndpoint) -> Option<u32> {
    if !reply.images.is_empty() || !reply.audios.is_empty() || !reply.videos.is_empty() {
        return None;
    }
    // No preformatted items: the reply renders from its text media alone, which
    // can only produce text parts.
    let Some(messages) = reply
        .raw_messages
        .as_ref()
        .filter(|items| !items.is_empty())
    else {
        return Some(0);
    };
    // The Responses lowerer drops replay-unsafe output items, so a lowered wire
    // count below the item count means the dispatched array is a subset of what
    // is inspected here and counting the items would over-report.
    if reply
        .lowered
        .as_ref()
        .is_some_and(|lowered| lowered.len() != messages.len())
    {
        return None;
    }
    if messages
        .iter()
        .all(|item| !matches!(item.get("content"), Some(Value::Array(_))))
    {
        return Some(0);
    }
    // `walk_items_arrays` walks both `messages` and `input`, so this reaches the
    // items for every message-array dialect.
    let payload = Value::Object(Map::from_iter([(
        "messages".to_string(),
        Value::Array(messages.clone()),
    )]));
    // An authoritative endpoint extractor owns zero as well as nonzero counts: take
    // the count only where the dialect reports it is the authoritative answer.
    // Without it a dialect whose extractor found nothing in this shape reports an
    // exact zero, and every later turn's count is silently short.
    let extracted = endpoint.extract_payload_inputs(&payload);
    extracted.owns_image_count.then_some(extracted.image_count)
}

/// Whether a per-dispatch override set could rewrite the item array the image
/// count was established over.
fn overrides_replace_items(overrides: &Overrides) -> bool {
    !overrides.is_empty()
        && (overrides.fields().contains_key("messages") || overrides.fields().contains_key("input"))
}

fn raw_token_ids(store: &dyn SegmentStore, handle: Option<Handle>) -> Result<Option<Vec<u32>>> {
    handle
        .map(|handle| Ok(store.required_token_ids(handle)?.to_vec()))
        .transpose()
}

/// Resolve the pre-serialized wire bytes for a token-native handle.
fn raw_token_ids_wire(
    store: &dyn SegmentStore,
    handle: Option<Handle>,
    preparation_copy: bool,
) -> Result<Option<Bytes>> {
    let Some(handle) = handle else {
        return Ok(None);
    };
    store.required_token_ids(handle)?;
    Ok(Some(if preparation_copy {
        preparation_wire(store, handle)?
    } else {
        store.shared(store.view(handle)?)?
    }))
}

fn content_string(store: &dyn SegmentStore, handle: Handle, kind: MediaKind) -> Result<String> {
    match (kind, store.required_node(handle)?.metadata) {
        (MediaKind::Text, ContentMetadata::Text { .. }) => {}
        (expected, ContentMetadata::Media { kind }) if expected == kind => {}
        (_, payload) => {
            return Err(DatasetError::PayloadKind {
                handle,
                expected: "matching text/media content",
                actual: payload.kind().kind_name(),
            });
        }
    }
    let bytes = store.bytes(store.view(handle)?)?;
    std::str::from_utf8(bytes)
        .map(str::to_string)
        .map_err(|error| DatasetError::InvalidWire(format!("handle {handle}: {error}")))
}

pub(crate) fn resolve_prompt(
    store: &dyn SegmentStore,
    handle: Option<Handle>,
) -> Result<Option<String>> {
    let Some(handle) = handle else {
        return Ok(None);
    };
    let node = store.required_node(handle)?;
    match node.metadata {
        ContentMetadata::Text { .. } => std::str::from_utf8(store.bytes(store.view(handle)?)?)
            .map(|text| Some(text.to_string()))
            .map_err(|error| DatasetError::InvalidWire(format!("handle {handle}: {error}"))),
        ContentMetadata::Message { .. } => {
            let value: Value = serde_json::from_slice(store.bytes(store.view(handle)?)?)?;
            value
                .get("content")
                .and_then(Value::as_str)
                .map(|text| Some(text.to_string()))
                .ok_or_else(|| {
                    DatasetError::InvalidWire(format!(
                        "prompt message handle {handle} has no string content"
                    ))
                })
        }
        payload => Err(DatasetError::PayloadKind {
            handle,
            expected: "text or message",
            actual: payload.kind().kind_name(),
        }),
    }
}

pub(crate) struct RecordedToolResults {
    pub(crate) ids: Vec<String>,
    invalid_field: Option<&'static str>,
}

impl RecordedToolResults {
    pub(crate) fn compile(store: &dyn SegmentStore, turn: &Turn) -> Result<Self> {
        let Some(handle) = turn.raw_messages else {
            return Ok(Self {
                ids: Vec::new(),
                invalid_field: None,
            });
        };
        match store.required_node(handle)?.metadata {
            ContentMetadata::Raw | ContentMetadata::Message { .. } => {}
            payload => {
                return Err(DatasetError::PayloadKind {
                    handle,
                    expected: "raw or message",
                    actual: payload.kind().kind_name(),
                });
            }
        }
        let scan = scan_recorded_tool_results(store.bytes(store.view(handle)?)?, handle)?;
        Ok(Self {
            ids: scan.ids,
            invalid_field: scan.invalid_field,
        })
    }
}

/// Read the tool-result call ids and the first malformed id field out of one
/// authored message array without materializing a `serde_json::Value` tree.
///
/// A recorded snapshot re-embeds the whole conversation prefix, so building the
/// tree allocates a map, a key, and a value for every field of every message in
/// the history. The extraction rules read six keys per message and keep only
/// the id strings, so this visits the same bytes with the same rules and
/// retains nothing else. `extract_tool_result_call_ids` and
/// [`invalid_tool_result_id_field`] remain the reference definitions; the
/// differential test below pins this scanner to them.
fn scan_recorded_tool_results(bytes: &[u8], handle: Handle) -> Result<RecordedToolResultsScan> {
    match serde_json::from_slice::<RecordedToolResultsScan>(bytes) {
        Ok(scan) => Ok(scan),
        // The canonical reader also accepts a sentinel-wrapped array. Keep
        // that exceptional path and its errors identical without building a
        // whole-document tree for ordinary snapshots.
        Err(_) => match serde_json::from_slice::<Value>(bytes) {
            Ok(Value::Array(messages)) => Ok(RecordedToolResultsScan {
                ids: extract_tool_result_call_ids(&messages),
                invalid_field: messages
                    .iter()
                    .filter_map(Value::as_object)
                    .find_map(invalid_tool_result_id_field),
            }),
            Ok(_) => Err(DatasetError::Validation(
                "raw_messages handle does not contain a JSON array".into(),
            )),
            Err(error) => Err(DatasetError::InvalidWire(format!(
                "raw_messages handle {handle}: {error}"
            ))),
        },
    }
}

/// The tool-result facts one authored message array carries.
#[derive(Default)]
struct RecordedToolResultsScan {
    ids: Vec<String>,
    invalid_field: Option<&'static str>,
}

impl RecordedToolResultsScan {
    /// Fold one message in, in authored order.
    fn push(&mut self, message: MessageScan<'_>) {
        // `Value::as_object` skips non-objects for both extractions.
        if !message.is_object {
            return;
        }
        if let Some(id) = nonempty_string(message.tool_call_id.as_ref()) {
            self.ids.push(id.into_owned());
        }
        if matches!(
            message.kind.as_ref().and_then(scanned_string).as_deref(),
            Some("function_call_output" | "custom_tool_call_output")
        ) && let Some(id) = nonempty_string(message.call_id.as_ref())
        {
            self.ids.push(id.into_owned());
        }
        for output in [
            message.function_call_output.as_ref(),
            message.custom_tool_call_output.as_ref(),
        ] {
            if let Some(id) = output.and_then(nested_call_id) {
                self.ids.push(id.into_owned());
            }
        }
        if self.invalid_field.is_none() {
            self.invalid_field = message.invalid_field();
        }
    }
}

impl<'de> Deserialize<'de> for RecordedToolResultsScan {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_seq(RecordedToolResultsVisitor)
    }
}

struct RecordedToolResultsVisitor;

impl<'de> Visitor<'de> for RecordedToolResultsVisitor {
    type Value = RecordedToolResultsScan;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON array of messages")
    }

    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut scan = RecordedToolResultsScan::default();
        while let Some(message) = seq.next_element::<MessageScan<'de>>()? {
            scan.push(message);
        }
        Ok(scan)
    }
}

/// The six fields the tool-result rules read, reduced from the authored JSON.
///
/// Each holds the last occurrence of its key, matching `serde_json::Map`'s
/// overwrite-on-duplicate behavior, and `Some` records presence even when the
/// value is `null` — the distinction `contains_key` draws and a
/// `tool_call_id: null` message depends on.
#[derive(Default)]
struct MessageScan<'a> {
    is_object: bool,
    tool_call_id: Option<ScannedValue<'a>>,
    role: Option<ScannedValue<'a>>,
    kind: Option<ScannedValue<'a>>,
    call_id: Option<ScannedValue<'a>>,
    function_call_output: Option<ScannedValue<'a>>,
    custom_tool_call_output: Option<ScannedValue<'a>>,
}

impl MessageScan<'_> {
    /// Reduce an exceptional map after the canonical reader interprets it.
    fn from_value(value: Value) -> Self {
        let Value::Object(mut object) = value else {
            return Self::default();
        };
        Self {
            is_object: true,
            tool_call_id: object.remove("tool_call_id").map(ScannedValue::from_value),
            role: object.remove("role").map(ScannedValue::from_value),
            kind: object.remove("type").map(ScannedValue::from_value),
            call_id: object.remove("call_id").map(ScannedValue::from_value),
            function_call_output: object
                .remove("function_call_output")
                .map(ScannedValue::from_value),
            custom_tool_call_output: object
                .remove("custom_tool_call_output")
                .map(ScannedValue::from_value),
        }
    }

    /// Mirror of [`invalid_tool_result_id_field`].
    fn invalid_field(&self) -> Option<&'static str> {
        let valid = |value: Option<&ScannedValue<'_>>| nonempty_string(value).is_some();
        if self.tool_call_id.is_some() && !valid(self.tool_call_id.as_ref()) {
            return Some("tool_call_id");
        }
        if self.role.as_ref().and_then(scanned_string).as_deref() == Some("tool")
            && self.tool_call_id.is_none()
            && self.function_call_output.is_none()
            && self.custom_tool_call_output.is_none()
        {
            return Some("tool_call_id");
        }
        if matches!(
            self.kind.as_ref().and_then(scanned_string).as_deref(),
            Some("function_call_output" | "custom_tool_call_output")
        ) && !valid(self.call_id.as_ref())
        {
            return Some("call_id");
        }
        for output in [
            self.function_call_output.as_ref(),
            self.custom_tool_call_output.as_ref(),
        ] {
            if let Some(output) = output
                && nested_call_id(output).is_none()
            {
                return Some("call_id");
            }
        }
        None
    }
}

impl<'de> Deserialize<'de> for MessageScan<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_any(MessageScanVisitor)
    }
}

struct MessageScanVisitor;

impl<'de> Visitor<'de> for MessageScanVisitor {
    type Value = MessageScan<'de>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON message")
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut scan = MessageScan {
            is_object: true,
            ..MessageScan::default()
        };
        let mut is_first = true;
        while let Some(key) = map.next_key::<MessageKey<'de>>()? {
            if is_first && key.0.as_ref() == RAW_VALUE_KEY {
                return raw_value_map(map).map(MessageScan::from_value);
            }
            is_first = false;
            let slot = match key.0.as_ref() {
                "tool_call_id" => &mut scan.tool_call_id,
                "role" => &mut scan.role,
                "type" => &mut scan.kind,
                "call_id" => &mut scan.call_id,
                "function_call_output" => &mut scan.function_call_output,
                "custom_tool_call_output" => &mut scan.custom_tool_call_output,
                _ => {
                    // A member the rules do not read is still validated
                    // exactly as the whole-row `Value` decode validated it.
                    map.next_value::<ValidatedSkip>()?;
                    continue;
                }
            };
            *slot = Some(map.next_value::<ScannedValue<'de>>()?);
        }
        Ok(scan)
    }

    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        while seq.next_element::<ValidatedSkip>()?.is_some() {}
        Ok(MessageScan::default())
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> std::result::Result<Self::Value, E> {
        Ok(MessageScan::default())
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
        Ok(MessageScan::default())
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
        Ok(MessageScan::default())
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
        Ok(MessageScan::default())
    }

    fn visit_str<E: de::Error>(self, _: &str) -> std::result::Result<Self::Value, E> {
        Ok(MessageScan::default())
    }

    fn visit_unit<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(MessageScan::default())
    }
}

/// A JSON object key that borrows unless it carries an escape sequence.
struct MessageKey<'de>(Cow<'de, str>);

impl<'de> Deserialize<'de> for MessageKey<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer
            .deserialize_str(MessageKeyVisitor)
            .map(MessageKey)
    }
}

struct MessageKeyVisitor;

impl<'de> Visitor<'de> for MessageKeyVisitor {
    type Value = Cow<'de, str>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON object key")
    }

    fn visit_borrowed_str<E: de::Error>(
        self,
        value: &'de str,
    ) -> std::result::Result<Self::Value, E> {
        Ok(Cow::Borrowed(value))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> std::result::Result<Self::Value, E> {
        Ok(Cow::Owned(value.to_owned()))
    }

    fn visit_string<E: de::Error>(self, value: String) -> std::result::Result<Self::Value, E> {
        Ok(Cow::Owned(value))
    }
}

/// One message member, validated under the rules the whole-row `Value` decode
/// applied and reduced to what the tool-result rules read.
///
/// A `&RawValue` capture keeps the authored bytes without validating numbers or
/// nesting, so a member the `Value` reader rejected as out of range or too deep
/// passed the scan. This keeps that validation and retains no tree except for
/// first-key sentinel maps, which use the canonical `Value` interpretation.
enum ScannedValue<'a> {
    /// A JSON string, borrowed when it carries no escape sequence.
    String(Cow<'a, str>),
    /// A JSON object; `call_id` is its last non-empty string `call_id`.
    Object { call_id: Option<Cow<'a, str>> },
    /// Any other validated value: null, a number, a boolean, or an array.
    Other,
}

impl ScannedValue<'_> {
    fn from_value(value: Value) -> Self {
        match value {
            Value::String(text) => Self::String(Cow::Owned(text)),
            Value::Object(mut object) => Self::Object {
                call_id: object.remove("call_id").and_then(|value| match value {
                    Value::String(text) if !text.is_empty() => Some(Cow::Owned(text)),
                    _ => None,
                }),
            },
            _ => Self::Other,
        }
    }
}

impl<'de> Deserialize<'de> for ScannedValue<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_any(ScannedValueVisitor)
    }
}

struct ScannedValueVisitor;

impl<'de> Visitor<'de> for ScannedValueVisitor {
    type Value = ScannedValue<'de>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_borrowed_str<E: de::Error>(
        self,
        value: &'de str,
    ) -> std::result::Result<Self::Value, E> {
        Ok(ScannedValue::String(Cow::Borrowed(value)))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> std::result::Result<Self::Value, E> {
        Ok(ScannedValue::String(Cow::Owned(value.to_owned())))
    }

    fn visit_string<E: de::Error>(self, value: String) -> std::result::Result<Self::Value, E> {
        Ok(ScannedValue::String(Cow::Owned(value)))
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut call_id = None;
        let mut is_first = true;
        while let Some(key) = map.next_key::<MessageKey<'de>>()? {
            if is_first && key.0.as_ref() == RAW_VALUE_KEY {
                return raw_value_map(map).map(ScannedValue::from_value);
            }
            is_first = false;
            if key.0.as_ref() == "call_id" {
                // The last occurrence wins, as `serde_json::Map` does, and only
                // a non-empty string counts, as `nested_call_id` requires.
                call_id = match map.next_value::<ScannedValue<'de>>()? {
                    ScannedValue::String(text) if !text.is_empty() => Some(text),
                    _ => None,
                };
            } else {
                map.next_value::<ValidatedSkip>()?;
            }
        }
        Ok(ScannedValue::Object { call_id })
    }

    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        while seq.next_element::<ValidatedSkip>()?.is_some() {}
        Ok(ScannedValue::Other)
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> std::result::Result<Self::Value, E> {
        Ok(ScannedValue::Other)
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
        Ok(ScannedValue::Other)
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
        Ok(ScannedValue::Other)
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
        Ok(ScannedValue::Other)
    }

    fn visit_unit<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(ScannedValue::Other)
    }
}

/// The string a scanned value holds, borrowed when it carries no escapes.
fn scanned_string<'a>(value: &ScannedValue<'a>) -> Option<Cow<'a, str>> {
    match value {
        ScannedValue::String(text) => Some(text.clone()),
        _ => None,
    }
}

/// The id a field holds when it is a non-empty string.
fn nonempty_string<'a>(value: Option<&ScannedValue<'a>>) -> Option<Cow<'a, str>> {
    let text = scanned_string(value?)?;
    (!text.is_empty()).then_some(text)
}

/// The `call_id` of a nested `function_call_output`/`custom_tool_call_output`.
///
/// Only an object contributes an id, and only a non-empty string `call_id`
/// counts — the same rule `Value::get` plus `push_call_id` applies.
fn nested_call_id<'a>(output: &ScannedValue<'a>) -> Option<Cow<'a, str>> {
    match output {
        ScannedValue::Object {
            call_id: Some(call_id),
        } if !call_id.is_empty() => Some(call_id.clone()),
        _ => None,
    }
}

pub(crate) fn is_tool_result_item(message: &Map<String, Value>) -> bool {
    message.contains_key("tool_call_id")
        || message.get("role").and_then(Value::as_str) == Some("tool")
        || matches!(
            message.get("type").and_then(Value::as_str),
            Some("function_call_output" | "custom_tool_call_output")
        )
        || message.contains_key("function_call_output")
        || message.contains_key("custom_tool_call_output")
}

/// Identify malformed recorded tool-result IDs without consulting live replies.
pub(crate) fn invalid_tool_result_id_field(message: &Map<String, Value>) -> Option<&'static str> {
    let valid = |value: Option<&Value>| {
        value
            .and_then(Value::as_str)
            .is_some_and(|id| !id.is_empty())
    };
    if message.contains_key("tool_call_id") && !valid(message.get("tool_call_id")) {
        return Some("tool_call_id");
    }
    if message.get("role").and_then(Value::as_str) == Some("tool")
        && !message.contains_key("tool_call_id")
        && !message.contains_key("function_call_output")
        && !message.contains_key("custom_tool_call_output")
    {
        return Some("tool_call_id");
    }
    if matches!(
        message.get("type").and_then(Value::as_str),
        Some("function_call_output" | "custom_tool_call_output")
    ) && !valid(message.get("call_id"))
    {
        return Some("call_id");
    }
    for field in ["function_call_output", "custom_tool_call_output"] {
        if let Some(output) = message.get(field)
            && !valid(output.get("call_id"))
        {
            return Some("call_id");
        }
    }
    None
}

/// Derive static admission and result-remapping metadata together at session
/// construction, parsing each authored message array only once.
fn live_turn_tool_metadata(store: &dyn SegmentStore, turn: &Turn) -> Result<(bool, bool)> {
    let has_declared_tools =
        raw_array(store, turn.tools, "tools")?.is_some_and(|tools| !tools.is_empty());
    let has_extra_tools = match turn.extra_body {
        Some(handle) => extra_has_tool_metadata(&raw_value(store, handle, "extra_body")?),
        None => false,
    };
    let messages = raw_array(store, turn.raw_messages, "raw_messages")?.unwrap_or_default();
    let has_results = messages
        .iter()
        .filter_map(Value::as_object)
        .any(is_tool_result_item);
    let has_message_tools = messages.iter().any(|message| {
        message.get("role").and_then(Value::as_str) == Some("tool")
            || message
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|kind| {
                    matches!(
                        kind,
                        "function_call"
                            | "custom_tool_call"
                            | "function_call_output"
                            | "custom_tool_call_output"
                    )
                })
            || [
                "tool_calls",
                "tool_call_id",
                "function_call",
                "function_call_output",
                "custom_tool_call",
                "custom_tool_call_output",
                "call_id",
            ]
            .iter()
            .any(|field| message.get(field).is_some())
    });
    Ok((
        has_declared_tools || has_extra_tools || has_message_tools,
        has_results,
    ))
}

/// Extras are forwarded verbatim and can override typed request fields. Any
/// tool key is therefore disqualifying, regardless of its value's JSON shape.
fn extra_has_tool_metadata(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().any(extra_has_tool_metadata),
        Value::Object(fields) => {
            fields.keys().any(|key| {
                matches!(
                    key.as_str(),
                    "tools"
                        | "tool_choice"
                        | "tool_calls"
                        | "tool_call_id"
                        | "functions"
                        | "function_call"
                        | "function_call_output"
                        | "custom_tool_call"
                        | "custom_tool_call_output"
                        | "call_id"
                )
            }) || fields.get("role").and_then(Value::as_str) == Some("tool")
                || fields
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|kind| {
                        matches!(
                            kind,
                            "function_call"
                                | "custom_tool_call"
                                | "function_call_output"
                                | "custom_tool_call_output"
                        )
                    })
                || fields.values().any(extra_has_tool_metadata)
        }
        _ => false,
    }
}

/// Whether this authored turn must be validated through live formatting instead
/// of a precomputed body plan. Called once while constructing the dataset cache.
pub(crate) fn turn_has_tool_results(store: &dyn SegmentStore, turn: &Turn) -> Result<bool> {
    let Some(handle) = turn.raw_messages else {
        return Ok(false);
    };
    let Value::Array(messages) = raw_value(store, handle, "raw_messages")? else {
        return Err(DatasetError::Validation(
            "raw_messages handle does not contain a JSON array".into(),
        ));
    };
    Ok(messages
        .iter()
        .filter_map(Value::as_object)
        .any(is_tool_result_item))
}

fn raw_value(store: &dyn SegmentStore, handle: Handle, field: &str) -> Result<Value> {
    match store.required_node(handle)?.metadata {
        ContentMetadata::Raw | ContentMetadata::Message { .. } => {}
        payload => {
            return Err(DatasetError::PayloadKind {
                handle,
                expected: "raw or message",
                actual: payload.kind().kind_name(),
            });
        }
    }
    serde_json::from_slice(store.bytes(store.view(handle)?)?)
        .map_err(|error| DatasetError::InvalidWire(format!("{field} handle {handle}: {error}")))
}

fn raw_array(
    store: &dyn SegmentStore,
    handle: Option<Handle>,
    field: &str,
) -> Result<Option<Vec<Value>>> {
    let Some(handle) = handle else {
        return Ok(None);
    };
    match raw_value(store, handle, field)? {
        Value::Array(values) => Ok(Some(values)),
        _ => Err(DatasetError::InvalidWire(format!(
            "{field} handle {handle} must contain a JSON array"
        ))),
    }
}

pub(crate) fn raw_object(
    store: &dyn SegmentStore,
    handle: Option<Handle>,
    field: &str,
) -> Result<Option<Map<String, Value>>> {
    let Some(handle) = handle else {
        return Ok(None);
    };
    #[cfg(any(test, feature = "test-util"))]
    if field == "extra_body" {
        RAW_EXTRA_BODY_DECODES.with(|count| count.set(count.get() + 1));
    }
    match raw_value(store, handle, field)? {
        Value::Object(values) => Ok(Some(values)),
        _ => Err(DatasetError::InvalidWire(format!(
            "{field} handle {handle} must contain a JSON object"
        ))),
    }
}

/// Extract the `generate` field from a raw Turn's `extra_body` handle.
///
/// Returns `Some(false)` when the authored extra_body contains `"generate": false`,
/// signalling a non-inference prewarm turn. Returns `None` when the field is absent
/// or the turn has no extra_body.
pub(crate) fn turn_generate(store: &dyn SegmentStore, turn: &Turn) -> Result<Option<bool>> {
    let Some(handle) = turn.extra_body else {
        return Ok(None);
    };
    let body = raw_object(store, Some(handle), "extra_body")?;
    Ok(body.and_then(|obj| obj.get("generate").and_then(|v| v.as_bool())))
}

/// A per-turn string object (`extra_headers`, `request_parameters`) in
/// authored order. The oracle updates its header and parameter dicts from the
/// turn's ordered objects; a sorted map would reorder them on the wire. `C`
/// carries Python-`dict` update semantics (`HeaderList`, `QueryParams`).
fn raw_string_dict<C>(store: &dyn SegmentStore, handle: Option<Handle>, field: &str) -> Result<C>
where
    C: FromIterator<(String, String)>,
{
    raw_object(store, handle, field)?
        .unwrap_or_default()
        .into_iter()
        .map(|(name, value)| match value {
            Value::String(value) => Ok((name, value)),
            _ => Err(DatasetError::Validation(format!(
                "{field}.{name} must be a string"
            ))),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use aiperf_core::endpoints::{
        ChatEndpoint, EndpointConfig, EndpointRegistry, EndpointType, RawEndpointConfig,
        extract_tool_result_call_ids,
    };
    use aiperf_core::registry::registry_id::RegistryId as EndpointId;
    use bytes::Bytes;
    use smallvec::smallvec;

    use super::*;
    use crate::dataset::model::{ContentGroup, CorrelationId, ModelId};
    use aiperf_core::segment_store::{LayeredSegmentBuilder, LayeredSegmentStore};

    fn model_endpoint() -> ModelEndpoint {
        ModelEndpoint {
            primary_model_name: "default-model".into(),
            endpoint: EndpointConfig {
                endpoint_type: EndpointType::Chat,
                streaming: true,
                use_server_token_count: true,
                ..EndpointConfig::default()
            },
        }
    }

    #[test]
    fn endpoint_registry_rejects_normalized_duplicates() {
        let mut resolver = BuiltinEndpointResolver::default();
        let error = resolver.register("CHAT", ChatEndpoint).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("duplicate endpoint registration")
        );
    }

    #[test]
    fn endpoint_registry_contains_every_native_dialect() {
        let resolver = BuiltinEndpointResolver::default();
        for name in [
            "chat",
            "chat_completions",
            "completions",
            "responses",
            "messages",
            "embeddings",
            "chat_embeddings",
            "nim_embeddings",
            "cohere_rankings",
            "hf_tei_rankings",
            "nim_rankings",
            "huggingface_generate",
            "image_generation",
            "image_edit",
            "video_generation",
            "image_retrieval",
            "solido_rag",
            "raw",
            "template",
        ] {
            assert!(resolver.resolve(Some(name)).is_ok(), "missing {name}");
        }
        assert_eq!(
            resolver
                .resolve_type(EndpointType::Messages)
                .unwrap()
                .descriptor()
                .id,
            "messages"
        );
    }

    fn message(
        pool: &mut LayeredSegmentBuilder,
        _parent: Option<Handle>,
        role: &str,
        text: &str,
    ) -> Handle {
        pool.intern_message(
            role,
            Bytes::from(
                serde_json::to_vec(&serde_json::json!({
                    "role": role,
                    "content": text
                }))
                .unwrap(),
            ),
            vec![text.len() as u32],
        )
        .unwrap()
    }

    #[test]
    fn preparation_wire_shares_sealed_chunks_and_copies_only_open_node_bytes() {
        let mut store = LayeredSegmentBuilder::new();
        let authored = b" \t{\"input\":\"exact\"}\n";
        let handle = store.intern_raw(authored).unwrap();
        let view = store.view(handle).unwrap();
        let copied = preparation_wire(&store, handle).unwrap();
        assert_eq!(copied.as_ref(), authored);
        assert_ne!(copied.as_ptr(), store.bytes(view).unwrap().as_ptr());
        store.intern_raw(vec![b'x'; 1024 * 1024 + 1]).unwrap();
        assert_eq!(copied.as_ref(), authored);
        assert!(preparation_wire(&store, Handle::from_parts(999, 0)).is_err());
        let media = store.intern_media(MediaKind::Image, b"image").unwrap();
        assert!(preparation_wire(&store, media).is_err());
        let store = store.freeze().unwrap();
        let shared = preparation_wire(&store, handle).unwrap();
        assert_eq!(shared.as_ref(), authored);
        assert_eq!(shared.as_ptr(), store.bytes(view).unwrap().as_ptr());
        assert!(preparation_wire(&store, media).is_err());
        drop(store);
        assert_eq!(shared.as_ref(), authored);
        assert_eq!(copied.as_ref(), authored);
    }

    fn dataset(
        mode: ConversationContextMode,
        turns: Vec<Turn>,
        store: Arc<LayeredSegmentStore>,
    ) -> Arc<Dataset> {
        dataset_with_programs(
            mode,
            turns,
            store,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
        )
    }

    fn dataset_with_programs(
        mode: ConversationContextMode,
        turns: Vec<Turn>,
        store: Arc<LayeredSegmentStore>,
        programs: Arc<aiperf_core::segment_store::program::ProgramArena>,
    ) -> Arc<Dataset> {
        let mut conversation = Conversation::new("session");
        conversation.turns = turns;
        conversation.context_mode = Some(mode);
        conversation.accuracy = Some(AccuracyAssociation {
            correlation_id: CorrelationId::from("corr"),
            task: "task".into(),
        });
        Arc::new(
            Dataset::new(
                vec![conversation],
                store,
                programs,
                "sequential",
                ConversationContextMode::DeltasWithoutResponses,
            )
            .unwrap(),
        )
    }

    #[test]
    fn responses_reset_replay_refuses_chaining_before_dispatch() {
        let mut pool = LayeredSegmentBuilder::new();
        let raw = pool.intern_raw(Bytes::from_static(b"[]")).unwrap();
        let data = dataset(
            ConversationContextMode::DeltasWithoutResponses,
            vec![Turn {
                raw_messages: Some(raw),
                reset_context: true,
                input_tokens: Some(0),
                ..Turn::default()
            }],
            Arc::new(pool.freeze().unwrap()),
        );
        let endpoint = prepare_endpoint("responses");
        assert!(
            data.validate_for_endpoint(endpoint.descriptor())
                .unwrap_err()
                .to_string()
                .contains("previous_response_id")
        );
        let mut session = ConversationSession::new(data, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        let error = session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                "m",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap_err();
        assert!(
            error.to_string().contains("including echoed store"),
            "{error}"
        );
    }

    #[test]
    fn reset_markers_reject_non_message_and_live_or_snapshot_contexts() {
        let mut pool = LayeredSegmentBuilder::new();
        let raw = pool.intern_raw(Bytes::from_static(b"[]")).unwrap();
        let store = Arc::new(pool.freeze().unwrap());
        for (mode, live, has_messages) in [
            (
                ConversationContextMode::MessageArrayWithResponses,
                false,
                true,
            ),
            (
                ConversationContextMode::MessageArrayWithoutResponses,
                false,
                true,
            ),
            (ConversationContextMode::DeltasWithoutResponses, true, true),
            (
                ConversationContextMode::DeltasWithoutResponses,
                false,
                false,
            ),
        ] {
            let mut conversation = Conversation::new("invalid-reset");
            conversation.has_live_delta_rows = live;
            conversation.turns.push(Turn {
                reset_context: true,
                raw_messages: has_messages.then_some(raw),
                ..Turn::default()
            });
            let error = Dataset::new(
                vec![conversation],
                store.clone(),
                Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                "sequential",
                mode,
            )
            .unwrap_err();
            assert!(error.to_string().contains("reset_context"), "{error}");
        }
    }

    #[test]
    fn reset_preserves_anthropic_system_and_tools_until_replaced() {
        for cached in [false, true] {
            let mut pool = LayeredSegmentBuilder::new();
            let system_a = serde_json::json!([{"type":"text","text":"system A","cache_control":{"type":"ephemeral"}}]);
            let system_b = serde_json::json!([{"type":"text","text":"system B"}]);
            let tools = serde_json::json!([{"name":"tool A","input_schema":{"type":"object"}}]);
            let systems = [&system_a, &system_b].map(|value| {
                pool.intern_raw(Bytes::from(serde_json::to_vec(value).unwrap()))
                    .unwrap()
            });
            let tools_handle = pool
                .intern_raw(Bytes::from(serde_json::to_vec(&tools).unwrap()))
                .unwrap();
            let turns = ["alpha", "RESET", "omega"]
                .into_iter()
                .enumerate()
                .map(|(index, text)| Turn {
                    raw_messages: Some(
                        pool.intern_raw(Bytes::from(
                            serde_json::to_vec(
                                &serde_json::json!([{"role":"user","content":text}]),
                            )
                            .unwrap(),
                        ))
                        .unwrap(),
                    ),
                    raw_system: match index {
                        0 => Some(systems[0]),
                        2 => Some(systems[1]),
                        _ => None,
                    },
                    tools: (index == 0).then_some(tools_handle),
                    reset_context: index == 1,
                    input_tokens: Some(1),
                    ..Turn::default()
                })
                .collect();
            let endpoint = prepare_endpoint("messages");
            let mut data = single_conversation_dataset(
                ConversationContextMode::DeltasWithResponses,
                turns,
                Arc::new(pool.freeze().unwrap()),
            );
            if cached {
                data.lower_programs(endpoint.as_ref(), "m").unwrap();
            }
            let mut session =
                ConversationSession::new(Arc::new(data), SessionId::from("session")).unwrap();
            for index in 0..3 {
                session.advance_to(index).unwrap();
                let request = session
                    .materialize_prepared(
                        &EndpointRequestMaterializer,
                        endpoint.as_ref(),
                        "m",
                        CreditPhase::Profiling,
                        &Overrides::new(),
                        None,
                    )
                    .unwrap();
                let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
                assert_eq!(
                    body["system"],
                    if index == 2 { &system_b } else { &system_a }.clone()
                );
                assert_eq!(body["tools"], tools);
                if index > 0 {
                    assert!(!body["messages"].to_string().contains("alpha"));
                }
            }
        }
    }

    #[test]
    fn reset_delta_windows_keep_wire_caches_tokens_tools_and_images_aligned() {
        for mode in [
            ConversationContextMode::DeltasWithoutResponses,
            ConversationContextMode::DeltasWithResponses,
        ] {
            for cached in [false, true] {
                let mut pool = LayeredSegmentBuilder::new();
                let rows = [
                    serde_json::json!([{"role":"user","content":[{"type":"text","text":"alpha"},{"type":"image_url","image_url":{"url":"https://example.test/image"}}]}]),
                    serde_json::json!([]),
                    serde_json::json!([{"role":"user","content":"omega"}]),
                    serde_json::json!([{"role":"user","content":"RESET"}]),
                    serde_json::json!([{"role":"user","content":"tail"}]),
                ];
                let tools = pool.intern_raw(Bytes::from_static(b"[]")).unwrap();
                let turns = rows
                    .iter()
                    .enumerate()
                    .map(|(index, row)| Turn {
                        raw_messages: Some(
                            pool.intern_raw(Bytes::from(serde_json::to_vec(row).unwrap()))
                                .unwrap(),
                        ),
                        reset_context: matches!(index, 1 | 3),
                        input_tokens: Some([2, 0, 2, 3, 1][index]),
                        tools: (index == 0).then_some(tools),
                        tool_tokens: if index == 0 { 7 } else { 0 },
                        ..Turn::default()
                    })
                    .collect();
                let endpoint = prepare_endpoint("chat");
                let mut data =
                    single_conversation_dataset(mode, turns, Arc::new(pool.freeze().unwrap()));
                if cached {
                    data.lower_programs(endpoint.as_ref(), "m").unwrap();
                    for index in 0..5 {
                        let plan = data
                            .request_program(&SessionId::from("session"), index)
                            .map(|(request, _)| request.plan);
                        match (mode, index, plan) {
                            (
                                _,
                                0,
                                Some(aiperf_core::segment_store::program::RequestPlan::Program {
                                    ..
                                }),
                            )
                            | (
                                ConversationContextMode::DeltasWithResponses,
                                1..=4,
                                Some(aiperf_core::segment_store::program::RequestPlan::Envelope {
                                    ..
                                }),
                            )
                            | (ConversationContextMode::DeltasWithoutResponses, 1..=4, None) => {}
                            _ => panic!(
                                "unexpected reset preparation: mode={mode:?} index={index} plan={plan:?}"
                            ),
                        }
                        // The empty root stops this prefix compiler. Static rows
                        // use complete envelopes; live continuations retain the
                        // structural path so the reply can select the first role.
                    }
                }
                let mut session =
                    ConversationSession::new(Arc::new(data), SessionId::from("session")).unwrap();
                let captures = mode == ConversationContextMode::DeltasWithoutResponses;
                let mut pinned = Vec::new();
                let mut retired_bindings = Vec::new();
                for index in 0..5 {
                    session.advance_to(index).unwrap();
                    let request = session
                        .materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint.as_ref(),
                            "m",
                            CreditPhase::Profiling,
                            &Overrides::new(),
                            None,
                        )
                        .unwrap();
                    let body: Value =
                        serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
                    let messages = body["messages"].as_array().unwrap();
                    assert_eq!(
                        messages.len(),
                        if captures {
                            [1, 0, 2, 1, 3][index]
                        } else {
                            [1, 0, 1, 1, 2][index]
                        },
                        "mode={mode:?} cached={cached} index={index}: {body}"
                    );
                    assert_eq!(
                        request.input_tokens,
                        Some(if captures {
                            [9, 7, 19, 10, 21][index]
                        } else {
                            [9, 7, 9, 10, 11][index]
                        })
                    );
                    let extracted = endpoint.extract_payload_inputs(&body);
                    // Chat's extractor declines an empty messages array. That
                    // exact wire shape still proves zero images independently.
                    assert_eq!(extracted.owns_image_count, !messages.is_empty());
                    assert_eq!(extracted.image_count, if index == 0 { 1 } else { 0 });
                    if let Some(known) = request.image_count {
                        assert_eq!(known, extracted.image_count);
                    }
                    if index > 0 {
                        assert_eq!(body["tools"], serde_json::json!([]));
                        assert!(!body.to_string().contains("alpha"));
                    }
                    let snapshot = session.pin_context().unwrap();
                    retired_bindings.push(Arc::downgrade(&snapshot.session.reply_context));
                    pinned.push((snapshot, request));
                    // Old bodies remain transport-owned while this request selects
                    // another root; old request bindings remain replayable as well.
                    for (snapshot, original) in &pinned {
                        let replay = snapshot
                            .materialize_prepared(
                                &EndpointRequestMaterializer,
                                endpoint.as_ref(),
                                "m",
                                CreditPhase::Profiling,
                                &Overrides::new(),
                                None,
                            )
                            .unwrap();
                        assert_eq!(
                            replay.body.to_wire().unwrap(),
                            original.body.to_wire().unwrap()
                        );
                        assert_eq!(replay.input_tokens, original.input_tokens);
                        assert_eq!(replay.image_count, original.image_count);
                    }
                    if captures {
                        session.capture_response(EndpointTurn {
                            lowered: Some(smallvec![Bytes::from(serde_json::to_vec(&serde_json::json!({"role":"assistant","content":format!("reply {index}")})).unwrap())]),
                            ..EndpointTurn::default()
                        }, 10, if index == 0 { None } else { Some(0) }).unwrap();
                    }
                }
                drop(session);
                assert!(
                    retired_bindings
                        .iter()
                        .all(|owner| owner.upgrade().is_some())
                );
                for (snapshot, original) in &pinned {
                    let replay = snapshot
                        .materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint.as_ref(),
                            "m",
                            CreditPhase::Profiling,
                            &Overrides::new(),
                            None,
                        )
                        .unwrap();
                    assert_eq!(
                        replay.body.to_wire().unwrap(),
                        original.body.to_wire().unwrap()
                    );
                }
                drop(pinned);
                assert!(
                    retired_bindings
                        .iter()
                        .all(|owner| owner.upgrade().is_none())
                );
            }
        }
    }

    #[test]
    fn compiled_context_roots_pin_branch_bindings_and_reclaim_superseded_owners() {
        let mut pool = LayeredSegmentBuilder::new();
        let turns = ["first", "second", "replacement", "tail"]
            .into_iter()
            .enumerate()
            .map(|(index, text)| Turn {
                raw_messages: Some(
                    pool.intern_raw(Bytes::from(
                        serde_json::to_vec(&serde_json::json!([{"role":"user","content":text}]))
                            .unwrap(),
                    ))
                    .unwrap(),
                ),
                reset_context: index == 2,
                input_tokens: Some(1),
                ..Turn::default()
            })
            .collect();
        let endpoint = prepare_endpoint("chat");
        let mut data = single_conversation_dataset(
            ConversationContextMode::DeltasWithoutResponses,
            turns,
            Arc::new(pool.freeze().unwrap()),
        );
        data.lower_programs(endpoint.as_ref(), "m").unwrap();
        let mut session =
            ConversationSession::new(Arc::new(data), SessionId::from("session")).unwrap();
        assert!(session.pin_context().is_err());
        session.advance_to(0).unwrap();
        let ContextRoot::Compiled(first) = session.reply_context.root else {
            panic!("prepared root must retain a compiled program identity");
        };
        session
            .capture_response(
                EndpointTurn {
                    lowered: Some(smallvec![Bytes::from_static(
                        b"{\"role\":\"assistant\",\"content\":\"first reply\"}"
                    )]),
                    ..EndpointTurn::default()
                },
                2,
                Some(0),
            )
            .unwrap();
        session.advance_to(1).unwrap();
        assert_eq!(session.reply_context.root, ContextRoot::Compiled(first));
        let snapshot = session.pin_context().unwrap();
        let old_owner = Arc::downgrade(&session.reply_context);
        let render = |snapshot: &ConversationContextSnapshot| {
            snapshot
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    "m",
                    CreditPhase::Profiling,
                    &Overrides::new(),
                    None,
                )
                .unwrap()
        };
        let in_flight = render(&snapshot);
        let original = in_flight.body.to_wire().unwrap();
        session
            .capture_response(
                EndpointTurn {
                    lowered: Some(smallvec![Bytes::from_static(
                        b"{\"role\":\"assistant\",\"content\":\"second reply\"}"
                    )]),
                    ..EndpointTurn::default()
                },
                3,
                Some(0),
            )
            .unwrap();
        assert_eq!(snapshot.session.reply_context.replies.len(), 1);
        assert_eq!(session.reply_context.replies.len(), 2);
        session.advance_to(2).unwrap();
        let ContextRoot::Compiled(replacement) = session.reply_context.root else {
            panic!("replacement must select a compiled root");
        };
        assert_ne!(replacement.root(), first.root());
        assert_eq!(replacement.first_turn(), 2);
        assert!(session.reply_context.replies.is_empty());
        let replacement = session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                "m",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap();
        let value: Value = serde_json::from_slice(&replacement.body.to_wire().unwrap()).unwrap();
        assert_eq!(
            value["messages"],
            serde_json::json!([{"role":"user","content":"replacement"}])
        );
        assert_eq!(render(&snapshot).body.to_wire().unwrap(), original);
        assert_eq!(in_flight.body.to_wire().unwrap(), original);
        drop(snapshot);
        assert!(old_owner.upgrade().is_none());
        // The transport body owns its bytes independently of live-binding owners.
        assert_eq!(in_flight.body.to_wire().unwrap(), original);
    }

    #[test]
    fn cumulative_token_session_counts_authored_and_captured_ids() {
        let mut pool = LayeredSegmentBuilder::new();
        let first = pool.intern_token_ids([1_u32, 2]).unwrap();
        let second = pool.intern_token_ids([3_u32]).unwrap();
        let store = Arc::new(pool.freeze().unwrap());
        let data = dataset(
            ConversationContextMode::DeltasWithoutResponses,
            vec![
                Turn {
                    body: Turn::dispatch_body(None, Some(first), &[]),
                    input_tokens: Some(2),
                    ..Turn::default()
                },
                Turn {
                    body: Turn::dispatch_body(None, Some(second), &[]),
                    input_tokens: Some(1),
                    ..Turn::default()
                },
            ],
            store.clone(),
        );
        let data = Arc::new(Arc::try_unwrap(data).unwrap().with_token_context_policy(
            aiperf_core::endpoints::TokenContextPolicy::CumulativeCaptured,
        ));
        let mut session = ConversationSession::new(data, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        session
            .capture_response(
                EndpointTurn {
                    role: Some("assistant".into()),
                    raw_token_ids: Some(vec![8, 9]),
                    ..EndpointTurn::default()
                },
                2,
                Some(0),
            )
            .unwrap();
        session.advance_to(1).unwrap();

        assert_eq!(session.request_tokens(store.as_ref()).unwrap(), Some(5));
    }

    #[test]
    fn raw_payload_is_byte_exact_and_explicit_overrides_are_tail_spliced() {
        let mut pool = LayeredSegmentBuilder::new();
        let wire = Bytes::from_static(b"{ \"messages\" : [ ], \"model\":\"authored\" }\n");
        let raw = pool.intern_raw(wire.clone()).unwrap();
        let data = dataset(
            ConversationContextMode::MessageArrayWithResponses,
            vec![Turn {
                body: Turn::dispatch_body(Some(raw), None, &[]),
                model: Some(ModelId::from("metadata-only")),
                input_tokens: Some(7),
                ..Turn::default()
            }],
            Arc::new(pool.freeze().unwrap()),
        );
        let mut session = ConversationSession::new(data, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        let exact = session
            .materialize(
                &EndpointRequestMaterializer,
                &ChatEndpoint,
                &model_endpoint(),
                CreditPhase::Profiling,
                &Overrides::new(),
            )
            .unwrap();
        assert_eq!(exact.body.to_wire().unwrap(), wire);
        assert_eq!(exact.input_tokens, Some(7));

        let mut overrides = Overrides::new();
        overrides.set_stream(true);
        let spliced = session
            .materialize(
                &EndpointRequestMaterializer,
                &ChatEndpoint,
                &model_endpoint(),
                CreditPhase::Profiling,
                &overrides,
            )
            .unwrap();
        assert_eq!(
            spliced.body.to_wire().unwrap(),
            b"{ \"messages\" : [ ], \"model\":\"authored\" ,\"stream\":true}\n"[..]
        );
    }

    #[test]
    fn media_suffixing_never_rewrites_raw_payload_bytes() {
        let mut pool = LayeredSegmentBuilder::new();
        let wire = Bytes::from_static(
            b"{ \"messages\" : [ {\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"uuid\":\"raw\"}]} ] }\n",
        );
        let raw = pool.intern_raw(wire.clone()).unwrap();
        let data = dataset(
            ConversationContextMode::MessageArrayWithResponses,
            vec![Turn {
                body: Turn::dispatch_body(Some(raw), None, &[]),
                model: Some(ModelId::from("metadata-only")),
                ..Turn::default()
            }],
            Arc::new(pool.freeze().unwrap()),
        );
        let mut session = ConversationSession::new(data, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        session.cache_bust_media_digest = Some("abc123".into());
        let endpoint = prepared_chat();
        let exact = session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                "primary-model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap();
        assert_eq!(exact.body.to_wire().unwrap(), wire);
    }

    #[test]
    fn resolve_turn_preserves_explicit_empty_raw_messages() {
        let mut pool = LayeredSegmentBuilder::new();
        let raw = pool.intern_raw(Bytes::from_static(b"[]")).unwrap();
        let turn = Turn {
            raw_messages: Some(raw),
            ..Turn::default()
        };
        let store = pool.freeze().unwrap();

        let resolved = resolve_turn(&store, &turn).unwrap();

        assert_eq!(resolved.raw_messages, Some(Vec::new()));
    }

    #[test]
    fn trace_identity_counts_only_explicit_first_turn_media() {
        let mut pool = LayeredSegmentBuilder::new();
        let text = pool.intern_text("user", b"prompt", 1).unwrap();
        let image = pool
            .intern_media(MediaKind::Image, b"http://example/image.png")
            .unwrap();
        let audio = pool.intern_media(MediaKind::Audio, b"audio").unwrap();
        let raw = pool
            .intern_raw(Bytes::from_static(
                br#"[{"role":"user","content":"opaque"}]"#,
            ))
            .unwrap();
        let lowered = pool
            .intern_message(
                "user",
                Bytes::from_static(br#"{"role":"user","content":"opaque"}"#),
                &[] as &[u32],
            )
            .unwrap();
        let tokens = pool.intern_token_ids([1_u32, 2]).unwrap();
        let store = pool.freeze().unwrap();
        let mut composed = content_turn(text, Some(image));
        composed
            .content
            .iter_mut()
            .find(|group| group.kind == MediaKind::Image)
            .unwrap()
            .handles
            .push(image);
        composed.content.push(ContentGroup {
            kind: MediaKind::Audio,
            name: "".into(),
            handles: smallvec![audio],
            uuids: smallvec![],
            intentional_empty: false,
        });
        assert_eq!(trace_identity_image_count(&composed, 0, &store), Some(2));
        assert_eq!(trace_identity_image_count(&composed, 1, &store), None);
        assert_eq!(
            trace_identity_image_count(&Turn::default(), 0, &store),
            Some(0)
        );
        let token_native = Turn {
            body: Turn::dispatch_body(None, Some(tokens), &[]),
            ..Turn::default()
        };
        assert_eq!(
            trace_identity_image_count(&token_native, 0, &store),
            Some(0)
        );
        for opaque in [
            Turn {
                raw_messages: Some(raw),
                ..composed.clone()
            },
            Turn {
                body: Turn::dispatch_body(Some(raw), None, &[]),
                ..composed.clone()
            },
            Turn {
                body: smallvec![lowered],
                body_is_lowered: true,
                ..composed.clone()
            },
            Turn {
                body: smallvec![lowered],
                ..composed
            },
        ] {
            assert_eq!(trace_identity_image_count(&opaque, 0, &store), None);
        }
    }

    #[test]
    fn trace_hash_materializer_skips_wire_body_but_preserves_dispatch_metadata() {
        let mut pool = LayeredSegmentBuilder::new();
        let hashes = pool.intern_trace_hash_ids([11_i64, 12], 128).unwrap();
        let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
        let hashes = programs
            .node(
                None,
                &[aiperf_core::segment_store::program::PromptItem::TraceHashIds(hashes)],
                0,
                0,
                &pool,
            )
            .unwrap();
        let data = dataset_with_programs(
            ConversationContextMode::DeltasWithResponses,
            vec![Turn {
                model: Some(ModelId::from("trace-model")),
                max_tokens: Some(9),
                streaming: Some(true),
                input_tokens: Some(17),
                trace_hash_ids: Some(hashes),
                ..Turn::default()
            }],
            Arc::new(pool.freeze().unwrap()),
            programs.finish(),
        );
        let mut session = ConversationSession::new(data, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();

        let request = session
            .materialize(
                &TraceHashAwareRequestMaterializer,
                &ChatEndpoint,
                &model_endpoint(),
                CreditPhase::Profiling,
                &Overrides::new(),
            )
            .unwrap();

        assert!(request.body.to_wire().unwrap().is_empty());
        assert_eq!(request.model, "trace-model");
        assert_eq!(request.max_tokens, Some(9));
        assert!(request.streaming);
        assert_eq!(request.input_tokens, Some(17));
        assert_eq!(request.image_count, Some(0));
        assert_eq!(
            request.endpoint_path.as_deref(),
            Some("/v1/chat/completions")
        );
        let prepared = prepare_endpoint("chat");
        let prepared_request = session
            .materialize_prepared(
                &TraceHashAwareRequestMaterializer,
                prepared.as_ref(),
                "default-model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap();
        assert!(prepared_request.body.to_wire().unwrap().is_empty());
        assert_eq!(prepared_request.image_count, Some(0));
        assert_eq!(prepared_request.input_tokens, request.input_tokens);
    }

    #[test]
    fn seek_to_jump_resume_equals_sequential_advance_for_message_array_responses() {
        // A recorded MessageArrayWithResponses conversation carries the full context
        // for each turn inside that turn's own message array (turn k embeds turns
        // 0..=k). Jump-resuming to turn k with `seek_to` must therefore reconstruct
        // byte-identical context to sequentially advancing 0 -> ... -> k.
        let build_data = || {
            let mut pool = LayeredSegmentBuilder::new();
            let q0 = message(&mut pool, None, "user", "q0");
            let a0 = message(&mut pool, Some(q0), "assistant", "a0");
            let q1 = message(&mut pool, Some(a0), "user", "q1");
            dataset(
                ConversationContextMode::MessageArrayWithResponses,
                vec![
                    Turn {
                        body: smallvec![q0],
                        input_tokens: Some(2),
                        max_tokens: Some(4),
                        ..Turn::default()
                    },
                    Turn {
                        body: smallvec![q0, a0, q1],
                        input_tokens: Some(5),
                        max_tokens: Some(4),
                        ..Turn::default()
                    },
                ],
                Arc::new(pool.freeze().unwrap()),
            )
        };

        // Sequential oracle: advance 0 -> 1 (no captured live reply is needed for a
        // with-responses mode) and materialize turn 1.
        let mut seq = ConversationSession::new(build_data(), SessionId::from("session")).unwrap();
        seq.advance_to(0).unwrap();
        seq.advance_to(1).unwrap();
        let seq_turn1 = seq
            .materialize(
                &EndpointRequestMaterializer,
                &ChatEndpoint,
                &model_endpoint(),
                CreditPhase::Profiling,
                &Overrides::new(),
            )
            .unwrap();

        // Jump-resume: a fresh session seeks straight to turn 1.
        let mut jump = ConversationSession::new(build_data(), SessionId::from("session")).unwrap();
        jump.seek_to(1).unwrap();
        let jump_turn1 = jump
            .materialize(
                &EndpointRequestMaterializer,
                &ChatEndpoint,
                &model_endpoint(),
                CreditPhase::Profiling,
                &Overrides::new(),
            )
            .unwrap();

        assert_eq!(jump_turn1.turn_index, 1);
        assert_eq!(
            jump_turn1.body, seq_turn1.body,
            "jump-resume to turn 1 is byte-identical to sequential advance to turn 1"
        );
        assert_eq!(jump_turn1.input_tokens, seq_turn1.input_tokens);

        // The reconstructed context contains the recorded prior turns 0..=1.
        let body: Value = serde_json::from_slice(&jump_turn1.body.to_wire().unwrap()).unwrap();
        let messages = body["messages"].to_string();
        assert!(
            messages.contains("q0"),
            "context carries turn 0: {messages}"
        );
        assert!(
            messages.contains("a0"),
            "context carries reply 0: {messages}"
        );
        assert!(
            messages.contains("q1"),
            "context carries turn 1: {messages}"
        );
        assert_eq!(body["messages"].as_array().unwrap().len(), 3);

        // seek_to(0) is identical to advance_to(0): the sequential contract is intact.
        let mut seek0 = ConversationSession::new(build_data(), SessionId::from("session")).unwrap();
        seek0.seek_to(0).unwrap();
        let mut adv0 = ConversationSession::new(build_data(), SessionId::from("session")).unwrap();
        adv0.advance_to(0).unwrap();
        let ov = Overrides::new();
        let seek0_body = seek0
            .materialize(
                &EndpointRequestMaterializer,
                &ChatEndpoint,
                &model_endpoint(),
                CreditPhase::Profiling,
                &ov,
            )
            .unwrap()
            .body;
        let adv0_body = adv0
            .materialize(
                &EndpointRequestMaterializer,
                &ChatEndpoint,
                &model_endpoint(),
                CreditPhase::Profiling,
                &ov,
            )
            .unwrap()
            .body;
        assert_eq!(seek0_body, adv0_body);
    }

    #[test]
    fn seek_to_rejects_jump_for_capture_dependent_context_modes() {
        // A without-responses mode reconstructs context from live captured replies,
        // which a jump cannot supply; seeking past turn 0 must fail closed rather than
        // silently drop the missing prior responses.
        let mut pool = LayeredSegmentBuilder::new();
        let q0 = message(&mut pool, None, "user", "q0");
        let q1 = message(&mut pool, Some(q0), "user", "q1");
        let data = dataset(
            ConversationContextMode::DeltasWithoutResponses,
            vec![
                Turn {
                    body: smallvec![q0],
                    input_tokens: Some(2),
                    ..Turn::default()
                },
                Turn {
                    body: smallvec![q1],
                    input_tokens: Some(3),
                    ..Turn::default()
                },
            ],
            Arc::new(pool.freeze().unwrap()),
        );
        let mut session = ConversationSession::new(data, SessionId::from("session")).unwrap();
        let error = session.seek_to(1).unwrap_err().to_string();
        assert!(
            error.contains("jump-resume"),
            "expected a jump-resume rejection, got: {error}"
        );
        // Seeking to turn 0 is still allowed for every mode.
        session.seek_to(0).unwrap();
    }

    #[test]
    fn raw_token_materializer_skips_endpoint_json_for_simulators() {
        let mut pool = LayeredSegmentBuilder::new();
        let raw_token_ids = pool.intern_token_ids([11_u32, 22, 33]).unwrap();
        let data = dataset(
            ConversationContextMode::MessageArrayWithResponses,
            vec![Turn {
                model: Some(ModelId::from("token-model")),
                max_tokens: Some(9),
                input_tokens: Some(3),
                body: Turn::dispatch_body(None, Some(raw_token_ids), &[]),
                ..Turn::default()
            }],
            Arc::new(pool.freeze().unwrap()),
        );
        let registry = EndpointRegistry::builtin().unwrap();
        let endpoint = registry
            .prepare(
                &EndpointId::new("vllm_generate").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        data.validate_for_endpoint(endpoint.descriptor()).unwrap();
        let mut session = ConversationSession::new(data, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();

        let request = session
            .materialize_prepared(
                &TraceHashAwareRequestMaterializer,
                endpoint.as_ref(),
                "default-model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap();

        assert!(request.body.to_wire().unwrap().is_empty());
        assert_eq!(request.raw_token_ids, Some(raw_token_ids));
        assert_eq!(request.model, "token-model");
        assert_eq!(request.max_tokens, Some(9));
        assert!(!request.streaming);
        assert_eq!(request.input_tokens, Some(3));
        assert_eq!(request.image_count, Some(0));
        assert_eq!(
            request.endpoint_path.as_deref(),
            Some("/inference/v1/generate")
        );
    }

    #[test]
    fn token_ids_inside_an_ordinary_raw_body_do_not_select_native_dispatch() {
        let mut pool = LayeredSegmentBuilder::new();
        let wire = Bytes::from_static(br#"{"messages":[],"token_ids":[11,22,33]}"#);
        let raw_payload = pool.intern_raw(wire.clone()).unwrap();
        let raw_token_ids = pool.intern_token_ids([11_u32, 22, 33]).unwrap();
        let data = dataset(
            ConversationContextMode::MessageArrayWithResponses,
            vec![Turn {
                input_tokens: Some(3),
                body: Turn::dispatch_body(Some(raw_payload), Some(raw_token_ids), &[]),
                ..Turn::default()
            }],
            Arc::new(pool.freeze().unwrap()),
        );
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &EndpointId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let mut session = ConversationSession::new(data, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();

        let request = session
            .materialize_prepared(
                &TraceHashAwareRequestMaterializer,
                endpoint.as_ref(),
                "default-model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap();

        assert_eq!(request.body.to_wire().unwrap(), wire);
        assert_eq!(request.raw_token_ids, None);
        assert_eq!(request.input_tokens, Some(3));
    }

    #[test]
    fn prepared_materializer_uses_the_bound_open_endpoint_directly() {
        let mut pool = LayeredSegmentBuilder::new();
        let text = pool
            .intern_text(
                String::from("user"),
                Bytes::from_static(b"hello"),
                u32::try_from(vec![1, 2].len()).unwrap(),
            )
            .unwrap();
        let data = dataset(
            ConversationContextMode::DeltasWithResponses,
            vec![Turn {
                role: Some(String::from("user")),
                content: smallvec![ContentGroup {
                    kind: MediaKind::Text,
                    name: "".into(),
                    handles: smallvec![text],
                    uuids: smallvec![],
                    intentional_empty: false,
                }],
                input_tokens: Some(2),
                max_tokens: Some(7),
                ..Turn::default()
            }],
            Arc::new(pool.freeze().unwrap()),
        );
        let registry = EndpointRegistry::builtin().unwrap();
        let endpoint = registry
            .prepare(
                &EndpointId::new("chat").unwrap(),
                RawEndpointConfig {
                    streaming: true,
                    use_server_token_count: true,
                    headers: aiperf_core::model::exchange::headers::HeaderList::from([(
                        "x-profile",
                        "bound",
                    )]),
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let mut session = ConversationSession::new(data, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();

        let request = session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                "direct-model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap();

        let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
        assert_eq!(body["model"], "direct-model");
        assert_eq!(body["messages"][0]["content"], "hello");
        assert_eq!(body["max_completion_tokens"], 7);
        assert_eq!(body["stream"], true);
        assert_eq!(request.headers["x-profile"], "bound");
        assert_eq!(
            request.endpoint_path.as_deref(),
            Some("/v1/chat/completions")
        );
    }

    #[test]
    fn deltas_without_responses_interleaves_live_assistant_and_accounts_tokens() {
        let mut pool = LayeredSegmentBuilder::new();
        let q0 = message(&mut pool, None, "user", "q0");
        let q1 = message(&mut pool, Some(q0), "user", "q1");
        let data = dataset(
            ConversationContextMode::DeltasWithoutResponses,
            vec![
                Turn {
                    body: smallvec![q0],
                    input_tokens: Some(2),
                    max_tokens: Some(4),
                    ..Turn::default()
                },
                Turn {
                    body: smallvec![q1],
                    input_tokens: Some(3),
                    max_tokens: Some(5),
                    audio_duration_seconds: Some(2.5),
                    ..Turn::default()
                },
            ],
            Arc::new(pool.freeze().unwrap()),
        );
        let mut session = ConversationSession::new(data, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        session
            .capture_response(
                EndpointTurn {
                    role: Some("assistant".into()),
                    texts: vec![Media::new(vec!["a0".into()])],
                    ..EndpointTurn::default()
                },
                11,
                Some(0),
            )
            .unwrap();
        session.advance_to(1).unwrap();
        let request = session
            .materialize(
                &EndpointRequestMaterializer,
                &ChatEndpoint,
                &model_endpoint(),
                CreditPhase::Profiling,
                &Overrides::new(),
            )
            .unwrap();
        let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
        assert_eq!(body["messages"][0]["content"], "q0");
        assert_eq!(body["messages"][1]["content"], "a0");
        assert_eq!(body["messages"][2]["content"], "q1");
        assert_eq!(request.input_tokens, Some(16));
        assert_eq!(request.max_tokens, Some(5));
        assert_eq!(request.audio_duration_seconds, Some(2.5));
        assert_eq!(request.accuracy.unwrap().correlation_id.as_str(), "corr");
    }

    #[test]
    fn message_array_without_responses_prefix_diffs_and_interleaves() {
        let mut pool = LayeredSegmentBuilder::new();
        let q0 = message(&mut pool, None, "user", "q0");
        let q1 = message(&mut pool, Some(q0), "user", "q1");
        let data = dataset(
            ConversationContextMode::MessageArrayWithoutResponses,
            vec![
                Turn {
                    body: smallvec![q0],
                    input_tokens: Some(2),
                    ..Turn::default()
                },
                Turn {
                    body: smallvec![q0, q1],
                    input_tokens: Some(5),
                    ..Turn::default()
                },
            ],
            Arc::new(pool.freeze().unwrap()),
        );
        let mut session = ConversationSession::new(data, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        session
            .capture_response(
                EndpointTurn {
                    role: Some("assistant".into()),
                    texts: vec![Media::new(vec!["a0".into()])],
                    ..EndpointTurn::default()
                },
                7,
                Some(0),
            )
            .unwrap();
        session.advance_to(1).unwrap();
        let request = session
            .materialize(
                &EndpointRequestMaterializer,
                &ChatEndpoint,
                &model_endpoint(),
                CreditPhase::Profiling,
                &Overrides::new(),
            )
            .unwrap();
        let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
        assert_eq!(body["messages"].as_array().unwrap().len(), 3);
        assert_eq!(body["messages"][0]["content"], "q0");
        assert_eq!(body["messages"][1]["content"], "a0");
        assert_eq!(body["messages"][2]["content"], "q1");
        assert_eq!(request.input_tokens, Some(12));
    }

    #[test]
    fn structured_content_headers_and_parameters_are_resolved_from_handles() {
        let mut pool = LayeredSegmentBuilder::new();
        let text = pool
            .intern_text(
                String::from("user"),
                Bytes::from_static(b"hello"),
                u32::try_from(vec![1, 2].len()).unwrap(),
            )
            .unwrap();
        let headers = pool
            .intern_raw(Bytes::from_static(br#"{"x-custom":"yes"}"#))
            .unwrap();
        let params = pool
            .intern_raw(Bytes::from_static(br#"{"api-version":"2026-01"}"#))
            .unwrap();
        let data = dataset(
            ConversationContextMode::DeltasWithResponses,
            vec![Turn {
                role: Some(String::from("user")),
                content: smallvec![ContentGroup {
                    kind: MediaKind::Text,
                    name: "".into(),
                    handles: smallvec![text],
                    uuids: smallvec![],
                    intentional_empty: false,
                }],
                input_tokens: Some(2),
                streaming: Some(false),
                extra_headers: Some(headers),
                request_parameters: Some(params),
                ..Turn::default()
            }],
            Arc::new(pool.freeze().unwrap()),
        );
        let mut session = ConversationSession::new(data, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        let request = session
            .materialize(
                &EndpointRequestMaterializer,
                &ChatEndpoint,
                &model_endpoint(),
                CreditPhase::Profiling,
                &Overrides::new(),
            )
            .unwrap();
        assert_eq!(request.headers["x-custom"], "yes");
        assert_eq!(request.parameters["api-version"], "2026-01");
        let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
        assert_eq!(body["messages"][0]["content"], "hello");
        assert_eq!(body["stream"], false);
        assert!(!request.streaming);
    }

    /// Per-turn extras keep their authored order from the stored object,
    /// through materialization, to the raw request head: `Z-Extra` before
    /// `A-Extra`, after the endpoint headers (the oracle's
    /// `headers.update(turn.extra_headers)`).
    #[test]
    fn per_turn_extra_headers_reach_the_wire_in_authored_order() {
        let mut pool = LayeredSegmentBuilder::new();
        let text = pool
            .intern_text(
                String::from("user"),
                Bytes::from_static(b"hello"),
                u32::try_from(vec![1, 2].len()).unwrap(),
            )
            .unwrap();
        let extra = pool
            .intern_raw(Bytes::from_static(br#"{"Z-Extra":"z","A-Extra":"a"}"#))
            .unwrap();
        let params = pool
            .intern_raw(Bytes::from_static(br#"{"z":"1","a":"2"}"#))
            .unwrap();
        let data = dataset(
            ConversationContextMode::DeltasWithResponses,
            vec![Turn {
                role: Some(String::from("user")),
                content: smallvec![ContentGroup {
                    kind: MediaKind::Text,
                    name: "".into(),
                    handles: smallvec![text],
                    uuids: smallvec![],
                    intentional_empty: false,
                }],
                input_tokens: Some(2),
                extra_headers: Some(extra),
                request_parameters: Some(params),
                ..Turn::default()
            }],
            Arc::new(pool.freeze().unwrap()),
        );
        let mut endpoint = model_endpoint();
        endpoint.endpoint.headers = HeaderList::from([("X-Endpoint", "e")]);
        let mut session = ConversationSession::new(data, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        let request = session
            .materialize(
                &EndpointRequestMaterializer,
                &ChatEndpoint,
                &endpoint,
                CreditPhase::Profiling,
                &Overrides::new(),
            )
            .unwrap();
        assert_eq!(
            request.headers.keys().collect::<Vec<_>>(),
            ["X-Endpoint", "Z-Extra", "A-Extra"]
        );
        assert_eq!(request.parameters.keys().collect::<Vec<_>>(), ["z", "a"]);

        let head = send_and_capture_head(&request.headers, &request.parameters);
        // Per-turn query parameters keep authored order on the wire too.
        assert!(
            head.starts_with("POST /v1/chat/completions?z=1&a=2 HTTP/1.1\r\n"),
            "{head}"
        );
        assert!(
            head.contains("\r\nX-Endpoint: e\r\nZ-Extra: z\r\nA-Extra: a\r\nAccept: "),
            "{head}"
        );
    }

    /// Send one streaming request carrying `headers` and `params` through the
    /// HTTP transport and return the raw request head the server received.
    fn send_and_capture_head(
        headers: &HeaderList,
        params: &aiperf_core::model::exchange::query::QueryParams,
    ) -> String {
        use aiperf_core::transport_http_wire::config::ClientConfig;
        use aiperf_core::transport_http_wire::models::RequestConfig;
        use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        tokio::task::LocalSet::new().block_on(&runtime, async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!(
                "http://{}/v1/chat/completions",
                listener.local_addr().unwrap()
            );
            let server = tokio::task::spawn_local(async move {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut head = Vec::new();
                while !head.windows(4).any(|window| window == b"\r\n\r\n") {
                    let mut chunk = [0_u8; 4096];
                    let read = stream.read(&mut chunk).await.unwrap();
                    assert!(read > 0, "client closed before a full head");
                    head.extend_from_slice(&chunk[..read]);
                }
                stream
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                    )
                    .await
                    .unwrap();
                String::from_utf8(head).unwrap()
            });
            let transport = HttpTransport::new(
                std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
                ClientConfig::default(),
            );
            let mut cfg = RequestConfig::new(url);
            cfg.headers = headers.clone();
            cfg.params = params.clone();
            let record = transport
                .send_request_bytes(&cfg, Bytes::from_static(b"{}"), true, |_| {})
                .await;
            assert_eq!(record.status, Some(200), "{:?}", record.error);
            server.await.unwrap()
        })
    }

    #[test]
    fn explicit_overrides_update_wire_and_effective_request_metadata() {
        let mut pool = LayeredSegmentBuilder::new();
        let text = pool
            .intern_text(
                String::from("user"),
                Bytes::from_static(b"hello"),
                u32::try_from(vec![1, 2].len()).unwrap(),
            )
            .unwrap();
        let data = dataset(
            ConversationContextMode::DeltasWithResponses,
            vec![Turn {
                role: Some(String::from("user")),
                model: Some(ModelId::from("authored-model")),
                max_tokens: Some(4),
                content: smallvec![ContentGroup {
                    kind: MediaKind::Text,
                    name: "".into(),
                    handles: smallvec![text],
                    uuids: smallvec![],
                    intentional_empty: false,
                }],
                input_tokens: Some(2),
                ..Turn::default()
            }],
            Arc::new(pool.freeze().unwrap()),
        );
        let mut session = ConversationSession::new(data, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        let mut overrides = Overrides::new();
        overrides.set_model("dispatch-model");
        overrides.set_max_tokens("max_completion_tokens", 13);
        overrides.set_stream(false);
        let request = session
            .materialize(
                &EndpointRequestMaterializer,
                &ChatEndpoint,
                &model_endpoint(),
                CreditPhase::Profiling,
                &overrides,
            )
            .unwrap();
        let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
        assert_eq!(body["model"], "dispatch-model");
        assert_eq!(body["max_completion_tokens"], 13);
        assert_eq!(body["stream"], false);
        assert_eq!(request.model, "dispatch-model");
        assert_eq!(request.max_tokens, Some(13));
        assert!(!request.streaming);
    }

    #[test]
    fn authored_extra_body_updates_effective_request_metadata() {
        let mut pool = LayeredSegmentBuilder::new();
        let text = pool
            .intern_text(
                String::from("user"),
                Bytes::from_static(b"hello"),
                u32::try_from(vec![1, 2].len()).unwrap(),
            )
            .unwrap();
        let extra = pool
            .intern_raw(Bytes::from_static(
                br#"{"model":"body-model","stream":false,"max_completion_tokens":15}"#,
            ))
            .unwrap();
        let data = dataset(
            ConversationContextMode::DeltasWithResponses,
            vec![Turn {
                role: Some(String::from("user")),
                model: Some(ModelId::from("turn-model")),
                max_tokens: Some(4),
                content: smallvec![ContentGroup {
                    kind: MediaKind::Text,
                    name: "".into(),
                    handles: smallvec![text],
                    uuids: smallvec![],
                    intentional_empty: false,
                }],
                extra_body: Some(extra),
                input_tokens: Some(2),
                ..Turn::default()
            }],
            Arc::new(pool.freeze().unwrap()),
        );
        let mut session = ConversationSession::new(data, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        let request = session
            .materialize(
                &EndpointRequestMaterializer,
                &ChatEndpoint,
                &model_endpoint(),
                CreditPhase::Profiling,
                &Overrides::new(),
            )
            .unwrap();
        let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
        assert_eq!(body["model"], "body-model");
        assert_eq!(body["stream"], false);
        assert_eq!(body["max_completion_tokens"], 15);
        assert_eq!(request.model, "body-model");
        assert_eq!(request.max_tokens, Some(15));
        assert!(!request.streaming);
    }

    #[test]
    fn responses_override_resolves_dialect_body_and_default_path() {
        let mut pool = LayeredSegmentBuilder::new();
        let text = pool
            .intern_text(
                String::from("user"),
                Bytes::from_static(b"hello responses"),
                u32::try_from(vec![1, 2].len()).unwrap(),
            )
            .unwrap();
        let data = dataset(
            ConversationContextMode::DeltasWithResponses,
            vec![Turn {
                role: Some(String::from("user")),
                endpoint: Some("responses".into()),
                max_tokens: Some(9),
                content: smallvec![ContentGroup {
                    kind: MediaKind::Text,
                    name: "".into(),
                    handles: smallvec![text],
                    uuids: smallvec![],
                    intentional_empty: false,
                }],
                input_tokens: Some(2),
                ..Turn::default()
            }],
            Arc::new(pool.freeze().unwrap()),
        );
        let mut session = ConversationSession::new(data, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        let resolver = BuiltinEndpointResolver::default();
        let endpoint = resolver
            .resolve(session.endpoint_override().unwrap())
            .unwrap();
        let mut configured = model_endpoint();
        configured.endpoint.endpoint_type = EndpointType::Responses;
        let request = session
            .materialize(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                &configured,
                CreditPhase::Profiling,
                &Overrides::new(),
            )
            .unwrap();
        let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
        assert!(body.get("messages").is_none());
        assert_eq!(body["input"][0]["content"], "hello responses");
        assert_eq!(body["max_output_tokens"], 9);
        assert_eq!(request.endpoint.as_deref(), Some("responses"));
        assert_eq!(request.endpoint_path.as_deref(), Some("/v1/responses"));
    }

    use aiperf_core::endpoints::{ShapeLowerer, TurnMessageLowerer};

    fn content_turn(text: Handle, image: Option<Handle>) -> Turn {
        let mut content = smallvec![ContentGroup {
            kind: MediaKind::Text,
            name: "".into(),
            handles: smallvec![text],
            uuids: smallvec![],
            intentional_empty: false,
        }];
        if let Some(image) = image {
            content.push(ContentGroup {
                kind: MediaKind::Image,
                name: "".into(),
                handles: smallvec![image],
                uuids: smallvec![],
                intentional_empty: false,
            });
        }
        Turn {
            role: Some(String::from("user")),
            content,
            input_tokens: Some(2),
            max_tokens: Some(7),
            ..Turn::default()
        }
    }

    fn prepared_chat() -> Box<dyn PreparedEndpoint> {
        EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &EndpointId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap()
    }

    fn dispatch_body(dataset: Arc<Dataset>, endpoint: &dyn PreparedEndpoint) -> Bytes {
        let mut session = ConversationSession::new(dataset, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint,
                "primary-model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap()
            .body
            .to_wire()
            .unwrap()
    }

    fn one_content_turn_dataset(
        text: Handle,
        image: Option<Handle>,
        store: Arc<LayeredSegmentStore>,
    ) -> Dataset {
        let mut conversation = Conversation::new("session");
        conversation.context_mode = Some(ConversationContextMode::MessageArrayWithResponses);
        conversation.turns = vec![content_turn(text, image)];
        Dataset::new(
            vec![conversation],
            store,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::MessageArrayWithResponses,
        )
        .unwrap()
    }

    #[test]
    fn program_lowering_does_not_publish_message_body_handles() {
        let mut pool = LayeredSegmentBuilder::new();
        let text = pool
            .intern_text(
                String::from("user"),
                Bytes::from_static(b"hello"),
                u32::try_from(vec![1, 2].len()).unwrap(),
            )
            .unwrap();
        let base = one_content_turn_dataset(text, None, Arc::new(pool.freeze().unwrap()));
        for dialect in ["chat", "responses", "messages"] {
            let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &aiperf_core::registry::registry_id::RegistryId::new(dialect).unwrap(),
                    aiperf_core::endpoints::RawEndpointConfig::default(),
                )
                .unwrap();
            let mut programmed = base.clone();
            programmed
                .lower_programs(endpoint.as_ref(), "primary-model")
                .unwrap();
            assert!(programmed.conversations()[0].turns[0].body.is_empty());
            assert_eq!(
                dispatch_body(Arc::new(base.clone()), endpoint.as_ref()),
                dispatch_body(Arc::new(programmed), endpoint.as_ref()),
                "{dialect}"
            );
        }
    }

    #[test]
    fn lowered_dispatch_body_preserves_bytes() {
        let mut pool = LayeredSegmentBuilder::new();
        let text = pool
            .intern_text(
                String::from("user"),
                Bytes::from_static(b"hello"),
                u32::try_from(vec![1, 2].len()).unwrap(),
            )
            .unwrap();
        let image = pool
            .intern_media(
                MediaKind::Image,
                Bytes::from_static(b"http://example/a.png"),
            )
            .unwrap();
        let base = one_content_turn_dataset(text, Some(image), Arc::new(pool.freeze().unwrap()));
        let endpoint = prepared_chat();

        let unlowered = Arc::new(base.clone());
        let mut lowered_ds = base;
        lowered_ds
            .lower_programs(endpoint.as_ref(), "primary-model")
            .unwrap();
        let lowered = Arc::new(lowered_ds);

        let before = dispatch_body(unlowered, endpoint.as_ref());
        let after = dispatch_body(lowered.clone(), endpoint.as_ref());
        assert_eq!(before, after);
        assert!(lowered.conversations()[0].turns[0].body.is_empty());
        assert!(matches!(
            lowered
                .request_program(&SessionId::from("session"), 0)
                .unwrap()
                .0
                .plan,
            aiperf_core::segment_store::program::RequestPlan::Program { .. }
        ));
    }

    #[test]
    fn identical_content_turns_share_program_ids_and_wire() {
        let mut pool = LayeredSegmentBuilder::new();
        let text = pool
            .intern_text(
                String::from("user"),
                Bytes::from_static(b"same"),
                u32::try_from(vec![9].len()).unwrap(),
            )
            .unwrap();
        let mut conversation = Conversation::new("session");
        conversation.context_mode = Some(ConversationContextMode::MessageArrayWithResponses);
        conversation.turns = vec![content_turn(text, None), content_turn(text, None)];
        let mut dataset = Dataset::new(
            vec![conversation],
            Arc::new(pool.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::MessageArrayWithResponses,
        )
        .unwrap();
        let endpoint = prepared_chat();
        dataset
            .lower_programs(endpoint.as_ref(), "primary-model")
            .unwrap();
        let first = dataset
            .request_program(&SessionId::from("session"), 0)
            .unwrap()
            .0
            .plan;
        let second = dataset
            .request_program(&SessionId::from("session"), 1)
            .unwrap()
            .0
            .plan;
        assert_eq!(
            first, second,
            "identical authored requests share program and spec IDs"
        );
        let wire = dispatch_turn(Arc::new(dataset), endpoint.as_ref(), 0, &Overrides::new());
        let value: Value = serde_json::from_slice(&wire).unwrap();
        assert_eq!(value["messages"][0]["content"], "same");
    }

    /// Resolves every turn to the one endpoint under test.
    struct SingleEndpointLookup<'a>(&'a dyn PreparedEndpoint);

    impl crate::dataset::TurnEndpointLookup for SingleEndpointLookup<'_> {
        fn endpoint_for(&self, _name: Option<&str>) -> Option<&dyn PreparedEndpoint> {
            Some(self.0)
        }
    }

    /// The optimization itself, not just its answer: after precompute, a
    /// continuation turn of the default live-chat context mode must carry an
    /// established `image_count`, so dispatch never deserializes the body it
    /// just built. Asserting only the value would pass on the parse fallback.
    #[test]
    fn continuation_turns_carry_an_established_image_count() {
        let mut pool = LayeredSegmentBuilder::new();
        let text = pool
            .intern_text(
                String::from("user"),
                Bytes::from_static(b"hello"),
                u32::try_from(vec![1, 2].len()).unwrap(),
            )
            .unwrap();
        let image = pool
            .intern_media(
                MediaKind::Image,
                Bytes::from_static(b"http://example/a.png"),
            )
            .unwrap();
        let mut conversation = Conversation::new("session");
        conversation.context_mode = Some(ConversationContextMode::DeltasWithoutResponses);
        // One image in turn 0; the deltas resend it under every later turn.
        conversation.turns = vec![
            content_turn(text, Some(image)),
            content_turn(text, None),
            content_turn(text, None),
        ];
        let mut dataset = Dataset::new(
            vec![conversation],
            Arc::new(pool.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap();
        let endpoint = prepared_chat();

        dataset
            .lower_programs(&SingleEndpointLookup(endpoint.as_ref()), "primary-model")
            .unwrap();
        let dataset = Arc::new(dataset);

        let mut session = ConversationSession::new(dataset, SessionId::from("session")).unwrap();
        for turn_index in 0..3 {
            session.advance_to(turn_index).unwrap();
            let request = session
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    "primary-model",
                    CreditPhase::Profiling,
                    &Overrides::new(),
                    None,
                )
                .unwrap();
            let body = request.body.clone().to_wire().unwrap();
            let parsed: Value = serde_json::from_slice(&body).unwrap();
            let on_the_wire = endpoint.extract_payload_inputs(&parsed).image_count;
            assert_eq!(
                request.image_count,
                Some(on_the_wire),
                "turn {turn_index} must establish the count the body actually carries"
            );
            let mut reply = EndpointTurn {
                role: Some("assistant".into()),
                texts: vec![Media::new(vec!["reply".to_string()])],
                ..EndpointTurn::default()
            };
            let lowerer =
                ShapeLowerer::for_program_policy(endpoint.message_program_policy().unwrap());
            reply.lowered = Some(lowerer.lower_turn(&reply).unwrap());
            let images = reply_image_count(&reply, endpoint.as_ref());
            assert_eq!(images, Some(0), "a text-only reply carries no image");
            session.capture_response(reply, 4, images).unwrap();
        }
    }

    /// A dialect that selects one turn out of the list rather than concatenating
    /// them all must not be prefix-summed: `kserve_v2_vlm` formats
    /// `request.turns().first()`, so under a delta mode the wire always carries
    /// turn 0's images and a sum would over-report every later turn. Those turns
    /// must stay unestablished so dispatch parses the body and gets the truth.
    #[test]
    fn a_turn_selecting_dialect_is_never_prefix_summed() {
        let mut pool = LayeredSegmentBuilder::new();
        let text = pool
            .intern_text(
                String::from("user"),
                Bytes::from_static(b"hello"),
                u32::try_from(vec![1, 2].len()).unwrap(),
            )
            .unwrap();
        let image = pool
            .intern_media(
                MediaKind::Image,
                Bytes::from_static(b"http://example/a.png"),
            )
            .unwrap();
        let mut conversation = Conversation::new("session");
        conversation.context_mode = Some(ConversationContextMode::DeltasWithoutResponses);
        // Every turn carries an image, so a prefix sum would report 1, 2, 3
        // while the wire only ever carries turn 0's one image.
        conversation.turns = vec![
            content_turn(text, Some(image)),
            content_turn(text, Some(image)),
            content_turn(text, Some(image)),
        ];
        let mut dataset = Dataset::new(
            vec![conversation],
            Arc::new(pool.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap();
        let endpoint = prepare_endpoint("kserve_v2_vlm");
        dataset
            .lower_programs(&SingleEndpointLookup(endpoint.as_ref()), "primary-model")
            .unwrap();

        let id = SessionId::from("session");
        assert_eq!(
            dataset.prepared_image_count(&id, 0),
            Some(1),
            "turn 0 is the one index every context mode renders in full"
        );
        for turn_index in 1..3 {
            assert_eq!(
                dataset.prepared_image_count(&id, turn_index),
                None,
                "turn {turn_index} must fall back to the parse, not a sum"
            );
        }
    }

    /// An extractor that owns its dialect's image count must be believed when it
    /// reports zero, not just when it reports some. `kserve_v2_vlm` omits the
    /// image tensor entirely when every image content is empty, so the wire
    /// carries no image and the count is exactly zero — while
    /// an authored handle count would say one, because `handles.len()` cannot see
    /// the formatter's `!content.is_empty()` filter.
    #[test]
    fn an_extractor_owning_its_count_is_believed_when_it_reports_zero() {
        let mut pool = LayeredSegmentBuilder::new();
        let text = pool
            .intern_text(
                String::from("user"),
                Bytes::from_static(b"hello"),
                u32::try_from(vec![1, 2].len()).unwrap(),
            )
            .unwrap();
        let empty_image = pool
            .intern_media(MediaKind::Image, Bytes::from_static(b""))
            .unwrap();
        let mut conversation = Conversation::new("session");
        conversation.context_mode = Some(ConversationContextMode::MessageArrayWithResponses);
        conversation.turns = vec![content_turn(text, Some(empty_image))];
        let mut dataset = Dataset::new(
            vec![conversation],
            Arc::new(pool.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::MessageArrayWithResponses,
        )
        .unwrap();
        let endpoint = prepare_endpoint("kserve_v2_vlm");
        dataset
            .lower_programs(&SingleEndpointLookup(endpoint.as_ref()), "primary-model")
            .unwrap();

        assert_eq!(
            dataset.prepared_image_count(&SessionId::from("session"), 0),
            Some(0),
            "an empty image content sends no image, so the count is exactly zero"
        );
    }

    /// The concatenation capability must follow the dialect, not its descriptor
    /// id: `kserve_chat` wraps `ChatEndpoint` under its own id
    /// and would otherwise send every continuation turn back to the parse.
    #[test]
    fn chat_wrapping_dialects_report_that_they_render_all_turns() {
        for id in ["chat", "responses", "messages", "kserve_chat"] {
            assert!(
                prepare_endpoint(id).renders_all_turns(),
                "{id} concatenates every turn and must say so"
            );
        }
        for id in ["kserve_v2_vlm", "kserve_v2_infer", "completions"] {
            assert!(
                !prepare_endpoint(id).renders_all_turns(),
                "{id} selects turns and must not be prefix-summed"
            );
        }
    }

    /// Dynamic templates retain structured history and never publish fixed
    /// envelope evidence. A split snapshot can still change their actual body.
    #[test]
    fn dynamic_templates_keep_unknown_evidence_and_exact_snapshot_selection() {
        let messages = serde_json::json!([
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "http://example/a.png"}}
            ]},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "http://example/b.png"}}
            ]},
        ]);
        let mut pool = LayeredSegmentBuilder::new();
        let raw_messages = pool
            .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
            .unwrap();
        let turn = Turn {
            role: Some(String::from("user")),
            raw_messages: Some(raw_messages),
            input_tokens: Some(2),
            ..Turn::default()
        };
        // Renders every authored message into a counted `messages` array, which
        // is exactly what `split_snapshot` then splits apart at dispatch.
        let template = r#"{"model":"m","messages":{{ turn.raw_messages | tojson }}}"#;
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &EndpointId::new("template").unwrap(),
                RawEndpointConfig {
                    template: Some(template.to_string()),
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();

        let store = pool.freeze().unwrap();
        let counts = |mode: ConversationContextMode| {
            let mut conversation = Conversation::new("session");
            conversation.context_mode = Some(mode);
            conversation.turns = vec![turn.clone()];
            let mut dataset = Dataset::new(
                vec![conversation],
                Arc::new(store.clone()),
                Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                "sequential",
                mode,
            )
            .unwrap();
            dataset
                .lower_programs(&SingleEndpointLookup(endpoint.as_ref()), "m")
                .unwrap();
            let evidence = dataset.prepared_image_count(&SessionId::from("session"), 0);
            let mut session =
                ConversationSession::new(Arc::new(dataset), SessionId::from("session")).unwrap();
            session.advance_to(0).unwrap();
            let request = session
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    "m",
                    CreditPhase::Profiling,
                    &Overrides::new(),
                    None,
                )
                .unwrap();
            assert_eq!(
                request.image_count, None,
                "a dynamic template has no fixed envelope evidence"
            );
            let payload = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
            let extracted = endpoint.extract_payload_inputs(&payload);
            assert!(extracted.owns_image_count);
            (evidence, extracted.image_count)
        };

        assert_eq!(
            counts(ConversationContextMode::MessageArrayWithResponses),
            (None, 2)
        );
        assert_eq!(
            counts(ConversationContextMode::MessageArrayWithoutResponses),
            (None, 1)
        );
    }

    fn prepare_endpoint(id: &str) -> Box<dyn PreparedEndpoint> {
        EndpointRegistry::builtin()
            .unwrap()
            .prepare(&EndpointId::new(id).unwrap(), RawEndpointConfig::default())
            .unwrap()
    }

    fn text_turn(
        pool: &mut LayeredSegmentBuilder,
        text: &'static [u8],
        with_max_tokens: bool,
        with_extra_body: bool,
    ) -> Turn {
        // Text-segment identity keys on role + tokens (authoritative tokens), not
        // bytes; derive distinct tokens per content so segments don't mis-dedup.
        let tokens: Vec<u32> = text.iter().map(|&byte| byte as u32).collect();
        let text_handle = pool
            .intern_text(
                String::from("user"),
                Bytes::from_static(text),
                u32::try_from(tokens.len()).unwrap(),
            )
            .unwrap();
        let extra_body = with_extra_body.then(|| {
            pool.intern_raw(Bytes::from_static(br#"{"temperature":0.5}"#))
                .unwrap()
        });
        Turn {
            role: Some(String::from("user")),
            content: smallvec![ContentGroup {
                kind: MediaKind::Text,
                name: "".into(),
                handles: smallvec![text_handle],
                uuids: smallvec![],
                intentional_empty: false,
            }],
            input_tokens: Some(2),
            max_tokens: with_max_tokens.then_some(7),
            extra_body,
            ..Turn::default()
        }
    }

    fn single_conversation_dataset(
        mode: ConversationContextMode,
        turns: Vec<Turn>,
        store: Arc<LayeredSegmentStore>,
    ) -> Dataset {
        let mut conversation = Conversation::new("session");
        conversation.context_mode = Some(mode);
        conversation.turns = turns;
        Dataset::new(
            vec![conversation],
            store,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            mode,
        )
        .unwrap()
    }

    #[test]
    fn production_static_text_cache_uses_shared_programs_with_exact_bodies() {
        for mode in [
            ConversationContextMode::DeltasWithResponses,
            ConversationContextMode::DeltasWithoutResponses,
        ] {
            for dialect in ["chat", "messages", "responses"] {
                let endpoint = prepare_endpoint(dialect);
                let mut pool = LayeredSegmentBuilder::new();
                let mut turns = vec![
                    text_turn(&mut pool, b"alpha", true, false),
                    text_turn(&mut pool, b"beta", true, false),
                    text_turn(&mut pool, b"gamma", true, false),
                ];
                for (turn, limit) in turns.iter_mut().zip([1, 12, 123]) {
                    turn.max_tokens = Some(limit);
                }
                let mut data =
                    single_conversation_dataset(mode, turns, Arc::new(pool.freeze().unwrap()));
                let reference = Arc::new(data.clone());
                data.lower_programs(endpoint.as_ref(), "primary-model")
                    .unwrap();
                let mut arena = None;
                let mut last = aiperf_core::segment_store::program::ProgramId::EMPTY;
                let mut first_spec = None;
                for index in 0..3 {
                    let (program, owner) = data
                        .request_program(&SessionId::from("session"), index)
                        .expect("production program compiled");
                    let aiperf_core::segment_store::program::RequestPlan::Program {
                        program: id,
                        spec,
                    } = program.plan
                    else {
                        panic!("expected program")
                    };
                    last = id;
                    assert!(
                        aiperf_core::host_probe::memory_footprint::MemoryFootprintSource::memory_footprint(
                            &data
                        )
                        .components
                        .iter()
                        .all(|row| !row.name.starts_with("dataset.body_plan")),
                        "compiled requests must retire fallback owners and position vectors"
                    );
                    assert_eq!(
                        program.reply_count,
                        if mode == ConversationContextMode::DeltasWithoutResponses {
                            index
                        } else {
                            0
                        }
                    );
                    assert!(
                        owner
                            .envelope(spec)
                            .unwrap()
                            .materialize_standalone()
                            .is_err()
                    );
                    if let Some(first) = first_spec {
                        assert_eq!(first, spec, "caps must not duplicate the static envelope");
                    }
                    first_spec = Some(spec);
                    assert_eq!(
                        program.bindings.output_token_limit,
                        Some([1, 12, 123][index])
                    );
                    assert_eq!(
                        owner.arena.node(id).unwrap().counts.tokens,
                        (index as u64 + 1) * 2
                    );
                    if let Some(previous) = arena.as_ref() {
                        assert!(Arc::ptr_eq(previous, &owner.arena));
                    }
                    arena = Some(owner.arena.clone());
                }
                // The shared owner also contains independent authored exports;
                // measure only the profiling chain this witness establishes.
                let (profile, _) = arena.unwrap().closure(&[last]).unwrap();
                assert_eq!(
                    profile.item_count(),
                    if mode == ConversationContextMode::DeltasWithoutResponses {
                        5
                    } else {
                        3
                    }
                );
                let data = Arc::new(data);
                for index in 0..3 {
                    for overrides in [Overrides::new(), {
                        let mut value = Overrides::new();
                        value.insert("seed", serde_json::json!(42));
                        value
                    }] {
                        assert_eq!(
                            dispatch_turn(data.clone(), endpoint.as_ref(), index, &overrides),
                            dispatch_turn(reference.clone(), endpoint.as_ref(), index, &overrides),
                            "{dialect} turn {index}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn compiled_warmup_programs_match_uncached_bodies_and_metadata() {
        for dialect in ["chat", "messages", "responses"] {
            for mode in [
                ConversationContextMode::DeltasWithResponses,
                ConversationContextMode::DeltasWithoutResponses,
                ConversationContextMode::MessageArrayWithResponses,
                ConversationContextMode::MessageArrayWithoutResponses,
            ] {
                let endpoint = prepare_endpoint(dialect);
                let mut pool = LayeredSegmentBuilder::new();
                let mut turn = text_turn(&mut pool, b"warmup", true, false);
                turn.max_tokens = Some(12);
                let mut dataset =
                    single_conversation_dataset(mode, vec![turn], Arc::new(pool.freeze().unwrap()));
                let reference = Arc::new(dataset.clone());
                dataset
                    .lower_programs(endpoint.as_ref(), "primary-model")
                    .unwrap();
                let dataset = Arc::new(dataset);
                let mut compiled =
                    ConversationSession::new(dataset, SessionId::from("session")).unwrap();
                let mut ordinary =
                    ConversationSession::new(reference, SessionId::from("session")).unwrap();
                compiled.advance_to(0).unwrap();
                ordinary.advance_to(0).unwrap();
                let field = if dialect == "responses" {
                    "input"
                } else {
                    "messages"
                };
                for replace_prompt in [false, true] {
                    for replace_limit in [false, true] {
                        let mut overrides = Overrides::new();
                        if replace_prompt {
                            overrides.insert(
                                field,
                                serde_json::json!([{"role":"user","content":"replacement"}]),
                            );
                        }
                        if replace_limit {
                            overrides.insert("max_tokens", serde_json::json!(99));
                            overrides.insert("max_completion_tokens", serde_json::json!(98));
                            overrides.insert("max_output_tokens", serde_json::json!(97));
                        }
                        let hits = CACHE_HITS.get();
                        let actual = compiled
                            .materialize_prepared(
                                &EndpointRequestMaterializer,
                                endpoint.as_ref(),
                                "primary-model",
                                CreditPhase::Warmup,
                                &overrides,
                                None,
                            )
                            .unwrap();
                        assert_eq!(CACHE_HITS.get(), hits + 1);
                        let expected = ordinary
                            .materialize_prepared(
                                &EndpointRequestMaterializer,
                                endpoint.as_ref(),
                                "primary-model",
                                CreditPhase::Warmup,
                                &overrides,
                                None,
                            )
                            .unwrap();
                        assert_eq!(
                            actual.body.to_wire().unwrap(),
                            expected.body.to_wire().unwrap(),
                            "{dialect} {mode:?} prompt={replace_prompt} limit={replace_limit}"
                        );
                        assert_eq!(actual.model, expected.model);
                        assert_eq!(actual.max_tokens, expected.max_tokens);
                        assert_eq!(actual.input_tokens, expected.input_tokens);
                        assert_eq!(
                            actual.image_count,
                            if replace_prompt { None } else { Some(0) }
                        );
                        assert_eq!(actual.streaming, expected.streaming);
                    }
                }
            }
        }
    }

    /// A captured assistant reply, lowered before capture exactly as
    /// `multiturn::NativeSessionBackend::build_next_turn` lowers one.
    fn captured_reply(endpoint: &dyn PreparedEndpoint, index: usize) -> EndpointTurn {
        let mut reply = EndpointTurn {
            role: Some("assistant".into()),
            texts: vec![Media::new(vec![format!("reply {index}")])],
            ..EndpointTurn::default()
        };
        if let Some(lowerer) = ShapeLowerer::for_descriptor_id(endpoint.descriptor().id) {
            reply.lowered = Some(lowerer.lower_turn(&reply).unwrap());
        }
        reply
    }

    #[test]
    fn repeated_snapshot_programs_select_live_reply_metadata() {
        for dialect in ["chat", "responses", "messages"] {
            let endpoint = prepare_endpoint(dialect);
            let mut pool = LayeredSegmentBuilder::new();
            let mut turn = text_turn(&mut pool, b"unchanged snapshot", true, false);
            turn.max_tokens = Some(4);
            turn.model = Some("authored-model".into());
            let mut dataset = single_conversation_dataset(
                ConversationContextMode::MessageArrayWithoutResponses,
                vec![turn.clone(), turn.clone(), turn],
                Arc::new(pool.freeze().unwrap()),
            );
            let reference = Arc::new(dataset.clone());
            dataset
                .lower_programs(endpoint.as_ref(), "primary-model")
                .unwrap();
            let dataset = Arc::new(dataset);
            for index in 0..3 {
                let hits = CACHE_HITS.get();
                let actual =
                    dispatch_turn(dataset.clone(), endpoint.as_ref(), index, &Overrides::new());
                assert_eq!(CACHE_HITS.get(), hits + 1);
                let expected = dispatch_turn(
                    reference.clone(),
                    endpoint.as_ref(),
                    index,
                    &Overrides::new(),
                );
                assert_eq!(actual, expected, "{dialect} repeated snapshot {index}");
            }
        }
    }

    #[test]
    fn production_snapshot_programs_share_repeated_prefixes_and_interleave_replies() {
        for dialect in ["chat", "responses", "messages"] {
            let endpoint = prepare_endpoint(dialect);
            let mut pool = LayeredSegmentBuilder::new();
            let q0 = message(&mut pool, None, "user", "q0");
            let q1 = message(&mut pool, Some(q0), "user", "q1");
            let turns = vec![
                Turn {
                    body: smallvec![q0],
                    input_tokens: Some(2),
                    ..Turn::default()
                },
                Turn {
                    body: smallvec![q0],
                    input_tokens: Some(2),
                    ..Turn::default()
                },
                Turn {
                    body: smallvec![q0, q1],
                    input_tokens: Some(5),
                    ..Turn::default()
                },
            ];
            let mut data = single_conversation_dataset(
                ConversationContextMode::MessageArrayWithoutResponses,
                turns,
                Arc::new(pool.freeze().unwrap()),
            );
            let reference = Arc::new(data.clone());
            data.lower_programs(endpoint.as_ref(), "primary-model")
                .unwrap();
            for index in 0..3 {
                let (program, owner) = data
                    .request_program(&SessionId::from("session"), index)
                    .expect("snapshot compiled");
                let aiperf_core::segment_store::program::RequestPlan::Program {
                    program: id, ..
                } = program.plan
                else {
                    panic!("expected program")
                };
                assert_eq!(program.reply_count, index);
                assert!(
                    aiperf_core::host_probe::memory_footprint::MemoryFootprintSource::memory_footprint(
                        &data
                    )
                    .components
                    .iter()
                    .all(|row| !row.name.starts_with("dataset.body_plan"))
                );
                if index == 2 {
                    let (profile, _) = owner.arena.closure(&[id]).unwrap();
                    assert_eq!(profile.item_count(), 4);
                }
            }
            let data = Arc::new(data);
            for index in 0..3 {
                let before = CACHE_HITS.get();
                let actual =
                    dispatch_turn(data.clone(), endpoint.as_ref(), index, &Overrides::new());
                assert_eq!(CACHE_HITS.get(), before + 1);
                let expected = dispatch_turn(
                    reference.clone(),
                    endpoint.as_ref(),
                    index,
                    &Overrides::new(),
                );
                assert_eq!(actual, expected, "{dialect} snapshot {index}");
            }
        }
    }

    fn dispatch_turn(
        dataset: Arc<Dataset>,
        endpoint: &dyn PreparedEndpoint,
        turn_index: usize,
        overrides: &Overrides,
    ) -> Bytes {
        let mut session = ConversationSession::new(dataset, SessionId::from("session")).unwrap();
        for index in 0..=turn_index {
            session.advance_to(index).unwrap();
            // A mode that splices live replies gets one after every turn but the
            // current, which is what makes a continuation body more than its
            // authored turns.
            if index < turn_index && session.should_capture_response() {
                session
                    .capture_response(captured_reply(endpoint, index), 3, Some(0))
                    .unwrap();
            }
        }
        session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint,
                "primary-model",
                CreditPhase::Profiling,
                overrides,
                None,
            )
            .unwrap()
            .body
            .to_wire()
            .unwrap()
    }

    #[test]

    fn grpc_materialization_folds_overrides_before_stream_correction() {
        let mut plan = BodyPlan::new().int("top_n", 1).bool("stream", true);
        let mut overrides = Overrides::new();
        overrides.set_max_tokens("top_n", 3);
        overrides.set_stream(true);

        let endpoint_overrides = grpc_endpoint_overrides(&mut plan, &overrides, Some(false));
        let projection: Value =
            serde_json::from_slice(&plan.materialize_standalone().unwrap()).unwrap();

        assert!(endpoint_overrides.is_empty());
        assert_eq!(projection["top_n"], 3);
        assert_eq!(projection["stream"], false);
    }

    #[test]
    fn websocket_materialization_resolves_handles_and_applies_overrides_before_dispatch() {
        let mut pool = LayeredSegmentBuilder::new();
        let turn = text_turn(&mut pool, b"hello world", true, false);
        let dataset = Arc::new(single_conversation_dataset(
            ConversationContextMode::MessageArrayWithResponses,
            vec![turn],
            Arc::new(pool.freeze().unwrap()),
        ));
        let endpoint = prepare_endpoint("responses");
        let mut session = ConversationSession::new(dataset, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        let mut overrides = Overrides::new();
        overrides.set_model("override-model");

        let request = session
            .materialize_prepared(
                &WsRequestMaterializer,
                endpoint.as_ref(),
                "primary-model",
                CreditPhase::Profiling,
                &overrides,
                None,
            )
            .unwrap();
        let operation = request.body.websocket().unwrap();
        let event: Value = serde_json::from_slice(operation.messages()[0].payload()).unwrap();
        let fallback: Value = serde_json::from_slice(
            operation
                .http_sse_fallback_body()
                .expect("Responses prepares an equivalent HTTP/SSE request"),
        )
        .unwrap();

        assert_eq!(request.model, "override-model");
        assert_eq!(event["type"], "response.create");
        assert_eq!(event["model"], "override-model");
        assert_eq!(event["input"][0]["content"], "hello world");
        assert_eq!(fallback["model"], "override-model");
        assert_eq!(fallback["input"][0]["content"], "hello world");
        assert_eq!(fallback["stream"], true);
    }

    #[test]
    fn websocket_marker_projection_reaches_event_and_http_fallback() {
        let mut pool = LayeredSegmentBuilder::new();
        let turn = text_turn(&mut pool, b"hello world", true, false);
        let dataset = Arc::new(single_conversation_dataset(
            ConversationContextMode::MessageArrayWithResponses,
            vec![turn],
            Arc::new(pool.freeze().unwrap()),
        ));
        let endpoint = prepare_endpoint("responses");
        let mut session = ConversationSession::new(dataset, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        session.bind_cache_bust(Some(
            aiperf_core::model::exchange::cache_bust::CacheBustMarker {
                target: aiperf_core::model::exchange::cache_bust::CacheBustTarget::SystemPrefix,
                text: "[rid:3af359325ea9]\n\n".into(),
            },
        ));
        let request = session
            .materialize_prepared(
                &WsRequestMaterializer,
                endpoint.as_ref(),
                "primary-model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap();
        let operation = request.body.websocket().unwrap();
        let event: Value = serde_json::from_slice(operation.messages()[0].payload()).unwrap();
        let fallback: Value =
            serde_json::from_slice(operation.http_sse_fallback_body().unwrap()).unwrap();
        assert_eq!(
            event["input"][0]["content"],
            "[rid:3af359325ea9]\n\nhello world"
        );
        assert_eq!(
            fallback["input"][0]["content"],
            event["input"][0]["content"]
        );
    }

    #[test]
    fn websocket_responses_live_admission_matches_tool_free_boundary() {
        let endpoint = prepare_endpoint("responses");
        for tools in [
            None,
            Some(serde_json::json!([{"type":"function", "function":{"name":"echo"}}])),
        ] {
            let should_admit = tools.is_none();
            let dataset = live_dataset_with_tools(
                vec![
                    vec![serde_json::json!({"role":"user", "content":"first"})],
                    vec![serde_json::json!({"role":"user", "content":"second"})],
                ],
                tools,
            );
            let mut session =
                ConversationSession::new(Arc::new(dataset), SessionId::from("session")).unwrap();
            session.advance_to(0).unwrap();
            let result = session.materialize_prepared(
                &WsRequestMaterializer,
                endpoint.as_ref(),
                "primary-model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            );
            if should_admit {
                let request = result.unwrap();
                let operation = request.body.websocket().unwrap();
                let event: Value =
                    serde_json::from_slice(operation.messages()[0].payload()).unwrap();
                assert_eq!(event["type"], "response.create");
                assert_eq!(event["input"][0]["content"], "first");
            } else {
                assert!(
                    result
                        .unwrap_err()
                        .to_string()
                        .contains("Mooncake live tool-call remap supports Chat only")
                );
            }
        }
    }

    #[test]
    fn websocket_materialization_reuses_historical_message_wires() {
        let mut pool = LayeredSegmentBuilder::new();
        let mut turn = text_turn(&mut pool, b"hello world", false, false);
        let message = pool
            .intern_message(
                "user",
                Bytes::from_static(br#"{"role":"user","content":"hello world","type":"message"}"#),
                vec![1],
            )
            .unwrap();
        turn.body = smallvec![message];
        turn.body_is_lowered = true;
        let dataset = single_conversation_dataset(
            ConversationContextMode::MessageArrayWithResponses,
            vec![turn],
            Arc::new(pool.freeze().unwrap()),
        );
        let endpoint = prepare_endpoint("responses");
        let mut session =
            ConversationSession::new(Arc::new(dataset), SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        COMPOSED_CONTENT_RESOLUTIONS.with(|count| count.set(0));

        session
            .materialize_prepared(
                &WsRequestMaterializer,
                endpoint.as_ref(),
                "primary-model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap();

        COMPOSED_CONTENT_RESOLUTIONS.with(|count| assert_eq!(count.get(), 0));
    }

    #[test]
    fn cached_plan_is_byte_identical_to_per_dispatch_format_across_matrix() {
        // Cache and per-dispatch formatting must remain byte-identical across the
        // endpoint, context, override, max-token, and extra-body matrix.
        //
        // `DeltasWithoutResponses` is here for its *continuation* turns, whose
        // cached plan holds only the authored turns and splices the live replies
        // in at dispatch. Byte identity against the fully formatted body is the
        // only thing that establishes those splice positions are right; the
        // per-turn assertions below additionally establish that the spliced path
        // is the one being compared, since a cache miss would also compare equal.
        for endpoint_id in ["chat", "responses", "messages"] {
            for mode in [
                ConversationContextMode::MessageArrayWithResponses,
                ConversationContextMode::DeltasWithResponses,
                ConversationContextMode::DeltasWithoutResponses,
            ] {
                for with_max_tokens in [false, true] {
                    for with_extra_body in [false, true] {
                        for overrides_variant in 0..4 {
                            let mut pool = LayeredSegmentBuilder::new();
                            let turns = vec![
                                text_turn(
                                    &mut pool,
                                    b"hello world",
                                    with_max_tokens,
                                    with_extra_body,
                                ),
                                text_turn(
                                    &mut pool,
                                    b"second turn",
                                    with_max_tokens,
                                    with_extra_body,
                                ),
                                text_turn(
                                    &mut pool,
                                    b"third turn",
                                    with_max_tokens,
                                    with_extra_body,
                                ),
                            ];
                            let base = single_conversation_dataset(
                                mode,
                                turns,
                                Arc::new(pool.freeze().unwrap()),
                            );
                            let endpoint = prepare_endpoint(endpoint_id);

                            let mut cached_ds = base.clone();
                            cached_ds
                                .lower_programs(endpoint.as_ref(), "primary-model")
                                .unwrap();

                            let uncached_ds = base;

                            let cached = Arc::new(cached_ds);
                            let uncached = Arc::new(uncached_ds);

                            let mut overrides = Overrides::new();
                            if overrides_variant > 0 {
                                overrides.set_stream(true);
                                overrides.set_model("override-model");
                            }
                            // This dialect's message-array field name, and the
                            // one a *different* dialect would use.
                            let (own, other) = if endpoint_id == "responses" {
                                ("input", "messages")
                            } else {
                                ("messages", "input")
                            };
                            if overrides_variant == 2 {
                                // Naming this plan's own array field replaces the
                                // whole array, replies included, so the splice
                                // must stand down rather than be applied to a
                                // field `merge_overrides` rewrote to a literal.
                                overrides.insert(
                                    own,
                                    serde_json::json!([{"role": "user", "content": "replaced"}]),
                                );
                            }
                            if overrides_variant == 3 {
                                // Naming only the *other* dialect's field must
                                // NOT stand the splice down: that field is an
                                // ordinary appended extra here. An implementation
                                // testing a set of known array names instead of
                                // this plan's own field would decline, and
                                // dispatch a continuation body with no history at
                                // all — which variant 2 cannot catch, since there
                                // the splice is meant to stand down either way.
                                overrides.insert(other, Value::from(7));
                            }

                            for turn_index in 0..3 {
                                let program =
                                    cached.request_program(&SessionId::from("session"), turn_index);
                                assert!(
                                    program.is_some(),
                                    "expected prepared request: endpoint={endpoint_id} mode={mode:?} ti={turn_index}"
                                );
                                let splices = mode
                                    == ConversationContextMode::DeltasWithoutResponses
                                    && turn_index > 0;
                                assert_eq!(
                                    program.and_then(|(program, _)| (program.reply_count != 0)
                                        .then_some(program.reply_count)),
                                    splices.then_some(turn_index),
                                    "wrong splice reservation: endpoint={endpoint_id} mode={mode:?} ti={turn_index}"
                                );
                                // Declining the cache is safe and invisible to the
                                // comparison below — a build that spliced nothing
                                // would reformat live and still agree — so count
                                // the dispatches that actually took the spliced
                                // path. Without this the whole saving could be
                                // gone with every assertion still passing.
                                let before = SPLICED_DISPATCHES.get();
                                // The splice counter above is blind to the hits
                                // that splice nothing — turn 0, and every turn of
                                // the static modes — which is most of this matrix
                                // and all of the input-array dialects' saving.
                                // Count the cache hit itself so declining is
                                // visible on its own.
                                let hits_before = CACHE_HITS.get();
                                let from_cache = dispatch_turn(
                                    cached.clone(),
                                    endpoint.as_ref(),
                                    turn_index,
                                    &overrides,
                                );
                                assert_eq!(
                                    CACHE_HITS.get() - hits_before,
                                    1,
                                    "dispatch did not take the precomputed plan: \
                                     endpoint={endpoint_id} mode={mode:?} \
                                     overrides={overrides_variant} ti={turn_index}"
                                );
                                assert_eq!(
                                    SPLICED_DISPATCHES.get() - before,
                                    // Everything but an override replacing this
                                    // plan's own array field must splice.
                                    u64::from(splices && overrides_variant != 2),
                                    "spliced-dispatch count: endpoint={endpoint_id} mode={mode:?} \
                                     overrides={overrides_variant} ti={turn_index}"
                                );
                                let from_format = dispatch_turn(
                                    uncached.clone(),
                                    endpoint.as_ref(),
                                    turn_index,
                                    &overrides,
                                );
                                assert_eq!(
                                    from_cache, from_format,
                                    "byte divergence: endpoint={endpoint_id} mode={mode:?} max_tokens={with_max_tokens} extra_body={with_extra_body} overrides={overrides_variant} turn={turn_index}"
                                );
                                // The cached plan on its own carries only the
                                // authored turns, so a continuation body that
                                // equals it never spliced anything and the row
                                // above would have compared two unspliced bodies.
                                // Not asserted for the array-replacing override,
                                // which is meant to leave nothing to splice.
                                if splices && overrides_variant != 2 {
                                    let (program, owner) = program
                                        .expect("continuation must use a direct program entry");
                                    let aiperf_core::segment_store::program::RequestPlan::Program {
                                        program: id,
                                        spec,
                                    } = program.plan
                                    else {
                                        panic!("expected program")
                                    };
                                    assert!(
                                        owner
                                            .envelope(spec)
                                            .unwrap()
                                            .materialize_standalone()
                                            .is_err()
                                    );
                                    assert!(owner.arena.splice_keys(id).unwrap().next().is_some());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn non_boolean_stream_is_read_with_python_truthiness() {
        // The oracle reads the merged `stream` with Python truthiness and sends
        // the authored literal unchanged, so a non-boolean value must decide
        // streaming rather than fail the request. The endpoint formatter uses
        // the same rule to negotiate `stream_options`, so the two layers agree.
        for (authored, expected_streaming) in [
            (Value::from(1), true),
            (Value::from(-2), true),
            (Value::from(0.5), true),
            (Value::from("yes"), true),
            (serde_json::json!([0]), true),
            (serde_json::json!({"any": "object"}), true),
            (Value::from(0), false),
            (Value::from(0.0), false),
            (Value::from(""), false),
            (serde_json::json!([]), false),
            (serde_json::json!({}), false),
            (Value::Null, false),
        ] {
            let mut object = serde_json::Map::new();
            object.insert("model".into(), Value::String("model".into()));
            object.insert("stream".into(), authored.clone());
            let plan = BodyPlan::from_object(&object).unwrap();
            let (effective, stream_fix) = effective_from_plan(
                &plan,
                &Turn::default(),
                "primary-model",
                true,
                true,
                &Overrides::new(),
            )
            .unwrap_or_else(|error| {
                panic!("a non-boolean stream {authored} must not fail dispatch: {error}")
            });
            assert_eq!(
                effective.streaming, expected_streaming,
                "stream {authored} must decide streaming by truthiness"
            );
            assert_eq!(
                stream_fix, None,
                "a streaming-capable endpoint keeps the authored stream {authored}"
            );
        }

        // A non-empty array of objects is spliced rather than read as a
        // literal, so it falls back to the configured streaming flag.
        let mut wires = serde_json::Map::new();
        wires.insert("model".into(), Value::String("model".into()));
        wires.insert("stream".into(), serde_json::json!([{}]));
        let plan = BodyPlan::from_object(&wires).unwrap();
        let (effective, stream_fix) = effective_from_plan(
            &plan,
            &Turn::default(),
            "primary-model",
            true,
            true,
            &Overrides::new(),
        )
        .expect("an array-of-objects stream is not read as a literal");
        assert!(effective.streaming);
        assert_eq!(stream_fix, None);
    }

    #[test]
    fn reported_metadata_matches_the_dispatched_body_across_overrides() {
        // `effective_from_plan` reports what the *plan* carries once overrides are
        // folded in, not what the override set asked for — the two differ whenever
        // a later cap name shadows an earlier one, or the plan declares a field the
        // overrides do not. Reading the override set instead would make the runtime
        // dispatch one body and record different metadata, silently.
        for endpoint_id in ["chat", "responses", "messages"] {
            for with_max_tokens in [false, true] {
                for overrides_variant in 0..3 {
                    let mut pool = LayeredSegmentBuilder::new();
                    let turns = vec![text_turn(&mut pool, b"hello", with_max_tokens, false)];
                    let mut data = single_conversation_dataset(
                        ConversationContextMode::MessageArrayWithResponses,
                        turns,
                        Arc::new(pool.freeze().unwrap()),
                    );
                    let endpoint = prepare_endpoint(endpoint_id);
                    data.lower_programs(endpoint.as_ref(), "primary-model")
                        .unwrap();

                    let overrides = match overrides_variant {
                        0 => Overrides::new(),
                        1 => {
                            let mut overrides = Overrides::new();
                            overrides.set_model("override-model");
                            overrides.set_stream(true);
                            overrides
                        }
                        // `max_tokens` is read before `max_completion_tokens`, so a
                        // plan carrying the latter shadows this override.
                        _ => {
                            let mut overrides = Overrides::new();
                            overrides.set_max_tokens("max_tokens", 99);
                            overrides
                        }
                    };

                    let mut session =
                        ConversationSession::new(Arc::new(data), SessionId::from("session"))
                            .unwrap();
                    session.advance_to(0).unwrap();
                    let request = session
                        .materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint.as_ref(),
                            "primary-model",
                            CreditPhase::Profiling,
                            &overrides,
                            None,
                        )
                        .unwrap();
                    let body: Value =
                        serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
                    let case = format!(
                        "endpoint={endpoint_id} max_tokens={with_max_tokens} overrides={overrides_variant}"
                    );

                    if let Some(model) = body.get("model") {
                        assert_eq!(
                            *model,
                            Value::String(request.model.clone()),
                            "model: {case}"
                        );
                    }
                    if let Some(stream) = body.get("stream") {
                        assert_eq!(*stream, Value::Bool(request.streaming), "stream: {case}");
                    }
                    // The reported cap is the last of these the body declares.
                    let dispatched_cap =
                        ["max_tokens", "max_completion_tokens", "max_output_tokens"]
                            .iter()
                            .filter_map(|field| body.get(*field))
                            .next_back();
                    if let Some(cap) = dispatched_cap {
                        assert_eq!(
                            *cap,
                            Value::from(request.max_tokens.unwrap()),
                            "max tokens: {case}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn warmup_phase_uses_its_compiled_program_with_system_folding() {
        // Warmup owns a separate envelope so phase-dependent system folding
        // cannot accidentally reuse the profiling formatter's preparation.
        let mut pool = LayeredSegmentBuilder::new();
        let system = pool
            .intern_text(
                String::from("system"),
                Bytes::from_static(b"be terse"),
                u32::try_from(vec![1].len()).unwrap(),
            )
            .unwrap();
        let system_turn_text = pool
            .intern_text(
                String::from("system"),
                Bytes::from_static(b"base"),
                u32::try_from(vec![2, 3].len()).unwrap(),
            )
            .unwrap();
        let system_turn = Turn {
            role: Some(String::from("system")),
            content: smallvec![ContentGroup {
                kind: MediaKind::Text,
                name: "".into(),
                handles: smallvec![system_turn_text],
                uuids: smallvec![],
                intentional_empty: false,
            }],
            input_tokens: Some(1),
            ..Turn::default()
        };
        let mut conversation = Conversation::new("session");
        conversation.context_mode = Some(ConversationContextMode::MessageArrayWithResponses);
        conversation.system = Some(system);
        conversation.turns = vec![system_turn];
        let mut dataset = Dataset::new(
            vec![conversation],
            Arc::new(pool.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::MessageArrayWithResponses,
        )
        .unwrap();
        let endpoint = prepare_endpoint("chat");
        dataset
            .lower_programs(endpoint.as_ref(), "primary-model")
            .unwrap();
        assert!(dataset.has_prepared_request(&SessionId::from("session"), 0));
        let dataset = Arc::new(dataset);

        let mut warmup_session =
            ConversationSession::new(dataset.clone(), SessionId::from("session")).unwrap();
        warmup_session.advance_to(0).unwrap();
        let hits_before = CACHE_HITS.get();
        let warmup_body = warmup_session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                "primary-model",
                CreditPhase::Warmup,
                &Overrides::new(),
                None,
            )
            .unwrap()
            .body
            .to_wire()
            .unwrap();
        assert_eq!(CACHE_HITS.get(), hits_before + 1);
        let profiling_body = dispatch_turn(dataset, endpoint.as_ref(), 0, &Overrides::new());
        assert_eq!(CACHE_HITS.get(), hits_before + 2);
        // The system merge has no phase branch, so both bodies agree.
        assert_eq!(warmup_body, profiling_body);
        let warmup: Value = serde_json::from_slice(&warmup_body).unwrap();
        assert_eq!(warmup["messages"][0]["content"], "be terse\n\nbase");
    }

    #[test]
    fn ineligible_turns_and_endpoints_are_never_cached() {
        // Token-native dispatch has no reusable message-array body plan to cache
        // (`precomputable_body() == false`).
        let endpoint_id = "vllm_generate";
        let mut pool = LayeredSegmentBuilder::new();
        let turn = text_turn(&mut pool, b"x", true, false);
        let mut dataset = single_conversation_dataset(
            ConversationContextMode::MessageArrayWithResponses,
            vec![turn],
            Arc::new(pool.freeze().unwrap()),
        );
        let endpoint = prepare_endpoint(endpoint_id);
        dataset
            .lower_programs(endpoint.as_ref(), "primary-model")
            .unwrap();
        assert!(
            !dataset.has_prepared_request(&SessionId::from("session"), 0),
            "endpoint {endpoint_id} must not be cached"
        );

        let mut pool = LayeredSegmentBuilder::new();
        let raw = pool
            .intern_raw(Bytes::from_static(br#"{"messages":[]}"#))
            .unwrap();
        let override_turn = Turn {
            endpoint: Some("responses".into()),
            content: smallvec![ContentGroup {
                kind: MediaKind::Text,
                name: "".into(),
                handles: smallvec![
                    pool.intern_text("user", Bytes::from_static(b"ov"), 1)
                        .unwrap()
                ],
                uuids: smallvec![],
                intentional_empty: false,
            }],
            input_tokens: Some(1),
            ..Turn::default()
        };
        let raw_turn = Turn {
            body: Turn::dispatch_body(Some(raw), None, &[]),
            input_tokens: Some(1),
            ..Turn::default()
        };
        let mut dataset = single_conversation_dataset(
            ConversationContextMode::MessageArrayWithResponses,
            vec![override_turn, raw_turn],
            Arc::new(pool.freeze().unwrap()),
        );
        let endpoint = prepare_endpoint("chat");
        dataset
            .lower_programs(endpoint.as_ref(), "primary-model")
            .unwrap();
        assert!(
            !dataset.has_prepared_request(&SessionId::from("session"), 0),
            "per-turn endpoint override must not be cached"
        );
        assert!(
            dataset.has_prepared_request(&SessionId::from("session"), 1),
            "raw body turn must retain its explicit request plan"
        );

        let mut pool = LayeredSegmentBuilder::new();
        let dag_turn = text_turn(&mut pool, b"graph", false, false);
        let mut conversation = Conversation::new("session");
        conversation.context_mode = Some(ConversationContextMode::MessageArrayWithResponses);
        conversation.turns = vec![dag_turn];
        conversation.dag = Some(crate::dataset::model::DagMetadata {
            branches: Default::default(),
            is_root: true,
            agent_depth: 0,
            parent_conversation_id: None,
            root_conversation_id: SessionId::from("session"),
        });
        let mut dataset = Dataset::new(
            vec![conversation],
            Arc::new(pool.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::MessageArrayWithResponses,
        )
        .unwrap();
        let endpoint = prepare_endpoint("chat");
        dataset
            .lower_programs(endpoint.as_ref(), "primary-model")
            .unwrap();
        assert!(
            !dataset.has_prepared_request(&SessionId::from("session"), 0),
            "graph/DAG conversation must not be cached"
        );
    }

    #[test]
    fn cached_first_turn_byte_identical_for_input_array_and_without_responses_modes() {
        // Input-array dialects (embeddings, image_retrieval) and both WithoutResponses
        // context modes now precompute their response-independent first turn. The
        // cached plan must dispatch byte-identically to per-request formatting.
        fn check(
            endpoint_id: &str,
            mode: ConversationContextMode,
            store: Arc<LayeredSegmentStore>,
            turn: Turn,
        ) {
            let base = single_conversation_dataset(mode, vec![turn], store);
            let endpoint = prepare_endpoint(endpoint_id);

            let mut cached_ds = base.clone();

            cached_ds
                .lower_programs(endpoint.as_ref(), "primary-model")
                .unwrap();

            let uncached_ds = base;

            let cached = Arc::new(cached_ds);
            let uncached = Arc::new(uncached_ds);
            assert!(
                cached.has_prepared_request(&SessionId::from("session"), 0),
                "expected cached first-turn plan: endpoint={endpoint_id} mode={mode:?}"
            );
            assert_eq!(
                dispatch_turn(cached, endpoint.as_ref(), 0, &Overrides::new()),
                dispatch_turn(uncached, endpoint.as_ref(), 0, &Overrides::new()),
                "cached first-turn body must match live formatting: endpoint={endpoint_id} mode={mode:?}"
            );
        }

        for mode in [
            ConversationContextMode::MessageArrayWithResponses,
            ConversationContextMode::DeltasWithoutResponses,
            ConversationContextMode::MessageArrayWithoutResponses,
        ] {
            let mut pool = LayeredSegmentBuilder::new();
            let turn = text_turn(&mut pool, b"embed me", false, false);
            check("embeddings", mode, Arc::new(pool.freeze().unwrap()), turn);

            let mut pool = LayeredSegmentBuilder::new();
            let text = pool
                .intern_text(
                    String::from("user"),
                    Bytes::from_static(b"look"),
                    u32::try_from(vec![9].len()).unwrap(),
                )
                .unwrap();
            let image = pool
                .intern_media(MediaKind::Image, Bytes::from_static(b"http://a"))
                .unwrap();
            check(
                "image_retrieval",
                mode,
                Arc::new(pool.freeze().unwrap()),
                content_turn(text, Some(image)),
            );

            let mut pool = LayeredSegmentBuilder::new();
            let turn = text_turn(&mut pool, b"chat me", false, false);
            check("chat", mode, Arc::new(pool.freeze().unwrap()), turn);
        }
    }

    #[test]
    fn same_text_different_media_turns_keep_distinct_programs_and_wire() {
        let mut pool = LayeredSegmentBuilder::new();
        let text = pool
            .intern_text(
                String::from("user"),
                Bytes::from_static(b"look"),
                u32::try_from(vec![9].len()).unwrap(),
            )
            .unwrap();
        let image_a = pool
            .intern_media(MediaKind::Image, Bytes::from_static(b"http://a"))
            .unwrap();
        let image_b = pool
            .intern_media(MediaKind::Image, Bytes::from_static(b"http://b"))
            .unwrap();
        let mut conversation = Conversation::new("session");
        conversation.context_mode = Some(ConversationContextMode::MessageArrayWithResponses);
        conversation.turns = vec![
            content_turn(text, Some(image_a)),
            content_turn(text, Some(image_b)),
        ];
        let mut dataset = Dataset::new(
            vec![conversation],
            Arc::new(pool.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::MessageArrayWithResponses,
        )
        .unwrap();
        let endpoint = prepared_chat();
        dataset
            .lower_programs(endpoint.as_ref(), "primary-model")
            .unwrap();
        let first = dataset
            .request_program(&SessionId::from("session"), 0)
            .unwrap()
            .0
            .plan;
        let second = dataset
            .request_program(&SessionId::from("session"), 1)
            .unwrap()
            .0
            .plan;
        assert_ne!(
            first, second,
            "distinct media must not share a prompt program"
        );
        let dataset = Arc::new(dataset);
        let left = dispatch_turn(dataset.clone(), endpoint.as_ref(), 0, &Overrides::new());
        let right = dispatch_turn(dataset, endpoint.as_ref(), 1, &Overrides::new());
        assert_ne!(left, right);
    }

    /// Build a `*WithoutResponses` continuation body, optionally with the
    /// dataset (and the captured reply) lowered to spliceable wires.
    ///
    /// `lower == false` is the reference: nothing carries `lowered`, so every
    /// turn — authored and captured alike — is rendered from its composed media
    /// on the live path, which is what the spliced path must reproduce byte for
    /// byte.
    ///
    /// `expect_lowered` pins the candidate's Program plan arm, independently of
    /// byte parity, so both sides cannot silently use unprepared formatting.
    fn continuation_body(
        endpoint: &dyn PreparedEndpoint,
        mode: ConversationContextMode,
        turns: Vec<Turn>,
        store: Arc<LayeredSegmentStore>,
        phase: CreditPhase,
        lower: bool,
        expect_lowered: bool,
    ) -> Bytes {
        let mut dataset = single_conversation_dataset(mode, turns, store);
        let lowerer = ShapeLowerer::for_descriptor_id(endpoint.descriptor().id).unwrap();
        if lower {
            dataset.lower_programs(endpoint, "primary-model").unwrap();
            assert!(
                dataset.has_prepared_request(&SessionId::from("session"), 0),
                "candidate must have a prepared request, not the unprepared reference path"
            );
            if expect_lowered {
                assert!(matches!(
                    dataset
                        .request_program(&SessionId::from("session"), 0)
                        .unwrap()
                        .0
                        .plan,
                    aiperf_core::segment_store::program::RequestPlan::Program { .. }
                ));
            }
        }
        let mut session =
            ConversationSession::new(Arc::new(dataset), SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        let mut reply = EndpointTurn {
            role: Some("assistant".into()),
            texts: vec![Media::new(vec!["prior reply".to_string()])],
            ..EndpointTurn::default()
        };
        if lower {
            reply.lowered = Some(lowerer.lower_turn(&reply).unwrap());
        }
        session.capture_response(reply, 3, Some(0)).unwrap();
        session.advance_to(1).unwrap();
        session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint,
                "primary-model",
                phase,
                &Overrides::new(),
                None,
            )
            .unwrap()
            .body
            .to_wire()
            .unwrap()
    }

    /// The spliced resolution drops a lowered turn's composed media and role
    /// because the formatter cannot reach them. If that were ever untrue the
    /// dispatched body would silently differ from the rendered one, so pin the
    /// two against each other across the message-array dialects, both phases,
    /// and both authored-turn shapes.
    ///
    /// Warmup is the load-bearing half: it re-renders the first turn from its
    /// media to fold the system prompt in, so it must stay off the spliced path.
    #[test]
    fn spliced_continuation_body_matches_the_rendered_one() {
        for endpoint_id in ["chat", "responses", "messages"] {
            let endpoint = prepare_endpoint(endpoint_id);
            for phase in [CreditPhase::Profiling, CreditPhase::Warmup] {
                for with_max_tokens in [false, true] {
                    let build = |lower: bool| {
                        let mut pool = LayeredSegmentBuilder::new();
                        let turns = vec![
                            text_turn(&mut pool, b"hello world", with_max_tokens, false),
                            text_turn(&mut pool, b"second turn", with_max_tokens, false),
                        ];
                        continuation_body(
                            endpoint.as_ref(),
                            ConversationContextMode::DeltasWithoutResponses,
                            turns,
                            Arc::new(pool.freeze().unwrap()),
                            phase,
                            lower,
                            true,
                        )
                    };
                    assert_eq!(
                        build(true),
                        build(false),
                        "spliced/rendered divergence: endpoint={endpoint_id} phase={phase:?} \
                         max_tokens={with_max_tokens}"
                    );
                }
            }
        }
    }

    /// Authored snapshots compile without changing their prefix-diff semantics;
    /// compare the candidate program against unprepared formatting.
    #[test]
    fn authored_snapshot_turns_are_unaffected_by_lowering() {
        let endpoint = prepare_endpoint("chat");
        let build = |lower: bool| {
            let mut pool = LayeredSegmentBuilder::new();
            let mut snapshot = |messages: Value| {
                let handle = pool
                    .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
                    .unwrap();
                Turn {
                    role: Some(String::from("user")),
                    raw_messages: Some(handle),
                    input_tokens: Some(2),
                    ..Turn::default()
                }
            };
            let turns = vec![
                snapshot(serde_json::json!([{"role": "user", "content": "first"}])),
                snapshot(serde_json::json!([
                    {"role": "user", "content": "first"},
                    {"role": "user", "content": "second"},
                ])),
            ];
            continuation_body(
                endpoint.as_ref(),
                ConversationContextMode::MessageArrayWithoutResponses,
                turns,
                Arc::new(pool.freeze().unwrap()),
                CreditPhase::Profiling,
                lower,
                // The control, inverted: these authored `raw_messages` snapshots
                // must come through the lowering pass untouched, which is the
                // whole claim this test makes.
                false,
            )
        };
        let body = build(true);
        assert_eq!(body, build(false));
        let parsed: Value = serde_json::from_slice(&body).unwrap();
        // Turn 0's snapshot, the captured reply, then turn 1's one-message delta.
        assert_eq!(parsed["messages"].as_array().unwrap().len(), 3);
        assert_eq!(parsed["messages"][1]["content"], "prior reply");
    }

    fn function_call_output_turn(pool: &mut LayeredSegmentBuilder, call_ids: &[&str]) -> Turn {
        let messages: Vec<Value> = call_ids
            .iter()
            .map(|id| {
                serde_json::json!({
                    "role": "tool",
                    "function_call_output": {
                        "call_id": id,
                        "output": "{\"temp\":72}",
                    }
                })
            })
            .collect();
        let handle = pool
            .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
            .unwrap();
        Turn {
            role: Some(String::from("tool")),
            raw_messages: Some(handle),
            input_tokens: Some(2),
            ..Turn::default()
        }
    }

    /// A tool-result turn whose `call_id`s all match the preceding assistant's
    /// emitted calls must pass validation, while a mismatched call_id must fail
    /// with a typed error naming the unknown call_id.
    #[test]
    fn tool_result_call_id_matches_passes_and_mismatch_fails() {
        let mut pool = LayeredSegmentBuilder::new();
        // Turn 0: user prompt (use text_turn helper)
        let user = text_turn(&mut pool, b"hello", false, false);
        // Turn 1: user-authored tool-result referencing call_id "call_1"
        let tool_result = function_call_output_turn(&mut pool, &["call_1"]);
        let turns = vec![user, tool_result];
        let dataset = Arc::new(single_conversation_dataset(
            ConversationContextMode::DeltasWithoutResponses,
            turns,
            Arc::new(pool.freeze().unwrap()),
        ));

        let mut session = ConversationSession::new(dataset, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();

        // Capture assistant reply with emitted call_id "call_1" (matching)
        let reply = EndpointTurn {
            role: Some("assistant".into()),
            raw_messages: Some(vec![serde_json::json!({
                "role": "assistant",
                "content": null,
                "function_call": {
                    "name": "get_weather",
                    "arguments": "{\"city\":\"SF\"}",
                    "call_id": "call_1",
                }
            })]),
            ..EndpointTurn::default()
        };
        session.capture_response(reply, 3, Some(0)).unwrap();

        // Validation: call_1 matches → succeeds
        session.advance_to(1).unwrap();
        assert!(
            session.validate_tool_result_call_ids().is_ok(),
            "matching call_id should pass validation"
        );

        // Now test mismatch: capture reply with "call_abc", tool-result has "call_xyz"
        let mut pool2 = LayeredSegmentBuilder::new();
        let user2 = text_turn(&mut pool2, b"test", false, false);
        let tool_result2 = function_call_output_turn(&mut pool2, &["call_xyz"]);
        let dataset2 = Arc::new(single_conversation_dataset(
            ConversationContextMode::DeltasWithoutResponses,
            vec![user2, tool_result2],
            Arc::new(pool2.freeze().unwrap()),
        ));
        let mut session2 = ConversationSession::new(dataset2, SessionId::from("session")).unwrap();
        session2.advance_to(0).unwrap();
        let reply2 = EndpointTurn {
            role: Some("assistant".into()),
            raw_messages: Some(vec![serde_json::json!({
                "role": "assistant",
                "content": null,
                "function_call": {
                    "name": "get_weather",
                    "arguments": "{\"city\":\"SF\"}",
                    "call_id": "call_abc",
                }
            })]),
            ..EndpointTurn::default()
        };
        session2.capture_response(reply2, 3, Some(0)).unwrap();
        session2.advance_to(1).unwrap();
        let err = session2.validate_tool_result_call_ids().unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("call_xyz"),
            "error must name the unknown call_id: {msg}"
        );
    }

    #[test]
    fn precomputed_dataset_declines_stale_tool_result_plan() {
        let mut pool = LayeredSegmentBuilder::new();
        let user = text_turn(&mut pool, b"weather?", false, false);
        let tool_messages = serde_json::json!([{
            "role": "tool",
            "tool_call_id": "call_stale",
            "content": "{\"temp\":72}",
        }]);
        let handle = pool
            .intern_raw(Bytes::from(serde_json::to_vec(&tool_messages).unwrap()))
            .unwrap();
        let tool_result = Turn {
            role: Some(String::from("tool")),
            raw_messages: Some(handle),
            input_tokens: Some(2),
            ..Turn::default()
        };
        let base = single_conversation_dataset(
            ConversationContextMode::DeltasWithoutResponses,
            vec![user, tool_result],
            Arc::new(pool.freeze().unwrap()),
        );
        let endpoint = prepare_endpoint("chat");
        let mut cached = base.clone();
        cached
            .lower_programs(endpoint.as_ref(), "primary-model")
            .unwrap();
        assert!(
            matches!(
                cached
                    .request_program(&SessionId::from("session"), 1)
                    .unwrap()
                    .0
                    .plan,
                aiperf_core::segment_store::program::RequestPlan::Program { .. }
            ),
            "recorded tool results compile wires but must still validate captured IDs at dispatch"
        );
        let uncached = base;

        let mut previous_error = None;
        for dataset in [Arc::new(cached), Arc::new(uncached)] {
            let mut session =
                ConversationSession::new(dataset, SessionId::from("session")).unwrap();
            session.advance_to(0).unwrap();
            session
                .capture_response(
                    EndpointTurn {
                        role: Some("assistant".into()),
                        raw_messages: Some(vec![serde_json::json!({
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "call_live",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": "{}"},
                            }],
                        })]),
                        lowered: Some(smallvec::smallvec![Bytes::from_static(
                            br#"{"role":"assistant","tool_calls":[{"id":"call_live","type":"function","function":{"name":"get_weather","arguments":"{}"}}]}"#,
                        )]),
                        ..EndpointTurn::default()
                    },
                    3,
                    Some(0),
                )
                .unwrap();
            session.advance_to(1).unwrap();
            let before = CACHE_HITS.get();
            let error = session
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    "primary-model",
                    CreditPhase::Profiling,
                    &Overrides::new(),
                    None,
                )
                .unwrap_err();
            assert!(matches!(error, DatasetError::Validation(_)), "{error}");
            assert!(error.to_string().contains("call_stale"), "{error}");
            assert!(error.to_string().contains("call_live"), "{error}");
            if let Some(expected) = &previous_error {
                assert_eq!(&error.to_string(), expected);
            } else {
                previous_error = Some(error.to_string());
            }
            assert_eq!(
                CACHE_HITS.get(),
                before,
                "invalid row must not use a cached plan"
            );
        }
    }

    #[test]
    fn tool_result_id_shapes_are_validated_after_precompute() {
        let cases = [
            (
                "chat null",
                "chat",
                serde_json::json!({"role": "tool", "tool_call_id": null, "content": "{}"}),
                Some("tool_call_id"),
            ),
            (
                "chat missing",
                "chat",
                serde_json::json!({"role": "tool", "content": "{}"}),
                Some("tool_call_id"),
            ),
            (
                "chat empty",
                "chat",
                serde_json::json!({"role": "tool", "tool_call_id": "", "content": "{}"}),
                Some("tool_call_id"),
            ),
            (
                "chat number",
                "chat",
                serde_json::json!({"role": "tool", "tool_call_id": 7, "content": "{}"}),
                Some("tool_call_id"),
            ),
            (
                "responses missing",
                "responses",
                serde_json::json!({"type": "function_call_output", "output": "{}"}),
                Some("call_id"),
            ),
            (
                "responses empty",
                "responses",
                serde_json::json!({"type": "function_call_output", "call_id": "", "output": "{}"}),
                Some("call_id"),
            ),
            (
                "responses number",
                "responses",
                serde_json::json!({"type": "function_call_output", "call_id": 7, "output": "{}"}),
                Some("call_id"),
            ),
            (
                "nested missing",
                "chat",
                serde_json::json!({"role": "tool", "function_call_output": {"output": "{}"}}),
                Some("call_id"),
            ),
            (
                "nested empty",
                "chat",
                serde_json::json!({"role": "tool", "function_call_output": {"call_id": "", "output": "{}"}}),
                Some("call_id"),
            ),
            (
                "nested number",
                "chat",
                serde_json::json!({"role": "tool", "function_call_output": {"call_id": 7, "output": "{}"}}),
                Some("call_id"),
            ),
            (
                "chat matching",
                "chat",
                serde_json::json!({"role": "tool", "tool_call_id": "call_live", "content": "{}"}),
                None,
            ),
        ];
        for (name, endpoint_id, message, expected_field) in cases {
            let mut pool = LayeredSegmentBuilder::new();
            let user = text_turn(&mut pool, b"weather?", false, false);
            let messages = serde_json::json!([message]);
            let handle = pool
                .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
                .unwrap();
            let result = Turn {
                raw_messages: Some(handle),
                input_tokens: Some(1),
                ..Turn::default()
            };
            let mut dataset = single_conversation_dataset(
                ConversationContextMode::DeltasWithoutResponses,
                vec![user, result],
                Arc::new(pool.freeze().unwrap()),
            );
            let endpoint = prepare_endpoint(endpoint_id);
            dataset
                .lower_programs(endpoint.as_ref(), "primary-model")
                .unwrap();
            assert!(
                matches!(
                    dataset
                        .request_program(&SessionId::from("session"), 1)
                        .unwrap()
                        .0
                        .plan,
                    aiperf_core::segment_store::program::RequestPlan::Program { .. }
                ),
                "{name} must use a direct program with dispatch-time ID validation"
            );
            assert_eq!(
                dataset
                    .request_program(&SessionId::from("session"), 1)
                    .unwrap()
                    .1
                    .recorded_results(0, 1)
                    .unwrap()
                    .invalid_field,
                expected_field,
                "{name} must retain the exact deferred invalid-ID field"
            );
            let mut session =
                ConversationSession::new(Arc::new(dataset), SessionId::from("session")).unwrap();
            session.advance_to(0).unwrap();
            session
            .capture_response(
                EndpointTurn {
                    raw_messages: Some(vec![serde_json::json!({
                        "role": "assistant",
                        "tool_calls": [{"id": "call_live", "type": "function", "function": {"name": "weather", "arguments": "{}"}}],
                    })]),
                    ..EndpointTurn::default()
                },
                1,
                Some(0),
            )
            .unwrap();
            session.advance_to(1).unwrap();
            let hits_before = CACHE_HITS.get();
            let materialized = session.materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                "primary-model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            );
            if let Some(field) = expected_field {
                let error = materialized.unwrap_err();
                assert!(
                    matches!(error, DatasetError::Validation(_)),
                    "{name}: {error}"
                );
                assert!(
                    error
                        .to_string()
                        .contains(&format!("missing or invalid {field}")),
                    "{name}: {error}"
                );
            } else {
                let body = materialized.unwrap().body.to_wire().unwrap();
                let body: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(body["messages"][2]["tool_call_id"], "call_live", "{name}");
            }
            assert_eq!(
                CACHE_HITS.get(),
                hits_before,
                "{name} bypassed live formatting"
            );
        }
    }

    #[test]
    fn raw_message_continuation_without_tool_results_keeps_cache_hit() {
        let mut pool = LayeredSegmentBuilder::new();
        let user = text_turn(&mut pool, b"first", false, false);
        let messages = serde_json::json!([{"role": "user", "content": "second"}]);
        let handle = pool
            .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
            .unwrap();
        let next = Turn {
            raw_messages: Some(handle),
            input_tokens: Some(1),
            ..Turn::default()
        };
        let mut dataset = single_conversation_dataset(
            ConversationContextMode::DeltasWithoutResponses,
            vec![user, next],
            Arc::new(pool.freeze().unwrap()),
        );
        let endpoint = prepare_endpoint("chat");
        dataset
            .lower_programs(endpoint.as_ref(), "primary-model")
            .unwrap();
        assert!(dataset.has_prepared_request(&SessionId::from("session"), 1));
        let mut session =
            ConversationSession::new(Arc::new(dataset), SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        session
            .capture_response(
                EndpointTurn {
                    lowered: Some(smallvec::smallvec![Bytes::from_static(
                        br#"{"role":"assistant","content":"reply"}"#,
                    )]),
                    ..EndpointTurn::default()
                },
                1,
                Some(0),
            )
            .unwrap();
        session.advance_to(1).unwrap();
        let hits_before = CACHE_HITS.get();
        let body = session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                "primary-model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap()
            .body
            .to_wire()
            .unwrap();
        assert_eq!(CACHE_HITS.get(), hits_before + 1);
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["messages"][2]["content"], "second");
    }

    /// The chat dialect emits `tool_calls[].id` on the assistant message and
    /// expects `tool_call_id` back on the tool message. A stale id in that
    /// shape must fail validation, not pass unchecked.
    #[test]
    fn chat_tool_call_id_mismatch_fails() {
        let build = |authored_id: &str| {
            let mut pool = LayeredSegmentBuilder::new();
            let user = text_turn(&mut pool, b"weather?", false, false);
            let messages = serde_json::json!([{
                "role": "tool",
                "tool_call_id": authored_id,
                "content": "{\"temp\":72}",
            }]);
            let handle = pool
                .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
                .unwrap();
            let tool_result = Turn {
                role: Some(String::from("tool")),
                raw_messages: Some(handle),
                input_tokens: Some(2),
                ..Turn::default()
            };
            let dataset = Arc::new(single_conversation_dataset(
                ConversationContextMode::DeltasWithoutResponses,
                vec![user, tool_result],
                Arc::new(pool.freeze().unwrap()),
            ));
            let mut session =
                ConversationSession::new(dataset, SessionId::from("session")).unwrap();
            session.advance_to(0).unwrap();
            session
                .capture_response(
                    EndpointTurn {
                        role: Some("assistant".into()),
                        raw_messages: Some(vec![serde_json::json!({
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "call_live",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": "{}"},
                            }],
                        })]),
                        ..EndpointTurn::default()
                    },
                    3,
                    Some(0),
                )
                .unwrap();
            session.advance_to(1).unwrap();
            session.validate_tool_result_call_ids()
        };

        assert!(build("call_live").is_ok(), "live id must pass");
        let msg = build("call_stale").unwrap_err().to_string();
        assert!(msg.contains("call_stale"), "must name the stale id: {msg}");
        assert!(
            msg.contains("call_live"),
            "must name what was emitted: {msg}"
        );
    }

    /// The Responses dialect emits type-tagged items rather than a message with
    /// `tool_calls`, so the extractors must read `call_id` off both sides of
    /// that shape too.
    #[test]
    fn responses_type_tagged_call_ids_are_correlated() {
        let emitted = extract_emitted_call_ids(&[serde_json::json!({
            "type": "function_call",
            "call_id": "call_resp",
            "name": "get_weather",
            "arguments": "{}",
        })]);
        assert_eq!(emitted, vec!["call_resp".to_string()]);

        let referenced = extract_tool_result_call_ids(&[serde_json::json!({
            "type": "function_call_output",
            "call_id": "call_resp",
            "output": "{\"temp\":72}",
        })]);
        assert_eq!(referenced, vec!["call_resp".to_string()]);

        // A plain message carries neither, and must not be mistaken for one.
        assert!(
            extract_emitted_call_ids(&[serde_json::json!({
                "type": "message",
                "content": "hello",
            })])
            .is_empty()
        );
    }

    /// The streaming scan must answer exactly what the `Value`-based reference
    /// extractors answer.
    ///
    /// Every shape that is easy to get subtly wrong is here: a message with no
    /// tool results, several results in one array, the nested output
    /// object, a `null` id (present but invalid), a non-object nested output,
    /// duplicate keys, escaped ids, and non-object array elements. A mutant
    /// that drops the nested extraction, treats `null` as absent, or stops
    /// borrowing escaped strings fails on the corresponding row.
    #[test]
    fn recorded_tool_results_scan_matches_the_value_extractors() {
        let cases: Vec<&[u8]> = vec![
            br#"[]"#,
            br#"[{"role":"user","content":"hello"}]"#,
            br#"[{"role":"tool","tool_call_id":"call_1","content":"a"},
                 {"role":"tool","tool_call_id":"call_2","content":"b"}]"#,
            br#"[{"role":"assistant","tool_calls":[]},
                 {"role":"tool","tool_call_id":"call_3"}]"#,
            br#"[{"type":"function_call_output","call_id":"call_4","output":"{}"}]"#,
            br#"[{"type":"custom_tool_call_output","call_id":"call_5","output":"{}"}]"#,
            br#"[{"role":"tool","function_call_output":{"call_id":"call_6","output":"{}"}}]"#,
            br#"[{"role":"tool","custom_tool_call_output":{"call_id":"call_7","output":"{}"}}]"#,
            br#"[{"role":"tool","function_call_output":{"output":"{}"}}]"#,
            br#"[{"role":"tool","function_call_output":"not an object"}]"#,
            br#"[{"role":"tool","tool_call_id":null,"content":"{}"}]"#,
            br#"[{"role":"tool","content":"{}"}]"#,
            br#"[{"role":"tool","tool_call_id":7,"content":"{}"}]"#,
            br#"[{"role":"tool","tool_call_id":"","content":"{}"}]"#,
            br#"[{"type":"function_call_output","call_id":7,"output":"{}"}]"#,
            br#"[{"type":"function_call_output","output":"{}"}]"#,
            br#"["not an object",7,null,[1,2],{"role":"tool","tool_call_id":"call_8"}]"#,
            br#"[{"role":"tool","tool_call_id":"call_with_\"quote\"","content":"{}"}]"#,
            br#"[{"role":"tool","tool_call_id":"call_\u00e9","content":"{}"}]"#,
            br#"[{"role":"tool","tool_call_id":"first","tool_call_id":"second"}]"#,
            br#"[{"tool_call_id":"a","tool_call_id":7}]"#,
            br#"[{"role":"tool","tool_call_id":"call_a","function_call_output":{"call_id":"call_b"}}]"#,
            br#"[{"tool_call_id":"top","type":"function_call_output","call_id":"typed",
                 "function_call_output":{"call_id":"nested"}}]"#,
        ];
        for bytes in cases {
            let value: Value = serde_json::from_slice(bytes).unwrap();
            let messages = value.as_array().unwrap();
            let scan = scan_recorded_tool_results(bytes, Handle::new(0)).unwrap();
            assert_eq!(
                scan.ids,
                extract_tool_result_call_ids(messages),
                "ids differ for {}",
                String::from_utf8_lossy(bytes)
            );
            assert_eq!(
                scan.invalid_field,
                messages
                    .iter()
                    .filter_map(Value::as_object)
                    .find_map(invalid_tool_result_id_field),
                "invalid field differs for {}",
                String::from_utf8_lossy(bytes)
            );
        }
    }

    /// A non-array document stays a validation error and malformed JSON stays a
    /// wire error, exactly as the `Value` decode reported them.
    #[test]
    fn recorded_tool_results_scan_keeps_the_decode_errors() {
        assert!(matches!(
            scan_recorded_tool_results(b"{}", Handle::new(0)),
            Err(DatasetError::Validation(_))
        ));
        assert!(matches!(
            scan_recorded_tool_results(b"\"text\"", Handle::new(0)),
            Err(DatasetError::Validation(_))
        ));
        assert!(matches!(
            scan_recorded_tool_results(b"not json", Handle::new(0)),
            Err(DatasetError::InvalidWire(_))
        ));
        assert!(matches!(
            scan_recorded_tool_results(b"[", Handle::new(0)),
            Err(DatasetError::InvalidWire(_))
        ));
        assert!(scan_recorded_tool_results(b"[]", Handle::new(0)).is_ok());
    }

    /// A member the scanner drops is validated exactly as the whole-row
    /// `Value` decode validated it. `IgnoredAny` and a `&RawValue` capture skip
    /// number range and nesting depth, so every shape below was accepted by the
    /// scan while the `Value` reader rejected it — and `compile`'s `.ok()`
    /// turned that into "no recorded tool results" instead of the wire error.
    #[test]
    fn recorded_tool_results_scan_validates_dropped_members_like_the_value_reader() {
        let cases: Vec<Vec<u8>> = vec![
            // A member the six-key rules never read.
            br#"[{"role":"tool","tool_call_id":"call_1","content":"x","meta":1e400}]"#.to_vec(),
            // A tracked member holding an out-of-range number.
            br#"[{"role":"tool","tool_call_id":1e400,"content":"{}"}]"#.to_vec(),
            // A nested tracked member holding an out-of-range number.
            br#"[{"role":"tool","function_call_output":{"call_id":1e400}}]"#.to_vec(),
            // A first-key sentinel reparses its string as JSON, even in a
            // tracked member whose ordinary object fields are discarded.
            br#"[{"role":{"$serde_json::private::RawValue":"1e400"}}]"#.to_vec(),
            // Deep nesting in a member the rules never read.
            format!(
                r#"[{{"role":"tool","tool_call_id":"call_1","content":{}}}]"#,
                "[".repeat(200) + &"]".repeat(200)
            )
            .into_bytes(),
        ];
        for bytes in cases {
            let text = String::from_utf8_lossy(&bytes);
            assert!(serde_json::from_slice::<Value>(&bytes).is_err(), "{text}");
            assert!(
                matches!(
                    scan_recorded_tool_results(&bytes, Handle::new(0)),
                    Err(DatasetError::InvalidWire(_))
                ),
                "{text}"
            );
        }
    }

    #[test]
    fn recorded_tool_results_scan_rejects_invalid_raw_value_sentinels() {
        for field in [
            "tool_call_id",
            "role",
            "type",
            "call_id",
            "function_call_output",
            "custom_tool_call_output",
        ] {
            let bytes = format!(r#"[{{"{field}":{{"$serde_json::private::RawValue":"1e400"}}}}]"#);
            let error = serde_json::from_str::<Value>(&bytes).unwrap_err();
            let handle = Handle::new(0);
            assert!(matches!(
                scan_recorded_tool_results(bytes.as_bytes(), handle),
                Err(DatasetError::InvalidWire(message))
                    if message == format!("raw_messages handle {handle}: {error}")
            ));
        }
    }

    #[test]
    fn recorded_tool_results_scan_accepts_raw_value_sentinels() {
        let cases: Vec<&[u8]> = vec![
            br#"[{"tool_call_id":{"$serde_json::private::RawValue":"\"c\""}}]"#,
            br#"[{"role":{"$serde_json::private::RawValue":"\"tool\""}}]"#,
            br#"[{"type":{"$serde_json::private::RawValue":"\"function_call_output\""},
                 "call_id":{"$serde_json::private::RawValue":"\"c\""}}]"#,
            br#"[{"function_call_output":{"$serde_json::private::RawValue":"{\"call_id\":\"c\"}"}}]"#,
            br#"[{"custom_tool_call_output":{"call_id":{"$serde_json::private::RawValue":"\"c\""}}}]"#,
            br#"[{"$serde_json::private::RawValue":"{\"tool_call_id\":\"c\"}"}]"#,
            br#"[{"$serde_json::private::RawValue":"\"not a message\""}]"#,
            // A later sentinel is an ordinary member, not embedded JSON.
            br#"[{"tool_call_id":{"call_id":"c","$serde_json::private::RawValue":"1e400"}}]"#,
            br#"[{"tool_call_id":"c","$serde_json::private::RawValue":"1e400"}]"#,
        ];
        for bytes in cases {
            let value: Value = serde_json::from_slice(bytes).unwrap();
            let messages = value.as_array().unwrap();
            let scan = scan_recorded_tool_results(bytes, Handle::new(0)).unwrap();
            assert_eq!(scan.ids, extract_tool_result_call_ids(messages));
            assert_eq!(
                scan.invalid_field,
                messages
                    .iter()
                    .filter_map(Value::as_object)
                    .find_map(invalid_tool_result_id_field)
            );
        }
    }

    #[test]
    fn recorded_tool_results_scan_accepts_raw_value_document() {
        let cases: Vec<&[u8]> = vec![
            br#"{"$serde_json::private::RawValue":"[]"}"#,
            br#"{"$serde_json::private::RawValue":"[{\"tool_call_id\":\"c\"},{\"role\":\"tool\"}]"}"#,
        ];
        for bytes in cases {
            let value: Value = serde_json::from_slice(bytes).unwrap();
            let messages = value.as_array().unwrap();
            let scan = scan_recorded_tool_results(bytes, Handle::new(0)).unwrap();
            assert_eq!(scan.ids, extract_tool_result_call_ids(messages));
            assert_eq!(
                scan.invalid_field,
                messages
                    .iter()
                    .filter_map(Value::as_object)
                    .find_map(invalid_tool_result_id_field)
            );
        }
    }

    /// `capture_response` clears `turn.raw_messages` for any reply the caller
    /// already lowered (every chat/Responses/Anthropic dialect, via
    /// `capture_completed_reply`). Correlation must still work off the ids
    /// captured before that clear, not by re-reading `raw_messages` off the
    /// stored reply.
    #[test]
    fn tool_call_id_correlates_even_when_the_reply_is_lowered() {
        let mut pool = LayeredSegmentBuilder::new();
        let user = text_turn(&mut pool, b"weather?", false, false);
        let tool_result = function_call_output_turn(&mut pool, &["call_1"]);
        let dataset = Arc::new(single_conversation_dataset(
            ConversationContextMode::DeltasWithoutResponses,
            vec![user, tool_result],
            Arc::new(pool.freeze().unwrap()),
        ));
        let mut session = ConversationSession::new(dataset, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();

        let reply = EndpointTurn {
            role: Some("assistant".into()),
            raw_messages: Some(vec![serde_json::json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{}"},
                }],
            })]),
            lowered: Some(smallvec::smallvec![Bytes::from_static(b"{}")]),
            ..EndpointTurn::default()
        };
        session.capture_response(reply, 3, Some(0)).unwrap();
        session.advance_to(1).unwrap();

        assert!(
            session.validate_tool_result_call_ids().is_ok(),
            "a lowered reply's raw_messages is cleared, but its emitted call_id \
             must still have been captured before the clear"
        );
    }

    fn live_dataset_with_tools(rows: Vec<Vec<Value>>, first_tools: Option<Value>) -> Dataset {
        let mut pool = LayeredSegmentBuilder::new();
        let mut turns: Vec<Turn> = rows
            .into_iter()
            .map(|messages| Turn {
                raw_messages: Some(
                    pool.intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
                        .unwrap(),
                ),
                input_tokens: Some(1),
                ..Turn::default()
            })
            .collect();
        if let (Some(tools), Some(first)) = (first_tools, turns.first_mut()) {
            first.tools = Some(
                pool.intern_raw(Bytes::from(serde_json::to_vec(&tools).unwrap()))
                    .unwrap(),
            );
        }
        let mut conversation = Conversation::new("session");
        conversation.context_mode = Some(ConversationContextMode::DeltasWithoutResponses);
        conversation.has_live_delta_rows = true;
        conversation.turns = turns;
        Dataset::new(
            vec![conversation],
            Arc::new(pool.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap()
    }

    fn live_dataset(rows: Vec<Vec<Value>>) -> Dataset {
        live_dataset_with_tools(rows, None)
    }

    fn live_session(rows: Vec<Vec<Value>>) -> ConversationSession {
        ConversationSession::new(Arc::new(live_dataset(rows)), SessionId::from("session")).unwrap()
    }

    fn live_reply(calls: &[(&str, &str)]) -> EndpointTurn {
        EndpointTurn {
            raw_messages: Some(vec![serde_json::json!({
                "role": "assistant",
                "tool_calls": calls.iter().map(|(id, name)| serde_json::json!({
                    "id": id, "type": "function", "function": {"name": name, "arguments": "{}"}
                })).collect::<Vec<_>>()
            })]),
            ..EndpointTurn::default()
        }
    }

    fn live_message(turn: &EndpointTurn, index: usize) -> Value {
        serde_json::from_slice(&turn.lowered.as_ref().unwrap()[index]).unwrap()
    }

    #[test]
    fn captured_live_ids_are_encoded_once_and_borrowed_after_reply_lowering() {
        let calls = [("call\"\\\n雪", "shell"), ("second", "shell")];
        let mut session = live_session(vec![
            vec![serde_json::json!({"role":"user","content":"first"})],
            vec![serde_json::json!({"role":"user","content":"second"})],
        ]);
        session.advance_to(0).unwrap();
        let mut reply = live_reply(&calls);
        reply.lowered = Some(
            ShapeLowerer::for_descriptor_id("chat")
                .unwrap()
                .lower_turn(&reply)
                .unwrap(),
        );
        session.capture_response(reply, 3, Some(0)).unwrap();
        assert!(session.reply_context.replies[0].turn.raw_messages.is_none());
        let source = SessionProgramSource(&session, false);
        let values = source.hole_values(SpliceKey(0));
        assert_eq!(values.len(), 2);
        for (value, (id, _)) in values.iter().zip(calls) {
            assert_eq!(value.as_ref(), serde_json::to_vec(id).unwrap());
            assert_eq!(serde_json::from_slice::<String>(value).unwrap(), id);
        }
        assert_eq!(
            values.as_ptr(),
            session.reply_context.replies[0].live_id_wires.as_ptr()
        );
        assert!(source.hole_values(SpliceKey(1)).is_empty());
    }

    #[test]
    fn live_programs_compile_static_inheritance_and_first_system_role_once() {
        for dialect in ["chat", "responses"] {
            let endpoint = prepare_endpoint(dialect);
            let tools = (dialect == "chat").then(|| {
                serde_json::json!([
                    {"type":"function","function":{"name":"echo","parameters":{"type":"object"}}}
                ])
            });
            let source = live_dataset_with_tools(
                vec![
                    vec![
                        serde_json::json!({"content":"base","role":"system"}),
                        serde_json::json!({"role":"user","content":"first"}),
                    ],
                    vec![serde_json::json!({"role":"user","content":"second"})],
                    vec![serde_json::json!({"role":"user","content":"third"})],
                ],
                tools,
            );
            let mut store = LayeredSegmentBuilder::over(Arc::clone(source.segments())).unwrap();
            let system = store
                .intern_text(
                    String::from("system"),
                    Bytes::from_static(b"host \"context\""),
                    u32::try_from(vec![1].len()).unwrap(),
                )
                .unwrap();
            let mut conversations = source.conversations().to_vec();
            conversations[0].system = Some(system);
            let mut dataset = Dataset::new(
                conversations,
                Arc::new(store.freeze().unwrap()),
                Arc::clone(source.programs()),
                "sequential",
                ConversationContextMode::DeltasWithoutResponses,
            )
            .unwrap();
            let reference = Arc::new(dataset.clone());
            dataset
                .lower_programs(endpoint.as_ref(), "primary-model")
                .unwrap();
            for index in 0..3 {
                assert!(
                    dataset
                        .request_program(&SessionId::from("session"), index)
                        .is_some()
                );
            }
            let dataset = Arc::new(dataset);
            for index in 0..3 {
                let hits = CACHE_HITS.get();
                let actual =
                    dispatch_turn(dataset.clone(), endpoint.as_ref(), index, &Overrides::new());
                assert_eq!(CACHE_HITS.get(), hits + 1);
                let expected = dispatch_turn(
                    reference.clone(),
                    endpoint.as_ref(),
                    index,
                    &Overrides::new(),
                );
                assert_eq!(actual, expected, "{dialect} live program turn {index}");
                if dialect == "chat" && index == 0 {
                    let body: Value = serde_json::from_slice(&actual).unwrap();
                    assert_eq!(body["messages"][0]["content"], "host \"context\"\n\nbase");
                }
            }
        }
    }

    #[test]
    fn prepared_choice_count_follows_final_plan_without_decoding_wire_history() {
        let endpoint = prepare_endpoint("chat");
        let source = live_dataset(vec![vec![serde_json::json!({
            "role": "user", "content": "large history is carried as byte views"
        })]]);
        for compiled in [false, true] {
            for n in [None, Some(0), Some(1), Some(3)] {
                let mut dataset = source.clone();
                if compiled {
                    dataset
                        .lower_programs(endpoint.as_ref(), "primary-model")
                        .unwrap();
                }
                let mut session =
                    ConversationSession::new(Arc::new(dataset), SessionId::from("session"))
                        .unwrap();
                session.advance_to(0).unwrap();
                let mut overrides = Overrides::new();
                if let Some(n) = n {
                    overrides.insert("n", Value::from(n));
                }
                let request = session
                    .materialize_prepared(
                        &EndpointRequestMaterializer,
                        endpoint.as_ref(),
                        "primary-model",
                        CreditPhase::Profiling,
                        &overrides,
                        None,
                    )
                    .unwrap();
                assert_eq!(request.num_choices, Some(n.filter(|n| *n > 1).unwrap_or(1)));
                let payload: Value =
                    serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
                assert_eq!(
                    request.num_choices,
                    Some(aiperf_core::endpoints::extract_payload(&payload).num_choices)
                );
            }
        }
    }

    #[test]
    fn live_result_programs_patch_borrowed_ids_and_keep_historical_bindings() {
        let endpoint = prepare_endpoint("chat");
        let source = live_dataset(vec![
            vec![serde_json::json!({"role":"user","content":"first"})],
            vec![serde_json::json!({"role":"user","content":"gap"})],
            vec![
                serde_json::json!({"role":"tool","tool_call_id":"recorded0","name":"shell","content":"fake tool_call_id: recorded0"}),
                serde_json::json!({"role":"tool","tool_call_id":"recorded1","name":"shell","content":"second"}),
            ],
            vec![serde_json::json!({"role":"user","content":"after results"})],
        ]);
        let mut prepared = source.clone();
        prepared
            .lower_programs(endpoint.as_ref(), "primary-model")
            .unwrap();
        assert!(
            prepared
                .request_program(&SessionId::from("session"), 2)
                .unwrap()
                .0
                .live_results
                .is_some()
        );
        for target in [2, 3] {
            for replace_prompt in [false, true] {
                let mut overrides = Overrides::new();
                if replace_prompt {
                    overrides.insert(
                        "messages",
                        serde_json::json!([{"role":"user","content":"override"}]),
                    );
                }
                let mut actual = None;
                for (compiled, dataset) in [(true, prepared.clone()), (false, source.clone())] {
                    let mut session =
                        ConversationSession::new(Arc::new(dataset), SessionId::from("session"))
                            .unwrap();
                    for index in 0..=target {
                        session.advance_to(index).unwrap();
                        if index == target {
                            break;
                        }
                        let mut reply = if index == 0 {
                            live_reply(&[
                                ("live\"\\\n雪", "shell"),
                                ("other-long-live-id", "shell"),
                            ])
                        } else {
                            EndpointTurn {
                                raw_messages: Some(vec![
                                    serde_json::json!({"role":"assistant","content":"reply"}),
                                ]),
                                ..EndpointTurn::default()
                            }
                        };
                        reply.lowered = Some(
                            ShapeLowerer::for_descriptor_id("chat")
                                .unwrap()
                                .lower_turn(&reply)
                                .unwrap(),
                        );
                        session.capture_response(reply, 3, Some(0)).unwrap();
                    }
                    let hits = CACHE_HITS.get();
                    let request = session
                        .materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint.as_ref(),
                            "primary-model",
                            CreditPhase::Profiling,
                            &overrides,
                            None,
                        )
                        .unwrap();
                    assert_eq!(CACHE_HITS.get(), hits + u64::from(compiled));
                    let wire = request.body.to_wire().unwrap();
                    if compiled {
                        assert!(session.live_turns.iter().all(|slot| slot.get().is_none()));
                        assert_eq!(session.result_bindings[2].get(), Some(&0));
                        let source = SessionProgramSource(&session, false);
                        let ids = source.hole_values(SpliceKey(
                            crate::dataset::program_bindings::RESULT_SOURCE_TAG | 2,
                        ));
                        assert_eq!(
                            ids.as_ptr(),
                            session.reply_context.replies[0].live_id_wires.as_ptr()
                        );
                        // The same invocation reuses the validated binding.
                        assert_eq!(
                            session
                                .materialize_prepared(
                                    &EndpointRequestMaterializer,
                                    endpoint.as_ref(),
                                    "primary-model",
                                    CreditPhase::Profiling,
                                    &overrides,
                                    None,
                                )
                                .unwrap()
                                .body
                                .to_wire()
                                .unwrap(),
                            wire
                        );
                        actual = Some((wire, request.input_tokens));
                    } else {
                        assert_eq!(actual.as_ref().unwrap(), &(wire, request.input_tokens));
                    }
                }
            }
        }
    }

    #[test]
    fn live_result_programs_preserve_validation_before_prompt_overrides() {
        let endpoint = prepare_endpoint("chat");
        for (results, calls) in [
            (
                serde_json::json!([{"role":"tool","tool_call_id":"id"}]),
                vec![],
            ),
            (
                serde_json::json!([{"role":"tool","tool_call_id":"id"}]),
                vec![("one", "shell"), ("two", "shell")],
            ),
            (
                serde_json::json!([{"role":"tool","tool_call_id":null}]),
                vec![("one", "shell")],
            ),
            (
                serde_json::json!([{"role":"tool","tool_call_id":"id","name":"wrong"}]),
                vec![("one", "shell")],
            ),
            (
                serde_json::json!([{"role":"tool","tool_call_id":"same"},{"role":"tool","tool_call_id":"same"}]),
                vec![("one", "shell"), ("two", "shell")],
            ),
        ] {
            let source = live_dataset(vec![
                vec![serde_json::json!({"role":"user","content":"first"})],
                results.as_array().unwrap().clone(),
            ]);
            let mut prepared = source.clone();
            prepared
                .lower_programs(endpoint.as_ref(), "primary-model")
                .unwrap();
            assert!(
                prepared
                    .request_program(&SessionId::from("session"), 1)
                    .is_some()
            );
            let mut expected = None;
            for dataset in [source, prepared] {
                let mut session =
                    ConversationSession::new(Arc::new(dataset), SessionId::from("session"))
                        .unwrap();
                session.advance_to(0).unwrap();
                let mut reply = live_reply(&calls);
                reply.lowered = Some(
                    ShapeLowerer::for_descriptor_id("chat")
                        .unwrap()
                        .lower_turn(&reply)
                        .unwrap(),
                );
                session.capture_response(reply, 1, Some(0)).unwrap();
                session.advance_to(1).unwrap();
                let mut overrides = Overrides::new();
                overrides.insert("messages", serde_json::json!([]));
                let error = session
                    .materialize_prepared(
                        &EndpointRequestMaterializer,
                        endpoint.as_ref(),
                        "primary-model",
                        CreditPhase::Profiling,
                        &overrides,
                        None,
                    )
                    .unwrap_err();
                assert!(
                    matches!(error, DatasetError::ToolCallDivergence { .. }),
                    "{error}"
                );
                if let Some(expected) = &expected {
                    assert_eq!(&error.to_string(), expected);
                } else {
                    expected = Some(error.to_string());
                }
            }
        }
    }

    #[test]
    fn live_programs_preserve_historical_first_row_results() {
        let endpoint = prepare_endpoint("chat");
        let source = live_dataset(vec![
            vec![
                serde_json::json!({"role":"assistant","tool_calls":[{"id":"historical","type":"function","function":{"name":"shell","arguments":"{}"}}]}),
                serde_json::json!({"role":"tool","tool_call_id":"historical","content":"original"}),
                serde_json::json!({"role":"user","content":"continue"}),
            ],
            vec![serde_json::json!({"role":"user","content":"next"})],
        ]);
        let mut prepared = source.clone();
        prepared
            .lower_programs(endpoint.as_ref(), "primary-model")
            .unwrap();
        for index in 0..2 {
            assert!(
                prepared
                    .request_program(&SessionId::from("session"), index)
                    .is_some()
            );
            let hits = CACHE_HITS.get();
            let actual = dispatch_turn(
                Arc::new(prepared.clone()),
                endpoint.as_ref(),
                index,
                &Overrides::new(),
            );
            assert_eq!(CACHE_HITS.get(), hits + 1);
            let expected = dispatch_turn(
                Arc::new(source.clone()),
                endpoint.as_ref(),
                index,
                &Overrides::new(),
            );
            assert_eq!(actual, expected);
            let body: Value = serde_json::from_slice(&actual).unwrap();
            assert_eq!(body["messages"][1]["tool_call_id"], "historical");
        }
    }

    #[test]
    fn live_result_programs_refuse_reusing_a_consumed_batch() {
        let endpoint = prepare_endpoint("chat");
        let source = live_dataset(vec![
            vec![serde_json::json!({"role":"user","content":"first"})],
            vec![
                serde_json::json!({"role":"tool","tool_call_id":"recorded1","name":"shell","content":"one"}),
            ],
            vec![
                serde_json::json!({"role":"tool","tool_call_id":"recorded2","name":"shell","content":"two"}),
            ],
        ]);
        let mut prepared = source.clone();
        prepared
            .lower_programs(endpoint.as_ref(), "primary-model")
            .unwrap();
        assert!(
            prepared
                .request_program(&SessionId::from("session"), 2)
                .is_some()
        );
        for materialize_middle in [false, true] {
            let mut expected = None;
            for dataset in [source.clone(), prepared.clone()] {
                let mut session =
                    ConversationSession::new(Arc::new(dataset), SessionId::from("session"))
                        .unwrap();
                for index in 0..2 {
                    session.advance_to(index).unwrap();
                    if index == 1 && materialize_middle {
                        session
                            .materialize_prepared(
                                &EndpointRequestMaterializer,
                                endpoint.as_ref(),
                                "primary-model",
                                CreditPhase::Profiling,
                                &Overrides::new(),
                                None,
                            )
                            .unwrap();
                    }
                    let mut reply = live_reply(if index == 0 {
                        &[("live", "shell")]
                    } else {
                        &[]
                    });
                    reply.lowered = Some(
                        ShapeLowerer::for_descriptor_id("chat")
                            .unwrap()
                            .lower_turn(&reply)
                            .unwrap(),
                    );
                    session.capture_response(reply, 1, Some(0)).unwrap();
                }
                session.advance_to(2).unwrap();
                let error = session
                    .materialize_prepared(
                        &EndpointRequestMaterializer,
                        endpoint.as_ref(),
                        "primary-model",
                        CreditPhase::Profiling,
                        &Overrides::new(),
                        None,
                    )
                    .unwrap_err();
                assert!(matches!(
                    error,
                    DatasetError::ToolCallDivergence {
                        turn: 2,
                        reason: "captured call batch already has authored results"
                    }
                ));
                if let Some(expected) = &expected {
                    assert_eq!(&error.to_string(), expected);
                } else {
                    expected = Some(error.to_string());
                }
            }
        }
    }

    #[test]
    fn captured_call_without_authored_results_keeps_continuation_cache() {
        let rows = vec![
            vec![serde_json::json!({"role":"user","content":"first"})],
            vec![serde_json::json!({"role":"user","content":"second"})],
        ];
        let endpoint = prepare_endpoint("chat");
        let mut dataset = live_dataset(rows);
        dataset
            .lower_programs(endpoint.as_ref(), "primary-model")
            .unwrap();
        assert!(dataset.has_prepared_request(&SessionId::from("session"), 1));
        let mut session =
            ConversationSession::new(Arc::new(dataset), SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        let mut reply = live_reply(&[("live", "echo")]);
        reply.lowered = Some(
            ShapeLowerer::for_descriptor_id("chat")
                .unwrap()
                .lower_turn(&reply)
                .unwrap(),
        );
        session.capture_response(reply, 1, Some(0)).unwrap();
        session.advance_to(1).unwrap();
        let hits_before = CACHE_HITS.get();
        let body = session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                "primary-model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap()
            .body
            .to_wire()
            .unwrap();
        assert_eq!(CACHE_HITS.get(), hits_before + 1);
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["messages"][1]["tool_calls"][0]["id"], "live");
        assert_eq!(body["messages"][2]["content"], "second");
    }

    #[test]
    fn live_responses_requires_every_authored_row_to_be_tool_free() {
        let first = vec![serde_json::json!({"role":"user", "content":"first"})];
        for (later, tools, allowed) in [
            (
                vec![serde_json::json!({"role":"user", "content":"second"})],
                None,
                true,
            ),
            (
                vec![serde_json::json!({"role":"user", "content":"second"})],
                Some(serde_json::json!([])),
                true,
            ),
            (
                vec![serde_json::json!({"role":"user", "content":"second"})],
                Some(serde_json::json!([{"type":"function", "function":{"name":"echo"}}])),
                false,
            ),
            (
                vec![
                    serde_json::json!({"role":"assistant", "tool_calls":[{"id":"c", "type":"function", "function":{"name":"echo", "arguments":"{}"}}]}),
                ],
                None,
                false,
            ),
            (
                vec![serde_json::json!({"role":"tool", "tool_call_id":"c", "content":"result"})],
                None,
                false,
            ),
            (
                vec![
                    serde_json::json!({"type":"function_call_output", "call_id":"c", "output":"result"}),
                ],
                None,
                false,
            ),
        ] {
            let dataset = Arc::new(live_dataset_with_tools(vec![first.clone(), later], tools));
            let session =
                ConversationSession::new(dataset.clone(), SessionId::from("session")).unwrap();
            let conversation = session
                .view
                .conversation_at(session.resident_position)
                .unwrap();
            assert_eq!(
                session
                    .validate_live_endpoint("responses", conversation)
                    .is_ok(),
                allowed
            );
            assert!(session.validate_live_endpoint("chat", conversation).is_ok());
            assert!(
                session
                    .validate_live_endpoint("completions", conversation)
                    .is_err()
            );
        }
    }

    #[test]
    fn live_responses_rejects_tool_extras_in_first_or_later_rows() {
        for row in [0, 1] {
            for extra in [
                serde_json::json!({"tools":[{"type":"function", "name":"echo"}]}),
                serde_json::json!({"tools":{"type":"function", "name":"echo"}}),
                serde_json::json!({"tools":"echo"}),
                serde_json::json!({"tools":null}),
                serde_json::json!({"tools":[]}),
                serde_json::json!({"input":[{"type":"function_call_output", "call_id":"c", "output":"result"}]}),
                serde_json::json!({"metadata":{"tools":true}}),
                serde_json::json!({"instructions":"tool-free policy", "temperature":0}),
            ] {
                let is_tool_free = extra.get("temperature").is_some();
                let mut pool = LayeredSegmentBuilder::new();
                let mut conversation = Conversation::new("session");
                conversation.context_mode = Some(ConversationContextMode::DeltasWithoutResponses);
                conversation.has_live_delta_rows = true;
                for index in 0..2 {
                    conversation.turns.push(Turn {
                        raw_messages: Some(
                            pool.intern_raw(Bytes::from_static(
                                br#"[{"role":"user","content":"question"}]"#,
                            ))
                            .unwrap(),
                        ),
                        extra_body: if index == row {
                            Some(
                                pool.intern_raw(Bytes::from(serde_json::to_vec(&extra).unwrap()))
                                    .unwrap(),
                            )
                        } else {
                            None
                        },
                        input_tokens: Some(1),
                        ..Turn::default()
                    });
                }
                let dataset = Dataset::new(
                    vec![conversation],
                    Arc::new(pool.freeze().unwrap()),
                    Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                    "sequential",
                    ConversationContextMode::DeltasWithoutResponses,
                )
                .unwrap();
                let session =
                    ConversationSession::new(Arc::new(dataset), SessionId::from("session"))
                        .unwrap();
                let conversation = session
                    .view
                    .conversation_at(session.resident_position)
                    .unwrap();
                let outcome = session.validate_live_endpoint("responses", conversation);
                assert_eq!(outcome.is_ok(), is_tool_free, "row={row} extra={extra}");
                if !is_tool_free {
                    assert!(
                        outcome
                            .unwrap_err()
                            .to_string()
                            .contains("Mooncake live tool-call remap supports Chat only")
                    );
                }
                assert!(session.validate_live_endpoint("chat", conversation).is_ok());
            }
        }
    }

    #[test]
    fn large_first_row_tools_survive_result_history_without_memo_clones() {
        let tools = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "echo",
                "description": "schema".repeat(1024),
                "parameters": {"type": "object"}
            }
        }]);
        let rows = vec![
            vec![serde_json::json!({"role":"user","content":"first"})],
            vec![serde_json::json!({"role":"tool","tool_call_id":"recorded","content":"one"})],
            vec![serde_json::json!({"role":"user","content":"continue"})],
        ];
        let endpoint = prepare_endpoint("chat");
        let dataset = live_dataset_with_tools(rows, Some(tools.clone()));
        let mut session =
            ConversationSession::new(Arc::new(dataset), SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        session
            .capture_response(live_reply(&[("live", "echo")]), 1, Some(0))
            .unwrap();
        session.advance_to(1).unwrap();
        for index in 1..=2 {
            let body = session
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    "primary-model",
                    CreditPhase::Profiling,
                    &Overrides::new(),
                    None,
                )
                .unwrap()
                .body
                .to_wire()
                .unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(body["tools"], tools);
            assert!(session.live_turns[0].get().unwrap().raw_tools.is_none());
            assert!(session.live_attrs[0].get().unwrap().tools.is_some());
            if index == 1 {
                session
                    .capture_response(
                        EndpointTurn {
                            raw_messages: Some(vec![serde_json::json!({
                                "role":"assistant","content":"done"
                            })]),
                            ..EndpointTurn::default()
                        },
                        1,
                        Some(0),
                    )
                    .unwrap();
                session.advance_to(2).unwrap();
            }
        }
    }

    #[test]
    fn live_results_bind_parallel_repeated_names_by_ordinal_and_remain_remapped() {
        let mut session = live_session(vec![
            vec![serde_json::json!({"role":"user","content":"first"})],
            vec![
                serde_json::json!({"role":"tool","tool_call_id":"old_a","name":"echo","content":"one"}),
                serde_json::json!({"role":"tool","tool_call_id":"old_b","name":"echo","content":"two"}),
            ],
            vec![serde_json::json!({"role":"user","content":"continue"})],
        ]);
        session.advance_to(0).unwrap();
        session
            .capture_response(
                live_reply(&[("live_a", "echo"), ("live_b", "echo")]),
                1,
                Some(0),
            )
            .unwrap();
        session.advance_to(1).unwrap();
        let first = session
            .resolve_history(session.view.segments().as_ref(), true, false)
            .unwrap();
        assert!(session.live_turns[0].get().unwrap().raw_messages.is_none());
        assert_eq!(live_message(&first[2], 0)["tool_call_id"], "live_a");
        assert_eq!(live_message(&first[2], 1)["tool_call_id"], "live_b");
        session
            .capture_response(EndpointTurn::default(), 1, Some(0))
            .unwrap();
        session.advance_to(2).unwrap();
        let later = session
            .resolve_history(session.view.segments().as_ref(), true, false)
            .unwrap();
        assert_eq!(live_message(&later[2], 0)["tool_call_id"], "live_a");
        assert!(session.live_turns[1].get().is_some());
    }

    #[test]
    fn live_result_can_follow_a_turn_without_results() {
        let mut session = live_session(vec![
            vec![serde_json::json!({"role":"user","content":"first"})],
            vec![serde_json::json!({"role":"user","content":"wait"})],
            vec![serde_json::json!({"role":"tool","tool_call_id":"recorded","content":"done"})],
        ]);
        session.advance_to(0).unwrap();
        session
            .capture_response(live_reply(&[("live", "echo")]), 1, Some(0))
            .unwrap();
        session.advance_to(1).unwrap();
        session
            .capture_response(EndpointTurn::default(), 1, Some(0))
            .unwrap();
        session.advance_to(2).unwrap();
        let turns = session
            .resolve_history(session.view.segments().as_ref(), false, false)
            .unwrap();
        assert_eq!(
            live_message(turns.last().unwrap(), 0)["tool_call_id"],
            "live"
        );
    }

    #[test]
    fn live_call_batch_cannot_be_reused_after_a_result_turn() {
        let mut session = live_session(vec![
            vec![serde_json::json!({"role":"user","content":"first"})],
            vec![serde_json::json!({"role":"tool","tool_call_id":"recorded_a","content":"one"})],
            vec![serde_json::json!({"role":"tool","tool_call_id":"recorded_b","content":"two"})],
        ]);
        assert_eq!(session.prior_result_turn, vec![None, None, Some(1)]);
        session.advance_to(0).unwrap();
        session
            .capture_response(live_reply(&[("live", "echo")]), 1, Some(0))
            .unwrap();
        session.advance_to(1).unwrap();
        session
            .resolve_history(session.view.segments().as_ref(), false, false)
            .unwrap();
        session
            .capture_response(EndpointTurn::default(), 1, Some(0))
            .unwrap();
        session.advance_to(2).unwrap();
        let error = session
            .resolve_history(session.view.segments().as_ref(), false, false)
            .unwrap_err();
        assert!(matches!(
            error,
            DatasetError::ToolCallDivergence { turn: 2, .. }
        ));
        assert!(error.to_string().contains("already has authored results"));
    }

    #[test]
    fn live_result_divergences_are_typed() {
        for (calls, results, reason) in [
            (
                vec![("live", "echo")],
                vec![serde_json::json!({"role":"tool","tool_call_id":""})],
                "nonempty",
            ),
            (
                vec![("live_a", "echo"), ("live_b", "echo")],
                vec![
                    serde_json::json!({"role":"tool","tool_call_id":"duplicate"}),
                    serde_json::json!({"role":"tool","tool_call_id":"duplicate"}),
                ],
                "duplicated",
            ),
            (
                vec![("live", "echo")],
                vec![serde_json::json!({"role":"tool","tool_call_id":"old","name":"other"})],
                "name",
            ),
            (
                vec![("live", "echo")],
                vec![
                    serde_json::json!({"role":"tool","tool_call_id":"old"}),
                    serde_json::json!({"role":"tool","tool_call_id":"second"}),
                ],
                "count",
            ),
        ] {
            let mut session = live_session(vec![
                vec![serde_json::json!({"role":"user","content":"first"})],
                results,
            ]);
            session.advance_to(0).unwrap();
            session
                .capture_response(live_reply(&calls), 1, Some(0))
                .unwrap();
            session.advance_to(1).unwrap();
            let error = session
                .resolve_history(session.view.segments().as_ref(), false, false)
                .unwrap_err();
            assert!(
                matches!(error, DatasetError::ToolCallDivergence { turn: 1, .. }),
                "{error}"
            );
            assert!(error.to_string().contains(reason), "{error}");
        }
        for id in ["", "duplicate"] {
            let mut session = live_session(vec![vec![
                serde_json::json!({"role":"user","content":"first"}),
            ]]);
            session.advance_to(0).unwrap();
            let calls = if id.is_empty() {
                vec![("", "echo")]
            } else {
                vec![(id, "echo"), (id, "echo")]
            };
            assert!(matches!(
                session.capture_response(live_reply(&calls), 1, Some(0)),
                Err(DatasetError::ToolCallDivergence { turn: 0, .. })
            ));
        }
    }

    #[test]
    fn live_first_row_history_is_not_rewritten_and_other_dialects_refuse() {
        let mut session = live_session(vec![vec![
            serde_json::json!({"role":"assistant","tool_calls":[{"id":"history","type":"function","function":{"name":"echo","arguments":"{}"}}]}),
            serde_json::json!({"role":"tool","tool_call_id":"history","content":"old"}),
        ]]);
        session.advance_to(0).unwrap();
        let turns = session
            .resolve_history(session.view.segments().as_ref(), false, false)
            .unwrap();
        assert_eq!(
            turns[0].raw_messages.as_ref().unwrap()[1]["tool_call_id"],
            "history"
        );
        for dialect in ["responses", "messages"] {
            let endpoint = prepare_endpoint(dialect);
            let result = session.materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                "primary-model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            );
            assert!(matches!(
                result,
                Err(DatasetError::ToolCallDivergence { turn: 0, .. })
            ));
        }
        let realtime = prepare_endpoint("realtime");
        assert!(matches!(
            session.materialize_prepared(
                &WsRequestMaterializer,
                realtime.as_ref(),
                "primary-model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            ),
            Err(DatasetError::ToolCallDivergence { turn: 0, .. })
        ));
        let grpc = prepare_endpoint("vllm_generate");
        assert!(matches!(
            session.materialize_prepared(
                &TraceHashAwareRequestMaterializer,
                grpc.as_ref(),
                "primary-model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            ),
            Err(DatasetError::ToolCallDivergence { turn: 0, .. })
        ));
        assert!(matches!(
            session.materialize_prepared_grpc(
                grpc.as_ref(),
                "primary-model",
                CreditPhase::Profiling,
                &Overrides::new(),
                uuid::Uuid::nil(),
                aiperf_core::endpoints::RawCapturePolicy::Disabled,
            ),
            Err(DatasetError::ToolCallDivergence { turn: 0, .. })
        ));
    }

    /// A tool-result item on turn 0 has no preceding turn to have emitted it.
    /// The `index - 1` lookup would wrap a `usize`, so the zero case must be
    /// answered before it is reached.
    #[test]
    fn tool_result_on_first_turn_is_allowed_without_underflow() {
        let mut pool = LayeredSegmentBuilder::new();
        let tool_result = function_call_output_turn(&mut pool, &["call_1"]);
        let dataset = Arc::new(single_conversation_dataset(
            ConversationContextMode::DeltasWithoutResponses,
            vec![tool_result],
            Arc::new(pool.freeze().unwrap()),
        ));
        let mut session = ConversationSession::new(dataset, SessionId::from("session")).unwrap();
        session.advance_to(0).unwrap();
        assert!(session.validate_tool_result_call_ids().is_ok());
    }

    /// An authored empty turn model means "no override", matching the endpoint
    /// layer's wire rule; a nonempty one still wins.
    #[test]
    fn effective_model_treats_an_empty_turn_model_as_absent() {
        let overrides = Overrides::new();
        for (model, expected) in [
            (None, "primary"),
            (Some(ModelId::new("")), "primary"),
            (Some(ModelId::new("override")), "override"),
        ] {
            let turn = Turn {
                model,
                ..Turn::default()
            };
            assert_eq!(
                effective_model(&turn, "primary", &overrides).unwrap(),
                expected
            );
        }
    }
}
