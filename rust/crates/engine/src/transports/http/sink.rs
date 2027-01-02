// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Online HTTP dispatch over Hyper.
//!
//! [`TransportSink`] implements [`Dispatcher`] over the clock-injected HTTP
//! client, with reporting owned by the caller's request task. It is
//! single-threaded (`!Send`, `Rc`-based) and driven on a `LocalSet`;
//! admit/token times are stamped from the same clock origin the run loop uses for
//! arrival, so all events share one timeline.
//!
//! Per-request cancellation and endpoint resolution consume the timing scalars
//! and preserve the full-send timer invariant.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;
use bytes::Bytes;

use aiperf_core::clock::Clock;
use aiperf_core::endpoints::{PreparedEndpoint, PreparedEndpointTable, RequestContentType};
use aiperf_core::model::metrics::ModelEndpoint;
use aiperf_core::request_execution::dispatch::PendingRequestReport;
use aiperf_core::request_execution::token_accounting::RecordTokenAccounting;

use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::transport_http_wire::client::pool::ConnectionManager;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::HttpVersion;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use serde_json::Value;
use {
    aiperf_core::request_execution::dispatch::DispatchResult,
    aiperf_core::request_execution::dispatch::Dispatcher,
    aiperf_core::request_execution::dispatch::PreparedEndpointBinding,
    aiperf_core::request_execution::dispatch::PreparedTurn,
    aiperf_core::request_execution::dispatch::Request,
};

use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use {
    aiperf_core::model::exchange::measure::ModelResponseMetadata,
    aiperf_core::model::exchange::measure::TurnResponseObserver,
};

pub(crate) mod endpoint_dispatch;

/// One listener-captured record to replay through the client plane.
///
/// Recorded-agent replay is a cross-crate capability: the phase plane spools
/// exchanges and replays them through [`TransportSink::replay_record`]. The
/// `endpoint_dispatch` module stays crate-private — it holds no other public
/// item — so this re-export is the crate's whole replayed-record surface.
pub use endpoint_dispatch::RecordReplayRequest;

use endpoint_dispatch::EndpointDispatchHooks;

type UrlMemoEntry = (Option<Box<str>>, String);
const RESPONSES_CONTINUATION_CAPACITY: usize = 64;

pub(super) fn is_multipart_endpoint(endpoint: &dyn PreparedEndpoint) -> bool {
    endpoint.config().as_raw().request_content_type.unwrap_or(
        if endpoint.descriptor().requires_form_data {
            RequestContentType::MultipartFormData
        } else {
            RequestContentType::ApplicationJson
        },
    ) == RequestContentType::MultipartFormData
}

fn enforce_turn_data_policy(
    data_policy: TurnDataPolicy,
    request_payload: &mut Bytes,
    record: &mut RequestRecord,
    model_response: &mut ModelResponseMetadata,
) {
    if !data_policy.retain_raw_exchange() || !data_policy.allow_public_content_hash() {
        *request_payload = Bytes::new();
        record.request_headers.clear();
        record.response_headers.clear();
        record.responses.clear();
        record.trailing_wire_only_responses = 0;
    }
    if !data_policy.allow_content_diagnostics() {
        if let Some(error) = &mut record.error {
            error.message = "restricted evaluator HTTP operation failed".to_string();
        }
        if model_response.error_message.is_some() {
            model_response.error_message =
                Some("restricted evaluator inference failed".to_string());
        }
    }
}

/// Construction policy for one online HTTP sink.
///
/// The client config owns Clock-enforced transport deadlines and protocol
/// selection; reuse and affinity remain per-request policies applied when a
/// materialized turn becomes a [`aiperf_core::transport_http_wire::models::request::RequestConfig`].
#[derive(Clone, Debug)]
pub struct TransportSinkConfig {
    /// Low-level HTTP client policy.
    pub client: ClientConfig,
    /// Connection pooling/lease strategy.
    pub connection_reuse: ConnectionReuseStrategy,
    /// Optional replacement for the default `X-Correlation-ID` header.
    pub session_header: Option<String>,
    /// Affinity derivation default when the environment does not explicitly select it.
    pub session_affinity_default: bool,
    /// Content-server origin (`http://host:port`) for this run, when the server
    /// is enabled. Media URLs starting with it are tagged at dispatch with
    /// `?rid&mi&td`; `None` disables tagging.
    pub content_server_base: Option<Arc<str>>,
    /// Whether a raw artifact will consume this run's per-dispatch request
    /// payload.
    /// This is the payload's ONLY consumer: `inputs.json` is projected from the
    /// resident dataset at finalize and never reads a dispatched body.
    ///
    /// **Defaults to `true`, the opposite of the identically-named field on
    /// [`GrpcTransportSinkConfig`], which defaults to `false`.** The asymmetry is
    /// deliberate: this type is built by struct literals that inherit the rest of
    /// their fields from [`Default`], so a site that has not been told the run's
    /// artifact selection must fail toward capturing (losing the per-dispatch
    /// saving) rather than toward silently emptying the raw artifact. The gRPC
    /// config is only ever constructed field-complete, so it has no such site to
    /// protect.
    ///
    /// [`GrpcTransportSinkConfig`]: crate::transports::grpc::GrpcTransportSinkConfig
    pub capture_raw: bool,
    /// Whether the run exports the rich `trace_data` records projection
    /// (`--export-http-trace`). When set, the dispatch seam retains a
    /// rich trace per request in the report (headers redacted at the seam)
    /// for the observer to rebase and the records writer to project.
    ///
    /// **Defaults to `false`.** Unlike `capture_raw`, trace retention includes
    /// request/response headers, so a struct-literal site that has not been
    /// told the run's artifact selection must fail toward NOT retaining them.
    pub trace_export: bool,
}

impl Default for TransportSinkConfig {
    fn default() -> Self {
        Self {
            client: ClientConfig::default(),
            connection_reuse: ConnectionReuseStrategy::default(),
            session_header: None,
            session_affinity_default: true,
            content_server_base: None,
            capture_raw: true,
            trace_export: false,
        }
    }
}

/// Live OpenAI-chat sink over [`crate::transports::http`]. Shares the caller's clock and
/// origin (`start_ns`) so admit/token timestamps sit on the same timeline as the
/// run loop's arrival events.
pub struct TransportSink {
    transport: HttpTransport,
    clock: Rc<dyn Clock>,
    urls: Vec<String>,
    base_urls: Vec<String>,
    model: String,
    start_ns: Cell<i64>,
    connection_reuse: ConnectionReuseStrategy,
    content_server_base: Option<Arc<str>>,
    /// Optional top-level JSON body field for the request's X-Request-ID.
    /// Captured once by endpoint policy at runner bootstrap.
    request_id_field: Option<&'static str>,
    /// Whether any configured artifact consumes the canonical request payload.
    /// With no consumer the dispatch paths below never take the handle, which
    /// leaves the assembled body with a single live handle and so avoids
    /// promoting it to a shared (heap-allocated) control block.
    capture_request_payload: bool,
    /// Whether the dispatch seam retains a rich trace per request for the
    /// `records.jsonl` `trace_data` projection. From
    /// [`TransportSinkConfig::trace_export`].
    trace_export: bool,
    /// When set, endpoint bindings built by this sink resolve their URLs
    /// against `base_urls` ahead of the prepared endpoint's authored `urls`.
    /// Set only by the WebSocket HTTP/SSE fallback, whose `base_urls` are the
    /// deliberately translated origins.
    prefer_default_base_urls: bool,
    prepared_endpoints: Option<Rc<PreparedEndpointTable>>,
    /// Worker-local post-response token accounting: visible output/reasoning
    /// counts from reconstructed response text and the client ISL of the sent
    /// body. Absent falls back to the observer's chunk-count accounting and
    /// the dataset-authored input length.
    token_accounting: Option<RecordTokenAccounting>,
    /// Per-endpoint memo for [`selected_url`](Self::selected_url), keyed by the
    /// request's `(url index, endpoint path)`.
    ///
    /// URL selection is pure — it depends only on the run's fixed `model` and
    /// `base_urls` plus that key — yet it ran three `String` allocations and four
    /// `{model_name}` pattern scans (or a full `Url::parse`) on every request to
    /// rebuild a byte-identical string. The slot is the URL index, so a
    /// round-robin selector over N endpoints hits every slot after its first
    /// pass instead of missing on every request (a single global entry is keyed
    /// on a value that changes per request whenever N > 1). Only successful
    /// renders are memoized, so template validation still fails closed on every
    /// request that would have failed before.
    ///
    /// Sized to `urls.len()` at construction; `urls` is immutable thereafter.
    url_memo: RefCell<Vec<Option<UrlMemoEntry>>>,
    /// Whether a raw HTTP-exchange artifact will consume the retained responses.
    ///
    /// When false the responses are released on the worker that produced them,
    /// because the only consumer — `RunCapture::record_http_exchange` — drops
    /// them behind its own `raw_enabled` guard. Under `Centralized` that consumer
    /// runs on the single coordinator thread, so leaving them attached funnels
    /// every request's response strings (151 per request at OSL 150) through
    /// one thread's allocator; a profile put `mi_free` + `_mi_page_malloc_zero`
    /// at 17.5% there versus 5.4% when each worker thread owns its capture. The
    /// gRPC sink already skips building this record for the same reason.
    ///
    /// Defaults to true so every other construction site retains raw
    /// responses; only the worker builder opts out.
    retain_raw_responses: Cell<bool>,
    /// Completed OpenAI Responses ids keyed by worker-local conversation.
    ///
    /// This is dispatch state only: it is intentionally absent from
    /// `PreparedTurn` and every protocol-v2 serialized request.
    responses_continuations: RefCell<BTreeMap<String, ResponsesContinuation>>,
    /// Warn once per worker-local prepared endpoint instance, across sessions.
    /// Membership is bounded by the run's endpoint table; identities are never
    /// serialized or logged. Replacing the table starts a fresh warning scope.
    responses_chaining_warnings: RefCell<BTreeSet<usize>>,
    /// Ambiguity warning scope is this worker-local sink owner, not the run.
    spec_decode_ambiguity_warned: Cell<bool>,
    /// Multipart request-ID warning scope is this worker-local sink owner.
    multipart_request_id_warned: bool,
}

/// Worker-local Responses continuation state for one session/branch key.
///
/// The oracle's session keeps a single `previous_response_id` slot
/// (`workers/worker.py` `_finalize_session_response`): a turn that returns
/// without a wire error overwrites it with `extract_response_id(record)` —
/// the stored id, or `None` when storage was not requested or the response
/// reports failed/incomplete — and a turn with a wire error leaves it alone,
/// so the next turn chains onto the last good id. A completed turn with no
/// content (a `generate: false` prewarm) has no wire error, so its id becomes
/// the head. The `Broken` marker records `None`, or a new child's inherited
/// headless prompt: both are initialized states that must NOT re-seed from a
/// parent, and the next turn sends full local history unless it authors an id.
#[derive(Clone, Debug, PartialEq, Eq)]
enum ResponsesContinuation {
    /// Chain head: the last completed stored response id (or a fork-seeded
    /// copy of the parent's head), plus whether that response's served history
    /// holds the verbatim system prompt as an input item. `instructions` is
    /// not carried across `previous_response_id` but stored input items are,
    /// so a head that already holds the prompt must not resend it.
    Head {
        /// The completed response id this chain continues.
        id: String,
        /// Whether the served history holds the verbatim system prompt.
        system_prompt_in_stored_history: bool,
        /// Configured prompt retained for a later authored chain switch.
        system_prompt: Option<Bytes>,
    },
    /// Headless state: either a turn returned without a wire error but captured
    /// no id (store not requested, or an in-band failed/incomplete response), or
    /// a newly forked child inherited only its headless parent's prompt. Neither
    /// state may re-seed from the parent; send full history unless an authored
    /// id selects a chain. The configured prompt survives in both cases.
    Broken { system_prompt: Option<Bytes> },
}

/// A copy of a live automatic chain head, read without consuming the slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ResponsesChainHead {
    /// The completed response id the next turn chains onto.
    pub(super) id: String,
    /// Whether that response's served history holds the verbatim system prompt.
    pub(super) system_prompt_in_stored_history: bool,
    /// Configured prompt retained for a later authored chain switch.
    pub(super) system_prompt: Option<Bytes>,
}

/// How a dispatched Responses turn ended, for the continuation slot.
#[derive(Clone, Debug)]
pub(super) enum ResponsesTurnOutcome<'a> {
    /// The exchange failed on the wire (transport, HTTP status, or a
    /// cancellation): the oracle keeps the last good id.
    WireError,
    /// The exchange returned without a wire error. `response_id` is the
    /// stored id to chain onto, or `None` when the response cannot parent a
    /// turn; content is not required.
    Returned {
        response_id: Option<&'a str>,
        system_prompt_in_stored_history: bool,
        system_prompt: Option<Bytes>,
    },
}

impl TransportSink {
    /// Build a sink targeting `base_url` for `model`. When `http2` is set,
    /// cleartext HTTP/2 (h2c prior-knowledge) multiplexes many streams over one
    /// connection.
    #[expect(
        clippy::expect_used,
        reason = "invariant: one base URL is a non-empty endpoint list"
    )]
    pub fn new(
        clock: Rc<dyn Clock>,
        start_ns: i64,
        base_url: &str,
        model: impl Into<String>,
        http2: bool,
    ) -> Self {
        Self::new_multi(clock, start_ns, &[base_url.to_string()], model, http2)
            .expect("a single base URL is a non-empty endpoint list")
    }

    /// Build a sink targeting an ordered, non-empty endpoint list. Request
    /// indices are resolved only at dispatch, so the issuer can pin a session's
    /// turn-0 selection across its continuation turns.
    pub fn new_multi(
        clock: Rc<dyn Clock>,
        start_ns: i64,
        base_urls: &[String],
        model: impl Into<String>,
        http2: bool,
    ) -> Result<Self> {
        let client = ClientConfig {
            http_version: if http2 {
                HttpVersion::Http2PriorKnowledge
            } else {
                HttpVersion::Http1Only
            },
            ..ClientConfig::default()
        };
        Self::new_multi_configured(
            clock,
            start_ns,
            base_urls,
            model,
            TransportSinkConfig {
                client,
                ..TransportSinkConfig::default()
            },
        )
    }

    /// Build a sink with explicit deadline, reuse, protocol, and session-header
    /// policy supplied by a resolved benchmark configuration.
    pub fn new_multi_configured(
        clock: Rc<dyn Clock>,
        start_ns: i64,
        base_urls: &[String],
        model: impl Into<String>,
        config: TransportSinkConfig,
    ) -> Result<Self> {
        Self::build(clock, start_ns, base_urls, model, config, None)
    }

    /// Build a sink whose transport acquires connections through an injected
    /// manager instead of the default pool.
    ///
    /// Mirrors [`HttpTransport::with_connection_manager`]. Every other
    /// constructor keeps the default `ConnectionPool`.
    pub fn new_multi_configured_with_connections(
        clock: Rc<dyn Clock>,
        start_ns: i64,
        base_urls: &[String],
        model: impl Into<String>,
        config: TransportSinkConfig,
        connections: Rc<dyn ConnectionManager>,
    ) -> Result<Self> {
        Self::build(clock, start_ns, base_urls, model, config, Some(connections))
    }

    fn build(
        clock: Rc<dyn Clock>,
        start_ns: i64,
        base_urls: &[String],
        model: impl Into<String>,
        config: TransportSinkConfig,
        connections: Option<Rc<dyn ConnectionManager>>,
    ) -> Result<Self> {
        if base_urls.is_empty() {
            anyhow::bail!("at least one base URL is required");
        }
        if base_urls.len() > u32::MAX as usize {
            anyhow::bail!("base URL count exceeds the u32 request-index representation");
        }
        if config
            .session_header
            .as_ref()
            .is_some_and(|header| header.trim().is_empty())
        {
            anyhow::bail!("session header must be non-empty when configured");
        }
        let mut transport = match connections {
            Some(connections) => {
                HttpTransport::with_connection_manager(clock.clone(), config.client, connections)
            }
            None => HttpTransport::new(clock.clone(), config.client),
        }
        .with_raw_capture(config.capture_raw)
        .with_trace_export(config.trace_export)
        .with_session_affinity_default(config.session_affinity_default);
        if let Some(header) = config.session_header {
            transport = transport.with_session_header(header);
        }
        let base_urls = base_urls
            .iter()
            .map(|base_url| base_url.trim_end_matches('/').to_string())
            .collect::<Vec<_>>();
        let urls: Vec<String> = base_urls
            .iter()
            .map(|base_url| format!("{base_url}/v1/chat/completions"))
            .collect();
        let url_memo = RefCell::new(vec![None; urls.len()]);
        Ok(Self {
            transport,
            clock,
            urls,
            base_urls,
            model: model.into(),
            start_ns: Cell::new(start_ns),
            connection_reuse: config.connection_reuse,
            content_server_base: config.content_server_base,
            request_id_field: aiperf_core::endpoints::request_id_field(),
            capture_request_payload: config.capture_raw,
            trace_export: config.trace_export,
            prefer_default_base_urls: false,
            prepared_endpoints: None,
            token_accounting: None,
            url_memo,
            retain_raw_responses: Cell::new(true),
            responses_continuations: RefCell::new(BTreeMap::new()),
            responses_chaining_warnings: RefCell::new(BTreeSet::new()),
            spec_decode_ambiguity_warned: Cell::new(false),
            multipart_request_id_warned: false,
        })
    }

    /// Declare whether a raw artifact will consume retained responses.
    ///
    /// See `Self::retain_raw_responses`. Called by the worker sink builder
    /// once per worker; the default keeps responses attached.
    pub fn set_retain_raw_responses(&self, retain: bool) {
        self.retain_raw_responses.set(retain);
    }

    /// Whether this sink retains response bodies for a raw artifact.
    ///
    /// A `test-support` hook, gated with the rest of this crate's fixture
    /// surface; it is `pub` rather than `pub(crate)` because the feature exists
    /// precisely so a downstream crate's tests can reach it.
    #[cfg(any(test, feature = "test-util"))]
    pub fn retains_raw_responses(&self) -> bool {
        self.retain_raw_responses.get()
    }

    /// Install worker-local prepared endpoint bindings.
    ///
    /// Execution commands carry only dense keys and canonical IDs; endpoint
    /// configuration and credentials remain in this worker-owned table.
    pub fn with_prepared_endpoints(mut self, endpoints: Rc<PreparedEndpointTable>) -> Self {
        if !self
            .prepared_endpoints
            .as_ref()
            .is_some_and(|current| Rc::ptr_eq(current, &endpoints))
        {
            self.responses_chaining_warnings.get_mut().clear();
        }
        if !self.multipart_request_id_warned
            && let Some(field) = self.request_id_field
            && (0..endpoints.len()).any(|index| {
                endpoints
                    .get(
                        aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(
                            index as u32,
                        ),
                    )
                    .is_ok_and(is_multipart_endpoint)
            })
        {
            tracing::warn!(
                field = ?field,
                "AIPERF_ENDPOINT_REQUEST_ID_FIELD is ignored for multipart endpoints: multipart request bodies are sent unchanged."
            );
            self.multipart_request_id_warned = true;
        }
        self.prepared_endpoints = Some(endpoints);
        self
    }

    /// Resolve this sink's requests against its own `base_urls` ahead of the
    /// prepared endpoint's authored `urls`. Only the WebSocket HTTP/SSE
    /// fallback sets this: its `base_urls` are the deliberately translated
    /// `ws(s)→http(s)` origins, and the shared prepared table still carries
    /// the authored `ws(s)://` values.
    pub fn with_prefer_default_base_urls(mut self) -> Self {
        self.prefer_default_base_urls = true;
        self
    }

    /// Attach an already-optional accounting. `None` leaves the sink without
    /// one, so its dispatch guard skips the body parse and tokenizer pass.
    #[must_use]
    pub fn with_optional_token_accounting(
        mut self,
        accounting: Option<RecordTokenAccounting>,
    ) -> Self {
        self.token_accounting = accounting;
        self
    }

    /// Whether this run has any consumer for the canonical request payload.
    ///
    /// The raw artifact writes it verbatim and is its only consumer; without it
    /// the payload handle is never taken, and the assembled body stays uniquely
    /// owned through dispatch.
    pub(super) fn captures_request_payload(&self) -> bool {
        self.capture_request_payload
    }

    /// Take the completed Responses id for this worker-local conversation.
    ///
    /// A `Broken` marker yields `None`: the chain exists but has no head.
    #[cfg(test)]
    pub(super) fn take_responses_continuation(
        &self,
        endpoint_id: &str,
        runtime_session_id: Option<&str>,
    ) -> Option<String> {
        if endpoint_id != "responses" {
            return None;
        }
        match self
            .responses_continuations
            .borrow_mut()
            .remove(runtime_session_id?)
        {
            Some(ResponsesContinuation::Head { id, .. }) => Some(id),
            Some(ResponsesContinuation::Broken { .. }) | None => None,
        }
    }

    /// Read a saved continuation head without consuming it. A reducer failure
    /// leaves this state intact so it cannot silently discard server-side
    /// history. A `Broken` marker reads as no continuation.
    pub(super) fn responses_continuation(
        &self,
        endpoint_id: &str,
        runtime_session_id: Option<&str>,
    ) -> Option<ResponsesChainHead> {
        if endpoint_id != "responses" {
            return None;
        }
        match self
            .responses_continuations
            .borrow()
            .get(runtime_session_id?)
        {
            Some(ResponsesContinuation::Head {
                id,
                system_prompt_in_stored_history,
                system_prompt,
            }) => Some(ResponsesChainHead {
                id: id.clone(),
                system_prompt_in_stored_history: *system_prompt_in_stored_history,
                system_prompt: system_prompt.clone(),
            }),
            Some(ResponsesContinuation::Broken { .. }) | None => None,
        }
    }

    /// Configured system prompt retained independently of whether the last
    /// response was eligible to parent an automatic chain.
    fn responses_system_prompt(
        &self,
        endpoint_id: &str,
        runtime_session_id: Option<&str>,
    ) -> Option<Bytes> {
        if endpoint_id != "responses" {
            return None;
        }
        match self
            .responses_continuations
            .borrow()
            .get(runtime_session_id?)?
        {
            ResponsesContinuation::Head { system_prompt, .. }
            | ResponsesContinuation::Broken { system_prompt } => system_prompt.clone(),
        }
    }

    /// Whether the branch key holds ANY continuation state — head or the
    /// `Broken` marker. A FORK branch seeds from its parent only when this is
    /// false: the oracle copies the parent's id once at child creation
    /// (`session_manager.seed_from_parent`), and a branch whose chain broke
    /// must never re-seed (the oracle assigns `None`, so the next turn sends
    /// full history).
    pub(super) fn responses_branch_seen(
        &self,
        endpoint_id: &str,
        runtime_session_id: &str,
    ) -> bool {
        endpoint_id == "responses"
            && self
                .responses_continuations
                .borrow()
                .contains_key(runtime_session_id)
    }

    /// Seed a FORK branch with a COPY of the parent branch's chain head. The
    /// parent's entry is untouched (every sibling must chain it), and the seed
    /// lands only on a never-seen branch key — the caller checks
    /// [`Self::responses_branch_seen`] first.
    pub(super) fn seed_fork_responses_continuation(
        &self,
        session: &str,
        parent_head: &ResponsesChainHead,
    ) {
        let mut continuations = self.responses_continuations.borrow_mut();
        if continuations.contains_key(session) {
            return;
        }
        if continuations.len() == RESPONSES_CONTINUATION_CAPACITY {
            continuations.pop_first();
        }
        continuations.insert(
            session.to_string(),
            ResponsesContinuation::Head {
                id: parent_head.id.clone(),
                // The child chains onto the parent's response, so the
                // parent's stored-history prompt state carries over.
                system_prompt_in_stored_history: parent_head.system_prompt_in_stored_history,
                system_prompt: parent_head.system_prompt.clone(),
            },
        );
    }

    /// Carry the parent's configured prompt into a newly seeded branch even
    /// when the parent has no automatic chain head to copy.
    fn inherit_fork_system_prompt(&self, session: &str, parent: &str) {
        let Some(prompt) = self.responses_system_prompt("responses", Some(parent)) else {
            return;
        };
        let mut continuations = self.responses_continuations.borrow_mut();
        let state = continuations.entry(session.to_owned()).or_insert_with(|| {
            ResponsesContinuation::Broken {
                system_prompt: Some(prompt.clone()),
            }
        });
        match state {
            ResponsesContinuation::Head { system_prompt, .. }
            | ResponsesContinuation::Broken { system_prompt } => {
                if system_prompt.is_none() {
                    *system_prompt = Some(prompt);
                }
            }
        }
    }

    /// Clear worker-local continuation state when a session has a terminal
    /// lifecycle event outside the Responses dispatch path.
    pub(super) fn clear_responses_continuation(&self, runtime_session_id: &str) {
        self.responses_continuations
            .borrow_mut()
            .remove(runtime_session_id);
    }

    /// Seed a Responses continuation head for a fixture session.
    ///
    /// A `test-support` hook, gated with the rest of this crate's fixture
    /// surface; it is `pub` rather than `pub(crate)` because the feature exists
    /// precisely so a downstream crate's tests can reach it.
    #[cfg(any(test, feature = "test-util"))]
    pub fn seed_responses_continuation(&self, session_id: &str, response_id: &str) {
        self.commit_responses_continuation(
            "responses",
            Some(session_id),
            false,
            ResponsesTurnOutcome::Returned {
                response_id: Some(response_id),
                system_prompt_in_stored_history: false,
                system_prompt: None,
            },
        );
    }

    /// Whether a usable chain head exists (the `Broken` marker is not one).
    #[cfg(any(test, feature = "test-util"))]
    pub fn has_responses_continuation(&self, session_id: &str) -> bool {
        matches!(
            self.responses_continuations.borrow().get(session_id),
            Some(ResponsesContinuation::Head { .. })
        )
    }

    /// Update the continuation slot after a dispatched turn, as the oracle's
    /// worker does (`_finalize_session_response`):
    ///
    /// - final turn → clear the entry (session over);
    /// - [`ResponsesTurnOutcome::WireError`] → keep whatever the slot holds:
    ///   the last good id survives a transport, HTTP or cancellation failure
    ///   (a failed turn may still advertise a `response.created` id for an
    ///   aborted response, and chaining onto it would corrupt server context);
    /// - [`ResponsesTurnOutcome::Returned`] with an id → `Head(id)`, whether
    ///   or not the turn produced content;
    /// - `Returned` without an id (store not requested, or an in-band
    ///   failed/incomplete response) → `Broken`.
    ///
    /// `system_prompt_in_stored_history` is the oracle's per-response
    /// `stored_history_has_system_prompt` flag, recorded next to the id: the
    /// response being chained onto is the one whose served history the flag
    /// describes.
    pub(super) fn commit_responses_continuation(
        &self,
        endpoint_id: &str,
        runtime_session_id: Option<&str>,
        is_final_turn: bool,
        outcome: ResponsesTurnOutcome<'_>,
    ) {
        if endpoint_id != "responses" {
            return;
        }
        let Some(session) = runtime_session_id else {
            return;
        };
        if is_final_turn {
            self.clear_responses_continuation(session);
            return;
        }
        let next = match outcome {
            ResponsesTurnOutcome::WireError => return,
            ResponsesTurnOutcome::Returned {
                response_id,
                system_prompt_in_stored_history,
                system_prompt,
            } => match response_id.filter(|response_id| !response_id.is_empty()) {
                Some(id) => ResponsesContinuation::Head {
                    id: id.to_string(),
                    system_prompt_in_stored_history,
                    system_prompt,
                },
                None => ResponsesContinuation::Broken { system_prompt },
            },
        };
        let mut continuations = self.responses_continuations.borrow_mut();
        if !continuations.contains_key(session)
            && continuations.len() == RESPONSES_CONTINUATION_CAPACITY
        {
            continuations.pop_first();
        }
        continuations.insert(session.to_string(), next);
    }

    /// Rebase an absolute monotonic nanosecond onto the run-relative timeline
    /// the observer records in. Integer throughout: the observer trait carries
    /// nanoseconds, so no millisecond round-trip happens here.
    fn relative_ns(&self, ns: i64) -> i64 {
        ns - self.start_ns.get()
    }

    /// Set the benchmark origin after execution resources have finished
    /// starting. This keeps backend startup outside phase timing.
    pub fn set_run_origin(&self, start_ns: i64) {
        self.start_ns.set(start_ns);
    }

    fn selected_url(&self, url_index: Option<u32>, endpoint_path: Option<&str>) -> Result<String> {
        let selected_index = url_index.unwrap_or(0) as usize;
        if let Some((path, rendered)) = self
            .url_memo
            .borrow()
            .get(selected_index)
            .and_then(Option::as_ref)
            && path.as_deref() == endpoint_path
        {
            return Ok(rendered.clone());
        }
        let selected_url = self.urls.get(selected_index).ok_or_else(|| {
            anyhow::anyhow!(
                "URL index {selected_index} is out of range for {} configured endpoints",
                self.urls.len()
            )
        })?;
        let rendered = match endpoint_path {
            None => selected_url.clone(),
            Some(path) if path.starts_with('/') => {
                // Expand the supported path template before removing a duplicate
                // `/v1` prefix.
                let template_remainder = path.replace("{model_name}", "");
                anyhow::ensure!(
                    !template_remainder.contains('{') && !template_remainder.contains('}'),
                    "endpoint path {path:?} contains an unsupported template placeholder"
                );
                let rendered = path.replace("{model_name}", &self.model);
                let base_url = self.base_urls.get(selected_index).ok_or_else(|| {
                    anyhow::anyhow!("endpoint URL index {selected_index} is out of range")
                })?;
                let rendered = if base_url.ends_with("/v1") && rendered.starts_with("/v1/") {
                    &rendered[3..]
                } else {
                    rendered.as_str()
                };
                format!("{base_url}{rendered}")
            }
            Some(url) if url::Url::parse(url).is_ok() => url.to_string(),
            Some(value) => {
                anyhow::bail!(
                    "per-request endpoint target {value:?} must be an absolute path or URL"
                )
            }
        };
        // The slot exists for every in-range index (the vector is sized to
        // `urls.len()` at construction), and the out-of-range case already
        // returned above.
        if let Some(slot) = self.url_memo.borrow_mut().get_mut(selected_index) {
            *slot = Some((endpoint_path.map(Box::from), rendered.clone()));
        }
        Ok(rendered)
    }
}

/// Follow a fixed JSON path without [`Value::pointer`].
///
/// `Value::pointer` splits its path on `/` and runs two `String::replace` calls
/// per segment to undo `~0`/`~1` escaping, so every lookup allocates and scans.
/// [`absorb_wire_response_metadata`] issues up to seven of them per decoded
/// response, which on a streamed reply is per generated token — profiling put
/// the resulting `str::replace` + `StrSearcher::new` + `Split<char>` at ~11% of
/// load-phase samples.
///
/// Every call site here uses a static, escape-free path, so walking the
/// segments directly is byte-identical and allocation-free. A segment naming an
/// array is indexed by its decimal value, matching pointer semantics.
fn dig<'v>(value: &'v Value, path: &[&str]) -> Option<&'v Value> {
    let mut current = value;
    for segment in path {
        current = match current {
            Value::Array(items) => items.get(segment.parse::<usize>().ok()?)?,
            _ => current.get(segment)?,
        };
    }
    Some(current)
}

pub(super) fn absorb_responses_replay_metadata(
    value: &Value,
    metadata: &mut ModelResponseMetadata,
) {
    if matches!(
        value.get("type").and_then(Value::as_str),
        Some("response.failed" | "response.incomplete" | "response.error" | "error")
    ) {
        metadata.responses_plain_text_fallback = true;
    }
}

pub(super) fn absorb_wire_response_metadata(
    value: &Value,
    endpoint_id: &str,
    metadata: &mut ModelResponseMetadata,
) {
    if let Some(response_id) = value
        .get("id")
        .or_else(|| value.get("request_id"))
        .or_else(|| dig(value, &["response", "id"]))
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
    {
        // Streaming repeats the same `id` on every chunk, so allocating per chunk
        // would build and discard 150 identical Strings for a 150-chunk response.
        // Allocate only on an actual change; last-wins semantics are unchanged
        // because an equal value would have overwritten itself.
        if metadata.response_id.as_deref() != Some(response_id) {
            metadata.response_id = Some(response_id.to_string());
        }
    }
    match endpoint_id {
        "chat" | "chat_embeddings" | "completions" | "kserve_chat" | "kserve_completions"
        | "nvext_token_data" => {
            // The oracle walks backward to the last finish-bearing choices[0].
            // Streaming calls arrive in order, so last non-null wins; a trailing
            // usage-only chunk with no choices changes nothing.
            if let Some(reason) =
                dig(value, &["choices", "0", "finish_reason"]).filter(|reason| !reason.is_null())
            {
                metadata.truncated = reason.as_str() == Some("length");
            }
        }
        "responses" => {
            // A nested response object wins whenever present, exactly as in the
            // oracle. Any status-bearing object decides the terminal result, so
            // a completed body clears an earlier incomplete signal.
            let source = value
                .get("response")
                .filter(|response| response.is_object())
                .unwrap_or(value);
            if let Some(status) = source.get("status").filter(|status| !status.is_null()) {
                let incomplete = status.as_str() == Some("incomplete");
                let reason = source
                    .get("incomplete_details")
                    .and_then(|details| details.get("reason"));
                metadata.truncated =
                    incomplete && reason.and_then(Value::as_str) == Some("max_output_tokens");
            }
        }
        "messages" => {
            // Anthropic Messages carries the stop reason at the top level of the
            // non-streaming `message` body and on `message_delta.delta`.
            let reason = match value.get("type").and_then(Value::as_str) {
                Some("message") => value.get("stop_reason"),
                Some("message_delta") => dig(value, &["delta", "stop_reason"]),
                _ => None,
            };
            if let Some(reason) = reason.filter(|reason| !reason.is_null()) {
                metadata.truncated = reason.as_str() == Some("max_tokens");
            }
        }
        // Every other endpoint inherits BaseEndpoint.is_truncated == False.
        _ => {}
    }
    // Diagnostic/replay metadata keeps its existing endpoint-normalized finish
    // reason independent of the exact truncation predicate above. In
    // particular, a non-conformant chat `max_tokens` reason is not truncation,
    // but its display normalization remains `length` as before.
    fn responses_incomplete_reason(source: &Value) -> Option<&Value> {
        if source.get("status").and_then(Value::as_str) != Some("incomplete") {
            return None;
        }
        source.get("incomplete_details")?.get("reason")
    }
    fn anthropic_stop_reason(value: &Value) -> Option<&Value> {
        match value.get("type").and_then(Value::as_str) {
            Some("message") => value.get("stop_reason"),
            Some("message_delta") => dig(value, &["delta", "stop_reason"]),
            _ => None,
        }
    }
    if let Some(finish_reason) = dig(value, &["choices", "0", "finish_reason"])
        .or_else(|| value.get("response").and_then(responses_incomplete_reason))
        .or_else(|| responses_incomplete_reason(value))
        .or_else(|| anthropic_stop_reason(value))
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
    {
        metadata.finish_reason = Some(normalize_finish_reason(finish_reason));
    }
    let usage = value
        .get("usage")
        .or_else(|| dig(value, &["response", "usage"]));
    metadata.cached_prompt_tokens = usage
        .and_then(|usage| {
            dig(usage, &["prompt_tokens_details", "cached_tokens"])
                .or_else(|| dig(usage, &["input_tokens_details", "cached_tokens"]))
                .or_else(|| usage.get("cache_read_input_tokens"))
        })
        .and_then(Value::as_u64)
        .or(metadata.cached_prompt_tokens);
}

pub(super) fn absorb_transport_error(
    error: Option<&ErrorDetails>,
    terminal: ReplayTerminalStatus,
    status: Option<u16>,
    metadata: &mut ModelResponseMetadata,
) {
    if terminal == ReplayTerminalStatus::Completed {
        metadata.error_kind = None;
        metadata.error_message = None;
        return;
    }
    if let Some(error) = error {
        metadata.error_kind = Some(error_kind_name(error.kind).to_string());
        metadata.error_message = Some(error.message.clone());
        return;
    }
    metadata.error_kind = Some(
        match terminal {
            ReplayTerminalStatus::Canceled => "cancelled",
            ReplayTerminalStatus::Rejected => "dispatch_rejected",
            ReplayTerminalStatus::Failed if status.is_some() => "http_error",
            ReplayTerminalStatus::Failed => "incomplete_response",
            // Completed transfers return before this classification.
            ReplayTerminalStatus::Completed => "completed",
        }
        .to_string(),
    );
    metadata.error_message = Some(status.map_or_else(
        || format!("request reached terminal status {terminal:?}"),
        |status| format!("request reached terminal HTTP status {status}"),
    ));
}

fn normalize_finish_reason(value: &str) -> String {
    match value {
        "max_output_tokens" | "max_tokens" => "length".to_string(),
        value => value.to_string(),
    }
}

fn error_kind_name(kind: ErrorKind) -> &'static str {
    match kind {
        ErrorKind::Http => "http_error",
        ErrorKind::Sse => "sse_error",
        ErrorKind::SseDepthLimit => "sse_error",
        ErrorKind::Cancelled => "cancelled",
        ErrorKind::Connect => "connect_error",
        ErrorKind::Protocol => "protocol_error",
        ErrorKind::Timeout => "timeout",
        ErrorKind::SendTimeout => "send_timeout",
        ErrorKind::Decode => "decode_error",
        ErrorKind::AwsEventStream => "aws_eventstream_error",
        ErrorKind::Other => "transport_error",
        ErrorKind::InvalidInferenceResult => "invalid_inference_result",
    }
}

#[async_trait(?Send)]
impl Dispatcher for TransportSink {
    fn finalize_dispatch_report(
        &self,
        report: &mut PendingRequestReport,
        settlement: aiperf_core::request_execution::dispatch::OperationSettlement,
    ) -> std::result::Result<(), aiperf_core::request_execution::dispatch::RequestReportError> {
        self.finalize_http_report(report, settlement)
    }

    async fn dispatch_collect(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        TransportSink::dispatch_collect(self, turn, observer, on_first_token, report).await
    }

    async fn dispatch_collect_streaming(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        responses: Option<&dyn TurnResponseObserver>,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        TransportSink::dispatch_collect_streaming(
            self,
            turn,
            observer,
            on_first_token,
            responses,
            report,
        )
        .await
    }

    async fn dispatch_collect_streaming_with_start(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        on_transport_start: &dyn Fn(i64),
        responses: Option<&dyn TurnResponseObserver>,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        TransportSink::dispatch_collect_streaming_with_start(
            self,
            turn,
            observer,
            on_first_token,
            on_transport_start,
            responses,
            report,
        )
        .await
    }

    fn inference_dimensions(&self, request: &Request) -> ModelEndpoint {
        ModelEndpoint {
            endpoint_url: self
                .selected_url(request.url_index, request.endpoint_path.as_deref())
                .ok(),
            model: Some(self.model.clone()),
        }
    }

    fn supports_response_streaming(&self) -> bool {
        true
    }

    fn supports_transport_start(&self) -> bool {
        // The endpoint-dispatch path reports the captured client HTTP start.
        true
    }
}

impl TransportSink {
    /// Release continuation and sticky connection state after a session settles.
    ///
    /// Public because `crate::request`'s `WorkerSink` implementation for
    /// this sink delegates to it. The trait declares `close_session` too, so a
    /// private inherent method of the same name is silently shadowed by the
    /// trait method and the delegation would call itself.
    pub fn close_session(&self, session_id: &str) {
        self.clear_responses_continuation(session_id);
        if self.connection_reuse == ConnectionReuseStrategy::StickyUserSessions {
            self.transport.release_session(session_id);
        }
    }

    fn prepared_endpoint_url(
        &self,
        reference: &aiperf_core::model::exchange::credit::PreparedEndpointReference,
        model: &str,
        path: Option<&str>,
        streaming: bool,
        url_index: Option<u32>,
    ) -> Result<String> {
        let table = self.prepared_endpoints.as_ref().ok_or_else(|| {
            anyhow::anyhow!("HTTP endpoint attribution requires a prepared table")
        })?;
        let endpoint = table.get(reference.key)?;
        anyhow::ensure!(
            endpoint.descriptor().id == reference.endpoint_id.as_str(),
            "prepared endpoint identity mismatch"
        );
        Ok(
            crate::transports::endpoint_binding::MetadataHttpEndpointBinding::from_prepared(
                endpoint,
                &self.base_urls,
                model,
            )
            .with_prefer_default_base_urls(self.prefer_default_base_urls)
            .endpoint_url(path, streaming, url_index)?,
        )
    }

    /// Resolve the final target using the same binding policy as HTTP dispatch.
    pub(crate) fn materialized_endpoint_url(&self, turn: &PreparedTurn) -> Result<String> {
        let PreparedEndpointBinding::Prepared(reference) = &turn.endpoint;
        self.prepared_endpoint_url(
            reference,
            &turn.model,
            turn.request.endpoint_path.as_deref(),
            turn.request.streaming,
            turn.request.url_index,
        )
    }

    /// Resolve the scheduled turn's actual model and endpoint dimensions.
    pub fn turn_inference_dimensions(&self, turn: &TurnToSend) -> ModelEndpoint {
        let endpoint_url = if let Some(model) = &turn.effective_model
            && self.prepared_endpoints.is_some()
        {
            let aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(reference) =
                &turn.endpoint;
            self.prepared_endpoint_url(
                reference,
                model,
                turn.endpoint_path.as_deref(),
                turn.streaming,
                turn.url_index,
            )
            .ok()
        } else {
            // Identity-only credits are provisional until worker materialization.
            // Standalone no-table dimension probes cannot dispatch a prepared turn.
            self.selected_url(turn.url_index, turn.endpoint_path.as_deref())
                .ok()
        };
        ModelEndpoint {
            endpoint_url,
            model: turn
                .effective_model
                .clone()
                .or_else(|| Some(self.model.clone())),
        }
    }

    /// Return the clock shared by this sink's worker-local dispatch path.
    ///
    /// Public because `crate::request`'s `WorkerSink` implementation for
    /// this sink delegates to it. The trait declares `clock` too, so a private
    /// inherent method of the same name is silently shadowed by the trait method
    /// and the delegation would call itself.
    pub fn clock(&self) -> &dyn Clock {
        self.clock.as_ref()
    }

    /// Execute an owned scheduler-free HTTP command and retain the exact wire
    /// exchange. Execution-placement adapters use this method on their local
    /// worker reactor while the ordinary direct path calls it in place.
    pub async fn dispatch_collect(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        self.dispatch_collect_streaming(turn, observer, on_first_token, None, report)
            .await
    }

    /// Dispatch one prepared turn and retain the exact wire exchange. This is
    /// the single collect primitive: `responses` is `Some` for the live-frame
    /// streaming path and `None` for terminal-only collection, so the surface is
    /// two methods ([`dispatch_collect`](Self::dispatch_collect) is the `None`
    /// convenience) rather than a family of near-duplicates.
    pub async fn dispatch_collect_streaming(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        responses: Option<&dyn TurnResponseObserver>,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        self.dispatch_collect_streaming_inner(
            turn,
            observer,
            on_first_token,
            None,
            responses,
            report,
        )
        .await
    }

    /// Dispatch while observing the captured client HTTP start before the
    /// request is sent (dispatch-anchored edges).
    pub async fn dispatch_collect_streaming_with_start(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        on_transport_start: &dyn Fn(i64),
        responses: Option<&dyn TurnResponseObserver>,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        self.dispatch_collect_streaming_inner(
            turn,
            observer,
            on_first_token,
            Some(on_transport_start),
            responses,
            report,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn dispatch_collect_streaming_inner(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        on_transport_start: Option<&dyn Fn(i64)>,
        responses: Option<&dyn TurnResponseObserver>,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        report.data_policy = Some(turn.data_policy);
        let PreparedEndpointBinding::Prepared(reference) = &turn.endpoint;
        report.prepared_endpoint = Some(reference.clone());
        let _ = report.begin_response_capture();
        let PreparedTurn {
            parent_correlation_id: _,
            is_spawn: _,
            runtime_session_id,
            responses_continuation_keys,
            mut request,
            model,
            endpoint,
            endpoint_aware: _,
            allows_response_chaining,
            data_policy,
            deferred: _,
        } = turn;
        // Responses continuation state keys by the DAG branch when the graph
        // path carried one (oracle per-branch x_correlation_id scope), so
        // sibling FORK branches each find the parent's chain head instead of
        // racing over one trace-level entry. The runtime session
        // remains the key everywhere else.
        let (continuation_session, continuation_fork_parent) = responses_continuation_keys
            .as_ref()
            .map(|keys| (keys.session.as_str(), keys.fork_parent.as_deref()))
            .unwrap_or((runtime_session_id.as_str(), None));
        if !data_policy.allow_result_cache() {
            request
                .headers
                .insert("cache-control".to_string(), "no-store".to_string());
            request
                .headers
                .insert("pragma".to_string(), "no-cache".to_string());
        }
        // Every product turn carries a prebuilt request body, so `PreparedTurn`
        // always reports endpoint_aware (see PreparedTurn::from_turn); there is no
        // non-endpoint-aware branch to take.
        let is_final_turn = request.is_final_turn;
        // Verbatim/recorded contexts must neither read nor install a live
        // continuation, even if a completed stored response supplies an id.
        if !allows_response_chaining {
            self.clear_responses_continuation(&runtime_session_id);
        }
        let collected = async {
            match endpoint {
                PreparedEndpointBinding::Prepared(reference) => {
                    let table = self.prepared_endpoints.as_ref().ok_or_else(|| {
                        anyhow::anyhow!(
                            "HTTP worker received prepared endpoint key {} without a prepared table",
                            reference.key.index()
                        )
                    })?;
                    let endpoint = table.get_shared(reference.key)?;
                    anyhow::ensure!(
                        endpoint.descriptor().id == reference.endpoint_id.as_str(),
                        "prepared endpoint key {} resolved to {:?}, expected {:?}",
                        reference.key.index(),
                        endpoint.descriptor().id,
                        reference.endpoint_id.as_str()
                    );
                    // The context-isolation gate covers the branch key too:
                    // recorded contexts carry neither chaining state nor a fork parent.
                    let hooks = EndpointDispatchHooks::new(
                        observer,
                        on_first_token,
                        responses,
                        data_policy,
                    );
                    let hooks = match on_transport_start {
                        Some(on_transport_start) => hooks.with_transport_start(on_transport_start),
                        None => hooks,
                    }
                    .with_session(
                        allows_response_chaining.then_some(continuation_session),
                        if allows_response_chaining { continuation_fork_parent } else { None },
                    );
                    self.dispatch_prepared_endpoint_collect_record_with_hooks_for_session(
                        request, endpoint, &model, hooks, report,
                    ).await
                }
            }
        }
        .await;
        if is_final_turn {
            self.clear_responses_continuation(continuation_session);
        }
        if report.control.is_none() {
            let original_error = collected
                .as_ref()
                .err()
                .map(|error| ErrorDetails::other(error.to_string()));
            let _ = report.freeze_control(original_error.as_ref());
            if report.error_details.is_none() {
                report.error_details = original_error.map(|error| match report.exchange() {
                    aiperf_core::request_execution::dispatch::ReportPayload::Captured(exchange) => {
                        error
                            .redact_secrets(&exchange.record.secret_values)
                            .into_redacted()
                    }
                    _ => error.into_redacted(),
                });
            }
        }
        if report.settlement.is_none() {
            let end_ns = report
                .exchange_mut()
                .and_then(|exchange| exchange.record.end_ns)
                .unwrap_or_else(|| self.clock.now_ns());
            let _ = report.freeze_settlement(
                aiperf_core::request_execution::dispatch::OperationSettlement {
                    terminal: ReplayTerminalStatus::Failed,
                    at_ns: self.relative_ns(end_ns),
                },
            );
        }
        if !data_policy.retain_raw_exchange() {
            use {
                aiperf_core::request_execution::dispatch::RequestReportError,
                aiperf_core::request_execution::dispatch::RequestTokenCounts,
            };
            let counts = std::mem::replace(&mut report.counts, RequestTokenCounts::NotRequested);
            match counts {
                RequestTokenCounts::Pending(counts) => match counts.resolve_required().await {
                    Ok(counts) => report.counts = RequestTokenCounts::Ready(counts),
                    Err(error) => report.latch_report_error(RequestReportError::TokenCounts(error)),
                },
                counts => report.counts = counts,
            }
        }
        collected.map_err(|error| {
            if let aiperf_core::request_execution::dispatch::ReportPayload::Captured(exchange) =
                report.exchange()
            {
                let message = format!("{error:#}");
                let redacted = exchange.record.secret_values.redact_text(&message);
                if redacted != message {
                    return anyhow::anyhow!(redacted);
                }
            }
            error
        })
    }
}

/// Tag content-server media URLs in `body` with `?rid&mi&td`, returning the
/// possibly-reserialized bytes along with the parsed payload (so the caller can
/// reuse it instead of re-parsing). Only URLs starting with `base` are rewritten;
/// bytes are reserialized only when a URL actually changed, and a non-JSON body
/// is returned unchanged.
fn tag_content_urls(body: Bytes, base: &str, rid: &str, wall_ns: u64) -> (Bytes, Option<Value>) {
    let Ok(mut value) = serde_json::from_slice::<Value>(&body) else {
        return (body, None);
    };
    if aiperf_core::transport_sdk::media_tag::tag_media_urls(&mut value, base, rid, wall_ns) == 0 {
        return (body, Some(value));
    }
    match serde_json::to_vec(&value) {
        Ok(bytes) => (Bytes::from(bytes), Some(value)),
        // Unreachable: `value` came from valid JSON. Keep the original on the
        // impossible error rather than panicking on the hot path.
        Err(_) => (body, Some(value)),
    }
}

#[cfg(test)]
mod tests {
    use aiperf_core::model::exchange::measure::Response;

    use super::*;

    #[test]
    fn transport_and_grpc_sinks_are_dispatchers() {
        fn assert_dispatcher<T: Dispatcher>() {}
        assert_dispatcher::<TransportSink>();
        #[cfg(feature = "grpc")]
        assert_dispatcher::<crate::transports::grpc::sink::GrpcTransportSink>();
        fn _takes_dyn(_: &dyn Dispatcher) {}
    }

    #[test]
    fn tag_content_urls_tags_only_matching_base() {
        let base = "http://127.0.0.1:8090";
        let body = Bytes::from(
            serde_json::to_vec(&serde_json::json!({
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "http://127.0.0.1:8090/content/images/a.png"}},
                    {"type": "image_url", "image_url": {"url": "https://cdn.example.com/user.jpg"}},
                ]}]
            }))
            .unwrap(),
        );
        let (tagged, _) = tag_content_urls(body, base, "req-9", 777);
        let value: Value = serde_json::from_slice(&tagged).unwrap();
        assert_eq!(
            value
                .pointer("/messages/0/content/0/image_url/url")
                .unwrap(),
            "http://127.0.0.1:8090/content/images/a.png?rid=req-9&mi=0&td=777"
        );
        assert_eq!(
            value
                .pointer("/messages/0/content/1/image_url/url")
                .unwrap(),
            "https://cdn.example.com/user.jpg"
        );
    }

    #[test]
    fn tag_content_urls_returns_body_unchanged_when_no_match() {
        let base = "http://127.0.0.1:8090";
        let original = Bytes::from(
            serde_json::to_vec(&serde_json::json!({
                "messages": [{"role": "user", "content": "plain text only"}]
            }))
            .unwrap(),
        );
        let (out, _) = tag_content_urls(original.clone(), base, "req", 1);
        assert_eq!(out, original);
    }

    #[test]
    fn endpoint_path_expands_primary_model_name() {
        let sink = TransportSink::new(
            aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
            0,
            "http://localhost:8000",
            "sklearn-iris",
            false,
        );
        assert_eq!(
            sink.selected_url(None, Some("/v1/models/{model_name}:predict"))
                .unwrap(),
            "http://localhost:8000/v1/models/sklearn-iris:predict"
        );
    }

    #[test]
    fn endpoint_path_deduplicates_v1_base_prefix() {
        let sink = TransportSink::new(
            aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
            0,
            "http://localhost:8000/v1",
            "sklearn-iris",
            false,
        );
        assert_eq!(
            sink.selected_url(None, Some("/v1/models/{model_name}:predict"))
                .unwrap(),
            "http://localhost:8000/v1/models/sklearn-iris:predict"
        );
    }

    #[test]
    fn endpoint_path_rejects_unknown_template_placeholders() {
        let sink = TransportSink::new(
            aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
            0,
            "http://localhost:8000",
            "fixture-model",
            false,
        );
        assert!(
            sink.selected_url(None, Some("/v1/models/{unknown}:predict"))
                .unwrap_err()
                .to_string()
                .contains("unsupported template placeholder")
        );
    }

    /// The memo is per endpoint index, so a round-robin selector over several
    /// endpoints must still resolve each index to its own URL on every pass.
    /// A single-entry memo keyed on the index would miss on every request here;
    /// a slot-mapping bug would return another endpoint's URL.
    #[test]
    fn endpoint_selection_memoizes_each_url_index_independently() {
        let sink = TransportSink::new_multi_configured(
            aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
            0,
            &[
                "http://first:8000".to_string(),
                "http://second:8000".to_string(),
                "http://third:8000".to_string(),
            ],
            "fixture-model",
            TransportSinkConfig::default(),
        )
        .expect("multi-endpoint sink");
        let expected = [
            "http://first:8000/v1/chat/completions",
            "http://second:8000/v1/chat/completions",
            "http://third:8000/v1/chat/completions",
        ];
        // Three passes: the first fills each slot, the rest must hit them.
        for _ in 0..3 {
            for (index, url) in expected.iter().enumerate() {
                assert_eq!(
                    sink.selected_url(Some(index as u32), Some("/v1/chat/completions"))
                        .unwrap(),
                    *url
                );
            }
        }
        // A different endpoint path on an already-memoized index must re-render
        // rather than serve the previous path's URL.
        assert_eq!(
            sink.selected_url(Some(1), Some("/v1/completions")).unwrap(),
            "http://second:8000/v1/completions"
        );
    }

    #[test]
    fn vllm_request_id_and_finish_reason_enter_normalized_metadata() {
        let mut metadata = ModelResponseMetadata::default();
        absorb_wire_response_metadata(
            &serde_json::json!({
                "request_id": "vllm-request-1",
                "choices": [{"finish_reason": "stop"}]
            }),
            "chat",
            &mut metadata,
        );

        assert_eq!(metadata.response_id.as_deref(), Some("vllm-request-1"));
        assert_eq!(metadata.finish_reason.as_deref(), Some("stop"));
        assert!(!metadata.truncated);
    }

    #[test]
    fn truncation_predicate_is_literal_and_endpoint_exact() {
        let body = || serde_json::json!({"choices": [{"finish_reason": "length"}]});
        let mut chat = ModelResponseMetadata::default();
        absorb_wire_response_metadata(&body(), "chat", &mut chat);
        assert!(chat.truncated);
        absorb_wire_response_metadata(
            &serde_json::json!({"choices": [{"finish_reason": "max_tokens"}]}),
            "chat",
            &mut chat,
        );
        assert!(!chat.truncated);
        assert_eq!(chat.finish_reason.as_deref(), Some("length"));

        for endpoint in ["kserve_chat", "kserve_completions", "nvext_token_data"] {
            let mut compatible = ModelResponseMetadata::default();
            absorb_wire_response_metadata(&body(), endpoint, &mut compatible);
            assert!(
                compatible.truncated,
                "chat-compatible endpoint {endpoint} must retain truncation detection"
            );
        }

        let mut template = ModelResponseMetadata::default();
        absorb_wire_response_metadata(&body(), "template", &mut template);
        assert!(!template.truncated);
        assert_eq!(template.finish_reason.as_deref(), Some("length"));
    }

    #[test]
    fn anthropic_stop_reason_enters_normalized_metadata() {
        // Non-streaming: the stop reason sits at the top level of the message.
        let mut metadata = ModelResponseMetadata::default();
        absorb_wire_response_metadata(
            &serde_json::json!({"type": "message", "stop_reason": "max_tokens"}),
            "messages",
            &mut metadata,
        );
        assert_eq!(metadata.finish_reason.as_deref(), Some("length"));
        assert!(metadata.truncated);

        // Streaming: `message_delta` carries it on `delta`, and a later
        // `message_start`-style null must not clear the latched value.
        let mut streamed = ModelResponseMetadata::default();
        absorb_wire_response_metadata(
            &serde_json::json!({"type": "message_start", "message": {"stop_reason": null}}),
            "messages",
            &mut streamed,
        );
        assert_eq!(streamed.finish_reason, None);
        absorb_wire_response_metadata(
            &serde_json::json!({"type": "message_delta", "delta": {"stop_reason": "max_tokens"}}),
            "messages",
            &mut streamed,
        );
        assert_eq!(streamed.finish_reason.as_deref(), Some("length"));
        absorb_wire_response_metadata(
            &serde_json::json!({"type": "message_stop"}),
            "messages",
            &mut streamed,
        );
        assert_eq!(streamed.finish_reason.as_deref(), Some("length"));
        assert!(streamed.truncated);
        absorb_wire_response_metadata(
            &serde_json::json!({"type": "error"}),
            "messages",
            &mut streamed,
        );
        assert!(!streamed.responses_plain_text_fallback);
    }

    #[test]
    fn responses_incomplete_reason_requires_the_incomplete_status() {
        let mut metadata = ModelResponseMetadata::default();
        absorb_wire_response_metadata(
            &serde_json::json!({
                "type": "response.completed",
                "response": {
                    "status": "completed",
                    "incomplete_details": {"reason": "max_output_tokens"}
                }
            }),
            "responses",
            &mut metadata,
        );
        // A completed body never reports the cap, even if it carries a stale
        // `incomplete_details`.
        assert_eq!(metadata.finish_reason, None);
        assert!(!metadata.truncated);
        absorb_responses_replay_metadata(
            &serde_json::json!({"type": "response.completed"}),
            &mut metadata,
        );
        assert!(!metadata.responses_plain_text_fallback);

        let incomplete = serde_json::json!({
            "type": "response.incomplete",
            "response": {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"}
            }
        });
        absorb_wire_response_metadata(&incomplete, "responses", &mut metadata);
        absorb_responses_replay_metadata(&incomplete, &mut metadata);
        assert_eq!(metadata.finish_reason.as_deref(), Some("length"));
        assert!(metadata.truncated);
        assert!(metadata.responses_plain_text_fallback);

        // A later completed status is terminal and clears the earlier cap. The
        // separate normalized diagnostic retains its last-set value.
        absorb_wire_response_metadata(
            &serde_json::json!({"response": {"status": "completed"}}),
            "responses",
            &mut metadata,
        );
        assert!(!metadata.truncated);
        assert_eq!(metadata.finish_reason.as_deref(), Some("length"));
    }

    #[test]
    fn prepared_turn_is_send_between_reactor_threads() {
        fn assert_send<T: Send>() {}
        assert_send::<PreparedTurn>();
    }

    #[test]
    fn restricted_turn_policy_erases_raw_exchange_and_content_diagnostics() {
        const SENTINEL: &str = "hidden-restricted-request-sentinel";

        let mut request_payload = Bytes::from_static(SENTINEL.as_bytes());
        let mut record = RequestRecord {
            request_headers: BTreeMap::from([("x-hidden".into(), SENTINEL.into())]),
            response_headers: BTreeMap::from([("x-hidden".into(), SENTINEL.into())]),
            responses: vec![Response::Text(
                aiperf_core::model::exchange::measure::TextResponse {
                    perf_ns: 1,
                    text: SENTINEL.into(),
                    body: Bytes::from_static(SENTINEL.as_bytes()),
                    content_type: Some("text/plain".into()),
                },
            )],
            error: Some(ErrorDetails::other(SENTINEL)),
            ..RequestRecord::started(0)
        };
        let mut model_response = ModelResponseMetadata {
            error_message: Some(SENTINEL.into()),
            ..ModelResponseMetadata::default()
        };

        enforce_turn_data_policy(
            TurnDataPolicy::restricted_transient(),
            &mut request_payload,
            &mut record,
            &mut model_response,
        );

        assert!(request_payload.is_empty());
        assert!(record.request_headers.is_empty());
        assert!(record.response_headers.is_empty());
        assert!(record.responses.is_empty());
        assert!(!record.error.as_ref().unwrap().message.contains(SENTINEL));
        assert!(!model_response.error_message.unwrap().contains(SENTINEL));
        assert!(!format!("{record:?}").contains(SENTINEL));
    }

    #[test]
    fn multipart_request_id_warning_is_once_per_sink_only_when_enabled() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::multipart_request_id_warning_is_once_per_sink_only_when_enabled"
            ),
            &[],
        ) {
            return;
        }
        fn multipart_table() -> PreparedEndpointTable {
            let mut table = PreparedEndpointTable::new();
            for _ in 0..2 {
                table
                    .push(
                        aiperf_core::endpoints::EndpointRegistry::builtin()
                            .unwrap()
                            .prepare(
                                &aiperf_core::registry::registry_id::RegistryId::new("image_edit")
                                    .unwrap(),
                                aiperf_core::endpoints::RawEndpointConfig::default(),
                            )
                            .unwrap(),
                    )
                    .unwrap();
            }
            table
        }
        let mut sink = TransportSink::new(
            aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
            0,
            "http://localhost:8000",
            "m",
            false,
        );
        sink.request_id_field = Some("rid");
        let (sink, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            sink.with_prepared_endpoints(Rc::new(multipart_table()))
        });
        drop(sink);
        assert_eq!(
            logs.matches("AIPERF_ENDPOINT_REQUEST_ID_FIELD is ignored")
                .count(),
            1,
            "two multipart bindings share one worker warning: {logs}"
        );

        let mut sink = TransportSink::new(
            aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
            0,
            "http://localhost:8000",
            "m",
            false,
        );
        sink.request_id_field = Some("rid'\nFORGED");
        let (sink, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            sink.with_prepared_endpoints(Rc::new(multipart_table()))
        });
        drop(sink);
        assert!(
            logs.contains(r#"field="rid'\nFORGED""#),
            "the structured field uses debug escaping: {logs}"
        );
        assert!(
            !logs.contains("rid'\nFORGED"),
            "a field cannot forge a second log line: {logs}"
        );

        let mut sink = TransportSink::new(
            aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
            0,
            "http://localhost:8000",
            "m",
            false,
        );
        sink.request_id_field = None;
        let (_sink, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            sink.with_prepared_endpoints(Rc::new(multipart_table()))
        });
        assert!(
            !logs.contains("AIPERF_ENDPOINT_REQUEST_ID_FIELD"),
            "unset injection stays silent: {logs}"
        );
    }
}
