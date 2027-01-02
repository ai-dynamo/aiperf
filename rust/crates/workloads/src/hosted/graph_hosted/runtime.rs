// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bind the existing async graph phase runtime to the participant executor.

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
    sync::{Arc, OnceLock},
};

use super::phase_runtime::{
    HostedGraphBackends, HostedGraphEvents, HostedGraphPhaseConfig, HostedNodeFinished,
};
use crate::graph::{
    errors::TraceError,
    execution::{
        LocalGraphTraceExecutionBackend, TraceCancellation, TraceCompletion, TraceFinalization,
        TracePlacement,
    },
    materialize::{GraphPrompt, MaterializedGraphRequest, SegmentItemsMaterializer},
    policy::{
        CompositeNodeDispatchPolicy, DagChildStopConfig, GraphCancellationConfig, NodeFailure,
        NodeFailureDisposition, NodeFailureKind, NodeFailurePolicy, NodePolicyChain,
        NodePolicyChainInputs, PrefillConcurrencyValidation, build_node_policy_chain,
    },
    sink::{
        GraphDispatchContext, GraphDispatchOptions, GraphReply, GraphReplyStatus, GraphSink,
        TraceSubphase,
    },
};
use crate::hosted::plan::{HostedDataset, HostedPlan};
use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::{
    TextTokenizer,
    credit::{CreditPhase, PreparedEndpointReference, TurnDataPolicy},
    wire::OpenAiChatMessage,
};
use aiperf_core::model::graph::model::GraphTraceProgram;
use aiperf_core::request_execution::dispatch::{
    IngestDemand, MeasuredContext, OperationControlPolicy, PreparedEndpointBinding, PreparedTurn,
    ReportDemand, Request,
};
use anyhow::{Result, anyhow};
use async_trait::async_trait;
use bytes::Bytes;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::hosted::{
    EmbedError, ModelKey, PreparationSummary, PromptIdentity, PromptProgram, PromptProvenance,
    PromptSource, RequestId, SessionKey, SessionRef, SubmitRequest,
    executor::EmbedExecutor,
    reactor::{Body, BodyFactory},
};

#[derive(Clone)]
pub struct PreparedGraph {
    pub tokenizer: Arc<dyn TextTokenizer>,
    pub apply_template: bool,
    pub tokenizer_name: String,
    pub tokenizer_revision: Option<String>,
    pub endpoint: PreparedEndpointBinding,
    pub model: String,
    pub system: Option<Arc<str>>,
    /// Construction inputs and lazily retained default-profile renderers,
    /// indexed by the node's selected unary/streaming mode.
    renderer_factory: crate::hosted::render::HostedRendererFactory,
    renderers: [OnceLock<Arc<crate::hosted::render::HostedRenderer>>; 2],
    /// Every eager node's raw overrides, decoded once at preparation.
    envelopes: Arc<Envelopes>,
    /// The dataset output fallback the live worker binds to the body of a
    /// node that authors no cap (`bind_default_output_tokens`).
    body_default_max_tokens: Option<u32>,
}

pub fn unsupported(what: &str, why: &str) -> EmbedError {
    EmbedError::Unsupported {
        what: what.into(),
        why: why.into(),
    }
}
pub fn native(error: impl std::fmt::Display) -> EmbedError {
    EmbedError::Lowering(Box::new(std::io::Error::other(error.to_string())))
}

/// Check ambient process identity without granting it partition authority.
/// Preparation calls this before acquisition; start rechecks before any runtime work.
pub fn validate_worker_group_environment() -> Result<(), EmbedError> {
    const WHAT: &str = "graph worker-group environment";
    fn read(name: &str) -> Result<Option<u32>, EmbedError> {
        match std::env::var(name) {
            Ok(value) => value.parse().map(Some).map_err(|_| {
                unsupported(WHAT, &format!("{name} must be an unsigned 32-bit integer; prepared worker_group_id=0, prepared worker_group_count=1"))
            }),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(std::env::VarError::NotUnicode(_)) => Err(unsupported(
                WHAT,
                &format!("{name} must be Unicode numeric identity; prepared worker_group_id=0, prepared worker_group_count=1"),
            )),
        }
    }
    let id = read("AIPERF_WORKER_GROUP_ID")?;
    let count = read("AIPERF_WORKER_GROUP_COUNT")?;
    if id.is_some_and(|value| value != 0) || count.is_some_and(|value| value != 1) {
        let display = |value: Option<u32>| value.map_or_else(|| "unset".into(), |v| v.to_string());
        return Err(unsupported(
            WHAT,
            &format!(
                "ambient AIPERF_WORKER_GROUP_ID={}, AIPERF_WORKER_GROUP_COUNT={} conflicts with prepared worker_group_id=0, prepared worker_group_count=1",
                display(id),
                display(count)
            ),
        ));
    }
    Ok(())
}

pub fn prepare(
    plan: &HostedPlan,
    summary: &mut PreparationSummary,
    renderer_factory: crate::hosted::render::HostedRendererFactory,
) -> Result<PreparedGraph, EmbedError> {
    validate_worker_group_environment()?;
    let HostedDataset::Graph(input) = &plan.dataset else {
        return Err(native("expected canonical graph input"));
    };
    // Adaptive diagnostics currently publish from the phase controller. They
    // cannot bypass the seam's reconciled artifact writer.
    if plan
        .phases
        .iter()
        .any(|p| p.common().adaptive_scale.is_some())
    {
        return Err(unsupported(
            "graph adaptive artifacts",
            "hosted graph adaptive diagnostics have no reconciled artifact sink",
        ));
    }
    // A graph cache-bust marker is spliced into the rendered prompt where the
    // live graph worker places it, and also submitted as the request's cache
    // salt (see `Sink::cache_salt`). Media UUID suffixing has no hosted
    // carrier; hosted media is refused anyway.
    if input.cache_bust_target.is_enabled() && input.cache_bust_media_uuids {
        return Err(unsupported(
            "graph cache bust media UUIDs",
            "hosted graph prompts carry no media identities to suffix",
        ));
    }
    if input.replay_resume || input.playback_output.is_some() || input.plan_fidelity_gate {
        return Err(unsupported(
            "graph replay artifacts",
            "hosted execution cannot publish or consume a second graph artifact set",
        ));
    }
    let tokenizer = plan
        .prepared_tokenizer
        .clone()
        .ok_or_else(|| native("graph tokenizer was not retained"))?;
    let crate::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(profiles) =
        &plan.endpoint;
    let (index, profile) = profiles
        .iter()
        .enumerate()
        .find(|(_, p)| p.profile_id == "default")
        .ok_or_else(|| native("graph default endpoint is absent"))?;
    let endpoint = PreparedEndpointBinding::Prepared(PreparedEndpointReference {
        key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(
            u32::try_from(index).map_err(native)?,
        ),
        endpoint_id: profile.endpoint_id.clone(),
    });
    let mut prepared = PreparedGraph {
        renderer_factory,
        renderers: [OnceLock::new(), OnceLock::new()],
        tokenizer,
        apply_template: plan.tokenizer.apply_chat_template,
        tokenizer_name: plan.tokenizer.name.clone(),
        tokenizer_revision: None,
        endpoint,
        model: plan
            .models
            .items
            .first()
            .ok_or_else(|| native("graph model is absent"))?
            .name
            .clone(),
        system: input.system_prompt.as_deref().map(Arc::from),
        envelopes: Arc::default(),
        body_default_max_tokens: if input.bind_default_output_tokens {
            Some(u32::try_from(input.default_output_tokens).map_err(native)?)
        } else {
            None
        },
    };
    // Generated-agent plans carry the profile seed, not an authored run seed.
    summary.provenance.seed = plan.random_seed.unwrap_or(0);
    summary.sessions = input.input.metadata.root_count as u64;
    summary.prompt_tokens = 0;
    summary.requested_output_tokens = 0;
    let materializer = SegmentItemsMaterializer::new(input.input.segments.clone());
    let mut envelopes = Envelopes::new();
    for program in &input.input.programs {
        // The stock recorded-replay projection already owns complete prompts
        // and recorded outcomes. No live driver decisions are needed; tool
        // execution and environments remain refused below.
        let recorded = program.driver
            == aiperf_core::model::graph::driver::TraceDriverSpec::recorded_replay()
            && program.replay.is_some()
            && program.warmup.is_none();
        if (!program.is_static_graph_program() && !recorded) || program.environment.is_some() {
            return Err(unsupported(
                "graph live content",
                "this graph driver needs live model or tool content; only authored static outcomes are hostable",
            ));
        }
        for graph in std::iter::once(&program.profiling.graph)
            .chain(program.warmup.as_ref().map(|p| &p.graph))
        {
            for node in graph.nodes.values() {
                let aiperf_core::model::graph::model::ExecutableGraphNode::Llm(node) = node else {
                    return Err(unsupported(
                        "graph live tool",
                        "tool execution is not an authored or recorded content outcome",
                    ));
                };
                let store = input.input.segments.as_ref();
                let tools = node
                    .request
                    .as_ref()
                    .and_then(|r| r.tools)
                    .map(|handle| -> Result<Vec<serde_json::Value>, EmbedError> {
                        let wire = store
                            .bytes(store.view(handle).map_err(native)?)
                            .map_err(native)?;
                        serde_json::from_slice(wire).map_err(native)
                    })
                    .transpose()?;
                let metadata = match EnvelopeKey::of(node) {
                    Some(key) => match envelopes.get(&key) {
                        Some(envelope) => Some(envelope.clone()),
                        None => {
                            let envelope =
                                Arc::new(NodeEnvelope::decode(store, key).map_err(native)?);
                            envelopes.insert(key, envelope.clone());
                            Some(envelope)
                        }
                    },
                    None => None,
                };
                let mut additional_body = None;
                if let Some(handle) = node.request.as_ref().and_then(|r| r.additional_body) {
                    let wire = store
                        .bytes(store.view(handle).map_err(native)?)
                        .map_err(native)?;
                    let body =
                        serde_json::from_slice::<serde_json::Map<String, serde_json::Value>>(wire)
                            .map_err(native)?;
                    // Validate authored types first, so malformed hints retain their
                    // specific diagnostic. Both checks happen before start exists.
                    refuse_authored_hints(&crate::hosted::hints::from_body(Some(&body))?)?;
                    additional_body = Some(body);
                }
                let prompt = materializer.static_prompt(graph, node).map_err(native)?;
                if recorded && (prompt.is_none() || node.recorded_assistant_response.is_none()) {
                    return Err(unsupported(
                        "graph recorded content",
                        "recorded replay requires complete static prompts and recorded outcomes",
                    ));
                }
                let token_ids = materializer.token_ids(node).map_err(native)?;
                let envelope = PromptEnvelope {
                    tools,
                    raw_system: metadata.as_ref().and_then(|m| m.raw_system.clone()),
                    // A typed additional body replaces the raw one, as live.
                    extra_body: additional_body
                        .or_else(|| metadata.as_ref().and_then(|m| m.extra_body.clone())),
                    marker: None,
                    // Typed override, then `metadata.model`; the renderer
                    // supplies the run default, as live.
                    model: node
                        .request
                        .as_ref()
                        .and_then(|request| request.model.as_deref())
                        .or_else(|| {
                            node.metadata
                                .get("model")
                                .and_then(serde_json::Value::as_str)
                        }),
                    max_tokens: node
                        .max_tokens
                        .map(u32::try_from)
                        .transpose()
                        .map_err(native)?,
                    session: None,
                    selector: node
                        .metadata
                        .get("endpoint")
                        .and_then(serde_json::Value::as_str),
                    streaming: node.streaming,
                };
                let identity = if let Some(tokens) = token_ids {
                    prepared.validate_token_native(&envelope)?;
                    // Preparation accounts geometry without allocating the owned
                    // token program that only an emitted submission needs.
                    Some((
                        tokens.ids().map_err(native)?.len() as u64,
                        if tokens.is_length_only {
                            PromptIdentity::LengthOnly
                        } else {
                            PromptIdentity::Authored
                        },
                    ))
                } else if prompt.is_some() {
                    // The per-session cache-bust marker is minted at run
                    // time, so preparation counts the unmarked prompt.
                    let prompt = prepared
                        .prompt(
                            None,
                            prompt.as_ref(),
                            &BTreeMap::new(),
                            envelope,
                            CreditPhase::Profiling,
                        )
                        .map_err(|error| {
                            crate::hosted::render::refusal(&error).unwrap_or_else(|| native(error))
                        })?;
                    Some((prompt.ids.len() as u64, prompt.provenance.identity))
                } else {
                    None
                };
                if let Some((count, identity)) = identity {
                    summary.prompt_tokens += count;
                    match identity {
                        PromptIdentity::Authored => {
                            summary.prompt_identity.authored_tokens += count
                        }
                        PromptIdentity::LengthOnly => {
                            summary.prompt_identity.length_only_tokens += count
                        }
                    }
                }
                summary.requested_output_tokens +=
                    node.max_tokens.unwrap_or(input.default_output_tokens) as u64;
            }
        }
    }
    prepared.envelopes = Arc::new(envelopes);
    Ok(prepared)
}

pub fn refuse_authored_hints(hints: &crate::hosted::RequestHints) -> Result<(), EmbedError> {
    // No `..`: a new hint field must make this admission decision fail to compile.
    let crate::hosted::RequestHints {
        preferred_dp_rank,
        preferred_prefill_dp_rank,
        kv_hints,
        priority,
        strict_priority,
        policy_class,
    } = hints;
    if preferred_dp_rank.is_some()
        || preferred_prefill_dp_rank.is_some()
        || kv_hints.is_some()
        || *priority != 0
        || *strict_priority != 0
        || policy_class.is_some()
    {
        return Err(unsupported(
            "graph-hosted authored hints",
            "placement and scheduling hints are admitted only on the scheduled path, where every emitted payload is validated against the recorded hint inventory; the graph path has no such inventory",
        ));
    }
    Ok(())
}

/// A graph node's raw request overrides from its metadata
/// (`raw_system_handle`, `extra_body_handle`), decoded as the live graph worker
/// decodes them.
struct NodeEnvelope {
    raw_system: Option<Vec<serde_json::Value>>,
    extra_body: Option<serde_json::Map<String, serde_json::Value>>,
}

/// The segment handles a node's raw overrides are stored under: the identity
/// a decoded [`NodeEnvelope`] is retained by. Handles index the graph input's
/// one segment store, so equal keys decode to equal envelopes whichever
/// program, graph or node carries them.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct EnvelopeKey {
    raw_system: Option<u64>,
    extra_body: Option<u64>,
}

impl EnvelopeKey {
    /// The node's override handles, `None` when it carries neither.
    fn of(node: &aiperf_core::model::graph::model::LlmNode) -> Option<Self> {
        let handle = |name: &str| node.metadata.get(name).and_then(serde_json::Value::as_u64);
        let key = Self {
            raw_system: handle("raw_system_handle"),
            extra_body: handle("extra_body_handle"),
        };
        (key.raw_system.is_some() || key.extra_body.is_some()).then_some(key)
    }
}

/// Decoded node envelopes by their handles.
type Envelopes = BTreeMap<EnvelopeKey, Arc<NodeEnvelope>>;

impl NodeEnvelope {
    fn decode(
        store: &dyn aiperf_core::segment_store::segment::SegmentStore,
        key: EnvelopeKey,
    ) -> Result<Self> {
        let value = |index: Option<u64>| -> Result<Option<serde_json::Value>> {
            let Some(index) = index else {
                return Ok(None);
            };
            let handle = aiperf_core::model::exchange::endpoint::Handle::from_raw(index);
            Ok(Some(serde_json::from_slice(
                store.bytes(store.view(handle)?)?,
            )?))
        };
        let raw_system = match value(key.raw_system)? {
            None => None,
            Some(serde_json::Value::Array(blocks)) => Some(blocks),
            Some(_) => anyhow::bail!("graph metadata \"raw_system_handle\" must be a JSON array"),
        };
        let extra_body = match value(key.extra_body)? {
            None => None,
            Some(serde_json::Value::Object(body)) => Some(body),
            Some(_) => anyhow::bail!("graph metadata \"extra_body_handle\" must be a JSON object"),
        };
        Ok(Self {
            raw_system,
            extra_body,
        })
    }

    /// The node's decoded envelope: the retained one for its handles, else a
    /// fresh decode (a lazy source's node). `None` when it carries none.
    fn lookup(
        retained: &Envelopes,
        store: &dyn aiperf_core::segment_store::segment::SegmentStore,
        node: &aiperf_core::model::graph::model::LlmNode,
    ) -> Result<Option<Arc<Self>>> {
        let Some(key) = EnvelopeKey::of(node) else {
            return Ok(None);
        };
        match retained.get(&key) {
            Some(envelope) => Ok(Some(envelope.clone())),
            None => Self::decode(store, key).map(Arc::new).map(Some),
        }
    }
}

/// The request fields a hosted graph prompt renders besides its messages:
/// the node's tool schemas and authored `raw_system`, and the session's
/// cache-bust marker with its target.
#[derive(Default)]
struct PromptEnvelope<'a> {
    tools: Option<Vec<serde_json::Value>>,
    raw_system: Option<Vec<serde_json::Value>>,
    /// The node's effective body overrides, merged into the body exactly as
    /// the live worker merges them.
    extra_body: Option<serde_json::Map<String, serde_json::Value>>,
    marker: Option<(&'a str, crate::input::graph_input::CacheBustTarget)>,
    /// The node's model, when it authors one.
    model: Option<&'a str>,
    /// The node's authored output cap, which the live body carries.
    max_tokens: Option<u32>,
    /// The live worker's wire identity (pinned call identity, else the
    /// continued session, else the trace instance), its correlation and
    /// conversation id. Unknown at preparation, which counts static prompts
    /// only.
    session: Option<&'a str>,
    /// The node's authored endpoint profile selector, when it names one.
    selector: Option<&'a str>,
    /// Whether the node's selected mode streams, which picks the renderer.
    streaming: bool,
}

impl PreparedGraph {
    /// Both streaming modes have a default-profile renderer. A different
    /// profile has neither a renderer nor an endpoint binding and is refused
    /// instead of being counted under the default profile's body.
    fn validate_renderer_selection(&self, envelope: &PromptEnvelope<'_>) -> Result<(), EmbedError> {
        let selector = envelope.selector.unwrap_or("default");
        if selector != "default" {
            return Err(unsupported(
                "graph endpoint profile selector",
                &format!(
                    "node selects endpoint profile {selector:?}, but hosted preparation retains only the default profile's renderers and endpoint binding"
                ),
            ));
        }
        Ok(())
    }

    /// Token-native ids are the complete prompt the model receives. A chat
    /// template, host system prompt, tool schema or `raw_system` would have
    /// to be rendered into them by a template the ids already bypassed, so
    /// they have no hosted token identity and are refused (fail closed).
    fn validate_token_native(&self, envelope: &PromptEnvelope<'_>) -> Result<(), EmbedError> {
        if envelope.tools.is_some()
            || envelope.raw_system.is_some()
            || envelope.extra_body.as_ref().is_some_and(prompt_affecting)
        {
            return Err(unsupported(
                "tool schema, raw_system or prompt override on a token-native graph prompt",
                "token IDs already specify the complete prompt, so tools, raw_system or prompt overrides have no position in it to render",
            ));
        }
        if self.apply_template {
            return Err(unsupported(
                "chat template cannot render token-native graph prompts",
                "token IDs already specify the complete prompt",
            ));
        }
        if self.system.is_some() {
            return Err(unsupported(
                "system prompt cannot prepend token-native graph prompts",
                "token IDs already specify the complete prompt",
            ));
        }
        Ok(())
    }

    fn prompt(
        &self,
        token_ids: Option<crate::graph::materialize::MaterializedTokenIds>,
        prompt: Option<&GraphPrompt>,
        replies: &BTreeMap<Bytes, Arc<[u32]>>,
        envelope: PromptEnvelope<'_>,
        phase: CreditPhase,
    ) -> Result<PromptProgram> {
        self.validate_renderer_selection(&envelope)?;
        if let Some(tokens) = token_ids {
            self.validate_token_native(&envelope)?;
            // The token-native segment already owns its wire. Hosted execution
            // emits IDs, not an endpoint body, and never renders/re-serializes it.
            let ids = tokens.ids()?;
            let provenance = if tokens.is_length_only {
                PromptProvenance::length_only(PromptSource::Synthesized {
                    scheme: "graph-token-geometry".into(),
                })
            } else {
                PromptProvenance::fully_authored(ids.len(), self.tokenizer_source())?
            };
            return Ok(PromptProgram {
                ids: ids.into(),
                provenance,
            });
        }
        self.prompt_from_wires(
            &prompt
                .ok_or_else(|| anyhow!("graph prompt is unavailable"))?
                .message_wires()?,
            replies,
            envelope,
            phase,
        )
    }

    fn tokenizer_source(&self) -> PromptSource {
        PromptSource::Tokenizer {
            name: self.tokenizer_name.clone(),
            revision: self.tokenizer_revision.clone(),
        }
    }

    /// Render the graph prompt as the live endpoint's own input accounting
    /// counts it, splicing each engine reply where that rendering carries it.
    /// Only ids before the first spliced reply form the authored prefix used
    /// for cross-session KV identity.
    fn prompt_from_wires(
        &self,
        wires: &[Bytes],
        replies: &BTreeMap<Bytes, Arc<[u32]>>,
        envelope: PromptEnvelope<'_>,
        phase: CreditPhase,
    ) -> Result<PromptProgram> {
        let (ids, authored_prefix) = self.encode(wires, replies, envelope, phase)?;
        let mut provenance = PromptProvenance::fully_authored(ids.len(), self.tokenizer_source())?;
        provenance.authored_prefix_tokens = u32::try_from(authored_prefix)?;
        Ok(PromptProgram {
            ids: ids.into(),
            provenance,
        })
    }

    /// Render the prompt through the live endpoint (`render::HostedRenderer`),
    /// under the node's model, output cap and live wire identity. Reply probes
    /// prove each reply is carried verbatim before its engine ids are spliced.
    /// The session marker lands where the live graph worker places it.
    fn encode(
        &self,
        wires: &[Bytes],
        replies: &BTreeMap<Bytes, Arc<[u32]>>,
        envelope: PromptEnvelope<'_>,
        phase: CreditPhase,
    ) -> Result<(Vec<u32>, usize)> {
        let mut messages = Vec::with_capacity(wires.len());
        let mut splices = Vec::new();
        let mut marker = envelope.marker;
        for wire in wires {
            if let Some(tokens) = replies.get(wire) {
                splices.push((messages.len(), &tokens[..]));
                messages.push(serde_json::Value::Null);
            } else {
                let mut message: serde_json::Value = serde_json::from_slice(wire)?;
                if let Some((text, target)) = marker
                    && crate::graph::cache_bust::prepend_cache_bust_marker(
                        std::slice::from_mut(&mut message),
                        text,
                        target,
                    )
                {
                    marker = None;
                }
                messages.push(message);
            }
        }
        let turn = aiperf_core::endpoints::models::Turn {
            model: envelope.model.map(str::to_owned),
            max_tokens: envelope.max_tokens.or(self.body_default_max_tokens),
            raw_messages: Some(messages),
            raw_tools: envelope.tools,
            raw_system: envelope.raw_system,
            extra_body: envelope.extra_body,
            ..Default::default()
        };
        let slot = &self.renderers[usize::from(envelope.streaming)];
        let renderer = if let Some(renderer) = slot.get() {
            renderer
        } else {
            let constructed = Arc::new(self.renderer_factory.build(Some(envelope.streaming))?);
            slot.get_or_init(|| constructed)
        };
        Ok(renderer
            .render_graph_with_authored_prefix(
                &turn,
                crate::hosted::render::RequestContext::graph(
                    self.system.as_ref(),
                    envelope.session,
                ),
                &splices,
                phase,
            )?
            .unwrap_or_default())
    }
}

/// Whether a body override changes what the prompt renders.
fn prompt_affecting(body: &serde_json::Map<String, serde_json::Value>) -> bool {
    ["messages", "prompt", "input", "system", "tools"]
        .iter()
        .any(|field| body.contains_key(*field))
}

/// Shared prepared graph resources, separate from candidate-specific phase
/// policy. Retain the plan instead of erasing it into a one-policy closure, so
/// one preparation can build any number of participants and a fork can derive
/// a different phase policy without re-preparing the document.
#[derive(Clone)]
pub struct PreparedGraphRun {
    pub plan: Arc<HostedPlan>,
    pub prepared: PreparedGraph,
    pub phases: Arc<[aiperf_core::protocol::protocol_dto::PhaseSpec]>,
}

impl PreparedGraphRun {
    /// A factory that builds a fresh body for each participant.
    pub fn factory(&self) -> BodyFactory {
        let run = self.clone();
        BodyFactory::new(move |clock, executor| {
            body(
                run.plan.clone(),
                run.prepared.clone(),
                run.phases.clone(),
                clock,
                executor,
            )
        })
    }

    /// The same prepared graph with `overlay` applied to its phase load.
    pub fn fork(&self, overlay: &crate::hosted::LoadOverlay) -> Result<Self, EmbedError> {
        if overlay.concurrency.is_some()
            && matches!(&self.plan.dataset, HostedDataset::Graph(input) if input.loop_plan.is_some())
        {
            return Err(EmbedError::Unsupported {
                what: "load overlay concurrency".into(),
                why: "the agentperf-v2 loop lays out one lane per unit of concurrency at \
                      preparation; prepare again with RunOverrides::concurrency"
                    .into(),
            });
        }
        let mut phases = self.phases.to_vec();
        crate::hosted::load::apply_graph(overlay, &mut phases)?;
        Ok(Self {
            plan: self.plan.clone(),
            prepared: self.prepared.clone(),
            phases: phases.into(),
        })
    }
}

pub fn factory(plan: HostedPlan, prepared: PreparedGraph) -> Result<PreparedGraphRun, EmbedError> {
    let phases = plan.phases.clone().into();
    Ok(PreparedGraphRun {
        plan: Arc::new(plan),
        prepared,
        phases,
    })
}

pub fn body(
    plan: Arc<HostedPlan>,
    prepared: PreparedGraph,
    phases: Arc<[aiperf_core::protocol::protocol_dto::PhaseSpec]>,
    clock: Rc<SimClock>,
    executor: Rc<EmbedExecutor>,
) -> Body {
    Box::pin(async move {
        validate_worker_group_environment()?;
        let HostedDataset::Graph(input) = &plan.dataset else {
            return Err(native("graph body received a linear dataset"));
        };
        let origin = clock.now_ns();
        let interval = plan.server_metrics_interval_ns().map_err(native)?;
        let _scrape = crate::hosted::scrape::ScrapeSchedule::start(
            interval,
            clock.clone(),
            executor.clone(),
        )?;
        // A lazy source publishes and removes tree layers while it runs, so it
        // must own its catalog writers: sharing one catalog across participants
        // would continue another participant's layer numbering and could remove
        // a layer still in use. The immutable published base stays shared.
        let (lazy_recipe, catalog) = match input.lazy_recipe.as_ref() {
            Some(recipe) => {
                let (recipe, catalog) = recipe.fresh().map_err(native)?;
                (Some(recipe), Some(catalog))
            }
            None => (None, input.catalog.clone()),
        };
        let lazy = lazy_recipe
            .as_ref()
            .map(|recipe| recipe.source_factory(prepared.tokenizer.clone(), None));
        let cache_bust = input.cache_bust_target.is_enabled().then(|| CacheBust {
            benchmark_id: plan.benchmark_id.clone(),
            target: input.cache_bust_target,
        });
        let backends = Backends {
            clock: clock.clone(),
            executor: executor.clone(),
            prepared,
            segments: input.input.segments.clone(),
            catalog,
            default_output: input.default_output_tokens,
            lazy,
            sequence: Rc::new(Cell::new(0)),
            origin,
            loop_plan: input.loop_plan.clone(),
            phase_identities: crate::scheduling::phase_identity::phase_identities(
                &plan.phases,
                &plan.authored_phase_indices,
            ),
            authored_phase_indices: plan.authored_phase_indices.clone(),
            cache_bust,
            continued_positions: Rc::default(),
        };
        let phases = phases.as_ref();
        // This prepared path is inert: adaptive/replay publication is refused
        // above, lazy reports have no results-root owner, and the engine
        // supplies no record, terminal, memory or selected-output publisher.
        super::phase_runtime::refuse_hosted_dag_fixed_schedule(
            &input.input.metadata.format,
            phases,
        )
        .map_err(|error| EmbedError::Execution(error.into()))?;
        let phase_backends = super::phase_runtime::PhaseBackends(&backends);
        let output = crate::graph::phase_runtime::run_graph_phases(
            phases,
            &plan.benchmark_id,
            &plan.artifact_dir,
            &input.input,
            clock,
            None,
            aiperf_core::rng::RngRoot::new(plan.random_seed),
            input.allow_dataset_wrap,
            input.cache_bust_target.is_enabled(),
            input.t_star_window,
            (0..phases.len()).map(|_| Vec::new()).collect(),
            &phase_backends,
            plan.failure_policy
                .unwrap_or(aiperf_core::config::failure::OnFailure::Abort),
            None,
            None,
            Rc::new(crate::timing::NoopPhaseObserver),
            None,
            None,
            None,
        )
        .await
        .map_err(|error| EmbedError::Execution(error.into()))?
        .phases;
        executor.wait_for_reports().await?;
        executor.set_summary(crate::hosted::SimulationSummary {
            phases: output
                .iter()
                .zip(phases)
                .map(|(stats, phase)| crate::hosted::PhaseOutcome {
                    name: phase.common().name.clone(),
                    role: if phase.common().is_warmup() {
                        crate::hosted::PhaseRole::Warmup
                    } else {
                        crate::hosted::PhaseRole::Profiling
                    },
                    exclude_from_results: phase.common().exclude_from_results,
                    seamless: phase.common().seamless,
                    requests_sent: stats.requests_sent,
                    requests_completed: stats.requests_completed,
                    requests_cancelled: stats.requests_cancelled,
                    sessions_started: stats.sent_sessions,
                    request_errors: stats.request_errors,
                    duration_expired: stats.timeout_triggered,
                    grace_expired: stats.grace_period_timeout_triggered,
                    completion_reason: stats
                        .completion_reason
                        .map(|reason| crate::hosted::scheduled::completion_reason(reason).into()),
                })
                .collect(),
            results: crate::hosted::ResultSummary::default(),
            adaptive: None,
        });
        Ok(())
    })
}

/// A sink error must reach the phase's fatal latch, not become a successful
/// empty node. The sink maps ledger-witnessed withdrawals to canceled replies;
/// those and engine-reported failed/canceled replies retain resilient handling.
pub struct HostedNodeFailurePolicy;
impl NodeFailurePolicy for HostedNodeFailurePolicy {
    fn on_failure(&self, failure: &NodeFailure) -> NodeFailureDisposition {
        match failure.kind {
            NodeFailureKind::Sink => NodeFailureDisposition::AbortTrace,
            NodeFailureKind::FailedReply
            | NodeFailureKind::CancelledReply
            | NodeFailureKind::Admission => NodeFailureDisposition::ContinueWithEmpty,
        }
    }
}

pub struct Backends {
    pub clock: Rc<dyn Clock>,
    pub executor: Rc<EmbedExecutor>,
    pub prepared: PreparedGraph,
    pub segments: Arc<dyn aiperf_core::segment_store::segment::SegmentStore>,
    pub catalog: Option<aiperf_core::segment_store::catalog::SegmentCatalog>,
    pub default_output: usize,
    pub lazy: Option<Rc<dyn crate::input::graph_input::LazyGraphTraceSourceFactory>>,
    pub sequence: Rc<Cell<u64>>,
    pub origin: i64,
    /// The AgentPerf v2 loop the profiling phase replays, laid out at
    /// preparation exactly as live preparation lays it out.
    pub loop_plan: Option<Arc<crate::graph::loop_plan::GraphLoopPlan>>,
    /// The plan's authored-origin map: the loop's synthesized WARMUP has no
    /// authored identity.
    pub authored_phase_indices: Vec<Option<usize>>,
    /// Each executed phase's identity, in execution order, derived from the
    /// authored-origin map, yielding the same exported identity as live execution.
    pub phase_identities: Vec<crate::scheduling::phase_identity::PhaseIdentity>,
    pub cache_bust: Option<CacheBust>,
    /// Session positions a settled trace hands to the trace that continues its
    /// session (a loop lane's first replay continues its primer).
    pub continued_positions: Rc<RefCell<BTreeMap<String, u32>>>,
}
impl HostedGraphBackends for Backends {
    fn loop_plan(&self) -> Option<Arc<crate::graph::loop_plan::GraphLoopPlan>> {
        self.loop_plan.clone()
    }

    fn authored_phase_indices(&self) -> &[Option<usize>] {
        &self.authored_phase_indices
    }

    fn lazy_trace_source(
        &self,
    ) -> Option<Rc<dyn crate::input::graph_input::LazyGraphTraceSourceFactory>> {
        self.lazy.clone()
    }
    fn prepare_backend(&self, config: HostedGraphPhaseConfig) -> Result<Rc<dyn TracePlacement>> {
        let phase_identity = self
            .phase_identities
            .get(config.phase_index)
            .ok_or_else(|| {
                anyhow!(
                    "hosted graph phase {} is outside the plan's {} phases",
                    config.phase_index,
                    self.phase_identities.len()
                )
            })?
            .record_identity();
        let issued = Rc::new(RefCell::new(BTreeMap::new()));
        let traces = Rc::new(RefCell::new(BTreeMap::new()));
        let sink = Rc::new(Sink {
            clock: self.clock.clone(),
            executor: self.executor.clone(),
            prepared: self.prepared.clone(),
            events: config.events.clone(),
            phase: config.metrics_phase,
            phase_identity,
            sequence: self.sequence.clone(),
            default_output: self.default_output,
            replies: RefCell::new(BTreeMap::new()),
            issued: issued.clone(),
            origin: self.origin,
            traces: traces.clone(),
            cache_bust: self.cache_bust.clone(),
        });
        let materializer = Rc::new(SegmentItemsMaterializer::new(self.segments.clone()));
        // The phase runtime configures the placement's prefill limit through
        // `TracePlacement::set_prefill_limit`, so the policy and the placement
        // must hold the same pool rather than a placement-unreachable copy.
        let (policies, prefill) = hosted_node_policy_chain(
            config.prefill_concurrency,
            config.cancellation,
            config.dag_child_stop,
            self.clock.clone(),
        )?
        .into_parts();
        let mut backend =
            LocalGraphTraceExecutionBackend::new(self.clock.clone(), materializer, sink)
                .with_node_policy(Rc::new(CompositeNodeDispatchPolicy::new(policies)))
                .with_node_failure(Rc::new(HostedNodeFailurePolicy));
        if let Some(catalog) = &self.catalog {
            backend = backend.with_catalog(catalog.clone());
        }
        Ok(Rc::new(Placement {
            backend,
            segments: self.segments.clone(),
            envelopes: self.prepared.envelopes.clone(),
            executor: self.executor.clone(),
            issued,
            phase: config.metrics_phase,
            prefill,
            traces,
            continued_positions: self.continued_positions.clone(),
        }))
    }
}

/// Build the hosted driver's node-policy chain.
///
/// The hosted driver runs one placement, so cancellation draws from the phase
/// root directly (no per-worker split), a zero prefill pool is accepted as
/// before, and no issue observer is installed: the hosted sink reports wire
/// issuance itself.
pub fn hosted_node_policy_chain(
    prefill_concurrency: Option<usize>,
    cancellation: Option<GraphCancellationConfig>,
    dag_child_stop: Option<DagChildStopConfig>,
    clock: Rc<dyn Clock>,
) -> Result<NodePolicyChain> {
    Ok(build_node_policy_chain(NodePolicyChainInputs {
        prefill_concurrency,
        prefill_validation: PrefillConcurrencyValidation::AcceptZero,
        cancellation,
        dag_child_stop,
        issue_observer: None,
        clock,
    })?)
}

pub struct Placement {
    pub backend: LocalGraphTraceExecutionBackend<OpenAiChatMessage>,
    /// The graph input's segments, which hold each node's raw overrides.
    segments: Arc<dyn aiperf_core::segment_store::segment::SegmentStore>,
    /// The eager nodes' overrides preparation decoded; only a lazy source's
    /// node decodes its own at placement.
    envelopes: Arc<Envelopes>,
    pub executor: Rc<EmbedExecutor>,
    pub issued: Rc<RefCell<BTreeMap<String, BTreeSet<RequestId>>>>,
    pub phase: aiperf_core::model::metrics::Phase,
    /// The prefill admission pool shared with the phase's node policy, when the
    /// phase authors `prefill_concurrency`.
    pub prefill: Option<Rc<crate::adaptive::SlotPool>>,
    /// Per-trace facts the sink reads at dispatch, shared with the sink.
    pub traces: Rc<RefCell<BTreeMap<String, Rc<TraceFacts>>>>,
    pub continued_positions: Rc<RefCell<BTreeMap<String, u32>>>,
}

/// Required live-reply history and its completion evidence.
#[derive(Default)]
struct ReplyFacts {
    /// Channels each consumer must find completed before it may dispatch.
    required: BTreeMap<String, Rc<[String]>>,
    /// Surviving producers of those channels, keyed by output channel.
    producers: BTreeMap<String, ProducerFacts>,
    /// Live output channels by producer node id. Recorded responses are not
    /// live replies and deliberately have no entry.
    live_outputs: BTreeMap<String, String>,
    /// Only successfully completed live replies, never failed or cancelled ones.
    completed: RefCell<BTreeSet<String>>,
}

struct ProducerFacts {
    conversation: Option<String>,
    turn_index: Option<u64>,
}

impl ReplyFacts {
    /// Retain required history for exactly the nodes surviving in `graph`.
    /// A producer chopped out of the graph is not a failed or cancelled producer.
    fn of(graph: &aiperf_core::model::graph::model::GraphRecord) -> Self {
        let mut facts = Self::default();
        let mut required_channels = BTreeSet::new();
        for (id, node) in graph.nodes.iter() {
            let aiperf_core::model::graph::model::ExecutableGraphNode::Llm(ref node) = *node else {
                continue;
            };
            if !node
                .metadata
                .get(aiperf_core::model::graph::input::LIVE_REPLIES_REQUIRED_METADATA)
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
            {
                continue;
            }
            let channels = if node
                .metadata
                .get(aiperf_core::model::graph::input::INPUT_TOKENS_EXCLUDE_LIVE_REPLIES_METADATA)
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
            {
                node.splice_channels(graph)
                    .map(|channels| channels.map(str::to_owned).collect::<Vec<_>>())
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            if channels.is_empty() {
                continue;
            }
            required_channels.extend(channels.iter().cloned());
            facts.required.insert(id.clone(), Rc::from(channels));
        }
        for (id, node) in graph.nodes.iter() {
            let aiperf_core::model::graph::model::ExecutableGraphNode::Llm(ref node) = *node else {
                continue;
            };
            if !required_channels.contains(&node.output) {
                continue;
            }
            facts.producers.insert(
                node.output.clone(),
                ProducerFacts {
                    conversation: node
                        .metadata
                        .get("conversation_id")
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_owned),
                    turn_index: node
                        .metadata
                        .get("turn_index")
                        .and_then(serde_json::Value::as_u64),
                },
            );
            if node.recorded_assistant_response.is_none() {
                facts.live_outputs.insert(id.clone(), node.output.clone());
            }
        }
        facts
    }

    fn require_live_replies(&self, node: &str) -> Result<()> {
        let Some(required) = self.required.get(node) else {
            return Ok(());
        };
        let completed = self.completed.borrow();
        let Some(missing) = required.iter().find(|channel| {
            !completed.contains(channel.as_str()) && self.producers.contains_key(channel.as_str())
        }) else {
            return Ok(());
        };
        let producer = &self.producers[missing];
        let conversation = producer.conversation.as_deref().unwrap_or_default();
        let turn = producer
            .turn_index
            .map_or_else(|| "?".to_owned(), |turn| turn.to_string());
        Err(anyhow!(
            "conversation {conversation:?} is missing the live response after snapshot turn {turn}"
        ))
    }

    fn capture(&self, node: &str, status: GraphReplyStatus) {
        if status != GraphReplyStatus::Completed {
            return;
        }
        if let Some(channel) = self.live_outputs.get(node) {
            self.completed.borrow_mut().insert(channel.clone());
        }
    }
}

/// Select a node's model exactly as live dispatch does: the typed request
/// override, then `metadata.model`, then the run default.
#[cfg(test)]
fn selected_model(
    node: &aiperf_core::model::graph::model::LlmNode,
    model_override: Option<String>,
    default: &str,
) -> String {
    model_override
        .or_else(|| {
            node.metadata
                .get("model")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        })
        .unwrap_or_else(|| default.to_owned())
}

/// Dispatch facts of every trace instance, retained until its reports finish:
/// the wire session it belongs to, each node's loop stamps, raw request
/// overrides, pinned call identity and metadata model, and snapshot reply
/// dependencies.
pub struct TraceFacts {
    /// Wire session identity: the continued session, else the trace itself.
    pub session: String,
    /// Requests the continued session already issued before this trace.
    pub position_base: u32,
    /// Source node authority for the shared planned-abort decision. This is a
    /// cheap reference to the topology's existing immutable map, not a clone of
    /// its prompts or an independent interpretation of abort metadata.
    authored_nodes: Arc<BTreeMap<String, aiperf_core::model::graph::model::ExecutableGraphNode>>,
    /// Loop stamps by node id, for the nodes that carry any.
    nodes: BTreeMap<String, LoopStamp>,
    /// Raw request overrides by node id, for the nodes that carry any.
    envelopes: BTreeMap<String, Arc<NodeEnvelope>>,
    /// The stable per-call identity a node pins (a request-only replay call's
    /// `request-replay:{trace}:{call}`), by node id: the identity the live
    /// worker formats that node's body under instead of the session.
    pinned: BTreeMap<String, String>,
    /// Record identity scope shared by all turns of each DAG branch. Unlike
    /// the wire session, this is qualified by the current trace instance.
    lineage_sessions: BTreeMap<String, String>,
    /// The model a node names in its metadata (`metadata.model`), by node id:
    /// below a typed per-call override and above the run default, as live.
    models: BTreeMap<String, String>,
    /// The endpoint profile a node selects in its metadata (`metadata.endpoint`),
    /// by node id. Hosted preparation retains only the default profile, so a
    /// non-default selection is refused rather than counted under it.
    selectors: BTreeMap<String, String>,
    /// Required live-reply history and its completion evidence.
    reply_facts: ReplyFacts,
}

/// One node's phase stamps (AgentPerf v2 loop stamps and request-only
/// replay exclusion), read from its metadata exactly as the live graph sink
/// reads them.
#[derive(Clone, Copy, Default)]
pub struct LoopStamp {
    /// A one-token priming request, measured in the warmup phase.
    pub primer: bool,
    /// A request-only replay ramp or boundary call
    /// (`REQUEST_REPLAY_EXCLUSION_METADATA`), measured in the warmup phase and
    /// never in profiling results.
    excluded: bool,
    /// Sent for load outside every measured slice.
    pub outside_slice: bool,
    /// The lane whose measured slice holds this request.
    pub slice_lane: Option<u32>,
}

impl LoopStamp {
    /// Whether this request is warmup traffic sent inside the profiling phase.
    #[cfg(test)]
    fn is_warmup(&self) -> bool {
        self.primer || self.excluded
    }

    fn of(node: &aiperf_core::model::graph::model::ExecutableGraphNode) -> Option<Self> {
        use aiperf_core::model::graph::input::{
            LOOP_OUTSIDE_SLICE_METADATA, LOOP_PRIMER_METADATA, LOOP_SLICE_LANE_METADATA,
        };
        let aiperf_core::model::graph::model::ExecutableGraphNode::Llm(node) = node else {
            return None;
        };
        let stamp = Self {
            primer: node.metadata.contains_key(LOOP_PRIMER_METADATA),
            excluded: node
                .metadata
                .contains_key(aiperf_core::model::graph::input::REQUEST_REPLAY_EXCLUSION_METADATA),
            outside_slice: node
                .metadata
                .get(LOOP_OUTSIDE_SLICE_METADATA)
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
            slice_lane: node
                .metadata
                .get(LOOP_SLICE_LANE_METADATA)
                .and_then(serde_json::Value::as_u64)
                .and_then(|lane| u32::try_from(lane).ok()),
        };
        (stamp.primer || stamp.excluded || stamp.outside_slice || stamp.slice_lane.is_some())
            .then_some(stamp)
    }
}

impl TraceFacts {
    /// Enforce the snapshot missing-reply contract before any prompt tokens are
    /// constructed. Producers removed by a loop chop are absent from
    /// `reply_facts.required`, so only failed/cancelled surviving producers refuse.
    fn require_live_replies(&self, node: &str) -> Result<()> {
        self.reply_facts.require_live_replies(node)
    }
}

#[async_trait(?Send)]
impl TracePlacement for Placement {
    async fn execute_trace(
        &self,
        program: GraphTraceProgram,
        cancel: Option<TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        let graph = &program.profiling.graph;
        let nodes: BTreeMap<String, LoopStamp> = graph
            .nodes
            .iter()
            .filter_map(|(id, node)| LoopStamp::of(node).map(|stamp| (id.clone(), stamp)))
            .collect();
        let mut envelopes = BTreeMap::new();
        for (id, node) in program.profiling.graph.nodes.iter() {
            if let aiperf_core::model::graph::model::ExecutableGraphNode::Llm(node) = node
                && let Some(envelope) =
                    NodeEnvelope::lookup(&self.envelopes, self.segments.as_ref(), node)
                        .map_err(|error| TraceError::Other(error.to_string()))?
            {
                envelopes.insert(id.clone(), envelope);
            }
        }
        let metadata = |name: &str| -> BTreeMap<String, String> {
            program
                .profiling
                .graph
                .nodes
                .iter()
                .filter_map(|(id, node)| {
                    let aiperf_core::model::graph::model::ExecutableGraphNode::Llm(node) = node
                    else {
                        return None;
                    };
                    node.metadata
                        .get(name)
                        .and_then(serde_json::Value::as_str)
                        .map(|value| (id.clone(), value.to_owned()))
                })
                .collect()
        };
        let pinned = metadata(aiperf_core::model::graph::input::RECORD_CORRELATION_ID_METADATA);
        let lineage_sessions = metadata("lineage_session");
        let models = metadata("model");
        let selectors = metadata("endpoint");
        let trace = program.profiling.trace.id.clone();
        let (session, position_base) = match &program.request_identity {
            Some(session) => (
                session.clone(),
                self.continued_positions
                    .borrow_mut()
                    .remove(session)
                    .unwrap_or(0),
            ),
            None => (trace.clone(), 0),
        };
        self.traces.borrow_mut().insert(
            trace,
            Rc::new(TraceFacts {
                session,
                position_base,
                authored_nodes: graph.nodes.clone(),
                nodes,
                envelopes,
                pinned,
                lineage_sessions,
                models,
                selectors,
                reply_facts: ReplyFacts::of(graph),
            }),
        );
        self.backend
            .execute_static_trace(
                program.profiling,
                self.phase,
                TraceSubphase::Profiling,
                cancel,
            )
            .await
    }
    async fn finish_trace_reports(
        &self,
        trace: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> TraceFinalization {
        let issued = self.issued.borrow_mut().remove(trace).unwrap_or_default();
        // A loop primer's session continues in its lane's first replay, which
        // starts only after every primer settled.
        if let Some(facts) = self.traces.borrow_mut().remove(trace)
            && facts.nodes.values().any(|stamp| stamp.primer)
        {
            let issued = u32::try_from(issued.len()).unwrap_or(u32::MAX);
            self.continued_positions.borrow_mut().insert(
                facts.session.clone(),
                facts.position_base.saturating_add(issued),
            );
        }
        let reporting = self
            .executor
            .wait_for_terminals(&issued)
            .await
            .map(|_| ())
            .map_err(|e| TraceError::Other(e.to_string()));
        TraceFinalization {
            execution,
            retirement: reporting.clone(),
            reporting,
        }
    }
    fn cancel_inflight(&self) -> Result<(), TraceError> {
        self.backend.cancel_inflight()
    }
    fn truncate_inflight(&self) -> Result<(), TraceError> {
        self.backend.truncate_inflight()
    }
    fn set_prefill_limit(&self, limit: usize) -> Result<(), TraceError> {
        // The phase runtime calls this for every phase authoring
        // `prefill_concurrency` (and for a prefill ramp). Refuse only when the
        // phase never built an admission pool, matching the live worker.
        let slots = self.prefill.as_ref().ok_or_else(|| {
            TraceError::Other(
                "hosted graph placement has no configured prefill admission pool".into(),
            )
        })?;
        slots.set_limit(limit);
        Ok(())
    }
}

pub struct Sink {
    pub clock: Rc<dyn Clock>,
    pub executor: Rc<EmbedExecutor>,
    pub prepared: PreparedGraph,
    pub events: Arc<dyn HostedGraphEvents>,
    pub phase: aiperf_core::model::metrics::Phase,
    /// The phase's exported record identity, as the live phase runtime stamps
    /// it; every request of this phase carries it, warmup traffic included.
    pub phase_identity: aiperf_core::model::metrics::ingest::RecordPhaseIdentity,
    pub sequence: Rc<Cell<u64>>,
    pub default_output: usize,
    pub replies: RefCell<BTreeMap<Bytes, Arc<[u32]>>>,
    pub issued: Rc<RefCell<BTreeMap<String, BTreeSet<RequestId>>>>,
    pub origin: i64,
    pub traces: Rc<RefCell<BTreeMap<String, Rc<TraceFacts>>>>,
    pub cache_bust: Option<CacheBust>,
}

/// The run's first-turn cache-bust identity; the engine mints its markers.
#[derive(Clone)]
pub struct CacheBust {
    pub benchmark_id: String,
    pub target: crate::input::graph_input::CacheBustTarget,
}
impl Sink {
    /// The live graph worker's per-session cache-bust marker. The prompt
    /// carries it where the live request does, and it is also submitted as
    /// the request's cache salt. A warmup-isolation target marks only warmup
    /// requests.
    fn cache_salt(
        &self,
        session: &str,
        phase: aiperf_core::model::metrics::Phase,
    ) -> Option<Arc<str>> {
        use crate::input::graph_input::CacheBustTarget;
        let cache_bust = self.cache_bust.as_ref()?;
        let isolation = matches!(
            cache_bust.target,
            CacheBustTarget::WarmupIsolationSystem | CacheBustTarget::WarmupIsolationFirstTurn
        );
        if isolation && phase != aiperf_core::model::metrics::Phase::Warmup {
            return None;
        }
        crate::graph::cache_bust::GraphCacheBust {
            benchmark_id: cache_bust.benchmark_id.clone(),
            target: cache_bust.target,
            prefix_hex_digits: crate::graph::cache_bust::GRAPH_CACHE_BUST_HEX_DIGITS,
            media_uuids: false,
        }
        .marker(session)
        .map(Arc::from)
    }
}
#[async_trait(?Send)]
impl GraphSink<OpenAiChatMessage> for Sink {
    async fn dispatch(
        &self,
        _: &str,
        _: GraphPrompt,
        _: Option<usize>,
        _: &dyn Fn(),
    ) -> Result<GraphReply<OpenAiChatMessage>> {
        anyhow::bail!("hosted graph dispatch requires trace context and a bound Request")
    }
    async fn dispatch_request_with_context(
        &self,
        node: &str,
        materialized: MaterializedGraphRequest,
        context: &GraphDispatchContext,
        options: GraphDispatchOptions,
        first: &dyn Fn(),
    ) -> Result<GraphReply<OpenAiChatMessage>> {
        let sequence = self.sequence.get();
        self.sequence.set(
            sequence
                .checked_add(1)
                .ok_or_else(|| anyhow!("graph request sequence overflow"))?,
        );
        let mut identity = blake3::Hasher::new_derive_key("aiperf hosted graph request v1");
        for part in [context.trace_instance.as_str(), node] {
            identity.update(&(part.len() as u64).to_le_bytes());
            identity.update(part.as_bytes());
        }
        identity.update(&sequence.to_le_bytes());
        let mut bytes = [0; 16];
        bytes.copy_from_slice(&identity.finalize().as_bytes()[..16]);
        // A `RequestId` is a UUIDv8: set its version and RFC 9562 variant bits.
        bytes[6] = (bytes[6] & 0x0f) | 0x80;
        bytes[8] = (bytes[8] & 0x3f) | 0x80;
        let uuid = Uuid::from_bytes(bytes);
        let id = RequestId::from_uuid_bytes(*uuid.as_bytes());
        let facts = self
            .traces
            .borrow()
            .get(context.trace_instance.as_str())
            .cloned();
        if let Some(facts) = facts.as_ref() {
            facts.require_live_replies(node)?;
        }
        let max = materialized.max_tokens.unwrap_or(self.default_output);
        // The authored cap reaches the live body; the output fallback binds
        // only where the live worker binds it (`body_default_max_tokens`).
        let body_max_tokens = materialized.max_tokens.map(u32::try_from).transpose()?;
        let additional_body = materialized
            .additional_body
            .as_ref()
            .map(|body| serde_json::from_slice::<serde_json::Map<String, serde_json::Value>>(body))
            .transpose()?;
        let hints = crate::hosted::hints::from_body(additional_body.as_ref())?;
        // Eager authored nodes are refused during preparation. Keep the same
        // invariant at emission for any nodes produced by a lazy source.
        refuse_authored_hints(&hints)?;
        let now = self.clock.now_ns();
        let session = facts
            .as_ref()
            .map_or(context.trace_instance.as_str(), |facts| {
                facts.session.as_str()
            });
        let stamp = facts
            .as_ref()
            .and_then(|facts| facts.nodes.get(node).copied())
            .unwrap_or_default();
        // Typed per-call override, then `metadata.model`, then the run
        // default, as the live worker selects it.
        let model = materialized
            .model
            .or_else(|| {
                facts
                    .as_ref()
                    .and_then(|facts| facts.models.get(node).cloned())
            })
            .unwrap_or_else(|| self.prepared.model.clone());
        // A loop priming request, and a request-only replay ramp or boundary
        // call, is warmup traffic sent inside the profiling phase, as the
        // live graph sink reports and formats it; neither enters results.
        let phase = if stamp.primer || stamp.excluded {
            aiperf_core::model::metrics::Phase::Warmup
        } else {
            self.phase
        };
        let asks_for_one_token = stamp.primer && max == 1;
        let tools = materialized
            .tools
            .as_deref()
            .map(serde_json::from_slice::<Vec<serde_json::Value>>)
            .transpose()?;
        let cache_salt = self.cache_salt(session, phase);
        let metadata = facts.as_ref().and_then(|facts| facts.envelopes.get(node));
        // Typed additional body replaces the raw envelope, as live. `generate`
        // is not protected by graph body validation, so these nodes can author
        // the same non-inference prewarm as a scheduled turn.
        let extra_body = additional_body.or_else(|| metadata.and_then(|m| m.extra_body.clone()));
        let is_prewarm = extra_body.as_ref().and_then(|body| body.get("generate"))
            == Some(&serde_json::Value::Bool(false));
        let prompt = self.prepared.prompt(
            materialized.token_ids,
            Some(&materialized.prompt),
            &self.replies.borrow(),
            PromptEnvelope {
                tools,
                raw_system: metadata.and_then(|m| m.raw_system.clone()),
                extra_body,
                marker: cache_salt
                    .as_deref()
                    .zip(self.cache_bust.as_ref().map(|cache_bust| cache_bust.target)),
                model: Some(model.as_str()),
                max_tokens: body_max_tokens,
                // The live worker's wire identity: a node's pinned call
                // identity, else the (continued) session.
                session: Some(
                    facts
                        .as_ref()
                        .and_then(|facts| facts.pinned.get(node))
                        .map_or(session, String::as_str),
                ),
                selector: facts
                    .as_ref()
                    .and_then(|facts| facts.selectors.get(node))
                    .map(String::as_str),
                streaming: materialized.streaming,
            },
            if phase == aiperf_core::model::metrics::Phase::Warmup {
                CreditPhase::Warmup
            } else {
                CreditPhase::Profiling
            },
        )?;
        let issued_ns = now
            .checked_sub(self.origin)
            .ok_or_else(|| anyhow!("graph issuance precedes run origin"))?;
        let submission = SubmitRequest {
            id,
            // Registration replaces this staging stamp at actual handoff.
            ready_at: crate::hosted::SimInstant::from_nanos(now),
            session: Some(SessionRef {
                key: SessionKey::new(session),
                // Count only requests already issued in this session, including
                // those of the session a continuing trace resumes. This is not
                // an authored comparison coordinate or a global ordering of
                // parallel graph nodes.
                position: facts
                    .as_ref()
                    .map_or(0, |facts| facts.position_base)
                    .saturating_add(u32::try_from(
                        self.issued
                            .borrow()
                            .get(context.trace_instance.as_str())
                            .map_or(0, BTreeSet::len),
                    )?),
            }),
            model: ModelKey::new(model.as_str()),
            prompt,
            max_output_tokens: u32::try_from(max)?,
            is_prewarm,
            output_plan: None,
            media: Arc::from([]),
            hints,
            cache_salt,
        };
        let input_length = submission.prompt.ids.len();
        self.executor.stage(submission)?;
        self.executor.state.borrow_mut().issued_scopes.insert(
            id,
            crate::hosted::executor::IssuedScope {
                issued_ns,
                has_credit_timestamp: true,
                worker_drop_ns: None,
                authored_schedule_ns: None,
                authored_schedule_at_ns: None,
                // A loop request sent for load is exported but never measured.
                in_results: phase != aiperf_core::model::metrics::Phase::Warmup
                    && !stamp.outside_slice
                    && !is_prewarm,
                collect_adaptive: false,
                // This sink stamps the request's phase columns below.
                scheduled_phase: None,
            },
        );
        self.issued
            .borrow_mut()
            .entry(context.trace_instance.as_str().into())
            .or_default()
            .insert(id);
        self.events
            .node_issued(Arc::from(context.trace_instance.as_str()), node.into())?;
        let turn = PreparedTurn {
            parent_correlation_id: None,
            is_spawn: false,
            runtime_session_id: context.trace_instance.as_str().into(),
            responses_continuation_keys: None,
            request: Request {
                uuid,
                input_length,
                max_output_tokens: max,
                prompt_text: None,
                body: None,
                headers: Default::default(),
                parameters: Default::default(),
                endpoint_path: None,
                streaming: materialized.streaming,
                x_correlation_id: Some(session.into()),
                is_final_turn: false,
                response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
                cancel_after_ns: options.cancel_after_ns,
                url_index: None,
                image_count: None,
                num_choices: None,
                recorded_api_time_ns: None,
                recorded_ttft_ns: None,
                current_turn_boundary: None,
                asks_for_one_token,
            },
            model,
            endpoint: self.prepared.endpoint.clone(),
            endpoint_aware: true,
            allows_response_chaining: false,
            data_policy: TurnDataPolicy::ordinary(),
            deferred: None,
        };
        let measured = MeasuredContext {
            credit_phase: if phase == aiperf_core::model::metrics::Phase::Warmup {
                CreditPhase::Warmup
            } else {
                CreditPhase::Profiling
            },
            arrival_ns: issued_ns,
            input_length,
            requested_output_length: max,
            metadata: aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata {
                use_server_token_count: Some(false),
                has_credit_timestamp: true,
                is_prewarm,
                // The hosted report exports the observer's record as is, so the
                // request carries the phase columns the live capture stamps.
                phase,
                phase_identity: Some(self.phase_identity.clone()),
                client_input_tokens: Some(Some(input_length as u64)),
                // Report identity is pinned per call, else trace-qualified DAG
                // lineage, else trace-qualified node. A continued wire session
                // must not merge distinct traces or flat nodes in the report.
                correlation_id: Some(
                    facts
                        .as_ref()
                        .and_then(|facts| facts.pinned.get(node))
                        .cloned()
                        .unwrap_or_else(|| {
                            let scope = facts
                                .as_ref()
                                .and_then(|facts| facts.lineage_sessions.get(node))
                                .map_or(node, String::as_str);
                            format!("{}:{scope}", context.trace_instance.as_str())
                        }),
                ),
                // A node's `max_tokens` is optional. The run's output fallback
                // bounds its dispatch budget, but reporting that fallback as an
                // authored OSL target would fabricate `RequestedOutputSequenceLength`
                // where the oracle raises `NoMetricValue`.
                requested_output_tokens_authored: materialized.max_tokens.is_some(),
                outside_slice: stamp.outside_slice,
                slice_lane: stamp.slice_lane,
                asked_for_one_token: asks_for_one_token,
                ..Default::default()
            },
            report: ReportDemand {
                ingest: IngestDemand::Consume,
                raw_exchange: false,
                response_capture: false,
            },
            control_policy: OperationControlPolicy {
                context_overflow_substrings: Arc::from(["maximum context length".into()]),
                classify_context_overflow: crate::agentx::scenario::is_context_overflow_response,
            },
        };
        // The graph executor already selected the earlier planned/configured
        // delay. Reuse its exact authority rule, including a tied planned
        // deadline, rather than relabeling every timed abort as a 499 failure.
        let cancel_reason = if facts.as_ref().is_some_and(|facts| {
            matches!(facts.authored_nodes.get(node),
                Some(aiperf_core::model::graph::model::ExecutableGraphNode::Llm(authored))
                    if crate::graph::executor::planned_abort_won(authored, &options))
        }) {
            crate::hosted::binding::CancelReason::Workload
        } else {
            crate::hosted::binding::CancelReason::Configured
        };
        let first_token_error = RefCell::new(None);
        let outcome = self
            .executor
            .execute_native(
                turn,
                measured,
                &|_| {
                    if let Err(error) = self
                        .events
                        .first_token(context.trace_instance.as_str().into(), uuid)
                    {
                        *first_token_error.borrow_mut() = Some(error);
                    }
                    first();
                },
                CancellationToken::new(),
                cancel_reason,
            )
            .await;
        if let Some(error) = first_token_error.into_inner() {
            return Err(error.into());
        }
        let outcome = match outcome {
            Ok(outcome) => outcome,
            Err(error) => {
                if self
                    .executor
                    .state
                    .borrow()
                    .records
                    .get(&id)
                    .is_some_and(|record| record.withdrawn)
                {
                    // A same-batch cancellation withdrew this obligation before
                    // engine submission. No engine terminal or NodeFinished may
                    // be invented; the ledger retains the withdrawal witness.
                    return Ok(GraphReply::cancelled());
                }
                return Err(error);
            }
        };
        let transport_start = self
            .executor
            .state
            .borrow()
            .records
            .get(&id)
            .and_then(|record| record.lifecycle.transport_started_at)
            .ok_or_else(|| anyhow!("graph settlement has no actual transport start"))?;
        let status = outcome.settlement.terminal;
        self.events.node_finished(
            context.trace_instance.as_str().into(),
            Some(node.into()),
            HostedNodeFinished {
                uuid,
                phase: self.phase,
                request_started_ns: now,
                latency_started_ns: transport_start.as_nanos(),
                run_origin_ns: self.origin,
                settlement: outcome.settlement,
                control: outcome.control,
                observations: outcome.observations,
                has_response: outcome.result.is_ok(),
            },
        )?;
        let state = self.executor.state.borrow();
        let record = state
            .records
            .get(&id)
            .ok_or_else(|| anyhow!("graph request has no terminal record"))?;
        let mut reply = GraphReply::from_text(format!("[AIPerf simulated graph reply {uuid}]"));
        reply.status = match status {
            aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed => {
                GraphReplyStatus::Completed
            }
            aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled => {
                GraphReplyStatus::Cancelled
            }
            _ => GraphReplyStatus::Failed,
        };
        if let Some(message) = &reply.message {
            let wire = Bytes::from(serde_json::to_vec(message)?);
            self.replies
                .borrow_mut()
                .insert(wire.clone(), record.tokens.clone().into());
            if let Some(facts) = facts.as_ref() {
                facts.reply_facts.capture(
                    node,
                    if status
                        == aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed
                    {
                        GraphReplyStatus::Completed
                    } else {
                        GraphReplyStatus::Failed
                    },
                );
            }
            reply.wire = Some(wire);
        }
        Ok(reply)
    }
}

#[cfg(test)]
mod authored_prefix_tests {
    use super::*;
    use aiperf_core::model::exchange::TokenizerResult;
    use serde_json::json;

    /// One token per UTF-8 byte, so authored token counts are exact.
    struct ByteTokenizer;

    impl TextTokenizer for ByteTokenizer {
        fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
            Ok(text.bytes().map(u32::from).collect())
        }

        fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
            Ok(token_ids.iter().map(|&id| char::from(id as u8)).collect())
        }

        fn bos_token_id(&self) -> Option<u32> {
            None
        }

        fn eos_token_id(&self) -> Option<u32> {
            None
        }

        fn name(&self) -> &str {
            "bytes"
        }
    }

    /// The run's default endpoint prepared for rendering, over the byte
    /// tokenizer: these tests assert token identity, not dialect formatting.
    fn test_renderer_factory() -> crate::hosted::render::HostedRendererFactory {
        let endpoints = aiperf_core::endpoints::EndpointRegistry::builtin()
            .expect("the builtin endpoint registry prepares");
        let profile = aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
            profile_id: "default".into(),
            endpoint_id: aiperf_core::registry::EndpointId::new("chat").expect("chat is builtin"),
            config: Default::default(),
            connection_reuse: Default::default(),
            client: Default::default(),
            session_header: None,
        };
        crate::hosted::render::HostedRendererFactory::new(
            endpoints,
            profile,
            "model".into(),
            Arc::new(ByteTokenizer),
            false,
        )
    }

    fn prepared() -> PreparedGraph {
        PreparedGraph {
            tokenizer: Arc::new(ByteTokenizer),
            apply_template: false,
            tokenizer_name: "bytes".into(),
            tokenizer_revision: None,
            endpoint: PreparedEndpointBinding::Prepared(PreparedEndpointReference {
                key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
                endpoint_id: aiperf_core::registry::EndpointId::new("chat").unwrap(),
            }),
            model: "model".into(),
            system: None,
            renderer_factory: test_renderer_factory(),
            renderers: [OnceLock::new(), OnceLock::new()],
            envelopes: Arc::default(),
            body_default_max_tokens: None,
        }
    }

    fn wire(role: &str, content: &str) -> Bytes {
        Bytes::from(
            serde_json::to_vec(&serde_json::json!({"role": role, "content": content})).unwrap(),
        )
    }

    /// A stand-in for any host's cross-session prefix-cache key: it must be
    /// derived from the authored prefix alone.
    fn cache_key(prompt: &PromptProgram) -> blake3::Hash {
        let mut hasher = blake3::Hasher::new();
        for id in prompt.authored_prefix() {
            hasher.update(&id.to_le_bytes());
        }
        hasher.finalize()
    }

    #[test]
    fn hosted_graph_prompt_with_spliced_engine_reply_is_not_fully_authored() {
        let graph = prepared();
        let user = wire("user", "hi");
        let assistant = wire("assistant", "recorded");
        let follow_up = wire("user", "more");
        let wires = [user, assistant.clone(), follow_up];
        // Two sessions share the authored history but the engine generated a
        // different reply in each.
        let session_a = BTreeMap::from([(assistant.clone(), Arc::<[u32]>::from([900, 901]))]);
        let session_b = BTreeMap::from([(assistant, Arc::<[u32]>::from([700]))]);
        let a = graph
            .prompt_from_wires(
                &wires,
                &session_a,
                PromptEnvelope::default(),
                CreditPhase::Profiling,
            )
            .unwrap();
        let b = graph
            .prompt_from_wires(
                &wires,
                &session_b,
                PromptEnvelope::default(),
                CreditPhase::Profiling,
            )
            .unwrap();

        // "hi " (the authored text plus the join separator live accounting
        // emits) is the only authored text before the first splice; "more"
        // after it does not reopen the prefix.
        assert_eq!(a.provenance.authored_prefix_tokens, 3);
        assert_eq!(a.authored_prefix(), b"hi ".map(u32::from));
        assert_eq!(&a.ids[3..5], &[900, 901], "the reply is spliced verbatim");
        assert_eq!(a.ids.len(), 3 + 2 + 5);
        assert!(
            !a.is_fully_authored(),
            "a spliced engine reply is not authored"
        );
        assert!(!b.is_fully_authored());

        // The cache key spans no generated token, so it agrees across sessions
        // whose prompts differ only in what the engine generated.
        assert!(!a.authored_prefix().contains(&900) && !b.authored_prefix().contains(&700));
        assert_ne!(a.ids, b.ids);
        assert_eq!(cache_key(&a), cache_key(&b));
    }

    #[test]
    fn hosted_graph_prompt_without_replies_is_fully_authored() {
        let graph = prepared();
        let wires = [wire("user", "hi"), wire("assistant", "recorded")];
        let prompt = graph
            .prompt_from_wires(
                &wires,
                &BTreeMap::new(),
                PromptEnvelope::default(),
                CreditPhase::Profiling,
            )
            .unwrap();
        assert!(prompt.is_fully_authored());
        assert_eq!(prompt.authored_prefix(), &*prompt.ids);
    }

    #[test]
    fn hosted_graph_prompt_opening_with_a_reply_has_no_authored_prefix() {
        let graph = prepared();
        let assistant = wire("assistant", "recorded");
        let replies = BTreeMap::from([(assistant.clone(), Arc::<[u32]>::from([900]))]);
        let prompt = graph
            .prompt_from_wires(
                &[assistant, wire("user", "hi")],
                &replies,
                PromptEnvelope::default(),
                CreditPhase::Profiling,
            )
            .unwrap();
        assert_eq!(prompt.provenance.authored_prefix_tokens, 0);
        assert!(prompt.authored_prefix().is_empty());
    }

    #[test]
    fn hosted_out_of_range_authored_prefix_claims_no_identity() {
        let mut prompt = prepared()
            .prompt_from_wires(
                &[wire("user", "hi")],
                &BTreeMap::new(),
                PromptEnvelope::default(),
                CreditPhase::Profiling,
            )
            .unwrap();
        prompt.provenance.authored_prefix_tokens = 3;
        assert!(prompt.authored_prefix().is_empty());
        assert!(!prompt.is_fully_authored());
    }

    fn metadata_node(output: &str) -> aiperf_core::model::graph::model::LlmNode {
        aiperf_core::model::graph::model::LlmNode {
            output: output.into(),
            streaming: true,
            inputs: Vec::new(),
            min_start_delay_us: None,
            max_tokens: None,
            program: aiperf_core::segment_store::program::ProgramId::EMPTY,
            current_turn_messages: None,
            request: None,
            recorded_assistant_response: None,
            metadata: Default::default(),
        }
    }

    #[test]
    fn model_selection_honors_typed_then_metadata_then_default() {
        let mut node = metadata_node("reply");
        assert_eq!(selected_model(&node, None, "default"), "default");
        node.metadata
            .insert("model".into(), json!("metadata-model"));
        assert_eq!(selected_model(&node, None, "default"), "metadata-model");
        node.request = Some(aiperf_core::model::graph::model::LlmRequestSpec::new(
            None,
            Some("typed-model".into()),
            None,
        ));
        assert_eq!(
            selected_model(
                &node,
                node.request
                    .as_ref()
                    .and_then(|request| request.model.clone()),
                "default",
            ),
            "typed-model"
        );
    }

    #[test]
    fn request_replay_exclusions_are_warmup_not_profiling() {
        let mut node = metadata_node("reply");
        node.metadata.insert(
            aiperf_core::model::graph::input::REQUEST_REPLAY_EXCLUSION_METADATA.into(),
            json!("ramp"),
        );
        let stamp = LoopStamp::of(&aiperf_core::model::graph::model::ExecutableGraphNode::Llm(
            node,
        ))
        .expect("request-replay exclusion retains a stamp");
        assert!(stamp.excluded);
        assert!(stamp.is_warmup());
    }

    fn required_reply_facts() -> ReplyFacts {
        ReplyFacts {
            required: [("consumer".to_owned(), Rc::from(vec!["reply".to_owned()]))].into(),
            producers: [(
                "reply".to_owned(),
                ProducerFacts {
                    conversation: Some("root".into()),
                    turn_index: Some(0),
                },
            )]
            .into(),
            live_outputs: [("producer".to_owned(), "reply".to_owned())].into(),
            completed: Default::default(),
        }
    }

    #[test]
    fn required_replies_refuse_failed_or_cancelled_producers_and_accept_completion() {
        let facts = required_reply_facts();
        for status in [
            crate::graph::sink::GraphReplyStatus::Failed,
            crate::graph::sink::GraphReplyStatus::Cancelled,
        ] {
            facts.capture("producer", status);
            let error = facts.require_live_replies("consumer").unwrap_err();
            assert!(error.to_string().contains("root"), "{error}");
            assert!(error.to_string().contains("snapshot turn 0"), "{error}");
        }
        facts.capture("producer", crate::graph::sink::GraphReplyStatus::Completed);
        facts.require_live_replies("consumer").unwrap();
    }

    #[test]
    fn a_chopped_producer_is_not_a_missing_live_reply() {
        let mut facts = required_reply_facts();
        facts.producers.clear();
        facts.live_outputs.clear();
        facts.require_live_replies("consumer").unwrap();
        facts.require_live_replies("unrelated").unwrap();
    }
}
