// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared request tables, prompt arena, and interned envelopes for dispatch and export.

use std::collections::HashMap;
use std::sync::Arc;

use aiperf_core::endpoints::{
    EndpointFactory, PreparedEndpoint, PreparedRequest, VllmGenerateFactory,
};
use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::CurrentTurnBoundary;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::segment_store::body_plan::{
    BodyPlan, FieldValue, JsonBodyMaterializer, RequestBindings, emit_program_contiguous,
};
use aiperf_core::segment_store::program::emission::ProgramEmission;
use aiperf_core::segment_store::program::{
    ByteView, ProgramArena, ProgramBuilder, ProgramCursor, ProgramId, PromptCounts, PromptItem,
    RequestPlan, RequestSpecId, SpliceKey, SpliceSource,
};
use bytes::Bytes;
use smallvec::SmallVec;

mod tokens;

use super::Dataset;
use crate::dataset::dataset_timing::{ArenaCounts, DatasetLoadTimingRecorder};
use crate::dataset::error::{DatasetError, Result};
use crate::dataset::model::{ConversationContextMode, Turn};
use crate::dataset::program_lowering::{CompiledTurn, ContextCompiler};
use crate::dataset::request::OUTPUT_TOKEN_FIELDS;
use crate::dataset::request::{raw_body_handle, resolve_prompt};
use aiperf_core::segment_store::layered::FreezePhaseObserver;
use aiperf_core::segment_store::segment::SegmentStore;

/// Reuse composed message storage only when endpoint lowering kept its exact bytes.
pub(super) fn intern_message_wire(
    store: &mut aiperf_core::segment_store::LayeredSegmentBuilder,
    message_handles: &[aiperf_core::model::exchange::endpoint::Handle],
    preferred: usize,
    wire: &[u8],
) -> Result<ByteView> {
    let mut candidates = 0;
    intern_message_wire_counted(store, message_handles, preferred, wire, &mut candidates)
}

/// [`intern_message_wire`], reporting how many candidate handles it compared.
///
/// The comparison is the operation that could make a pass quadratic: each wire
/// is checked against every message handle of its turn, so a turn with `n`
/// messages costs up to `n²` byte comparisons. A caller that publishes the
/// count can tell that from a profiler-free two-size measurement.
pub(super) fn intern_message_wire_counted(
    store: &mut aiperf_core::segment_store::LayeredSegmentBuilder,
    message_handles: &[aiperf_core::model::exchange::endpoint::Handle],
    preferred: usize,
    wire: &[u8],
    candidates: &mut u64,
) -> Result<ByteView> {
    intern_message_wire_probed(store, message_handles, preferred, wire, candidates)
        .map(|(view, _)| view)
}

/// [`intern_message_wire_counted`], reporting whether an existing composed
/// message was reused.
///
/// A caller that reuses a previously interned view needs to know which of the
/// two outcomes produced it: a composed-message view is chosen from the current
/// turn's handles and can change between turns, while a fresh raw node dedups
/// by content and is therefore stable for identical bytes.
pub(super) fn intern_message_wire_probed(
    store: &mut aiperf_core::segment_store::LayeredSegmentBuilder,
    message_handles: &[aiperf_core::model::exchange::endpoint::Handle],
    preferred: usize,
    wire: &[u8],
    candidates: &mut u64,
) -> Result<(ByteView, bool)> {
    let handles = message_handles.get(preferred).into_iter().chain(
        message_handles
            .iter()
            .enumerate()
            .filter_map(|(index, handle)| (index != preferred).then_some(handle)),
    );
    for &handle in handles {
        *candidates += 1;
        let view = ByteView::new(store, handle)?;
        if store.bytes(view)? == wire {
            return Ok((view, true));
        }
    }
    let handle = store.intern_raw(wire)?;
    Ok((ByteView::new(store, handle)?, false))
}

/// One authored projection entry for `inputs.json`.
///
/// The delta pass may build this from the same compiled body it already owns
/// for the dispatch profile when both passes would issue an identical
/// `PreparedRequest`; see [`CompileContext::requests`].
#[derive(Clone, Copy)]
pub(super) struct AuthoredRequest {
    pub(super) plan: RequestPlan,
    pub(super) bindings: RequestBindings,
}

/// Immutable context lineage of one dispatched program request: the compiled
/// program identity of the context window's root request (the
/// `ContextCompiler::push` result for the window's first turn), plus the first
/// authored turn index of that window, which is the origin of its reply splice
/// namespace. The lineage is chosen once when the window root is lowered;
/// continuation turns of the same branch carry the same lineage, and a
/// branch/replacement window selects a new root whose namespace cannot
/// address earlier replies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ContextLineage {
    root: ProgramId,
    first_turn: usize,
}

impl ContextLineage {
    pub(crate) fn new(root: ProgramId, first_turn: usize) -> Self {
        Self { root, first_turn }
    }

    /// The window root request's compiled program identity.
    pub(crate) fn root(&self) -> ProgramId {
        self.root
    }

    /// The first authored turn index of the window (reply splice origin).
    pub(crate) fn first_turn(&self) -> usize {
        self.first_turn
    }
}

pub(crate) struct RequestPrograms {
    pub(crate) arena: Arc<ProgramArena>,
    profile: Vec<Vec<Option<ProgramRequest>>>,
    warmup: Vec<Vec<Option<ProgramRequest>>>,
    requests: Vec<Vec<Option<AuthoredRequest>>>,
    specs: Vec<RequestSpec>,
    policies: Vec<BindingPolicy>,
    recorded_results: Vec<Vec<Option<crate::dataset::request::RecordedToolResults>>>,
}

#[derive(Default)]
struct OutputLimitBinding {
    limit: Option<u32>,
    field: Option<&'static str>,
    extra: Option<serde_json::Value>,
}

impl OutputLimitBinding {
    fn new(
        endpoint: &dyn PreparedEndpoint,
        limit: Option<u32>,
        turn_extra: Option<&serde_json::Map<String, serde_json::Value>>,
    ) -> Self {
        let field = endpoint.output_token_field();
        let extra = field.and_then(|field| {
            turn_extra
                .and_then(|extra| extra.get(field))
                .or_else(|| {
                    endpoint
                        .config()
                        .as_raw()
                        .extra
                        .as_ref()
                        .and_then(|extra| extra.get(field))
                })
                .cloned()
        });
        // A dialect default occupies the slot an authored cap would, unless
        // an extra owns the field and fixes its literal.
        let limit = match extra {
            None => limit.or(endpoint.default_output_token_limit()),
            Some(_) => limit,
        };
        Self {
            limit,
            field,
            extra,
        }
    }
}

struct RequestSpec {
    envelope: Arc<BodyPlan>,
    policy: usize,
    extra_output_fields: [bool; 3],
    /// Exact evidence extracted from a complete immutable envelope at preparation.
    /// Program prompt images are owned by the arena's counted request leaf instead.
    images: Option<u32>,
}

/// One endpoint/model binding, compared through [`BindingPolicy::matches`].
///
/// `matches` deduplicates policies at compile time and revalidates them at
/// dispatch, avoiding construction and cloning of a discarded candidate policy.
struct BindingPolicy {
    dialect: &'static str,
    model: String,
    flags: [bool; 4],
    extra: Option<serde_json::Value>,
}

impl BindingPolicy {
    fn new(endpoint: &dyn PreparedEndpoint, model: &str) -> Self {
        let config = endpoint.config().as_raw();
        Self {
            dialect: endpoint.descriptor().id,
            model: model.to_owned(),
            flags: [
                config.streaming,
                config.use_legacy_max_tokens,
                config.use_server_token_count,
                config.per_chunk_usage,
            ],
            extra: config.extra.clone().map(serde_json::Value::Object),
        }
    }

    fn matches(&self, endpoint: &dyn PreparedEndpoint, model: &str) -> bool {
        let config = endpoint.config().as_raw();
        self.dialect == endpoint.descriptor().id
            && self.model == model
            && self.flags
                == [
                    config.streaming,
                    config.use_legacy_max_tokens,
                    config.use_server_token_count,
                    config.per_chunk_usage,
                ]
            && self.extra.as_ref().and_then(serde_json::Value::as_object) == config.extra.as_ref()
    }
}

/// One dispatch entry; arena and envelope ownership live only in the table.
#[derive(Debug, Clone)]
pub(crate) struct ProgramRequest {
    pub(crate) plan: RequestPlan,
    pub(crate) bindings: RequestBindings,
    /// Context window lineage: `Some` for compiled program plans, where the
    /// root is the window root request's compiled program identity. `None`
    /// for envelope-only and raw-body plans, which carry no prompt program —
    /// never a placeholder identity.
    pub(crate) lineage: Option<ContextLineage>,
    pub(crate) reply_first: usize,
    pub(crate) reply_count: usize,
    pub(crate) field: usize,
    pub(crate) live_results:
        Option<Arc<Vec<Vec<crate::dataset::request::live_results::LiveResultSpec>>>>,
    /// How many trailing items of this request's message array belong to the
    /// authored current turn, plus the merge details a continuation rewrite
    /// must undo. Recorded per turn, not on the shared envelope: two turns can
    /// reuse one envelope while their current-turn boundaries differ.
    pub(crate) current_turn_boundary: Option<CurrentTurnBoundary>,
}

impl ProgramRequest {
    /// This request's context window lineage, when it has a compiled program.
    pub(crate) fn lineage(&self) -> Option<ContextLineage> {
        self.lineage
    }
}

pub(super) struct CompileContext {
    pub(super) builder: ProgramBuilder,
    specs: SpecCompiler,
    pub(super) profile: Vec<Vec<Option<ProgramRequest>>>,
    pub(super) warmup: Vec<Vec<Option<ProgramRequest>>>,
    /// Authored projection for `inputs.json`, one slot per authored turn.
    ///
    /// The delta pass fills a conversation's slots when the body it compiled
    /// for the dispatch profile is provably the same body the authored
    /// projection needs, so the request pass does not compile it a second
    /// time. A conversation is shared only when every turn was filled; a
    /// partially filled conversation is rebuilt from scratch by the request
    /// pass, whose program nodes deduplicate against the discarded ones.
    pub(super) requests: Vec<Vec<Option<AuthoredRequest>>>,
    source_authored: Option<Vec<Vec<Option<AuthoredRequest>>>>,
}

impl CompileContext {
    pub(super) fn new(dataset: &Dataset) -> Result<Self> {
        Ok(Self {
            builder: ProgramBuilder::over(
                Arc::clone(&dataset.programs),
                dataset.segments.snapshot_layout().next_layer,
            )?,
            specs: SpecCompiler::default(),
            profile: dataset
                .conversations
                .iter()
                .map(|conversation| vec![None; conversation.turns.len()])
                .collect(),
            warmup: dataset
                .conversations
                .iter()
                .map(|conversation| {
                    let len = if conversation
                        .turns
                        .first()
                        .is_some_and(|turn| turn.message_program.is_some())
                    {
                        conversation.turns.len()
                    } else {
                        usize::from(!conversation.turns.is_empty())
                    };
                    vec![None; len]
                })
                .collect(),
            requests: dataset
                .conversations
                .iter()
                .map(|conversation| {
                    if dataset.metadata.needs_authored_input_programs {
                        vec![None; conversation.turns.len()]
                    } else {
                        // The authored projection is never built on this path:
                        // every write into this table is gated on the same
                        // flag, and the request pass overwrites the slot
                        // wholesale. Reserving a per-turn table here would be
                        // pure preparation-time waste.
                        Vec::new()
                    }
                })
                .collect(),
            source_authored: (dataset.metadata.needs_authored_input_programs
                && dataset.conversations.iter().any(|conversation| {
                    conversation
                        .turns
                        .first()
                        .is_some_and(|turn| turn.message_program.is_some())
                }))
            .then(|| {
                dataset
                    .conversations
                    .iter()
                    .map(|conversation| {
                        if conversation
                            .turns
                            .first()
                            .is_some_and(|turn| turn.message_program.is_some())
                        {
                            vec![None; conversation.turns.len()]
                        } else {
                            Vec::new()
                        }
                    })
                    .collect()
            }),
        })
    }

    pub(super) fn set_source_authored(
        &mut self,
        position: usize,
        turn: usize,
        request: &ProgramRequest,
    ) -> Result<()> {
        if let Some(rows) = &mut self.source_authored {
            let slot = rows
                .get_mut(position)
                .and_then(|row| row.get_mut(turn))
                .ok_or_else(|| {
                    DatasetError::Validation("authored source slot is missing".into())
                })?;
            *slot = Some(AuthoredRequest {
                plan: request.plan,
                bindings: request.bindings,
            });
        }
        Ok(())
    }

    pub(super) fn envelope(
        &mut self,
        envelope: BodyPlan,
        current_turn_boundary: Option<CurrentTurnBoundary>,
        endpoint: &dyn PreparedEndpoint,
        model: &str,
        store: &dyn SegmentStore,
        images: Option<u32>,
    ) -> Result<Option<ProgramRequest>> {
        // Keep formatter/materializer failures at the original dispatch boundary.
        let Ok(wire) = JsonBodyMaterializer::materialize(&envelope, store, &Overrides::new())
        else {
            return Ok(None);
        };
        let policy = self.specs.bind(endpoint, model);
        let spec = self
            .specs
            .intern_body(Arc::new(envelope), wire, policy, endpoint, images)?;
        Ok(Some(ProgramRequest {
            plan: RequestPlan::Envelope { spec },
            bindings: RequestBindings::default(),
            // Envelope-only plans hold no compiled prompt program, so there is
            // no program identity to root a lineage in.
            lineage: None,
            reply_first: 0,
            reply_count: 0,
            field: 0,
            live_results: None,
            current_turn_boundary,
        }))
    }

    pub(super) fn request(
        &mut self,
        compiled: (BodyPlan, ProgramId, usize, ContextLineage),
        current_turn_boundary: Option<CurrentTurnBoundary>,
        binding: (&dyn PreparedEndpoint, &str),
        turn: &Turn,
        store: &dyn SegmentStore,
    ) -> Result<ProgramRequest> {
        let (envelope, program, field, lineage) = compiled;
        let (endpoint, model) = binding;
        let BodyPlan::Fields(fields) = &envelope else {
            return Err(DatasetError::Validation(
                "program envelope is not a field plan".into(),
            ));
        };
        let name = fields
            .fields()
            .get(field)
            .ok_or_else(|| DatasetError::Validation("program prompt field is missing".into()))?
            .0
            .to_string();
        let policy = self.specs.bind(endpoint, model);
        let extra = crate::dataset::request::raw_object(store, turn.extra_body, "extra_body")?;
        let limits = OutputLimitBinding::new(endpoint, turn.max_tokens, extra.as_ref());
        let (spec, bindings) =
            self.specs
                .intern(Arc::new(envelope), &name, limits, store, policy)?;
        Ok(ProgramRequest {
            plan: RequestPlan::Program { program, spec },
            bindings,
            lineage: Some(lineage),
            reply_first: 0,
            reply_count: 0,
            field,
            live_results: None,
            current_turn_boundary,
        })
    }
}

impl RequestPrograms {
    pub(super) fn authored_request_count(&self) -> usize {
        self.requests
            .iter()
            .flatten()
            .filter(|request| request.is_some())
            .count()
    }

    pub(crate) fn profile(&self, position: usize, turn: usize) -> Option<&ProgramRequest> {
        self.profile.get(position)?.get(turn)?.as_ref()
    }

    pub(crate) fn warmup(&self, position: usize, turn: usize) -> Option<&ProgramRequest> {
        self.warmup.get(position)?.get(turn)?.as_ref()
    }

    pub(crate) fn recorded_results(
        &self,
        position: usize,
        turn: usize,
    ) -> Option<&crate::dataset::request::RecordedToolResults> {
        self.recorded_results.get(position)?.get(turn)?.as_ref()
    }

    pub(crate) fn envelope(&self, spec: RequestSpecId) -> Result<&Arc<BodyPlan>> {
        self.specs
            .get(spec.0 as usize)
            .map(|spec| &spec.envelope)
            .ok_or_else(|| DatasetError::Validation("request program spec is missing".into()))
    }

    pub(crate) fn envelope_images(&self, spec: RequestSpecId) -> Option<u32> {
        self.specs.get(spec.0 as usize)?.images
    }

    pub(crate) fn has_fixed_extra_output_limit(
        &self,
        request: RequestPlan,
        plan: &BodyPlan,
    ) -> bool {
        let (RequestPlan::Program { spec, .. } | RequestPlan::Envelope { spec }) = request else {
            return false;
        };
        self.specs.get(spec.0 as usize).is_some_and(|spec| {
            OUTPUT_TOKEN_FIELDS
                .iter()
                .zip(spec.extra_output_fields)
                .any(|(field, is_extra)| {
                    is_extra
                        && spec
                            .envelope
                            .literal_field(field)
                            .is_some_and(|value| plan.literal_field(field) == Some(value))
                })
        })
    }

    pub(crate) fn matches(
        &self,
        plan: RequestPlan,
        endpoint: &dyn PreparedEndpoint,
        model: &str,
    ) -> bool {
        match plan {
            RequestPlan::RawBody(_) => true,
            RequestPlan::Program { spec, .. } | RequestPlan::Envelope { spec } => self
                .specs
                .get(spec.0 as usize)
                .and_then(|spec| self.policies.get(spec.policy))
                .is_some_and(|policy| policy.matches(endpoint, model)),
        }
    }

    pub(crate) fn matches_authored(
        &self,
        position: usize,
        turn: usize,
        endpoint: &dyn PreparedEndpoint,
        model: &str,
    ) -> bool {
        self.requests
            .get(position)
            .and_then(|turns| turns.get(turn))
            .and_then(Option::as_ref)
            .is_some_and(|request| self.matches(request.plan, endpoint, model))
    }

    pub(crate) fn materialize(
        &self,
        position: usize,
        turn: usize,
        store: &dyn SegmentStore,
        cursor: &mut ProgramCursor,
    ) -> Result<Option<Bytes>> {
        let Some(request) = self
            .requests
            .get(position)
            .and_then(|turns| turns.get(turn))
            .and_then(Option::as_ref)
        else {
            return Ok(None);
        };
        let body = match request.plan {
            RequestPlan::RawBody(handle) => {
                JsonBodyMaterializer::materialize(&BodyPlan::raw(handle), store, &Overrides::new())?
            }
            RequestPlan::Envelope { spec } => {
                JsonBodyMaterializer::materialize(self.envelope(spec)?, store, &Overrides::new())?
            }
            RequestPlan::Program { program, spec } => {
                let envelope = self.envelope(spec)?;
                let mut emission =
                    ProgramEmission::new(&self.arena, program, store, &NoSplices, cursor);
                emit_program_contiguous(envelope, store, &mut emission, &request.bindings)?
            }
        };
        Ok(Some(body))
    }
}

impl MemoryFootprintSource for RequestPrograms {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.vector("dataset.request_programs.policies", &self.policies);
        for policy in &self.policies {
            tracker.string("dataset.request_programs.model", &policy.model);
            if let Some(extra) = &policy.extra {
                tracker.json("dataset.request_programs.extra", extra);
            }
        }
        if tracker.enter_shared(&self.arena) {
            tracker.inline_value("dataset.request_programs.arena_owner", self.arena.as_ref());
            self.arena.record_memory(tracker);
        }
        tracker.vector("dataset.request_programs.profile", &self.profile);
        tracker.vector("dataset.request_programs.warmup", &self.warmup);
        for turns in &self.profile {
            tracker.vector("dataset.request_programs.profile_turns", turns);
        }
        for turns in &self.warmup {
            tracker.vector("dataset.request_programs.warmup_turns", turns);
        }
        for request in self
            .profile
            .iter()
            .flatten()
            .chain(self.warmup.iter().flatten())
            .flatten()
        {
            if let Some(specs) = &request.live_results
                && tracker.enter_shared(specs)
            {
                tracker.inline_value("dataset.live_results.owner", specs.as_ref());
                tracker.vector("dataset.live_results.turns", specs.as_ref());
                for turn in specs.iter() {
                    tracker.vector("dataset.live_results.specs", turn);
                    for spec in turn {
                        if let Some(Some(name)) = &spec.name {
                            tracker.string("dataset.live_results.name", name);
                        }
                    }
                }
            }
        }
        tracker.vector(
            "dataset.request_programs.recorded_results",
            &self.recorded_results,
        );
        for turns in &self.recorded_results {
            tracker.vector("dataset.request_programs.recorded_result_turns", turns);
            for results in turns.iter().flatten() {
                tracker.vector("dataset.request_programs.recorded_result_ids", &results.ids);
                for id in &results.ids {
                    tracker.string("dataset.request_programs.recorded_result_id", id);
                }
            }
        }
        tracker.vector("dataset.request_programs.requests", &self.requests);
        for turns in &self.requests {
            tracker.vector("dataset.request_programs.turns", turns);
        }
        tracker.vector("dataset.request_programs.specs", &self.specs);
        for spec in &self.specs {
            if tracker.enter_shared(&spec.envelope) {
                tracker.inline_value("dataset.request_spec.owner", spec.envelope.as_ref());
                spec.envelope.record_memory(tracker);
            }
        }
    }
}

/// Local, mutex-free accumulators for the sub-phases of the request-program
/// compile loop.
///
/// [`DatasetLoadTimingRecorder::span`] takes the recorder's mutex, so a
/// per-turn span over a multi-million-turn corpus would cost more than the work
/// it attributes. Each region is instead bracketed by two [`mark`] clock reads
/// and summed here, then published once through `record_accumulated` when the
/// loop finishes.
///
/// [`mark`]: DatasetLoadTimingRecorder::mark
#[derive(Default)]
struct LoopPhases {
    resolve_ns: u64,
    compile_body_ns: u64,
    intern_wire_ns: u64,
    program_push_ns: u64,
    spec_intern_ns: u64,
    /// The per-turn shape probes (message-program / raw-body / endpoint
    /// eligibility) and the field selection that precede the resolve.
    probe_ns: u64,
    /// `PreparedRequest` construction.
    request_new_ns: u64,
    /// The message-handle lookup and the per-conversation compiler.
    handles_ns: u64,
    /// Call counts, published beside the durations.
    counts: super::PassCounts,
}

impl LoopPhases {
    /// Publish every accumulated region as one span each, on the same timeline
    /// as the ordinary phases.
    fn publish(&self, timing: Option<&DatasetLoadTimingRecorder>) {
        let Some(timing) = timing else {
            return;
        };
        timing.record_accumulated("rb_loop_resolve", self.resolve_ns);
        timing.record_accumulated("rb_loop_compile_body", self.compile_body_ns);
        timing.record_accumulated("rb_loop_intern_wire", self.intern_wire_ns);
        timing.record_accumulated("rb_loop_program_push", self.program_push_ns);
        timing.record_accumulated("rb_loop_spec_intern", self.spec_intern_ns);
        timing.record_accumulated("rb_loop_probe", self.probe_ns);
        timing.record_accumulated("rb_loop_request_new", self.request_new_ns);
        timing.record_accumulated("rb_loop_handles", self.handles_ns);
        self.counts.publish(Some(timing), "rb_request");
    }
}

/// Add the time since `mark` to one accumulator slot.
///
/// A free function rather than a method so the caller can borrow one field of
/// the accumulator at a time.
fn add_elapsed(timing: Option<&DatasetLoadTimingRecorder>, mark: Option<u64>, slot: &mut u64) {
    if let (Some(timing), Some(mark)) = (timing, mark) {
        *slot += timing.mark().saturating_sub(mark);
    }
}

/// Scope guard form of [`add_elapsed`] for a region with early `continue`s.
///
/// The region is one block; every exit path drops the guard, so a `continue`
/// cannot silently under-count it.
struct Elapsed<'a, 'b> {
    timing: Option<&'a DatasetLoadTimingRecorder>,
    mark: Option<u64>,
    slot: &'b mut u64,
}

impl<'a, 'b> Elapsed<'a, 'b> {
    fn new(timing: Option<&'a DatasetLoadTimingRecorder>, slot: &'b mut u64) -> Self {
        Self {
            timing,
            mark: timing.map(|timing| timing.mark()),
            slot,
        }
    }
}

impl Drop for Elapsed<'_, '_> {
    fn drop(&mut self) {
        if let (Some(timing), Some(mark)) = (self.timing, self.mark) {
            *self.slot += timing.mark().saturating_sub(mark);
        }
    }
}

impl Dataset {
    pub(super) fn compile_request_programs(
        &mut self,
        endpoints: &(impl super::TurnEndpointLookup + ?Sized),
        model: &str,
        context: CompileContext,
        timing: Option<&DatasetLoadTimingRecorder>,
    ) -> Result<()> {
        let endpoint = endpoints.endpoint_for(None).ok_or_else(|| {
            DatasetError::Validation("default endpoint is unavailable for program lowering".into())
        })?;
        let mut store =
            aiperf_core::segment_store::LayeredSegmentBuilder::over(Arc::clone(&self.segments))?;
        let CompileContext {
            mut builder,
            mut specs,
            mut profile,
            mut warmup,
            mut requests,
            mut source_authored,
        } = context;
        builder.new_layer(store.write_layer())?;
        specs.bind(endpoint, model);
        let mut token_dispatch = Vec::new();
        let mut phases = LoopPhases::default();
        for (position, conversation) in self.conversations.iter().enumerate() {
            // The delta pass already compiled this conversation's authored
            // projection from the same bodies it compiled for dispatch.
            if !requests[position].is_empty() && requests[position].iter().all(Option::is_some) {
                continue;
            }
            let mut turns = Vec::with_capacity(conversation.turns.len());
            // The system and user prompts are conversation-level constants, so
            // resolve them once per conversation on first use instead of
            // re-parsing the same two handles for every turn (delta_programs
            // hoists them the same way). The `Result` is cached rather than
            // propagated so a malformed prompt still turns only the turns that
            // reach this point into `None`, exactly as the per-turn call did.
            let mut prompts: Option<Result<_>> = None;
            let compiler_mark = timing.map(|timing| timing.mark());
            let mut compiler = ContextCompiler::new(
                &builder,
                ProgramId::EMPTY,
                ConversationContextMode::MessageArrayWithResponses,
            )?;
            add_elapsed(timing, compiler_mark, &mut phases.handles_ns);
            phases.counts.conversations += 1;
            phases.counts.compiler_new += 1;
            for (index, turn) in conversation.turns.iter().enumerate() {
                // Everything that decides whether this turn is lowerable here,
                // and which prompt field it owns, is the pass's residual: it is
                // neither prompt resolution nor body compilation.
                let (bound, field) = {
                    let _probe = Elapsed::new(timing, &mut phases.probe_ns);
                    if turn.message_program.is_some() {
                        if !self.metadata.needs_authored_input_programs {
                            turns.push(None);
                            continue;
                        }
                        let request = source_authored
                            .as_mut()
                            .and_then(|rows| rows.get_mut(position))
                            .and_then(|row| row.get_mut(index))
                            .and_then(Option::take)
                            .ok_or_else(|| {
                                DatasetError::Validation(
                                    "unpatched authored source program is missing".into(),
                                )
                            })?;
                        turns.push(Some(request));
                        continue;
                    }
                    if let Some(handle) = raw_body_handle(turn, &store)? {
                        turns.push(self.metadata.needs_authored_input_programs.then_some(
                            AuthoredRequest {
                                plan: RequestPlan::RawBody(handle),
                                bindings: RequestBindings::default(),
                            },
                        ));
                        continue;
                    }
                    let Some(bound) = endpoints
                        .endpoint_for(turn.endpoint.as_deref())
                        .filter(|_| conversation.dag.is_none())
                    else {
                        turns.push(None);
                        continue;
                    };
                    // vLLM's token dispatch still shares this compilation pass.
                    if !self.metadata.needs_authored_input_programs
                        && bound.descriptor().id != VllmGenerateFactory.descriptor().id
                    {
                        turns.push(None);
                        continue;
                    }
                    let field = if let Some(policy) = bound.message_program_policy() {
                        Some(policy.field())
                    } else {
                        match bound.descriptor().id {
                            id if id == VllmGenerateFactory.descriptor().id => Some("token_ids"),
                            "sglang_generate" | "sglang_runtime_v1_generate" => Some("input_ids"),
                            _ if bound.precomputable_body() => None,
                            _ => {
                                turns.push(None);
                                continue;
                            }
                        }
                    };
                    (bound, field)
                };
                phases.counts.turns += 1;
                // This is the original authored projection: no live remap,
                // selected history, inherited tools, or dispatch overrides.
                let prompts = match &mut prompts {
                    Some(prompts) => &*prompts,
                    slot @ None => {
                        let prompts_mark = timing.map(|timing| timing.mark());
                        let resolved = (|| {
                            Ok((
                                resolve_prompt(&store, conversation.system)?.map(Arc::<str>::from),
                                resolve_prompt(&store, conversation.user_context)?,
                            ))
                        })();
                        add_elapsed(timing, prompts_mark, &mut phases.resolve_ns);
                        &*slot.insert(resolved)
                    }
                };
                let resolve_mark = timing.map(|timing| timing.mark());
                let (Ok(resolved), Ok((system, user_context))) = (
                    crate::dataset::request::resolve_turn_for_preparation(&store, turn, false),
                    prompts.as_ref().map_err(|_| ()),
                ) else {
                    turns.push(None);
                    continue;
                };
                add_elapsed(timing, resolve_mark, &mut phases.resolve_ns);
                let request_new_mark = timing.map(|timing| timing.mark());
                let request = PreparedRequest::new(
                    model,
                    std::slice::from_ref(&resolved),
                    system.clone(),
                    user_context.as_deref(),
                    CreditPhase::Profiling,
                    None,
                    None,
                    Some(conversation.session_id.as_str()),
                );
                add_elapsed(timing, request_new_mark, &mut phases.request_new_ns);
                phases.counts.request_new += 1;
                phases.counts.compile_body += 1;
                let (mut envelope, message_wires, message_field, current_turn_boundary) = {
                    let _compile = Elapsed::new(timing, &mut phases.compile_body_ns);
                    if bound.message_program_policy().is_some() {
                        #[cfg(any(test, feature = "test-util"))]
                        super::note_body_compilation();
                        let Ok(
                            aiperf_core::endpoints::registry::PreparedBodyCompilation::Messages {
                                envelope,
                                field,
                                wires,
                                current_turn_boundary,
                                ..
                            },
                        ) = bound.compile_body_program(&request)
                        else {
                            turns.push(None);
                            continue;
                        };
                        (envelope, Some(wires), Some(field), current_turn_boundary)
                    } else {
                        let Ok(mut envelope) = bound.format_payload(&request) else {
                            turns.push(None);
                            continue;
                        };
                        // Keep one turn's provenance off the shared envelope.
                        let boundary = envelope.take_current_turn_boundary();
                        (envelope, None, None, boundary)
                    }
                };
                let Some(field) = field else {
                    let spec_mark = timing.map(|timing| timing.mark());
                    let Ok(wire) =
                        JsonBodyMaterializer::materialize(&envelope, &store, &Overrides::new())
                    else {
                        turns.push(None);
                        continue;
                    };
                    let policy = specs.bind(bound, model);
                    let spec = specs.intern_body(
                        Arc::new(envelope),
                        wire,
                        policy,
                        bound,
                        bound.prepared_image_count(&request),
                    )?;
                    add_elapsed(timing, spec_mark, &mut phases.spec_intern_ns);
                    phases.counts.spec_intern += 1;
                    turns.push(self.metadata.needs_authored_input_programs.then_some(
                        AuthoredRequest {
                            plan: RequestPlan::Envelope { spec },
                            bindings: RequestBindings::default(),
                        },
                    ));
                    continue;
                };
                let is_token_array = matches!(field, "token_ids" | "input_ids");
                let items = {
                    let _wire = Elapsed::new(timing, &mut phases.intern_wire_ns);
                    if is_token_array {
                        let Ok(wire) = envelope.take_token_array(field) else {
                            turns.push(None);
                            continue;
                        };
                        let handle = store.intern_raw(wire)?;
                        vec![PromptItem::TokenIds(ByteView::new(&store, handle)?)]
                    } else {
                        let Some(wires) = message_wires else {
                            turns.push(None);
                            continue;
                        };
                        let handles_mark = timing.map(|timing| timing.mark());
                        let message_handles =
                            crate::dataset::request::body_message_handles(turn, &store)?;
                        add_elapsed(timing, handles_mark, &mut phases.handles_ns);
                        phases.counts.body_handles += 1;
                        let mut items = Vec::with_capacity(wires.len());
                        for (position, wire) in wires.into_iter().enumerate() {
                            phases.counts.intern_wire += 1;
                            items.push(PromptItem::Seg(intern_message_wire_counted(
                                &mut store,
                                &message_handles,
                                position,
                                &wire,
                                &mut phases.counts.intern_candidates,
                            )?));
                        }
                        items
                    }
                };
                let field_index = message_field.or_else(|| match &envelope {
                    BodyPlan::Fields(fields) => fields
                        .fields()
                        .iter()
                        .position(|(name, _)| name.as_ref() == field),
                    _ => None,
                });
                let push_mark = timing.map(|timing| timing.mark());
                phases.counts.program_push += 1;
                let program = compiler.push(
                    &mut builder,
                    &store,
                    &CompiledTurn {
                        wires: &items,
                        reset: false,
                        tokens: 0,
                        images: 0,
                    },
                )?;
                add_elapsed(timing, push_mark, &mut phases.program_push_ns);
                let lineage = compiler.lineage();
                let spec_mark = timing.map(|timing| timing.mark());
                let bound_policy = specs.bind(bound, model);
                // `resolve_turn_for_preparation` already parsed this turn's
                // `extra_body` into `resolved.extra_body`, and `format_payload`
                // consumes that same value. Re-parsing the handle here would
                // decode the identical object a second time for every turn.
                let limits =
                    OutputLimitBinding::new(bound, turn.max_tokens, resolved.extra_body.as_ref());
                let (spec, bindings) =
                    specs.intern(Arc::new(envelope), field, limits, &store, bound_policy)?;
                add_elapsed(timing, spec_mark, &mut phases.spec_intern_ns);
                phases.counts.spec_intern += 1;
                if bound.descriptor().id == VllmGenerateFactory.descriptor().id
                    && self.metadata.token_context_policy
                        != aiperf_core::endpoints::TokenContextPolicy::CumulativeCaptured
                    && (index == 0
                        || self.context_mode(conversation)
                            == ConversationContextMode::MessageArrayWithResponses)
                    && let (Some(tokens), Some(field)) = (turn.input_tokens, field_index)
                {
                    // vLLM formats exactly one token payload in both phases.
                    // Multi-turn delta continuations must keep their existing
                    // formatter error instead of becoming independent requests.
                    let id = builder.node(Some(program), &[], tokens, 0, &store)?;
                    token_dispatch.push((
                        position,
                        index,
                        ProgramRequest {
                            plan: RequestPlan::Program { program: id, spec },
                            bindings,
                            lineage: Some(lineage),
                            reply_first: 0,
                            reply_count: 0,
                            field,
                            live_results: None,
                            current_turn_boundary,
                        },
                    ));
                }
                turns.push(self.metadata.needs_authored_input_programs.then_some(
                    AuthoredRequest {
                        plan: RequestPlan::Program { program, spec },
                        bindings,
                    },
                ));
            }
            requests[position] = turns;
        }
        token_dispatch.extend(tokens::compile(
            self,
            endpoints,
            model,
            &mut builder,
            &mut store,
            &mut specs,
        )?);
        for (position, index, request) in token_dispatch {
            if profile.len() <= position {
                profile.resize_with(self.conversations.len(), Vec::new);
            }
            profile[position].resize_with(self.conversations[position].turns.len(), || None);
            if index == 0 {
                if warmup.len() <= position {
                    warmup.resize_with(self.conversations.len(), Vec::new);
                }
                warmup[position].resize_with(1, || None);
                warmup[position][0] = Some(request.clone());
            }
            profile[position][index] = Some(request);
        }
        for (position, conversation) in self.conversations.iter().enumerate() {
            for (index, turn) in conversation.turns.iter().enumerate() {
                if let Some(handle) = raw_body_handle(turn, &store)? {
                    if profile.len() <= position {
                        profile.resize_with(self.conversations.len(), Vec::new);
                    }
                    profile[position].resize_with(conversation.turns.len(), || None);
                    let entry = ProgramRequest {
                        plan: RequestPlan::RawBody(handle),
                        bindings: RequestBindings::default(),
                        // Raw replay bodies carry no compiled prompt program.
                        lineage: None,
                        reply_first: 0,
                        reply_count: 0,
                        field: 0,
                        live_results: None,
                        // A raw authored body carries no recorded boundary; the
                        // continuation rewrite keeps its last-assistant fallback.
                        current_turn_boundary: None,
                    };
                    if index == 0 {
                        if warmup.len() <= position {
                            warmup.resize_with(self.conversations.len(), Vec::new);
                        }
                        warmup[position].resize_with(1, || None);
                        warmup[position][0] = Some(entry.clone());
                    }
                    profile[position][index] = Some(entry);
                }
            }
        }
        phases.publish(timing);
        let recorded_results_mark = timing.map(|timing| timing.mark());
        let recorded_results = self
            .conversations
            .iter()
            .map(|conversation| {
                conversation
                    .turns
                    .iter()
                    .map(|turn| {
                        // Malformed input that could not compile retains its
                        // original parser error at dispatch, not preparation.
                        (!conversation.has_live_delta_rows)
                            .then(|| {
                                crate::dataset::request::RecordedToolResults::compile(&store, turn)
                                    .ok()
                            })
                            .flatten()
                    })
                    .collect()
            })
            .collect();
        if let (Some(timing), Some(mark)) = (timing, recorded_results_mark) {
            timing.record_accumulated("rb_recorded_results", timing.mark().saturating_sub(mark));
        }
        // Endpoint-bound programs are not portable authored dataset data.
        // Publish both owners together: re-lowering may add only programs when
        // every body wire already exists in the restored content store.
        // Both writers are terminal locals; the outer private dataset draft
        // already owns rollback. Consume them without a second mutable checkpoint.
        let published = {
            let start = timing.map(|timing| timing.mark());
            let observer = timing.map(|timing| timing.freeze_observer("validate_request_freeze"));
            let published = store.finish_with_programs_observed(
                &mut builder,
                observer
                    .as_ref()
                    .map(|observer| observer as &dyn FreezePhaseObserver),
            )?;
            if let (Some(timing), Some(start)) = (timing, start) {
                timing.record_with_arena("freeze_request", start, || ArenaCounts {
                    entries: published.store.len() as u64,
                    program_nodes: published.programs.len() as u64,
                });
            }
            published
        };
        // Publish which token-span validator the freeze ran. The receipt needs
        // a count, not an inference from a timing difference.
        if let Some(timing) = timing {
            let fast = aiperf_core::segment_store::program::take_token_span_probe_count();
            timing.record_counters(&[("rb_token_span_probe_fast", fast)]);
        }
        let arena = published.programs;
        let segments = published.store;
        self.request_programs = Some(Arc::new(RequestPrograms {
            arena,
            recorded_results,
            profile,
            warmup,
            requests,
            specs: specs.envelopes,
            policies: specs.policies,
        }));
        let roots_mark = timing.map(|timing| timing.mark());
        self.context_roots = self
            .conversations
            .iter()
            .enumerate()
            .map(|(position, conversation)| {
                crate::dataset::request::context::ContextRoots::compile(
                    conversation,
                    self.context_mode(conversation),
                    self.request_programs.as_deref(),
                    position,
                )
            })
            .collect::<Vec<_>>()
            .into();
        if let (Some(timing), Some(mark)) = (timing, roots_mark) {
            timing.record_accumulated("rb_context_roots", timing.mark().saturating_sub(mark));
        }
        self.segments = segments;
        Ok(())
    }
}

#[derive(PartialEq, Eq, Hash)]
struct SpecIdentity {
    policy: usize,
    wire: Bytes,
    extra_output_fields: [bool; 3],
    slots: Vec<(usize, u8)>,
    // Complete envelopes retain their metadata/mutation representation as well
    // as their bytes; a literal field and opaque wire are not interchangeable.
    envelope_shape: Option<Vec<u8>>,
    // Identical flattened bytes can originate from different typed modalities.
    images: Option<u32>,
}

/// One envelope already published for a structural fingerprint.
///
/// `intern` builds a `SpecIdentity` by cloning the whole envelope and
/// materializing an identity body, then discards it after the lookup. A linear
/// corpus reuses a handful of envelope shapes (only the per-turn output limit
/// varies), so the fingerprint lets a repeat envelope skip that clone and
/// materialization entirely; the structural compare keeps a hash collision from
/// returning another envelope's spec.
struct FastSpec {
    envelope: Arc<BodyPlan>,
    field: String,
    limit: Option<u32>,
    extra: Option<serde_json::Value>,
    policy: usize,
    id: RequestSpecId,
}

#[derive(Default)]
struct SpecCompiler {
    index: HashMap<SpecIdentity, RequestSpecId>,
    fast: HashMap<u64, Vec<FastSpec>>,
    envelopes: Vec<RequestSpec>,
    policies: Vec<BindingPolicy>,
}

impl SpecCompiler {
    fn bind(&mut self, endpoint: &dyn PreparedEndpoint, model: &str) -> usize {
        // Compare against the stored policies in place. Building a candidate
        // `BindingPolicy` first would clone the model string and the endpoint's
        // `extra` object on every turn only to discard them on a hit, and this
        // runs once per compiled turn.
        if let Some(index) = self
            .policies
            .iter()
            .position(|existing| existing.matches(endpoint, model))
        {
            return index;
        }
        let index = self.policies.len();
        self.policies.push(BindingPolicy::new(endpoint, model));
        index
    }

    fn intern(
        &mut self,
        mut envelope: Arc<BodyPlan>,
        field: &str,
        limits: OutputLimitBinding,
        store: &dyn SegmentStore,
        policy: usize,
    ) -> Result<(RequestSpecId, RequestBindings)> {
        let OutputLimitBinding {
            limit,
            field: output_field,
            extra,
        } = limits;
        let bindings = RequestBindings {
            output_token_limit: limit,
        };
        if let (Some(limit), Some(name)) = (limit, output_field)
            && extra.is_none()
            && envelope
                .literal_field(name)
                .and_then(serde_json::Value::as_u64)
                == Some(u64::from(limit))
        {
            Arc::make_mut(&mut envelope).reserve_output_token_limit(name)?;
        }
        let BodyPlan::Fields(fields) = envelope.as_ref() else {
            return Err(DatasetError::Validation(
                "authored envelope is not a field plan".into(),
            ));
        };
        // A repeat envelope (same policy, field, output limit and literal
        // fields) already published its spec. Answer from the fingerprint cache
        // instead of cloning the envelope and materializing an identity body
        // that would hash to a key already present.
        let fingerprint = spec_fingerprint(&envelope, field, limit, extra.as_ref(), policy);
        if let Some(entries) = self.fast.get(&fingerprint) {
            for entry in entries {
                if entry.policy == policy
                    && entry.field == field
                    && entry.limit == limit
                    && entry.extra == extra
                    && entry.envelope.as_ref() == envelope.as_ref()
                {
                    return Ok((entry.id, bindings));
                }
            }
        }
        let slots = fields
            .fields()
            .iter()
            .enumerate()
            .filter_map(|(index, (_, value))| match value {
                FieldValue::Reserved => Some((index, 0)),
                FieldValue::OutputTokenLimit => Some((index, 1)),
                _ => None,
            })
            .collect::<Vec<_>>();
        let mut identity = envelope.as_ref().clone();
        // Array elements require objects, even for identity-only placeholders.
        identity.fill_reserved(field, SmallVec::from_buf([Bytes::from_static(b"{}")]))?;
        identity.bind_request(&RequestBindings {
            output_token_limit: Some(1),
        })?;
        let key = SpecIdentity {
            policy,
            wire: JsonBodyMaterializer::materialize(&identity, store, &Overrides::new())?,
            extra_output_fields: OUTPUT_TOKEN_FIELDS.map(|field| {
                output_field == Some(field)
                    && extra
                        .as_ref()
                        .is_some_and(|value| envelope.literal_field(field) == Some(value))
            }),
            slots,
            envelope_shape: None,
            images: None,
        };
        let id = self.publish(key, envelope.clone(), policy, None)?;
        self.fast.entry(fingerprint).or_default().push(FastSpec {
            envelope,
            field: field.to_owned(),
            limit,
            extra,
            policy,
            id,
        });
        Ok((id, bindings))
    }

    fn intern_body(
        &mut self,
        envelope: Arc<BodyPlan>,
        wire: Bytes,
        policy: usize,
        endpoint: &dyn PreparedEndpoint,
        images: Option<u32>,
    ) -> Result<RequestSpecId> {
        let images = images.or_else(|| {
            serde_json::from_slice(&wire).ok().and_then(|value| {
                let extracted = endpoint.extract_payload_inputs(&value);
                extracted.owns_image_count.then_some(extracted.image_count)
            })
        });
        let shape = match envelope.as_ref() {
            BodyPlan::Raw(_) => vec![0],
            BodyPlan::Prebuilt(_) => vec![1],
            BodyPlan::Fields(fields) => std::iter::once(2)
                .chain(fields.fields().iter().map(|(_, value)| match value {
                    FieldValue::Literal(_) => 0,
                    FieldValue::Segment(_) => 1,
                    FieldValue::Segments(_) => 2,
                    FieldValue::Wires(_) => 3,
                    FieldValue::Wire(_) => 4,
                    FieldValue::Reserved => 5,
                    FieldValue::OutputTokenLimit => 6,
                }))
                .collect(),
        };
        self.publish(
            SpecIdentity {
                policy,
                wire,
                slots: Vec::new(),
                extra_output_fields: [false; 3],
                envelope_shape: Some(shape),
                images,
            },
            envelope,
            policy,
            images,
        )
    }

    fn publish(
        &mut self,
        key: SpecIdentity,
        envelope: Arc<BodyPlan>,
        policy: usize,
        images: Option<u32>,
    ) -> Result<RequestSpecId> {
        if let Some(id) = self.index.get(&key) {
            return Ok(*id);
        }
        let id = RequestSpecId(
            u32::try_from(self.envelopes.len())
                .map_err(|_| DatasetError::Validation("too many authored request specs".into()))?,
        );
        self.envelopes.push(RequestSpec {
            envelope,
            policy,
            extra_output_fields: key.extra_output_fields,
            images,
        });
        self.index.insert(key, id);
        Ok(id)
    }
}

/// Allocation-free structural fingerprint of one authored envelope's spec key.
///
/// Hashes exactly the inputs `SpecCompiler::intern` turns into a `SpecIdentity`:
/// the binding policy, the reserved field name, the output limit, whether an
/// extra override exists, and every literal/segment field. A `LiteralValue` is
/// hashed through its already-serialized wire, so no `serde_json` pass runs
/// here. The fingerprint is only a bucket; `intern` still compares the full
/// envelope structurally before reusing a spec.
fn spec_fingerprint(
    envelope: &BodyPlan,
    field: &str,
    limit: Option<u32>,
    extra: Option<&serde_json::Value>,
    policy: usize,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    policy.hash(&mut hasher);
    field.hash(&mut hasher);
    limit.hash(&mut hasher);
    extra.is_some().hash(&mut hasher);
    match envelope {
        BodyPlan::Raw(handle) => {
            0u8.hash(&mut hasher);
            handle.hash(&mut hasher);
        }
        BodyPlan::Prebuilt(bytes) => {
            1u8.hash(&mut hasher);
            bytes.hash(&mut hasher);
        }
        BodyPlan::Fields(program) => {
            2u8.hash(&mut hasher);
            for (name, value) in program.fields() {
                name.hash(&mut hasher);
                match value {
                    FieldValue::Literal(literal) => {
                        0u8.hash(&mut hasher);
                        literal.wire().map(|wire| wire.as_ref()).hash(&mut hasher);
                    }
                    FieldValue::Segment(handle) => {
                        1u8.hash(&mut hasher);
                        handle.hash(&mut hasher);
                    }
                    FieldValue::Segments(handles) => {
                        2u8.hash(&mut hasher);
                        handles.hash(&mut hasher);
                    }
                    FieldValue::Wires(wires) => {
                        3u8.hash(&mut hasher);
                        wires.hash(&mut hasher);
                    }
                    FieldValue::Wire(wire) => {
                        4u8.hash(&mut hasher);
                        wire.hash(&mut hasher);
                    }
                    FieldValue::Reserved => 5u8.hash(&mut hasher),
                    FieldValue::OutputTokenLimit => 6u8.hash(&mut hasher),
                }
            }
        }
    }
    hasher.finish()
}

#[cfg(test)]
#[path = "request_programs_tests.rs"]
mod tests;

struct NoSplices;
impl SpliceSource for NoSplices {
    fn wires(&self, _: SpliceKey) -> &[Bytes] {
        &[]
    }
    fn counts(&self, _: SpliceKey) -> PromptCounts {
        PromptCounts::default()
    }
    fn hole_values(&self, _: SpliceKey) -> &[Bytes] {
        &[]
    }
}
