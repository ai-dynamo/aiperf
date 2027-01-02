// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Graph prompt materialization over pre-serialized message slices.
//!
//! Static views borrow the pinned store; dynamic items read captured channel
//! state. Bound programs stream into the dialect envelope without constructing
//! message-handle lists. Authored arrays and text have
//! already been compiled before the catalog freezes.

mod current_turn;
pub mod logical_text;
mod prompt_publication;
mod variant_binding;
mod variants;

pub use current_turn::{
    CurrentTurnBodyKey, CurrentTurnMediaKey, CurrentTurnMessages, PreparedCurrentBody,
};
pub use variants::GraphPromptVariant;

use std::cell::RefCell;
#[cfg(test)]
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::rc::Rc;

use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use std::error::Error;
use std::fmt::{self, Display};
use std::sync::Arc;

use crate::dataset::DatasetError;
use aiperf_core::model::graph::body::{AdditionalBodyError, decode_additional_body_wire};
use aiperf_core::model::graph::model::{GraphRecord, LlmNode};
use aiperf_core::segment_store::body_plan::{
    BodyPlan, FieldValue, RequestBindings, RequestBody, emit_program_contiguous,
    emit_program_to_sink,
};
use aiperf_core::segment_store::error::{SegmentError, SegmentResult};
use aiperf_core::segment_store::program::body::{StorePin, VectoredBodySink};
use aiperf_core::segment_store::program::emission::ProgramEmission;
use aiperf_core::segment_store::program::{
    BodySink, ProgramArena, ProgramCursor, ProgramId, PromptCounts, SpliceKey, SpliceSource,
};
use aiperf_core::segment_store::segment::{ContentKind, SegmentStore};
use bytes::Bytes;

use crate::graph::channel_store::ChannelSnapshot;
use crate::graph::reducers::ChanVal;

/// Build a node's ordered wire-message slices from its program and channel state.
pub trait PromptMaterializer {
    /// Reserve worker-local traversal state before admitting a graph or window.
    fn prepare_graph(&self, _graph: &GraphRecord) {}

    /// Materialize without decoding or reserializing static messages.
    fn build(
        &self,
        graph: &GraphRecord,
        node: &LlmNode,
        inputs: ChannelSnapshot,
    ) -> Result<GraphPrompt, DatasetError>;

    /// Publish an exact ready snapshot before any firing delay. Exceptional
    /// whole-array fragments get a separate canonical representation; original
    /// bytes stay unchanged, including for message-only custom sinks.
    fn publish_snapshot(
        &self,
        graph: &GraphRecord,
        node: &LlmNode,
        inputs: ChannelSnapshot,
    ) -> Result<GraphPrompt, DatasetError> {
        let mut prompt = self.build(graph, node, inputs)?;
        prompt.prepare_snapshot_publication();
        Ok(prompt)
    }

    /// Compose typed request fields after dynamic prompt assembly.
    ///
    /// Lightweight materializers retain the message-only contract; the shared
    /// segment materializer overrides this to resolve node-owned raw fields.
    fn materialize_request(
        &self,
        node: &LlmNode,
        prompt: GraphPrompt,
    ) -> Result<MaterializedGraphRequest, GraphRequestMaterializationError> {
        if node
            .metadata
            .contains_key(aiperf_core::model::graph::model::TOKEN_IDS_HANDLE_METADATA_KEY)
        {
            return Err(GraphRequestMaterializationError(
                "materializer cannot resolve token-native prompt".into(),
            ));
        }
        Ok(MaterializedGraphRequest {
            token_ids: None,
            prompt,
            current_turn_messages: None,
            uses_raw_messages: false,
            tools: None,
            model: None,
            additional_body: None,
            max_tokens: node.max_tokens,
            streaming: node.streaming,
        })
    }

    /// Resolve the strict-source successor assistant response when the node
    /// owns one. Lightweight materializers fail closed rather than silently
    /// discarding a source-selected response.
    fn recorded_assistant_response(
        &self,
        node: &LlmNode,
    ) -> Result<Option<Bytes>, GraphRequestMaterializationError> {
        if node.recorded_assistant_response.is_some() {
            return Err(GraphRequestMaterializationError(
                "materializer cannot resolve recorded assistant response".into(),
            ));
        }
        Ok(None)
    }
}

/// Exact token-native prompt and its original serialized segment wire.
#[derive(Clone)]
pub struct MaterializedTokenIds {
    store: Arc<dyn SegmentStore>,
    handle: aiperf_core::model::exchange::endpoint::Handle,
    /// Original segment wire, retained without re-serialization.
    pub wire: Bytes,
    /// True for hash expansion or length synthesis, not authored prompt content.
    pub is_length_only: bool,
}

impl MaterializedTokenIds {
    /// Borrow the validated IDs from their held immutable store, without copying
    /// prompt-sized arrays for consumers that do not need an owned token buffer.
    pub fn ids(&self) -> SegmentResult<&[u32]> {
        self.store.required_token_ids(self.handle)
    }
}

impl fmt::Debug for MaterializedTokenIds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MaterializedTokenIds")
            .field("handle", &self.handle)
            .field("is_length_only", &self.is_length_only)
            .finish_non_exhaustive()
    }
}

/// Fully typed core request assembled for one graph LLM node.
#[derive(Debug, Clone)]
pub struct MaterializedGraphRequest {
    /// Token-native identity, when the node declares a token-ID handle.
    pub token_ids: Option<MaterializedTokenIds>,
    /// Bound program and captured dynamic sources under a worker-local pin.
    pub prompt: GraphPrompt,
    /// Exact source-owned current delta, separate from the inherited prompt.
    /// `None` is unknown; an empty carrier is authoritative.
    pub current_turn_messages: Option<CurrentTurnMessages>,
    /// Whether the endpoint must render message objects as decoded raw messages.
    pub uses_raw_messages: bool,
    /// Optional pre-serialized tool array.
    pub tools: Option<Bytes>,
    /// Optional typed model override.
    pub model: Option<String>,
    /// Optional pre-serialized non-protected request fields.
    pub additional_body: Option<Bytes>,
    /// Typed generation cap.
    pub max_tokens: Option<usize>,
    /// Typed streaming flag.
    pub streaming: bool,
}

/// Failure while resolving typed request fields from the shared segment store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphRequestMaterializationError(pub String);

impl Display for GraphRequestMaterializationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for GraphRequestMaterializationError {}

impl From<DatasetError> for GraphRequestMaterializationError {
    fn from(error: DatasetError) -> Self {
        Self(error.to_string())
    }
}

impl From<SegmentError> for GraphRequestMaterializationError {
    fn from(error: SegmentError) -> Self {
        Self::from(DatasetError::from(error))
    }
}

impl From<AdditionalBodyError> for GraphRequestMaterializationError {
    fn from(error: AdditionalBodyError) -> Self {
        Self(error.to_string())
    }
}

/// Resolve node-owned request fields after dynamic message assembly.
pub trait GraphRequestMaterializer {
    /// Compose prebuilt message wires with the typed fields owned by `node`.
    fn materialize(
        &self,
        node: &LlmNode,
        prompt: GraphPrompt,
    ) -> Result<MaterializedGraphRequest, GraphRequestMaterializationError>;
}

/// Shared-store plus dynamic-splice materializer.
pub struct SegmentItemsMaterializer {
    store: Arc<dyn SegmentStore>,
    cursor: Rc<RefCell<ProgramCursor>>,
    prepared: RefCell<Option<Rc<PromptCatalog>>>,
    /// Per-arena fragment classification retained across admissions. The flat
    /// fast path admits one trace per request over an unchanged arena, and each
    /// streaming window extends an already-admitted arena; without this the
    /// whole prompt would be re-walked and re-parsed on every one of them.
    fragment_memo: RefCell<prompt_publication::FragmentMemo>,
    validated_bodies: RefCell<
        HashMap<
            aiperf_core::model::exchange::endpoint::Handle,
            Result<(), GraphRequestMaterializationError>,
        >,
    >,
}

impl MemoryFootprintSource for SegmentItemsMaterializer {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        if tracker.enter_shared(&self.store) {
            tracker.inline_value("graph.materializer.store_owner", self.store.as_ref());
            self.store.record_store_memory(tracker);
        }
        let validated = self.validated_bodies.borrow();
        tracker.hash_map("graph.materializer.request_validation", &validated);
        for result in validated.values() {
            if let Err(error) = result {
                tracker.string("graph.materializer.request_validation.error", &error.0);
            }
        }
        record_cursor(&self.cursor, tracker);
        self.fragment_memo.borrow().record_memory(tracker);
        if let Some(catalog) = self.prepared.borrow().as_ref() {
            record_catalog(catalog, tracker);
        }
    }
}

/// Worker-scope retained census of one prompt catalog: worker-local cursor
/// state only. Every shared, root-owned structure — the segment store, the
/// program arena, the channel names, and the store pin's tracked bytes — is
/// accounted once by the root census, so a worker census labels it instead of
/// re-claiming its bytes.
fn record_catalog_worker_scope(catalog: &Rc<PromptCatalog>, tracker: &mut MemoryTracker) {
    if !tracker.enter_local(catalog) {
        return;
    }
    tracker.inline_value("graph.prompt.catalog_owner", catalog.as_ref());
    record_cursor(&catalog.cursor, tracker);
    prompt_publication::record_fragment_programs(&catalog.fragment_programs, tracker);
    tracker.unknown("graph.materializer.catalog_store_root_owned");
    tracker.unknown("graph.materializer.catalog_programs_root_owned");
    tracker.unknown("graph.materializer.catalog_channels_root_owned");
    tracker.unknown("graph.materializer.catalog_pin_store_backed");
}

impl SegmentItemsMaterializer {
    /// Worker-scope retained census: the worker-local validation table,
    /// cursor, and prepared catalog, with every shared, root-owned structure
    /// (the segment store above all) labelled rather than walked — the root
    /// census accounts those bytes once.
    pub fn record_worker_scope_memory(&self, tracker: &mut MemoryTracker) {
        tracker.unknown("graph.materializer.store_root_owned");
        let validated = self.validated_bodies.borrow();
        tracker.hash_map("graph.materializer.request_validation", &validated);
        for result in validated.values() {
            if let Err(error) = result {
                tracker.string("graph.materializer.request_validation.error", &error.0);
            }
        }
        record_cursor(&self.cursor, tracker);
        self.fragment_memo.borrow().record_memory(tracker);
        if let Some(catalog) = self.prepared.borrow().as_ref() {
            record_catalog_worker_scope(catalog, tracker);
        }
    }

    /// Bind the graph materializer to the universal segment store.
    pub fn new(store: Arc<dyn SegmentStore>) -> Self {
        Self {
            store,
            cursor: Rc::new(RefCell::new(ProgramCursor::default())),
            prepared: RefCell::new(None),
            fragment_memo: RefCell::new(prompt_publication::FragmentMemo::default()),
            validated_bodies: RefCell::new(HashMap::new()),
        }
    }

    /// Move this materializer's per-arena fragment classification into a
    /// successor admitted over a later snapshot of the same program-arena
    /// lineage.
    ///
    /// A windowed admission publishes a fresh `Arc` over the same append-only
    /// program layers, so a successor materializer that starts empty would
    /// re-walk every ancestor chain and re-parse every earlier turn's wires.
    /// The classification is portable across such snapshots; the successor's
    /// own `prepare_graph` decides whether the arena really is a successor and
    /// discards the classification when it is not.
    pub fn transfer_fragment_memo_to(&self, successor: &Self) {
        let memo = std::mem::take(&mut *self.fragment_memo.borrow_mut());
        *successor.fragment_memo.borrow_mut() = memo;
    }

    /// Build only a wholly static frozen prompt, without inventing channel values.
    /// Dynamic splices and filled holes remain unavailable for cold compilation.
    pub fn static_prompt(
        &self,
        graph: &GraphRecord,
        node: &LlmNode,
    ) -> Result<Option<GraphPrompt>, DatasetError> {
        if !program_is_static(&graph.programs, node.program)? {
            return Ok(None);
        }
        self.build(graph, node, ChannelSnapshot::new()).map(Some)
    }

    /// Resolve a node's token-native source once, with mandatory provenance.
    /// Wrong payload kinds, missing markers and malformed handles fail closed.
    pub fn token_ids(
        &self,
        node: &LlmNode,
    ) -> Result<Option<MaterializedTokenIds>, GraphRequestMaterializationError> {
        use aiperf_core::model::graph::model::{
            TOKEN_IDS_HANDLE_METADATA_KEY, TOKEN_IDS_PROVENANCE_METADATA_KEY,
        };
        let Some(value) = node.metadata.get(TOKEN_IDS_HANDLE_METADATA_KEY) else {
            return Ok(None);
        };
        let raw = value.as_u64().ok_or_else(|| {
            GraphRequestMaterializationError("token_ids_handle must be an unsigned integer".into())
        })?;
        let handle = aiperf_core::model::exchange::endpoint::Handle::from_raw(raw);
        let is_length_only = match node
            .metadata
            .get(TOKEN_IDS_PROVENANCE_METADATA_KEY)
            .and_then(serde_json::Value::as_str)
        {
            Some("authored") => false,
            Some("length_only") => true,
            _ => {
                return Err(GraphRequestMaterializationError(
                    "token-native prompt requires token_ids_provenance=authored or length_only"
                        .into(),
                ));
            }
        };
        self.store.required_token_ids(handle)?;
        Ok(Some(MaterializedTokenIds {
            store: self.store.clone(),
            handle,
            wire: self.store.shared(self.store.view(handle)?)?,
            is_length_only,
        }))
    }

    fn validate_additional_body(
        &self,
        handle: aiperf_core::model::exchange::endpoint::Handle,
    ) -> Result<(), GraphRequestMaterializationError> {
        if let Some(result) = self.validated_bodies.borrow().get(&handle) {
            return result.clone();
        }
        let result = raw_wire(self.store.as_ref(), handle, "additional body").and_then(|wire| {
            decode_additional_body_wire(&wire, "additional body")
                .map(|_| ())
                .map_err(Into::into)
        });
        self.validated_bodies
            .borrow_mut()
            .insert(handle, result.clone());
        result
    }
}

fn program_is_static(programs: &ProgramArena, root: ProgramId) -> SegmentResult<bool> {
    let mut next = Some(root);
    while let Some(id) = next.filter(|id| *id != ProgramId::EMPTY) {
        let program = programs.node(id)?;
        for item in programs.own_items(id)? {
            match item {
                aiperf_core::segment_store::program::PromptItem::Seg(_) => {}
                aiperf_core::segment_store::program::PromptItem::Patched { holes, .. }
                    if holes.is_empty() => {}
                _ => return Ok(false),
            }
        }
        next = program.prefix;
    }
    Ok(true)
}

struct ChannelSplices<'a> {
    inputs: &'a ChannelSnapshot,
    names: &'a [String],
    variant: Option<&'a variant_binding::VariantBinding>,
}

impl SpliceSource for ChannelSplices<'_> {
    fn wires(&self, key: SpliceKey) -> &[Bytes] {
        if let Some(variant) = self.variant {
            return variant.wires(self.inputs, self.names, key);
        }
        match self
            .names
            .get(key.0 as usize)
            .and_then(|name| self.inputs.get(name))
            .map(Rc::as_ref)
        {
            Some(ChanVal::EncodedMessages { wires, .. }) => wires,
            _ => &[],
        }
    }

    fn counts(&self, _: SpliceKey) -> PromptCounts {
        PromptCounts::default()
    }

    fn hole_values(&self, _: SpliceKey) -> &[Bytes] {
        &[]
    }
}

struct PromptCatalog {
    programs: Arc<ProgramArena>,
    names: Arc<Vec<String>>,
    store: Arc<dyn SegmentStore>,
    pin: StorePin,
    cursor: Rc<RefCell<ProgramCursor>>,
    fragment_programs: Option<Rc<HashMap<ProgramId, bool>>>,
}

fn record_cursor(cursor: &Rc<RefCell<ProgramCursor>>, tracker: &mut MemoryTracker) {
    if tracker.enter_local(cursor) {
        tracker.inline_value("graph.prompt.cursor_owner", cursor.as_ref());
        cursor.borrow().record_memory(tracker);
    }
}

fn record_catalog(catalog: &Rc<PromptCatalog>, tracker: &mut MemoryTracker) {
    if !tracker.enter_local(catalog) {
        return;
    }
    tracker.inline_value("graph.prompt.catalog_owner", catalog.as_ref());
    record_cursor(&catalog.cursor, tracker);
    prompt_publication::record_fragment_programs(&catalog.fragment_programs, tracker);
    if tracker.enter_shared(&catalog.store) {
        tracker.inline_value("graph.materializer.store_owner", catalog.store.as_ref());
        catalog.store.record_store_memory(tracker);
    }
    catalog.pin.record_memory(tracker);
    if tracker.enter_shared(&catalog.programs) {
        tracker.inline_value("graph.programs.owner", catalog.programs.as_ref());
        catalog.programs.record_memory(tracker);
    }
    if tracker.enter_shared(&catalog.names) {
        tracker.inline_value("graph.program_channels.owner", catalog.names.as_ref());
        tracker.vector("graph.program_channels.names", &catalog.names);
        for name in catalog.names.iter() {
            tracker.string("graph.program_channels.name", name);
        }
    }
}

/// A bound program and its captured channel state, not a list of payload handles.
/// The outer owner and cursor stay worker-local, including across window admission.
#[derive(Clone, Default)]
pub struct GraphPrompt {
    catalog: Option<Rc<PromptCatalog>>,
    program: ProgramId,
    inputs: Option<Rc<ChannelSnapshot>>,
    variant: Option<variant_binding::VariantBinding>,
    publication: Option<Rc<prompt_publication::PromptPublication>>,
    is_published: bool,
    presentation_error: Option<Rc<str>>,
}

impl MemoryFootprintSource for GraphPrompt {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        if let Some(catalog) = self.catalog.as_ref() {
            record_catalog(catalog, tracker);
        }
        if let Some(variant) = &self.variant {
            variant.record_memory(tracker);
        }
        self.record_snapshot_memory(tracker);
    }
}

impl fmt::Debug for GraphPrompt {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GraphPrompt")
            .field("program", &self.program)
            .finish_non_exhaustive()
    }
}

/// Conversation-level system prompt placement for a spliced message array.
///
/// A dialect that folds the host system prompt into its message array (Chat)
/// cannot carry it in the envelope: the program holds only recorded message
/// wires, so the splice must add the prompt itself. Dialects that keep the
/// prompt in their own envelope field (Messages `system`, Responses
/// `instructions`) never receive an injection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SystemInjection {
    /// Emit this complete message wire ahead of the program's first message.
    Prepend(Bytes),
    /// Fold `system` into the program's leading `role: system` message,
    /// matching the oracle's `_prepend_system_text` in every phase.
    MergeIntoLeading {
        system: String,
        /// Separator after the prompt when it becomes its own text part of
        /// list-shaped leading content.
        list_separator: aiperf_core::endpoints::SystemPromptListSeparator,
    },
}

impl GraphPrompt {
    fn prepare_snapshot_publication(&mut self) {
        if let Some(catalog) = &self.catalog
            && prompt_publication::needs_publication(self, catalog)
        {
            self.publication = Some(Rc::new(prompt_publication::PromptPublication::capture(
                self, catalog,
            )));
        }
    }

    fn record_snapshot_memory(&self, tracker: &mut MemoryTracker) {
        if let Some(inputs) = &self.inputs
            && tracker.enter_local(inputs)
        {
            tracker.inline_value("graph.prompt.snapshot_owner", inputs.as_ref());
            crate::graph::channel_store::record_snapshot(inputs, tracker);
        }
        if let Some(publication) = &self.publication {
            prompt_publication::PromptPublication::record_owner(publication, tracker);
        }
        if let Some(error) = &self.presentation_error
            && tracker.enter_local(error)
        {
            tracker.shared_bytes("graph.prompt.presentation_error", error.as_bytes());
        }
    }

    /// Whether canonical selection is already pinned, or the prompt is empty.
    pub fn is_normalized(&self) -> bool {
        self.variant.is_some() || self.catalog.is_none()
    }

    /// Whether readiness already sealed the exact presentation or its failure.
    pub fn is_published(&self) -> bool {
        self.is_published
    }

    /// Pin original-byte presentation at readiness, with no normalization.
    pub fn publish_original(&mut self) {
        self.is_published = true;
    }

    /// Seal a normalization failure for the existing post-permit dispatch boundary.
    pub fn publish_failure(&mut self, error: String) {
        self.presentation_error = Some(Rc::from(error));
        self.is_published = true;
    }

    /// Validate readiness publication without consulting current stage state.
    pub fn validate_publication(&self) -> Result<(), GraphRequestMaterializationError> {
        if !self.is_published {
            return Err(GraphRequestMaterializationError(
                "graph prompt was not published at readiness".into(),
            ));
        }
        if let Some(error) = &self.presentation_error {
            return Err(GraphRequestMaterializationError(error.to_string()));
        }
        Ok(())
    }

    /// Worker-scope retained census: the worker-local channel snapshot and
    /// catalog cursor, with shared, root-owned catalog structures labelled
    /// rather than walked.
    pub fn record_worker_scope_memory(&self, tracker: &mut MemoryTracker) {
        if let Some(catalog) = self.catalog.as_ref() {
            if let Some(variant) = &self.variant {
                if let Some(publication) = &variant.publication {
                    prompt_publication::PromptPublication::record_owner(publication, tracker);
                } else {
                    variant_binding::record_variant_catalog(catalog, tracker);
                }
                variant.record_memory(tracker);
            } else {
                record_catalog_worker_scope(catalog, tracker);
            }
        }
        self.record_snapshot_memory(tracker);
    }

    /// An input-free prompt with no backing store or fragment allocations.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Whether this presentation consists entirely of immutable source wires.
    /// Missing source provenance and dynamic splices/holes do not establish this.
    pub fn is_static(&self) -> SegmentResult<bool> {
        let Some(catalog) = &self.catalog else {
            return Ok(false);
        };
        program_is_static(&catalog.programs, self.program)
    }

    /// Whether the prompt's first message carries `role`.
    ///
    /// Reads only the root-most program node's first compiled message wire, so
    /// a dialect that moves a leading system message into its own field can
    /// decide, once per node, that its reusable envelope cannot hold the
    /// prompt as compiled. A prompt that is empty, dynamic at its head, or not
    /// a message object answers `false`.
    pub fn leads_with_role(&self, role: &str) -> SegmentResult<bool> {
        #[derive(serde::Deserialize)]
        struct RoleProbe<'a> {
            #[serde(borrow)]
            role: Option<std::borrow::Cow<'a, str>>,
        }
        let Some(catalog) = &self.catalog else {
            return Ok(false);
        };
        let mut root = None;
        let mut next = Some(self.program);
        while let Some(id) = next.filter(|id| *id != ProgramId::EMPTY) {
            if !catalog.programs.own_items(id)?.is_empty() {
                root = Some(id);
            }
            next = catalog.programs.node(id)?.prefix;
        }
        let Some(root) = root else {
            return Ok(false);
        };
        let Some(aiperf_core::segment_store::program::PromptItem::Seg(view)) =
            catalog.programs.own_items(root)?.first()
        else {
            return Ok(false);
        };
        let wire = catalog.store.bytes(*view)?;
        Ok(serde_json::from_slice::<RoleProbe<'_>>(wire)
            .ok()
            .and_then(|probe| probe.role)
            .is_some_and(|actual| actual == role))
    }

    /// Compare immutable program/presentation identity without inspecting media.
    ///
    /// A cold compiler must first establish a static source; this comparison is
    /// not equality for live channel snapshots or filled dynamic holes.
    pub fn same_static_presentation(&self, other: &Self) -> bool {
        let (Some(left), Some(right)) = (&self.catalog, &other.catalog) else {
            return false;
        };
        // Static programs do not read a captured snapshot, even when a node's
        // separate readiness gates captured predecessor channel values.
        self.program == other.program
            && Arc::ptr_eq(&left.programs, &right.programs)
            && Arc::ptr_eq(&left.names, &right.names)
            && Arc::ptr_eq(&left.store, &right.store)
    }

    /// Stream the program directly through a compiled dialect envelope.
    pub fn render(
        &self,
        envelope: &BodyPlan,
        bindings: &RequestBindings,
    ) -> SegmentResult<RequestBody> {
        self.with_emission(|program, store| {
            let Some(catalog) = &self.catalog else {
                return emit_program_contiguous(envelope, store, program, bindings)
                    .map(RequestBody::wire);
            };
            let mut sink = VectoredBodySink::new(catalog.pin.clone());
            emit_program_to_sink(envelope, store, program, bindings, &mut sink)?;
            RequestBody::views(sink.finish()?)
        })
    }

    /// Stream the program through a compiled dialect envelope, injecting a
    /// conversation-level system prompt into the envelope's reserved message
    /// array.
    ///
    /// `injection` is dialect-selected by the caller and is `None` whenever the
    /// dialect keeps the prompt in its own envelope field, so the ordinary
    /// splice is unchanged. When it is present the program's message wires are
    /// collected to place the prompt ahead of them; that opt-in path runs only
    /// for a run with an authored system prompt.
    pub fn render_with_system(
        &self,
        envelope: &BodyPlan,
        bindings: &RequestBindings,
        injection: Option<&SystemInjection>,
    ) -> SegmentResult<RequestBody> {
        let Some(injection) = injection else {
            return self.render(envelope, bindings);
        };
        let mut wires = self.message_wires()?;
        match injection {
            SystemInjection::Prepend(wire) => wires.insert(0, wire.clone()),
            SystemInjection::MergeIntoLeading {
                system,
                list_separator,
            } => {
                let first = wires.first_mut().ok_or_else(|| {
                    SegmentError::Validation(
                        "cannot merge a system prompt into an empty message array".into(),
                    )
                })?;
                let mut message: serde_json::Value = serde_json::from_slice(first)
                    .map_err(|error| SegmentError::InvalidWire(error.to_string()))?;
                let object = message.as_object_mut().ok_or_else(|| {
                    SegmentError::InvalidWire(
                        "the leading message must be a JSON object to merge a system prompt".into(),
                    )
                })?;
                aiperf_core::endpoints::openai::prepend_system_into_message(
                    object,
                    system,
                    *list_separator,
                );
                *first = Bytes::from(
                    serde_json::to_vec(&message)
                        .map_err(|error| SegmentError::InvalidWire(error.to_string()))?,
                );
            }
        }
        let BodyPlan::Fields(fields) = envelope else {
            return Err(SegmentError::ReservedField(
                "a whole-body plan has no reserved prompt field".into(),
            ));
        };
        let mut reserved = fields
            .fields()
            .iter()
            .filter(|(_, value)| matches!(value, FieldValue::Reserved));
        let Some((name, _)) = reserved.next() else {
            return Err(SegmentError::ReservedField(
                "a program envelope must have exactly one reserved prompt field".into(),
            ));
        };
        if reserved.next().is_some() {
            return Err(SegmentError::ReservedField(
                "a program envelope must have exactly one reserved prompt field".into(),
            ));
        }
        let name = name.to_string();
        let mut body = envelope.clone();
        body.bind_request(bindings)?;
        body.fill_reserved(&name, wires.into())?;
        Ok(RequestBody::wire(body.materialize_standalone()?))
    }

    /// Export the exact message array for a structure-consuming boundary.
    pub fn message_array(&self) -> SegmentResult<Bytes> {
        if self.catalog.is_none() {
            return Ok(Bytes::from_static(b"[]"));
        }
        self.with_emission(|program, _| program.materialize())
    }

    /// Materialize each message's exact wire bytes separately, through the
    /// same emission and splice resolution as `message_array` but without the
    /// array framing. Raw-provenance fallback rendering renders these bytes
    /// verbatim; a demanded logical-text projection may decode a separate view.
    pub fn message_wires(&self) -> SegmentResult<Vec<Bytes>> {
        if self.catalog.is_none() {
            return Ok(Vec::new());
        }
        self.with_emission(|program, store| {
            let mut sink = MessageWireSink::new(store);
            program.emit(&mut sink)?;
            sink.finish()
        })
    }

    /// Measure static and captured dynamic prompt accounting without JSON.
    pub fn counts(&self) -> SegmentResult<PromptCounts> {
        self.with_emission(|program, _| program.counts())
    }

    fn with_emission<T>(
        &self,
        emit: impl FnOnce(&mut ProgramEmission<'_>, &dyn SegmentStore) -> SegmentResult<T>,
    ) -> SegmentResult<T> {
        if let Some(catalog) = self.catalog.as_ref() {
            let empty = ChannelSnapshot::new();
            let splices = ChannelSplices {
                inputs: self.inputs.as_deref().unwrap_or(&empty),
                names: catalog.names.as_slice(),
                variant: self.variant.as_ref(),
            };
            let mut cursor = catalog.cursor.borrow_mut();
            let mut program = ProgramEmission::new(
                catalog.programs.as_ref(),
                self.program,
                catalog.store.as_ref(),
                &splices,
                &mut cursor,
            );
            return emit(&mut program, catalog.store.as_ref());
        }
        let store = aiperf_core::segment_store::LayeredSegmentStore::default();
        let arena = ProgramArena::default();
        let mut cursor = ProgramCursor::default();
        let inputs = ChannelSnapshot::new();
        let splices = ChannelSplices {
            inputs: &inputs,
            names: &[],
            variant: None,
        };
        let mut program = ProgramEmission::new(&arena, self.program, &store, &splices, &mut cursor);
        emit(&mut program, &store)
    }
}

impl PromptMaterializer for SegmentItemsMaterializer {
    fn prepare_graph(&self, graph: &GraphRecord) {
        // Retain validation failures for the existing node-dispatch boundary.
        for node in graph.nodes.values().filter_map(|node| node.as_llm()) {
            if let Some(handle) = node.request.as_ref().and_then(|spec| spec.additional_body) {
                let _ = self.validate_additional_body(handle);
            }
        }
        self.cursor.borrow_mut().prepare(&graph.programs);
        let fragment_programs = prompt_publication::fragment_programs(
            graph,
            self.store.as_ref(),
            &mut self.fragment_memo.borrow_mut(),
        );
        *self.prepared.borrow_mut() = Some(Rc::new(PromptCatalog {
            programs: graph.programs.clone(),
            names: graph.program_channels.clone(),
            store: self.store.clone(),
            pin: StorePin::new(self.store.clone()),
            cursor: self.cursor.clone(),
            fragment_programs: Some(fragment_programs),
        }));
    }

    fn build(
        &self,
        graph: &GraphRecord,
        node: &LlmNode,
        inputs: ChannelSnapshot,
    ) -> Result<GraphPrompt, DatasetError> {
        for key in graph.programs.splice_keys(node.program)? {
            let name = graph.program_channels.get(key.0 as usize).ok_or_else(|| {
                SegmentError::Validation("unknown graph prompt channel key".into())
            })?;
            if matches!(
                inputs.get(name).map(Rc::as_ref),
                Some(ChanVal::Val(serde_json::Value::Array(_)))
            ) {
                return Err(SegmentError::Validation(
                    "graph prompt channel array was not encoded at publication".into(),
                )
                .into());
            }
        }
        let is_prepared = self.prepared.borrow().as_ref().is_some_and(|catalog| {
            Arc::ptr_eq(&catalog.programs, &graph.programs)
                && Arc::ptr_eq(&catalog.names, &graph.program_channels)
        });
        if !is_prepared {
            self.prepare_graph(graph);
        }
        let catalog = self.prepared.borrow().as_ref().cloned().ok_or_else(|| {
            SegmentError::Validation("graph prompt catalog was not admitted".into())
        })?;
        graph.programs.node(node.program)?;
        Ok(GraphPrompt {
            catalog: Some(catalog),
            program: node.program,
            inputs: (!inputs.is_empty()).then(|| Rc::new(inputs)),
            variant: None,
            publication: None,
            is_published: false,
            presentation_error: None,
        })
    }

    fn materialize_request(
        &self,
        node: &LlmNode,
        prompt: GraphPrompt,
    ) -> Result<MaterializedGraphRequest, GraphRequestMaterializationError> {
        GraphRequestMaterializer::materialize(self, node, prompt)
    }

    fn recorded_assistant_response(
        &self,
        node: &LlmNode,
    ) -> Result<Option<Bytes>, GraphRequestMaterializationError> {
        node.recorded_assistant_response
            .map(|handle| raw_wire(self.store.as_ref(), handle, "recorded assistant response"))
            .transpose()
    }
}

impl GraphRequestMaterializer for SegmentItemsMaterializer {
    fn materialize(
        &self,
        node: &LlmNode,
        prompt: GraphPrompt,
    ) -> Result<MaterializedGraphRequest, GraphRequestMaterializationError> {
        let current_turn_messages = node
            .current_turn_messages
            .as_deref()
            .map(|handles| CurrentTurnMessages::resolve(self.store.clone(), handles))
            .transpose()?;
        let token_ids = self.token_ids(node)?;
        let Some(spec) = node.request.as_ref() else {
            return Ok(MaterializedGraphRequest {
                token_ids,
                prompt,
                current_turn_messages,
                uses_raw_messages: uses_raw_messages(node),
                tools: None,
                model: None,
                additional_body: None,
                max_tokens: node.max_tokens,
                streaming: node.streaming,
            });
        };
        let tools = spec
            .tools
            .map(|handle| raw_wire(self.store.as_ref(), handle, "tools"))
            .transpose()?;
        let additional_body = spec
            .additional_body
            .map(|handle| {
                self.validate_additional_body(handle)?;
                raw_wire(self.store.as_ref(), handle, "additional body")
            })
            .transpose()?;
        Ok(MaterializedGraphRequest {
            token_ids,
            prompt,
            current_turn_messages,
            uses_raw_messages: uses_raw_messages(node),
            tools,
            model: spec.model.clone(),
            additional_body,
            max_tokens: node.max_tokens,
            streaming: node.streaming,
        })
    }
}

fn uses_raw_messages(node: &LlmNode) -> bool {
    node.request
        .as_ref()
        .is_some_and(|request| request.uses_recorded_raw_messages())
}

fn raw_wire(
    store: &dyn SegmentStore,
    handle: aiperf_core::model::exchange::endpoint::Handle,
    label: &str,
) -> Result<Bytes, GraphRequestMaterializationError> {
    let node = store.required_node(handle)?;
    if node.kind() != ContentKind::Raw {
        return Err(GraphRequestMaterializationError(format!(
            "{label} handle {handle} must reference raw bytes"
        )));
    };
    Ok(store.shared(store.view(handle)?)?)
}

/// Build hostile static fixtures past the strict compiler, so reader-side
/// publication tests reach the boundary they exercise. No production path uses it.
#[cfg(test)]
pub(crate) fn archived_fixture_programs(
    groups: &[Vec<aiperf_core::segment_store::program::PromptItem>],
    store: &dyn SegmentStore,
) -> (Arc<ProgramArena>, Vec<ProgramId>) {
    use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem};
    let mut builder = ProgramBuilder::new();
    let ids = (0..groups.len())
        .map(|index| {
            builder
                .node(
                    None,
                    &[PromptItem::Splice(SpliceKey(index as u32))],
                    0,
                    0,
                    store,
                )
                .unwrap()
        })
        .collect();
    let mut wire = serde_json::to_value(builder.arena()).unwrap();
    for (index, items) in groups.iter().enumerate() {
        let bytes: u64 = items
            .iter()
            .map(|item| match item {
                PromptItem::Seg(view) => view.len() as u64,
                _ => panic!("hostile static fixture requires Seg items"),
            })
            .sum();
        let node = &mut wire["layers"][0]["nodes"][index];
        node["items"] = serde_json::to_value(items).unwrap();
        node["own"]["bytes"] = bytes.into();
        node["own"]["messages"] = (items.len() as u64).into();
    }
    (Arc::new(serde_json::from_value(wire).unwrap()), ids)
}

/// Collects one exact byte vector per emitted message for
/// `GraphPrompt::message_wires`; separators and framing are dropped.
/// View-resolution failures are retained and surface at `finish`.
struct MessageWireSink<'a> {
    store: &'a dyn SegmentStore,
    messages: Vec<Bytes>,
    current: Vec<u8>,
    started: bool,
    error: Option<SegmentError>,
}

impl<'a> MessageWireSink<'a> {
    fn new(store: &'a dyn SegmentStore) -> Self {
        Self {
            store,
            messages: Vec::new(),
            current: Vec::new(),
            started: false,
            error: None,
        }
    }

    fn finish(mut self) -> SegmentResult<Vec<Bytes>> {
        if let Some(error) = self.error {
            return Err(error);
        }
        if self.started {
            self.messages
                .push(Bytes::from(std::mem::take(&mut self.current)));
        }
        Ok(self.messages)
    }
}

impl BodySink for MessageWireSink<'_> {
    fn message(&mut self) {
        if self.started {
            self.messages
                .push(Bytes::from(std::mem::take(&mut self.current)));
        }
        self.started = true;
    }

    fn view(&mut self, view: aiperf_core::segment_store::program::ByteView) {
        match view.bytes(self.store) {
            Ok(bytes) => self.current.extend_from_slice(bytes),
            Err(error) => {
                if self.error.is_none() {
                    self.error = Some(error);
                }
            }
        }
    }

    fn owned(&mut self, bytes: &Bytes) {
        self.current.extend_from_slice(bytes);
    }

    fn inline(&mut self, bytes: &[u8]) {
        self.current.extend_from_slice(bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::exchange::wire::OpenAiChatMessage as Msg;
    use aiperf_core::model::graph::segment::intern_message;
    use aiperf_core::segment_store::LayeredSegmentBuilder;
    use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem};

    pub(super) fn prompt_graph(
        materializer: &SegmentItemsMaterializer,
        handles: &[aiperf_core::model::exchange::endpoint::Handle],
        splice: bool,
    ) -> (GraphRecord, LlmNode) {
        let mut builder = ProgramBuilder::default();
        let mut items = Vec::new();
        for (index, handle) in handles.iter().enumerate() {
            if splice && index == 1 {
                items.push(PromptItem::Splice(SpliceKey(0)));
            }
            items.push(PromptItem::Seg(
                (materializer.store.as_ref()).view(*handle).unwrap(),
            ));
        }
        let program = builder
            .node(None, &items, 0, 0, materializer.store.as_ref())
            .unwrap();
        let mut graph = GraphRecord {
            programs: builder.finish(),
            program_channels: Arc::new(if splice { vec!["pred".into()] } else { vec![] }),
            ..GraphRecord::default()
        };
        let mut node: LlmNode = serde_json::from_value(json!({"output":"o"})).unwrap();
        node.program = program;
        Arc::make_mut(&mut graph.nodes).insert("node".into(), node.clone().into());
        (graph, node)
    }
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use serde_json::{Value, json};

    #[test]
    fn token_native_materialization_preserves_ids_wire_and_provenance() {
        use aiperf_core::model::graph::model::{
            TOKEN_IDS_HANDLE_METADATA_KEY, TOKEN_IDS_PROVENANCE_METADATA_KEY,
        };
        let mut store = LayeredSegmentBuilder::new();
        let handle = store
            .intern_token_ids_with_wire([10, 20, 30], b"[ 10,20, 30 ]")
            .unwrap();
        let materializer = SegmentItemsMaterializer::new(Arc::new(store.freeze().unwrap()));
        let mut node: LlmNode = serde_json::from_value(json!({"output":"o"})).unwrap();
        node.metadata
            .insert(TOKEN_IDS_HANDLE_METADATA_KEY.into(), json!(handle.raw()));
        for (marker, length_only) in [("authored", false), ("length_only", true)] {
            node.metadata
                .insert(TOKEN_IDS_PROVENANCE_METADATA_KEY.into(), json!(marker));
            let request = materializer
                .materialize_request(&node, GraphPrompt::empty())
                .unwrap();
            let tokens = request.token_ids.unwrap();
            let again = materializer.token_ids(&node).unwrap().unwrap();
            assert_eq!(
                tokens.ids().unwrap().as_ptr(),
                again.ids().unwrap().as_ptr(),
                "re-firing must borrow the same stored ID array"
            );
            assert_eq!(tokens.ids().unwrap(), &[10, 20, 30]);
            assert_eq!(&*tokens.wire, b"[ 10,20, 30 ]");
            assert_eq!(tokens.is_length_only, length_only);
        }
        node.metadata.remove(TOKEN_IDS_PROVENANCE_METADATA_KEY);
        assert!(
            materializer
                .materialize_request(&node, GraphPrompt::empty())
                .unwrap_err()
                .to_string()
                .contains("token_ids_provenance")
        );
        node.metadata
            .insert(TOKEN_IDS_HANDLE_METADATA_KEY.into(), json!("not-a-handle"));
        assert!(materializer.token_ids(&node).is_err());
    }

    #[test]
    fn token_native_materialization_refuses_wrong_segment_kind() {
        use aiperf_core::model::graph::model::{
            TOKEN_IDS_HANDLE_METADATA_KEY, TOKEN_IDS_PROVENANCE_METADATA_KEY,
        };
        let mut store = LayeredSegmentBuilder::new();
        let handle = store.intern_raw(b"[10,20]").unwrap();
        let materializer = SegmentItemsMaterializer::new(Arc::new(store.freeze().unwrap()));
        let node: LlmNode = serde_json::from_value(json!({"output":"o", "metadata": {
            TOKEN_IDS_HANDLE_METADATA_KEY:handle.raw(), TOKEN_IDS_PROVENANCE_METADATA_KEY:"length_only"
        }})).unwrap();
        assert!(materializer.token_ids(&node).is_err());
    }

    #[test]
    fn current_turn_carrier_preserves_unknown_empty_and_exact_wires_separate_from_history() {
        let mut store = LayeredSegmentBuilder::new();
        let raw = store.intern_raw(Bytes::from_static(
            br#"[{"role":"user","content":"earlier A"},{ "role" : "user", "content" : "current B" }]"#,
        )).unwrap();
        let handles =
            aiperf_core::model::graph::segment::compile_message_array(&mut store, raw).unwrap();
        let materializer = SegmentItemsMaterializer::new(Arc::new(store.freeze().unwrap()));
        let (mut graph, mut node) = prompt_graph(&materializer, &handles, false);
        let mut programs = ProgramBuilder::default();
        let prefix = programs
            .node(
                None,
                &[PromptItem::Seg(
                    materializer.store.view(handles[0]).unwrap(),
                )],
                0,
                0,
                materializer.store.as_ref(),
            )
            .unwrap();
        node.program = programs
            .node(
                Some(prefix),
                &[PromptItem::Seg(
                    materializer.store.view(handles[1]).unwrap(),
                )],
                0,
                0,
                materializer.store.as_ref(),
            )
            .unwrap();
        graph.programs = programs.finish();
        Arc::make_mut(&mut graph.nodes).insert("node".into(), node.clone().into());
        for declared in [None, Some(vec![]), Some(vec![handles[1]])] {
            node.current_turn_messages = declared.clone();
            let prompt = materializer.build(&graph, &node, BTreeMap::new()).unwrap();
            let request = materializer.materialize_request(&node, prompt).unwrap();
            assert_eq!(request.current_turn_messages.is_some(), declared.is_some());
            if let Some(current) = request.current_turn_messages {
                if declared.as_ref().unwrap().is_empty() {
                    assert!(current.wires().is_empty());
                } else {
                    assert_eq!(
                        current.wires(),
                        [Bytes::from_static(
                            br#"{ "role" : "user", "content" : "current B" }"#
                        )]
                    );
                }
            }
            let history: Value =
                serde_json::from_slice(&request.prompt.message_array().unwrap()).unwrap();
            assert_eq!(history.as_array().unwrap().len(), 2);
            assert_eq!(history[0]["content"], "earlier A");
        }
        node.current_turn_messages = Some(vec![raw]);
        assert!(
            materializer
                .materialize_request(&node, GraphPrompt::empty())
                .unwrap_err()
                .to_string()
                .contains("compiled message")
        );
    }

    #[test]
    fn cold_static_prompt_rejects_dynamic_sources_before_materialization() {
        let mut store = LayeredSegmentBuilder::new();
        let first = store
            .intern_raw(Bytes::from_static(br#"{"role":"system","content":"S"}"#))
            .unwrap();
        let second = store
            .intern_raw(Bytes::from_static(br#"{"role":"user","content":"U"}"#))
            .unwrap();
        let materializer = SegmentItemsMaterializer::new(Arc::new(store.freeze().unwrap()));
        let (graph, node) = prompt_graph(&materializer, &[first, second], true);
        assert!(materializer.static_prompt(&graph, &node).unwrap().is_none());
        assert!(
            materializer.prepared.borrow().is_none(),
            "no invented channel snapshot is materialized"
        );
        let prompt = materializer.build(&graph, &node, BTreeMap::new()).unwrap();
        assert!(!prompt.is_static().unwrap());
        assert!(!GraphPrompt::empty().is_static().unwrap());
    }

    #[test]
    fn static_presentation_identity_binds_source_store_and_variant_not_readiness_gates() {
        let mut store = LayeredSegmentBuilder::new();
        let handle = store
            .intern_raw(Bytes::from_static(br#"{"role":"user","content":"U"}"#))
            .unwrap();
        let store = Arc::new(store.freeze().unwrap());
        let materializer = SegmentItemsMaterializer::new(store.clone());
        let (graph, mut node) = prompt_graph(&materializer, &[handle], false);
        node.inputs
            .push(aiperf_core::model::graph::model::ChannelRequirement {
                channel: "gate".into(),
                count: Default::default(),
            });
        let cold = materializer.static_prompt(&graph, &node).unwrap().unwrap();
        let mut inputs = ChannelSnapshot::new();
        inputs.insert(
            "gate".into(),
            Rc::new(ChanVal::encoded_messages(vec![(
                json!({"role":"assistant","content":"gate"}),
                Bytes::from_static(br#"{"role":"assistant","content":"gate"}"#),
            )])),
        );
        let hot = SegmentItemsMaterializer::new(store.clone())
            .build(&graph, &node, inputs)
            .unwrap();
        assert!(cold.is_static().unwrap());
        assert!(cold.same_static_presentation(&hot));
        let (foreign, foreign_node) = prompt_graph(&materializer, &[handle], false);
        assert!(
            !cold.same_static_presentation(
                &materializer
                    .static_prompt(&foreign, &foreign_node)
                    .unwrap()
                    .unwrap()
            )
        );
        let plain = GraphPromptVariant::prepare(&graph, store.as_ref(), None).unwrap();
        let marked =
            GraphPromptVariant::prepare(&graph, store.as_ref(), Some(("marker ", "user"))).unwrap();
        let mut cold_plain = cold.clone();
        let mut hot_plain = hot.clone();
        assert!(cold_plain.apply_variant(&plain).unwrap());
        assert!(hot_plain.apply_variant(&plain).unwrap());
        assert!(cold_plain.is_static().unwrap());
        assert!(cold_plain.same_static_presentation(&hot_plain));
        assert!(!cold.same_static_presentation(&cold_plain));
        let mut hot_marked = hot;
        assert!(hot_marked.apply_variant(&marked).unwrap());
        assert!(!cold_plain.same_static_presentation(&hot_marked));
        assert_ne!(
            cold_plain.message_array().unwrap(),
            hot_marked.message_array().unwrap()
        );
    }

    #[test]
    fn interleaves_static_segments_and_retained_dynamic_wire() {
        let tokenizer = TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::new();
        let system = intern_message(&mut store, &Msg::new("system", "S"), &tokenizer).unwrap();
        let user = intern_message(&mut store, &Msg::new("user", "again"), &tokenizer).unwrap();
        let materializer = SegmentItemsMaterializer::new(Arc::new(store.freeze().unwrap()));
        let (graph, node) = prompt_graph(&materializer, &[system, user], true);
        let reply = json!({"role":"assistant","content":"prior reply"});
        let reply_wire = Bytes::from_static(br#"{"role":"assistant","content":"prior reply"}"#);
        let mut inputs = BTreeMap::new();
        inputs.insert(
            "pred".to_string(),
            Rc::new(ChanVal::encoded_messages(vec![(reply, reply_wire.clone())])),
        );

        let prompt = materializer.build(&graph, &node, inputs).unwrap();
        assert_eq!(prompt.counts().unwrap().messages, 3);
        let array = prompt.message_array().unwrap();
        let messages: Vec<&serde_json::value::RawValue> = serde_json::from_slice(&array).unwrap();
        assert_eq!(messages[1].get().as_bytes(), reply_wire);
    }

    #[test]
    fn expands_raw_message_arrays_without_reencoding_the_objects() {
        let mut store = LayeredSegmentBuilder::new();
        let raw = store
            .intern_raw(Bytes::from_static(
                br#"[ { "role" : "system", "content" : "S" },{"role":"user","content":"U"}]"#,
            ))
            .unwrap();
        let compiled =
            aiperf_core::model::graph::segment::compile_message_array(&mut store, raw).unwrap();
        let materializer = SegmentItemsMaterializer::new(Arc::new(store.freeze().unwrap()));
        let (graph, node) = prompt_graph(&materializer, &compiled, false);

        let prompt = materializer.build(&graph, &node, BTreeMap::new()).unwrap();
        assert_eq!(prompt.counts().unwrap().messages, 2);
        assert_eq!(
            prompt.message_array().unwrap(),
            Bytes::from_static(
                br#"[{ "role" : "system", "content" : "S" },{"role":"user","content":"U"}]"#,
            )
        );
    }

    #[test]
    fn authored_graph_cannot_select_recorded_raw_message_rendering() {
        let tokenizer = TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::new();
        let message = intern_message(&mut store, &Msg::new("user", "U"), &tokenizer).unwrap();
        let materializer = SegmentItemsMaterializer::new(Arc::new(store.freeze().unwrap()));
        let (graph, mut node) = prompt_graph(&materializer, &[message], false);
        node.request = Some(
            serde_json::from_value(json!({
                "rendering": "RecordedRawMessages"
            }))
            .unwrap(),
        );
        node.metadata
            .insert("aiperf.raw_messages_rendering".into(), Value::Bool(true));

        let messages = materializer.build(&graph, &node, BTreeMap::new()).unwrap();
        let request = materializer.materialize_request(&node, messages).unwrap();

        assert!(!request.uses_raw_messages);
    }

    #[test]
    fn recorded_request_provenance_marks_parent_chained_segments_for_raw_rendering() {
        let tokenizer = TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::new();
        let message = intern_message(&mut store, &Msg::new("user", "U"), &tokenizer).unwrap();
        let materializer = SegmentItemsMaterializer::new(Arc::new(store.freeze().unwrap()));
        let (graph, mut node) = prompt_graph(&materializer, &[message], false);
        node.request =
            Some(aiperf_core::model::graph::model::LlmRequestSpec::raw_messages(None, None, None));

        let messages = materializer.build(&graph, &node, BTreeMap::new()).unwrap();
        let request = materializer.materialize_request(&node, messages).unwrap();

        assert!(request.uses_raw_messages);
    }

    #[test]
    fn uncompiled_message_variants_are_rejected_before_dispatch() {
        for item in [
            json!({"text": 0, "role": "system"}),
            json!({"raw_messages": 0}),
        ] {
            assert!(
                serde_json::from_value::<LlmNode>(json!({"output": "o", "items": [item]})).is_err()
            );
        }
    }

    /// The per-message accessor emits each message's exact authored bytes
    /// through the same program emission as the array — verbatim, in order,
    /// without the framing brackets — so raw-provenance fallback rendering
    /// never decodes them into a Value.
    #[test]
    fn message_wires_match_array_items_byte_exact() {
        let first = r#"{"z":1e2,"role":"user","content":"A","vendor":{"w":18446744073709551617}}"#;
        let second = r#"{"content":"B","role":"user","note":"A"}"#;
        let mut pool = LayeredSegmentBuilder::new();
        let handles: Vec<_> = [first, second]
            .iter()
            .map(|wire| {
                pool.intern_raw(Bytes::from_static(wire.as_bytes()))
                    .unwrap()
            })
            .collect();
        let materializer = SegmentItemsMaterializer::new(Arc::new(pool.freeze().unwrap()));
        let (graph, node) = prompt_graph(&materializer, &handles, false);
        let prompt = materializer.build(&graph, &node, BTreeMap::new()).unwrap();
        let wires = prompt.message_wires().unwrap();
        assert_eq!(wires.len(), 2);
        assert_eq!(wires[0].as_ref(), first.as_bytes());
        assert_eq!(wires[1].as_ref(), second.as_bytes());
        let array = prompt.message_array().unwrap();
        let expected = format!("[{first},{second}]");
        assert_eq!(array.as_ref(), expected.as_bytes());
    }

    /// The accessor resolves dynamic splices through the same program binding
    /// as the array, keeping each item's exact bytes and grouping.
    #[test]
    fn message_wires_resolve_splices_like_the_array() {
        let first = r#"{"role":"user","content":"A"}"#;
        let second = r#"{"role":"user","content":"B"}"#;
        let mut pool = LayeredSegmentBuilder::new();
        let handles: Vec<_> = [first, second]
            .iter()
            .map(|wire| {
                pool.intern_raw(Bytes::from_static(wire.as_bytes()))
                    .unwrap()
            })
            .collect();
        let materializer = SegmentItemsMaterializer::new(Arc::new(pool.freeze().unwrap()));
        let (graph, node) = prompt_graph(&materializer, &handles, true);
        let dynamic = Bytes::from_static(br#"{ "role" : "user", "content" : "dyn" }"#);
        let inputs = BTreeMap::from([(
            "pred".into(),
            Rc::new(ChanVal::encoded_messages(vec![(
                serde_json::json!({"role":"user","content":"dyn"}),
                dynamic.clone(),
            )])),
        )]);
        let prompt = materializer.build(&graph, &node, inputs).unwrap();
        let wires = prompt.message_wires().unwrap();
        assert_eq!(wires.len(), 3);
        assert_eq!(wires[0].as_ref(), first.as_bytes());
        assert_eq!(wires[1].as_ref(), dynamic.as_ref());
        assert_eq!(wires[2].as_ref(), second.as_bytes());
        let dynamic_text = std::str::from_utf8(&dynamic).unwrap();
        let array = prompt.message_array().unwrap();
        let expected = format!("[{first},{dynamic_text},{second}]");
        assert_eq!(array.as_ref(), expected.as_bytes());
    }

    /// Dynamic-first programs resolve the channel before static items, in
    /// emission order.
    #[test]
    fn message_wires_dynamic_first_matches_array() {
        let first = r#"{"role":"user","content":"A"}"#;
        let mut pool = LayeredSegmentBuilder::new();
        let handle = pool
            .intern_raw(Bytes::from_static(first.as_bytes()))
            .unwrap();
        let materializer = SegmentItemsMaterializer::new(Arc::new(pool.freeze().unwrap()));
        let mut builder = ProgramBuilder::default();
        let mut graph = GraphRecord {
            program_channels: Arc::new(vec!["pred".into()]),
            ..GraphRecord::default()
        };
        let mut node: LlmNode = serde_json::from_value(json!({"output": "o"})).unwrap();
        let program = builder
            .node(
                None,
                &[
                    PromptItem::Splice(SpliceKey(0)),
                    PromptItem::Seg(materializer.store.view(handle).unwrap()),
                ],
                0,
                0,
                materializer.store.as_ref(),
            )
            .unwrap();
        node.program = program;
        Arc::make_mut(&mut graph.nodes).insert("n".into(), node.clone().into());
        graph.programs = builder.finish();
        let dynamic = Bytes::from_static(br#"{ "role" : "user", "content" : "dyn" }"#);
        let inputs = BTreeMap::from([(
            "pred".into(),
            Rc::new(ChanVal::encoded_messages(vec![(
                serde_json::json!({"role":"user","content":"dyn"}),
                dynamic.clone(),
            )])),
        )]);
        let prompt = materializer.build(&graph, &node, inputs).unwrap();
        let wires = prompt.message_wires().unwrap();
        assert_eq!(wires.len(), 2);
        assert_eq!(wires[0].as_ref(), dynamic.as_ref());
        assert_eq!(wires[1].as_ref(), first.as_bytes());
        let dynamic_text = std::str::from_utf8(&dynamic).unwrap();
        let array = prompt.message_array().unwrap();
        let expected = format!("[{dynamic_text},{first}]");
        assert_eq!(array.as_ref(), expected.as_bytes());
    }

    /// The accessor carries the admitted variant: the marked item's content
    /// token is spliced, the sibling keeps its original bytes.
    #[test]
    fn message_wires_carry_the_marked_variant_per_item() {
        let first = r#"{"role":"user","content":"A"}"#;
        let second = r#"{ "role" : "user", "content" : "B" }"#;
        let mut pool = LayeredSegmentBuilder::new();
        let handles: Vec<_> = [first, second]
            .iter()
            .map(|wire| {
                pool.intern_raw(Bytes::from_static(wire.as_bytes()))
                    .unwrap()
            })
            .collect();
        let materializer = SegmentItemsMaterializer::new(Arc::new(pool.freeze().unwrap()));
        let (graph, node) = prompt_graph(&materializer, &handles, false);
        let mut prompt = materializer.build(&graph, &node, BTreeMap::new()).unwrap();
        let variant = variants::GraphPromptVariant::prepare(
            &graph,
            materializer.store.as_ref(),
            Some(("m:", "user")),
        )
        .unwrap();
        assert!(prompt.apply_variant(&variant).unwrap());
        let wires = prompt.message_wires().unwrap();
        assert_eq!(wires.len(), 2);
        assert_eq!(wires[0].as_ref(), br#"{"role":"user","content":"m:A"}"#);
        assert_eq!(wires[1].as_ref(), second.as_bytes());
        let array = prompt.message_array().unwrap();
        let expected = format!("[{},{second}]", r#"{"role":"user","content":"m:A"}"#);
        assert_eq!(array.as_ref(), expected.as_bytes());
    }

    /// A marked variant over a dynamic-first program: marker-once semantics
    /// mark the FIRST role-matching message — the dynamic channel item, in
    /// its canonical generated-channel presentation — while the static
    /// authored sibling keeps its original bytes; the array agrees
    /// item-for-item.
    #[test]
    fn message_wires_marked_dynamic_first_and_array_agreement() {
        let static_wire = r#"{"role":"user","content":"A"}"#;
        let mut pool = LayeredSegmentBuilder::new();
        let handle = pool
            .intern_raw(Bytes::from_static(static_wire.as_bytes()))
            .unwrap();
        let materializer = SegmentItemsMaterializer::new(Arc::new(pool.freeze().unwrap()));
        let mut builder = ProgramBuilder::default();
        let mut graph = GraphRecord {
            program_channels: Arc::new(vec!["pred".into()]),
            ..GraphRecord::default()
        };
        let mut node: LlmNode = serde_json::from_value(json!({"output": "o"})).unwrap();
        let program = builder
            .node(
                None,
                &[
                    PromptItem::Splice(SpliceKey(0)),
                    PromptItem::Seg(materializer.store.view(handle).unwrap()),
                ],
                0,
                0,
                materializer.store.as_ref(),
            )
            .unwrap();
        node.program = program;
        Arc::make_mut(&mut graph.nodes).insert("n".into(), node.clone().into());
        graph.programs = builder.finish();
        let dynamic = Bytes::from_static(br#"{ "role" : "user", "content" : "dyn" }"#);
        let inputs = BTreeMap::from([(
            "pred".into(),
            Rc::new(ChanVal::encoded_messages(vec![(
                serde_json::json!({"role":"user","content":"dyn"}),
                dynamic.clone(),
            )])),
        )]);
        let mut prompt = materializer.build(&graph, &node, inputs).unwrap();
        let variant = variants::GraphPromptVariant::prepare(
            &graph,
            materializer.store.as_ref(),
            Some(("m:", "user")),
        )
        .unwrap();
        assert!(prompt.apply_variant(&variant).unwrap());
        let wires = prompt.message_wires().unwrap();
        assert_eq!(wires.len(), 2);
        // Marker-once semantics: the FIRST role-matching message (the dynamic
        // channel item) carries the marker in its canonical channel form;
        // the static sibling keeps its original authored bytes.
        assert_eq!(wires[0].as_ref(), br#"{"role":"user","content":"m:dyn"}"#);
        assert_eq!(wires[1].as_ref(), static_wire.as_bytes());
        let array = prompt.message_array().unwrap();
        let expected = format!(
            "[{},{}]",
            r#"{"role":"user","content":"m:dyn"}"#, static_wire
        );
        assert_eq!(array.as_ref(), expected.as_bytes());
    }

    /// A Patched item with no holes emits as one message with its exact
    /// authored bytes through the accessor.
    #[test]
    fn message_wires_group_patched_items_as_one_message() {
        let wire_text = r#"{"role":"tool","tool_call_id":"authored","content":"result"}"#;
        let mut pool = LayeredSegmentBuilder::new();
        let handle = pool
            .intern_raw(Bytes::from_static(wire_text.as_bytes()))
            .unwrap();
        let materializer = SegmentItemsMaterializer::new(Arc::new(pool.freeze().unwrap()));
        let mut builder = ProgramBuilder::default();
        let mut graph = GraphRecord {
            // A Patched item's channel binding must be declared even with no
            // holes to fill: the validator resolves SpliceKey(0) by name.
            program_channels: Arc::new(vec!["pred".into()]),
            ..GraphRecord::default()
        };
        let mut node: LlmNode = serde_json::from_value(json!({"output": "o"})).unwrap();
        let program = builder
            .node(
                None,
                &[PromptItem::Patched {
                    wire: materializer.store.view(handle).unwrap(),
                    holes: Box::default(),
                    from: SpliceKey(0),
                }],
                0,
                0,
                materializer.store.as_ref(),
            )
            .unwrap();
        node.program = program;
        Arc::make_mut(&mut graph.nodes).insert("n".into(), node.clone().into());
        graph.programs = builder.finish();
        let prompt = materializer.build(&graph, &node, BTreeMap::new()).unwrap();
        let wires = prompt.message_wires().unwrap();
        assert_eq!(wires.len(), 1);
        assert_eq!(wires[0].as_ref(), wire_text.as_bytes());
        let array = prompt.message_array().unwrap();
        assert_eq!(array.as_ref(), format!("[{wire_text}]").as_bytes());
    }
}
