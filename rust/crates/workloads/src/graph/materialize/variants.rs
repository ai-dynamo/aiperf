// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Admission-time exact-wire message program variants for structure-free replay.
//! Plain programs reference the authored slices verbatim; the marked program
//! splices the marker into only the effective content token of the original bytes.

use super::*;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::{ByteView, ProgramBuilder, PromptItem};
use serde_json::Value;
use std::sync::Arc;
use std::sync::Weak;

use super::variant_binding::{
    MarkedChannel, VariantBinding, canonical_error, channel_forms, record_occurrences,
    record_variant_catalog,
};
use crate::graph::encoded_message_forms::EncodedMessageForms;

#[derive(Clone, Copy)]
enum BindingItem {
    Static { matches_role: bool },
    Splice(SpliceKey),
}

struct LoweredProgram {
    plain: ProgramId,
    marked: ProgramId,
    has_static_role: bool,
    prefix: ProgramId,
    items: Vec<BindingItem>,
}

struct MarkedCache {
    source: Weak<EncodedMessageForms>,
    channel: Rc<MarkedChannel>,
}

/// Prefix-shared exact-wire programs with immutable, occurrence-specific binding.
/// Original channel bytes remain available through the unmodified source prompt.
pub struct GraphPromptVariant {
    source: Arc<ProgramArena>,
    names: Arc<Vec<String>>,
    catalog: Rc<PromptCatalog>,
    marked_catalog: Rc<PromptCatalog>,
    programs: HashMap<ProgramId, Result<LoweredProgram, String>>,
    occurrences: Rc<Vec<SpliceKey>>,
    marker: Option<(String, String)>,
    admission_error: Option<String>,
    chain: RefCell<Vec<ProgramId>>,
    marked_channels: RefCell<HashMap<SpliceKey, MarkedCache>>,
}

impl GraphPromptVariant {
    /// Prepare per-stage variants at admission and retain failures per
    /// selected root. Static wires keep their authored bytes (only the marked
    /// message's content token is edited); dynamic messages use publication
    /// sidecars, never a whole-prompt Value tree.
    pub fn prepare(
        graph: &GraphRecord,
        store: &dyn SegmentStore,
        marker: Option<(&str, &str)>,
    ) -> SegmentResult<Self> {
        let mut pool = LayeredSegmentBuilder::new();
        let mut plain = ProgramBuilder::new();
        let mut marked = ProgramBuilder::new();
        let mut order = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for node in graph.nodes.values().filter_map(|node| node.as_llm()) {
            let mut chain = Vec::new();
            let mut next = Some(node.program);
            while let Some(id) = next {
                if id == ProgramId::EMPTY || !seen.insert(id) {
                    break;
                }
                chain.push(id);
                next = graph.programs.node(id).ok().and_then(|node| node.prefix);
            }
            order.extend(chain.into_iter().rev());
        }
        let mut programs =
            HashMap::<ProgramId, Result<LoweredProgram, String>>::with_capacity(order.len() + 1);
        programs.insert(
            ProgramId::EMPTY,
            Ok(LoweredProgram {
                plain: ProgramId::EMPTY,
                marked: ProgramId::EMPTY,
                has_static_role: false,
                prefix: ProgramId::EMPTY,
                items: Vec::new(),
            }),
        );
        let mut occurrences = Vec::new();
        let mut wires = HashMap::<ByteView, (ByteView, ByteView, bool)>::new();
        for id in &order {
            let lower = (|| -> SegmentResult<LoweredProgram> {
                let node = graph.programs.node(*id)?;
                let prefix = node.prefix.unwrap_or_default();
                let parent = programs
                    .get(&prefix)
                    .ok_or_else(|| {
                        SegmentError::Validation("graph variant prefix was not admitted".into())
                    })?
                    .as_ref()
                    .map_err(|error| SegmentError::Validation(error.clone()))?;
                let mut has_static_role = parent.has_static_role;
                let mut plain_items = Vec::new();
                let mut marked_items = Vec::new();
                let mut items = Vec::new();
                for item in graph.programs.own_items(*id)? {
                    let view = match item {
                        PromptItem::Splice(source) => {
                            if graph.program_channels.get(source.0 as usize).is_none() {
                                return Err(SegmentError::Validation(
                                    "unknown graph prompt channel key".into(),
                                ));
                            }
                            let occurrence =
                                SpliceKey(u32::try_from(occurrences.len()).map_err(|_| {
                                    SegmentError::Validation(
                                        "too many graph prompt splice occurrences".into(),
                                    )
                                })?);
                            occurrences.push(*source);
                            plain_items.push(PromptItem::Splice(occurrence));
                            marked_items.push(PromptItem::Splice(occurrence));
                            items.push(BindingItem::Splice(occurrence));
                            continue;
                        }
                        PromptItem::Seg(view) => *view,
                        PromptItem::Patched { wire, holes, .. } if holes.is_empty() => *wire,
                        PromptItem::Patched { .. } => {
                            // Graph channels supply no hole values. Preserve the
                            // source interpreter's selected-program error.
                            return Err(SegmentError::Validation(
                                "missing live tool-call replacement".into(),
                            ));
                        }
                        _ => {
                            return Err(SegmentError::Validation(
                                "graph prompt normalization requires JSON messages".into(),
                            ));
                        }
                    };
                    let (plain_wire, with_marker, matches_role) = if let Some(entry) =
                        wires.get(&view)
                    {
                        *entry
                    } else {
                        // Decode once for role/marker inspection only. The
                        // dispatched wires keep the authored bytes: the plain
                        // program carries the original slice, and the marked
                        // program edits only the marked message's content token
                        // (mark_message_preserving_wires) — no `Value`
                        // re-encode, so escape spellings, key/array order and
                        // noncanonical or out-of-range numeric lexemes survive.
                        let value: Value = serde_json::from_slice(view.bytes(store)?)
                            .map_err(|error| SegmentError::Validation(error.to_string()))?;
                        let plain_wire = intern_exact(&mut pool, view.bytes(store)?)?;
                        let matches_role = marker.is_some_and(|(_, role)| {
                            value.get("role").and_then(Value::as_str) == Some(role)
                        });
                        let with_marker = if let Some((text, _)) = marker.filter(|_| matches_role) {
                            mark_message_preserving_wires(
                                &mut pool,
                                view.bytes(store)?,
                                &value,
                                text,
                            )?
                        } else {
                            plain_wire
                        };
                        let entry = (plain_wire, with_marker, matches_role);
                        wires.insert(view, entry);
                        entry
                    };
                    plain_items.push(PromptItem::Seg(plain_wire));
                    marked_items.push(PromptItem::Seg(if !has_static_role {
                        with_marker
                    } else {
                        plain_wire
                    }));
                    items.push(BindingItem::Static { matches_role });
                    has_static_role |= matches_role;
                }
                let prefix_counts = graph.programs.node(prefix)?.counts;
                let tokens = node.counts.tokens - prefix_counts.tokens;
                let images = node.counts.images - prefix_counts.images;
                Ok(LoweredProgram {
                    plain: plain.node(
                        (parent.plain != ProgramId::EMPTY).then_some(parent.plain),
                        &plain_items,
                        tokens,
                        images,
                        &pool,
                    )?,
                    marked: marked.node(
                        (parent.marked != ProgramId::EMPTY).then_some(parent.marked),
                        &marked_items,
                        tokens,
                        images,
                        &pool,
                    )?,
                    has_static_role,
                    prefix,
                    items,
                })
            })();
            programs.insert(
                *id,
                lower.map_err(|error| match error {
                    SegmentError::Validation(message) => message,
                    error => error.to_string(),
                }),
            );
        }
        let store: Arc<dyn SegmentStore> = Arc::new(pool.freeze()?);
        let catalog = lowered_catalog(
            plain.finish(),
            graph.program_channels.clone(),
            store.clone(),
        );
        let marked_catalog =
            lowered_catalog(marked.finish(), graph.program_channels.clone(), store);
        Ok(Self {
            source: graph.programs.clone(),
            names: graph.program_channels.clone(),
            catalog,
            marked_catalog,
            programs,
            occurrences: Rc::new(occurrences),
            marker: marker.map(|(text, role)| (text.into(), role.into())),
            admission_error: None,
            chain: RefCell::new(Vec::with_capacity(order.len())),
            marked_channels: RefCell::new(HashMap::new()),
        })
    }

    /// Retain a failed admission under its exact source identity. Dispatch of
    /// another catalog is unaffected; selecting this catalog reports the error.
    pub fn admission_failure(graph: &GraphRecord, error: &SegmentError) -> Self {
        let store: Arc<dyn SegmentStore> =
            Arc::new(aiperf_core::segment_store::LayeredSegmentStore::default());
        let catalog = lowered_catalog(
            Arc::new(ProgramArena::default()),
            graph.program_channels.clone(),
            store,
        );
        Self {
            source: graph.programs.clone(),
            names: graph.program_channels.clone(),
            catalog: catalog.clone(),
            marked_catalog: catalog,
            programs: HashMap::new(),
            occurrences: Rc::new(Vec::new()),
            marker: None,
            admission_error: Some(error.to_string()),
            chain: RefCell::new(Vec::new()),
            marked_channels: RefCell::new(HashMap::new()),
        }
    }

    fn program(&self, id: ProgramId) -> SegmentResult<&LoweredProgram> {
        if let Some(error) = &self.admission_error {
            return Err(SegmentError::Validation(error.clone()));
        }
        self.programs
            .get(&id)
            .ok_or_else(|| {
                SegmentError::Validation("graph prompt normalization root was not admitted".into())
            })?
            .as_ref()
            .map_err(|error| SegmentError::Validation(error.clone()))
    }

    fn binding(
        &self,
        id: ProgramId,
        inputs: &ChannelSnapshot,
    ) -> SegmentResult<(bool, VariantBinding)> {
        self.marked_channels
            .borrow_mut()
            .retain(|_, entry| entry.source.strong_count() != 0);
        let mut chain = self.chain.borrow_mut();
        chain.clear();
        let mut next = id;
        while next != ProgramId::EMPTY {
            chain.push(next);
            next = self.program(next)?.prefix;
        }
        let mut selected = None;
        let mut raw_slots = 0u64;
        let mut has_empty_fragment = false;
        for id in chain.iter().rev() {
            for item in &self.program(*id)?.items {
                let slots = match *item {
                    BindingItem::Static { matches_role } => {
                        if matches_role && selected.is_none() {
                            selected = Some(None);
                        }
                        1
                    }
                    BindingItem::Splice(occurrence) => {
                        let source = self.occurrences[occurrence.0 as usize];
                        let Some(forms) = channel_forms(inputs, &self.names, source)? else {
                            continue;
                        };
                        let canonical = forms.canonical().map_err(canonical_error)?;
                        has_empty_fragment |=
                            canonical.wires().is_empty() && !forms.entries().is_empty();
                        if let Some((_, role)) = &self.marker
                            && canonical.first_role(role).is_some()
                            && selected.is_none()
                        {
                            selected = Some(Some((occurrence, forms)));
                        }
                        forms.entries().len() as u64
                    }
                };
                raw_slots = raw_slots.checked_add(slots).ok_or_else(|| {
                    SegmentError::Validation("graph prompt fragment count overflow".into())
                })?;
            }
        }
        // A single whitespace-only fragment frames as []; beside any other
        // emitted slot its original comma placement makes the array invalid.
        if has_empty_fragment && raw_slots != 1 {
            return Err(SegmentError::Validation(
                "invalid graph prompt message array: empty fragment between messages".into(),
            ));
        }
        let marks_static = matches!(selected, Some(None));
        let marked = if let Some(Some((occurrence, forms))) = selected {
            let (text, role) = self.marker.as_ref().ok_or_else(|| {
                SegmentError::Validation("graph prompt marker selection has no marker".into())
            })?;
            let mut cache = self.marked_channels.borrow_mut();
            // One cache slot per admitted source channel, not per earlier
            // publication. In-flight prompts retain replaced marked owners.
            let key = self.occurrences[occurrence.0 as usize];
            let channel = if let Some(entry) = cache
                .get(&key)
                .filter(|entry| entry.source.as_ptr() == Arc::as_ptr(forms))
            {
                entry.channel.clone()
            } else {
                let channel = Rc::new(MarkedChannel::new(
                    forms.canonical().map_err(canonical_error)?,
                    text,
                    role,
                )?);
                cache.insert(
                    key,
                    MarkedCache {
                        source: Arc::downgrade(forms),
                        channel: channel.clone(),
                    },
                );
                channel
            };
            Some((occurrence, channel))
        } else {
            None
        };
        Ok((
            marks_static,
            VariantBinding {
                occurrences: self.occurrences.clone(),
                marked,
                publication: None,
            },
        ))
    }

    /// Count fresh lowered state without charging the root's source arena or names.
    pub fn record_worker_scope_memory(&self, tracker: &mut MemoryTracker) {
        tracker.unknown("graph.variant.source_root_owned");
        tracker.unknown("graph.variant.channel_names_root_owned");
        self.record_owned_memory(tracker);
        record_variant_catalog(&self.catalog, tracker);
        record_variant_catalog(&self.marked_catalog, tracker);
    }

    fn record_owned_memory(&self, tracker: &mut MemoryTracker) {
        tracker.hash_map("graph.variant.program_map", &self.programs);
        if let Some(error) = &self.admission_error {
            tracker.string("graph.variant.admission_error", error);
        }
        for program in self.programs.values() {
            match program {
                Ok(program) => tracker.vector("graph.variant.binding_items", &program.items),
                Err(error) => tracker.string("graph.variant.program_error", error),
            }
        }
        tracker.vector("graph.variant.binding_cursor", &self.chain.borrow());
        record_occurrences(&self.occurrences, tracker);
        if let Some((text, role)) = &self.marker {
            tracker.string("graph.variant.marker", text);
            tracker.string("graph.variant.role", role);
        }
        let cache = self.marked_channels.borrow();
        tracker.hash_map("graph.variant.marked_cache", &cache);
        for entry in cache.values() {
            MarkedChannel::record_owner(&entry.channel, tracker);
        }
    }
}

fn lowered_catalog(
    programs: Arc<ProgramArena>,
    names: Arc<Vec<String>>,
    store: Arc<dyn SegmentStore>,
) -> Rc<PromptCatalog> {
    let mut cursor = ProgramCursor::default();
    cursor.prepare(&programs);
    Rc::new(PromptCatalog {
        programs,
        names,
        pin: StorePin::new(store.clone()),
        store,
        cursor: Rc::new(RefCell::new(cursor)),
        fragment_programs: None,
    })
}

impl MemoryFootprintSource for GraphPromptVariant {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        if tracker.enter_shared(&self.source) {
            tracker.inline_value("graph.variant.source_owner", self.source.as_ref());
            self.source.record_memory(tracker);
        }
        self.record_owned_memory(tracker);
        record_catalog(&self.catalog, tracker);
        record_catalog(&self.marked_catalog, tracker);
    }
}

impl GraphPrompt {
    /// Bind only to the exact source arena and channel-name table.
    /// A selected invalid wire is an error, not permission to reparse the prompt.
    pub fn apply_variant(
        &mut self,
        variant: &GraphPromptVariant,
    ) -> Result<bool, GraphRequestMaterializationError> {
        let Some(catalog) = self.catalog.as_ref() else {
            return Ok(false);
        };
        if !Arc::ptr_eq(&catalog.programs, &variant.source)
            || !Arc::ptr_eq(&catalog.names, &variant.names)
        {
            return Ok(false);
        }
        if let Some(error) = &variant.admission_error {
            return Err(GraphRequestMaterializationError(error.clone()));
        }
        if let Some(publication) = &self.publication {
            if !publication.matches(catalog, self.program) {
                return Err(GraphRequestMaterializationError(
                    "graph prompt publication has a foreign snapshot identity".into(),
                ));
            }
            let canonical = publication.canonical()?;
            let (published_catalog, program) = publication.lowered()?;
            let marked = variant
                .marker
                .as_ref()
                .map(|(text, role)| {
                    MarkedChannel::new(canonical, text, role)
                        .map(|channel| (SpliceKey(0), Rc::new(channel)))
                })
                .transpose()?;
            self.variant = Some(VariantBinding {
                occurrences: variant.occurrences.clone(),
                marked,
                publication: Some(publication.clone()),
            });
            self.catalog = Some(published_catalog.clone());
            self.program = program;
            self.is_published = true;
            return Ok(true);
        }
        // A shared arena can back several independently admitted graph roots.
        // An absent root belongs to another catalog; a retained root error still
        // fails below rather than authorizing structural normalization.
        if !variant.programs.contains_key(&self.program) {
            return Ok(false);
        }
        let program = variant.program(self.program)?;
        let empty = ChannelSnapshot::new();
        let inputs = self.inputs.as_deref().unwrap_or(&empty);
        let (marks_static, binding) = variant.binding(self.program, inputs)?;
        self.catalog = Some(if marks_static {
            variant.marked_catalog.clone()
        } else {
            variant.catalog.clone()
        });
        self.program = if marks_static {
            program.marked
        } else {
            program.plain
        };
        self.variant = Some(binding);
        self.is_published = true;
        Ok(true)
    }
}

/// Intern one already-validated message's ORIGINAL bytes: content-addressed
/// interning preserves the authored slice verbatim (escape spellings,
/// key/array order, and noncanonical or out-of-range numeric lexemes all
/// survive) — no decode/re-encode normalization.
fn intern_exact(pool: &mut LayeredSegmentBuilder, bytes: &[u8]) -> SegmentResult<ByteView> {
    let handle = pool.intern_raw(bytes)?;
    (pool).view(handle)
}

/// Locate the EFFECTIVE (last-wins, matching `Value` duplicate semantics)
/// `content` member's value span inside the original message bytes. The
/// visitor delegates all tokenization to serde_json's parser — no separate
/// scanner; each member value is borrowed as a `RawValue` whose text points
/// into the original buffer, so its span is plain pointer arithmetic. Keys
/// compare decoded (escaped key spellings match `content` as they do in a
/// `Value` map); every byte outside the returned span is left untouched by
/// the caller, including duplicate members, escaped key spellings, and
/// whitespace.
struct ContentSpan {
    start: usize,
    end: usize,
}

struct ContentSpanVisitor;

impl<'de> serde::de::Visitor<'de> for ContentSpanVisitor {
    type Value = Option<ContentSpan>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("a JSON object")
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut span = None;
        while let Some(key) = map.next_key::<String>()? {
            let raw = map.next_value::<&'de serde_json::value::RawValue>()?;
            if key == "content" {
                let start = raw.get().as_ptr() as usize;
                span = Some(ContentSpan {
                    start,
                    end: start + raw.get().len(),
                });
            }
        }
        Ok(span)
    }
}

fn content_value_span(bytes: &[u8]) -> SegmentResult<Option<ContentSpan>> {
    use serde::Deserializer as _;
    let base = bytes.as_ptr() as usize;
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    deserializer
        .deserialize_map(ContentSpanVisitor)
        .map(|span| {
            span.map(|span| ContentSpan {
                start: span.start - base,
                end: span.end - base,
            })
        })
        .map_err(|error| SegmentError::Validation(error.to_string()))
}

/// Quote a marker for insertion into a JSON string or string field.
/// The quotes are stripped for splicing.
fn quote_json_string(text: &str) -> String {
    // `Value`'s `Display` is its compact JSON serialization, which for a
    // string is the quoted, escaped literal.
    Value::String(text.to_owned()).to_string()
}

/// Splice `insert` into the original message bytes at `at` and intern the
/// result: a temporary splice buffer is constructed and interned (the store
/// retains its own packed copy).
fn splice_intern(
    pool: &mut LayeredSegmentBuilder,
    bytes: &[u8],
    at: usize,
    insert: &str,
) -> SegmentResult<ByteView> {
    let mut out = Vec::with_capacity(bytes.len() + insert.len());
    out.extend_from_slice(&bytes[..at]);
    out.extend_from_slice(insert.as_bytes());
    out.extend_from_slice(&bytes[at..]);
    let handle = pool.intern_raw(&out)?;
    (pool).view(handle)
}

/// Mark one already-validated message by splicing the marker into the
/// EFFECTIVE content token of the ORIGINAL bytes — a content-token-only
/// edit: every other key (including duplicates and escaped spellings),
/// whitespace, and value byte survives verbatim; a message whose content is
/// absent, non-markable, or already marked keeps its original bytes
/// byte-identical. Marker selection and idempotency mirror
/// `prepend_marker`'s decoded-content checks.
fn mark_message_preserving_wires(
    pool: &mut LayeredSegmentBuilder,
    bytes: &[u8],
    value: &Value,
    marker: &str,
) -> SegmentResult<ByteView> {
    if !value.is_object() {
        return intern_exact(pool, bytes);
    }
    let Some(span) = content_value_span(bytes)? else {
        return intern_exact(pool, bytes);
    };
    match value.get("content") {
        Some(Value::String(text)) => {
            if text.starts_with(marker) {
                return intern_exact(pool, bytes);
            }
            debug_assert_eq!(
                bytes[span.start], b'"',
                "content span starts at the string token"
            );
            let quoted = quote_json_string(marker);
            splice_intern(pool, bytes, span.start + 1, &quoted[1..quoted.len() - 1])
        }
        Some(Value::Array(parts)) => {
            let part_value = serde_json::json!({"type": "text", "text": marker.trim_end()});
            if parts.first() == Some(&part_value) {
                return intern_exact(pool, bytes);
            }
            debug_assert_eq!(
                bytes[span.start], b'[',
                "content span starts at the array token"
            );
            let part = format!(
                "{{\"type\":\"text\",\"text\":{}}}",
                quote_json_string(marker.trim_end())
            );
            let non_empty = bytes[span.start + 1..span.end]
                .iter()
                .any(|byte| !byte.is_ascii_whitespace() && *byte != b']');
            let insertion = if non_empty { format!("{part},") } else { part };
            splice_intern(pool, bytes, span.start + 1, &insertion)
        }
        _ => intern_exact(pool, bytes),
    }
}

/// Intern a JSON value's compact re-encode. Test-only: production variant
/// preparation keeps authored wire bytes (see `intern_exact`).
#[cfg(test)]
fn intern_value(pool: &mut LayeredSegmentBuilder, value: &Value) -> SegmentResult<ByteView> {
    let bytes =
        serde_json::to_vec(value).map_err(|error| SegmentError::Validation(error.to_string()))?;
    let handle = pool.intern_raw(Bytes::from(bytes))?;
    (pool).view(handle)
}

/// Value-domain marker insertion retained for test reference oracles only;
/// production variant preparation splices the original bytes instead
/// (`mark_message_preserving_wires`).
#[cfg(test)]
pub(super) fn prepend_marker(value: &mut Value, marker: &str) {
    match value.get_mut("content") {
        Some(Value::String(content)) if !content.starts_with(marker) => {
            content.insert_str(0, marker);
        }
        Some(Value::Array(parts)) => {
            let part = serde_json::json!({"type": "text", "text": marker.trim_end()});
            if parts.first() != Some(&part) {
                parts.insert(0, part);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::materialize::tests::prompt_graph;

    #[test]
    fn variants_match_value_reference_and_keep_prefix_storage_linear() {
        for content in [
            serde_json::json!("hello"),
            serde_json::json!("marker\nhello"),
            serde_json::json!([{"type":"text","text":"hello"}]),
            serde_json::json!([{"type":"text","text":"marker"}]),
            Value::Null,
        ] {
            let mut pool = LayeredSegmentBuilder::new();
            let first = serde_json::json!({"role":"user","content":content});
            let second = serde_json::json!({"role":"user","content":"second"});
            let handles: Vec<_> = [&first, &second]
                .into_iter()
                .map(|value| {
                    pool.intern_raw(Bytes::from(serde_json::to_string(value).unwrap()))
                        .unwrap()
                })
                .collect();
            let materializer = SegmentItemsMaterializer::new(Arc::new(pool.freeze().unwrap()));
            let (graph, node) = prompt_graph(&materializer, &handles, false);
            let mut prompt = materializer
                .build(&graph, &node, Default::default())
                .unwrap();
            let mut expected = vec![first, second];
            prepend_marker(&mut expected[0], "marker\n");
            let variant = GraphPromptVariant::prepare(
                &graph,
                materializer.store.as_ref(),
                Some(("marker\n", "user")),
            )
            .unwrap();
            assert!(prompt.apply_variant(&variant).unwrap());
            // Compact authored wires stay byte-identical through the variant:
            // the reference re-encode of the same canonical bytes is exact.
            assert_eq!(
                prompt.message_array().unwrap().as_ref(),
                serde_json::to_vec(&expected).unwrap()
            );
            assert_eq!(variant.catalog.programs.item_count(), 2);
            // A prompt captured before later admission retains its own catalog.
            materializer.prepare_graph(&GraphRecord::default());
            assert_eq!(
                prompt.message_array().unwrap().as_ref(),
                serde_json::to_vec(&expected).unwrap()
            );
        }
    }

    /// Build a single-node prompt graph over exact authored message wires.
    fn exact_wire_fixture(
        wires: &[&'static str],
    ) -> (
        SegmentItemsMaterializer,
        GraphRecord,
        crate::graph::materialize::GraphPrompt,
    ) {
        let mut pool = LayeredSegmentBuilder::new();
        let handles: Vec<_> = wires
            .iter()
            .map(|wire| {
                pool.intern_raw(Bytes::from_static(wire.as_bytes()))
                    .unwrap()
            })
            .collect();
        let materializer = SegmentItemsMaterializer::new(Arc::new(pool.freeze().unwrap()));
        let (graph, node) = prompt_graph(&materializer, &handles, false);
        let prompt = materializer
            .build(&graph, &node, Default::default())
            .unwrap();
        (materializer, graph, prompt)
    }

    /// Exact-wire contract: with no role match, both programs carry the
    /// authored message slices byte-for-byte — noncanonical numeric
    /// spellings, out-of-range integer lexemes, and authored key order all
    /// survive.
    #[test]
    fn variants_preserve_authored_wire_bytes_verbatim() {
        let first = r#"{"z":1e2,"role":"user","content":"A","vendor":{"w":18446744073709551617}}"#;
        let second = r#"{"content":"B","role":"user","note":"A"}"#;
        let (materializer, graph, mut prompt) = exact_wire_fixture(&[first, second]);
        let variant = GraphPromptVariant::prepare(
            &graph,
            materializer.store.as_ref(),
            Some(("m:", "system")),
        )
        .unwrap();
        assert!(prompt.apply_variant(&variant).unwrap());
        let expected = format!("[{first},{second}]");
        assert_eq!(
            prompt.message_array().unwrap().as_ref(),
            expected.as_bytes()
        );
    }

    /// The marked program edits only the marked message's content token:
    /// sibling messages keep their authored bytes, and the marked message
    /// keeps its original VALUE lexemes (wide integers, noncanonical
    /// spellings) under the content-token-only original-byte contract.
    #[test]
    fn marked_variant_edits_only_the_content_token() {
        let first = r#"{"role":"user","content":"A","vendor":{"w":18446744073709551617,"z":1e2}}"#;
        let second = r#"{"content":"B","role":"user","note":"A"}"#;
        let (materializer, graph, mut prompt) = exact_wire_fixture(&[first, second]);
        let variant = GraphPromptVariant::prepare(
            &graph,
            materializer.store.as_ref(),
            Some(("mark:", "user")),
        )
        .unwrap();
        assert!(prompt.apply_variant(&variant).unwrap());
        // Authored key order and value lexemes survive; only the content
        // token of the first role-matching message gains the marker.
        let expected = format!(
            "[{},{}]",
            r#"{"role":"user","content":"mark:A","vendor":{"w":18446744073709551617,"z":1e2}}"#,
            second
        );
        assert_eq!(
            prompt.message_array().unwrap().as_ref(),
            expected.as_bytes()
        );
    }

    /// Marker application across content forms under the content-token-only
    /// byte-splice contract: one case per single-message fixture so each is
    /// the first role match. The marker part keeps its construction order
    /// ("type" before "text", per `prepend_marker`) and the marker text keeps
    /// non-whitespace characters; duplicate keys are all retained with only
    /// the EFFECTIVE (last) content value spliced; escaped key spellings stay
    /// verbatim; escaped content spellings survive outside the insertion.
    #[test]
    fn marked_variant_content_forms_and_current_key_semantics() {
        let cases: [(&str, &str); 10] = [
            // Array content: part inserted first; original part bytes kept.
            (
                r#"{"role":"user","content":[{"type":"text","text":"hi"}],"keep":1e2}"#,
                r#"{"role":"user","content":[{"type":"text","text":"mark:"},{"type":"text","text":"hi"}],"keep":1e2}"#,
            ),
            // Empty array content: no comma.
            (
                r#"{"role":"user","content":[]}"#,
                r#"{"role":"user","content":[{"type":"text","text":"mark:"}]}"#,
            ),
            // Already marked: byte-identical original (idempotent no-op).
            (
                r#"{"content":"mark:hi","role":"user"}"#,
                r#"{"content":"mark:hi","role":"user"}"#,
            ),
            // Duplicate content keys: both retained; only the effective
            // (last) value is spliced.
            (
                r#"{"role":"user","content":"x","content":"y"}"#,
                r#"{"role":"user","content":"x","content":"mark:y"}"#,
            ),
            // Escaped key spelling retained verbatim; the value is spliced.
            (
                "{\"rol\\u0065\":\"user\",\"content\":\"x\"}",
                "{\"rol\\u0065\":\"user\",\"content\":\"mark:x\"}",
            ),
            // Pre-existing value escapes survive outside the insertion.
            (
                "{\"role\":\"user\",\"content\":\"\\u0041bc\"}",
                "{\"role\":\"user\",\"content\":\"mark:\\u0041bc\"}",
            ),
            // Pretty outer whitespace is preserved around the splice.
            (
                "{ \"role\" : \"user\", \"content\" : \"x\" }",
                "{ \"role\" : \"user\", \"content\" : \"mark:x\" }",
            ),
            // Escaped CONTENT key spelling: the effective content token is
            // still located (decoded key match) and only its value spliced.
            (
                "{\"role\":\"user\",\"con\\u0074ent\":\"x\"}",
                "{\"role\":\"user\",\"con\\u0074ent\":\"mark:x\"}",
            ),
            // Mixed duplicate spellings: the last-wins decoded content value
            // is the one spliced; the earlier duplicate stays verbatim.
            (
                "{\"role\":\"user\",\"con\\u0074ent\":\"x\",\"content\":\"y\"}",
                "{\"role\":\"user\",\"con\\u0074ent\":\"x\",\"content\":\"mark:y\"}",
            ),
            // Already marked with noncanonical spacing/escapes: no-op keeps
            // every original byte.
            (
                "{ \"content\":  \"mark:hi\" , \"role\": \"user\" }",
                "{ \"content\":  \"mark:hi\" , \"role\": \"user\" }",
            ),
        ];
        for (wire, expected_message) in cases {
            let (materializer, graph, mut prompt) = exact_wire_fixture(&[wire]);
            let variant = GraphPromptVariant::prepare(
                &graph,
                materializer.store.as_ref(),
                Some(("mark:", "user")),
            )
            .unwrap();
            assert!(prompt.apply_variant(&variant).unwrap());
            let expected = format!("[{expected_message}]");
            assert_eq!(
                prompt.message_array().unwrap().as_ref(),
                expected.as_bytes(),
                "wire {wire}"
            );
        }
        // A marker containing characters that need JSON quoting is escaped at
        // insertion; the surrounding original bytes are untouched.
        let (materializer, graph, mut prompt) =
            exact_wire_fixture(&[r#"{"role":"user","content":"x"}"#]);
        let variant = GraphPromptVariant::prepare(
            &graph,
            materializer.store.as_ref(),
            Some(("m\"\\", "user")),
        )
        .unwrap();
        assert!(prompt.apply_variant(&variant).unwrap());
        let expected = r#"[{"role":"user","content":"m\"\\x"}]"#;
        assert_eq!(
            prompt.message_array().unwrap().as_ref(),
            expected.as_bytes()
        );
    }

    /// Marker-once selection: with several role-matching messages only the
    /// first is spliced; every sibling keeps its authored bytes verbatim
    /// (duplicate keys and escaped spellings included).
    #[test]
    fn marked_variant_marks_only_the_first_matching_message() {
        let first = r#"{"role":"user","content":"one"}"#;
        let second = r#"{"role":"user","content":"two","content":"two!"}"#;
        let third = r#"{"role":"user","content":"three"}"#;
        let (materializer, graph, mut prompt) = exact_wire_fixture(&[first, second, third]);
        let variant = GraphPromptVariant::prepare(
            &graph,
            materializer.store.as_ref(),
            Some(("mark:", "user")),
        )
        .unwrap();
        assert!(prompt.apply_variant(&variant).unwrap());
        let expected = format!(
            "[{},{},{}]",
            r#"{"role":"user","content":"mark:one"}"#, second, third
        );
        assert_eq!(
            prompt.message_array().unwrap().as_ref(),
            expected.as_bytes()
        );
    }

    #[test]
    fn variants_share_chain_prefixes_and_only_copy_reachable_wires() {
        let mut pool = LayeredSegmentBuilder::new();
        let mut builder = ProgramBuilder::new();
        let mut graph = GraphRecord::default();
        let mut prefix = None;
        for index in 0..128 {
            let wire = intern_value(
                &mut pool,
                &serde_json::json!({"role":"user","content":format!("turn {index}")}),
            )
            .unwrap();
            let id = builder
                .node(prefix, &[PromptItem::Seg(wire)], 1, 0, &pool)
                .unwrap();
            let mut node: LlmNode =
                serde_json::from_value(serde_json::json!({"output":format!("o{index}")})).unwrap();
            node.program = id;
            Arc::make_mut(&mut graph.nodes).insert(format!("n{index}"), node.into());
            prefix = Some(id);
        }
        // An unrelated trace can share the arena without being copied.
        let unrelated = intern_value(
            &mut pool,
            &serde_json::json!({"role":"user","content":"unrelated"}),
        )
        .unwrap();
        builder
            .node(None, &[PromptItem::Seg(unrelated)], 0, 0, &pool)
            .unwrap();
        graph.programs = builder.finish();
        let store = pool.freeze().unwrap();
        let variant =
            GraphPromptVariant::prepare(&graph, &store, Some(("marker\n", "user"))).unwrap();
        assert_eq!(variant.catalog.programs.len(), 128);
        assert_eq!(variant.catalog.programs.item_count(), 128);
        assert!(variant.catalog.store.len() <= 256);
    }

    #[test]
    fn variants_normalize_empty_hole_patched_messages_without_changing_semantics() {
        let mut pool = LayeredSegmentBuilder::new();
        let wire = intern_value(
            &mut pool,
            &serde_json::json!({"role":"tool","tool_call_id":"authored","content":"result"}),
        )
        .unwrap();
        let mut builder = ProgramBuilder::new();
        let id = builder
            .node(
                None,
                &[PromptItem::Patched {
                    wire,
                    holes: Box::default(),
                    from: SpliceKey(0),
                }],
                0,
                0,
                &pool,
            )
            .unwrap();
        let mut node: LlmNode =
            serde_json::from_value(serde_json::json!({"output":"out"})).unwrap();
        node.program = id;
        let graph = GraphRecord {
            nodes: std::collections::BTreeMap::from([("node".into(), node.clone().into())]).into(),
            programs: builder.finish(),
            program_channels: Arc::new(vec!["calls".into()]),
            ..GraphRecord::default()
        };
        let materializer = SegmentItemsMaterializer::new(Arc::new(pool.freeze().unwrap()));
        let mut prompt = materializer
            .build(&graph, &node, Default::default())
            .unwrap();
        let before = prompt.message_array().unwrap();
        let variant =
            GraphPromptVariant::prepare(&graph, materializer.store.as_ref(), None).unwrap();
        assert!(prompt.apply_variant(&variant).unwrap());
        assert_eq!(prompt.message_array().unwrap(), before);
    }

    #[test]
    fn variants_normalize_dynamic_wires_without_changing_direct_or_foreign_catalogs() {
        let mut pool = LayeredSegmentBuilder::new();
        let handles: Vec<_> = ["first", "second"]
            .into_iter()
            .map(|text| {
                pool.intern_raw(Bytes::from(
                    serde_json::to_vec(&serde_json::json!({"role":"user","content":text})).unwrap(),
                ))
                .unwrap()
            })
            .collect();
        let materializer = SegmentItemsMaterializer::new(Arc::new(pool.freeze().unwrap()));
        let (graph, node) = prompt_graph(&materializer, &handles, true);
        let dynamic = Bytes::from_static(br#"{ "role" : "user", "content" : "dynamic" }"#);
        let inputs = std::collections::BTreeMap::from([(
            "pred".into(),
            Rc::new(ChanVal::encoded_messages(vec![(
                serde_json::json!({"role":"user","content":"dynamic"}),
                dynamic.clone(),
            )])),
        )]);
        let mut prompt = materializer.build(&graph, &node, inputs).unwrap();
        let before = prompt.message_array().unwrap();
        let variant = GraphPromptVariant::prepare(
            &graph,
            materializer.store.as_ref(),
            Some(("marker\n", "user")),
        )
        .unwrap();
        let direct = prompt.clone();
        assert!(prompt.apply_variant(&variant).unwrap());
        let mut expected: Vec<Value> = serde_json::from_slice(&before).unwrap();
        prepend_marker(&mut expected[0], "marker\n");
        assert_eq!(
            prompt.message_array().unwrap().as_ref(),
            serde_json::to_vec(&expected).unwrap()
        );
        assert_eq!(direct.message_array().unwrap(), before);
        assert!(
            before
                .windows(dynamic.len())
                .any(|bytes| bytes == dynamic.as_ref())
        );
        let (other, node) = prompt_graph(&materializer, &handles, false);
        let mut other_prompt = materializer
            .build(&other, &node, Default::default())
            .unwrap();
        assert!(!other_prompt.apply_variant(&variant).unwrap());
        let mut other_names = graph.clone();
        other_names.program_channels = Arc::new(vec!["other".into()]);
        let mut foreign_names = materializer
            .build(&other_names, &node_for(&graph), Default::default())
            .unwrap();
        assert!(!foreign_names.apply_variant(&variant).unwrap());
    }

    fn node_for(graph: &GraphRecord) -> LlmNode {
        graph
            .nodes
            .values()
            .find_map(|node| node.as_llm())
            .unwrap()
            .clone()
    }

    fn dynamic_fixture(
        pattern: &[Option<&str>],
    ) -> (SegmentItemsMaterializer, GraphRecord, LlmNode) {
        let mut pool = LayeredSegmentBuilder::new();
        let mut builder = ProgramBuilder::new();
        let mut prefix = None;
        let mut graph = GraphRecord::default();
        for (index, item) in pattern.iter().enumerate() {
            let item = match item {
                Some("a") => PromptItem::Splice(SpliceKey(0)),
                Some("b") => PromptItem::Splice(SpliceKey(1)),
                Some(role) => PromptItem::Seg(
                    intern_value(
                        &mut pool,
                        &serde_json::json!({"role":role,"content":"static"}),
                    )
                    .unwrap(),
                ),
                None => continue,
            };
            let program = builder.node(prefix, &[item], 1, 0, &pool).unwrap();
            let mut node: LlmNode =
                serde_json::from_value(serde_json::json!({"output":format!("o{index}")})).unwrap();
            node.program = program;
            Arc::make_mut(&mut graph.nodes).insert(format!("n{index:04}"), node.into());
            prefix = Some(program);
        }
        graph.programs = builder.finish();
        graph.program_channels = Arc::new(vec!["a".into(), "b".into()]);
        let node = graph
            .nodes
            .last_key_value()
            .unwrap()
            .1
            .as_llm()
            .unwrap()
            .clone();
        (
            SegmentItemsMaterializer::new(Arc::new(pool.freeze().unwrap())),
            graph,
            node,
        )
    }

    fn channel(values: Vec<Value>) -> Rc<ChanVal> {
        Rc::new(ChanVal::encoded_messages(
            values
                .into_iter()
                .map(|value| {
                    let wire = Bytes::from(serde_json::to_vec_pretty(&value).unwrap());
                    (value, wire)
                })
                .collect(),
        ))
    }

    fn reference(prompt: &GraphPrompt, marker: Option<(&str, &str)>) -> Vec<u8> {
        let mut values: Vec<Value> =
            serde_json::from_slice(&prompt.message_array().unwrap()).unwrap();
        if let Some((text, role)) = marker
            && let Some(first) = values
                .iter_mut()
                .find(|value| value.get("role").and_then(Value::as_str) == Some(role))
        {
            prepend_marker(first, text);
        }
        serde_json::to_vec(&values).unwrap()
    }

    #[test]
    fn ordered_dynamic_binding_matches_first_role_for_repeated_occurrences_and_prefixes() {
        let marker = "marker\n";
        for role in ["user", "system"] {
            for content in [
                serde_json::json!(null),
                serde_json::json!(42),
                serde_json::json!("hello"),
                serde_json::json!("marker\nhello"),
                serde_json::json!([{"type":"text","text":"hello"}]),
                serde_json::json!([{"type":"text","text":"marker"}]),
            ] {
                for pattern in [
                    vec![Some("a"), Some(role), Some("a")],
                    vec![Some(role), Some("a"), Some("a")],
                    vec![Some("b"), Some("a"), Some(role), Some("a")],
                    vec![Some("a"), Some("b"), Some(role)],
                ] {
                    let (materializer, graph, node) = dynamic_fixture(&pattern);
                    let inputs = BTreeMap::from([
                        (
                            "a".into(),
                            channel(vec![
                                serde_json::json!({"role":role,"content":content}),
                                serde_json::json!({"role":role,"content":"later"}),
                            ]),
                        ),
                        (
                            "b".into(),
                            channel(vec![
                                serde_json::json!({"role":"assistant","content":"other"}),
                            ]),
                        ),
                    ]);
                    let mut prompt = materializer.build(&graph, &node, inputs).unwrap();
                    let expected = reference(&prompt, Some((marker, role)));
                    let original = prompt.clone();
                    let original_bytes = original.message_array().unwrap();
                    let variant = GraphPromptVariant::prepare(
                        &graph,
                        materializer.store.as_ref(),
                        Some((marker, role)),
                    )
                    .unwrap();
                    assert!(prompt.apply_variant(&variant).unwrap());
                    let expected_messages = serde_json::from_slice::<Vec<Value>>(&expected)
                        .unwrap()
                        .len() as u64;
                    for _ in 0..3 {
                        assert_eq!(prompt.counts().unwrap().messages, expected_messages);
                        assert_eq!(prompt.message_array().unwrap().as_ref(), expected);
                    }
                    assert_eq!(original.message_array().unwrap(), original_bytes);
                    assert_eq!(variant.catalog.programs.item_count(), pattern.len());
                    assert_eq!(variant.marked_catalog.programs.item_count(), pattern.len());
                }
            }
        }
    }

    #[test]
    fn missing_content_empty_and_unset_channels_do_not_shift_marker_selection() {
        let (materializer, graph, node) = dynamic_fixture(&[Some("a"), Some("b"), Some("user")]);
        let variant = GraphPromptVariant::prepare(
            &graph,
            materializer.store.as_ref(),
            Some(("marker\n", "user")),
        )
        .unwrap();
        for first in [
            None,
            Some(channel(vec![])),
            Some(channel(vec![serde_json::json!({"role":"user"})])),
        ] {
            let mut inputs = BTreeMap::from([(
                "b".into(),
                channel(vec![serde_json::json!({"role":"user","content":"later"})]),
            )]);
            if let Some(first) = first {
                inputs.insert("a".into(), first);
            }
            let mut prompt = materializer.build(&graph, &node, inputs).unwrap();
            let expected = reference(&prompt, Some(("marker\n", "user")));
            assert!(prompt.apply_variant(&variant).unwrap());
            assert_eq!(prompt.message_array().unwrap().as_ref(), expected);
        }
    }

    #[test]
    fn marked_channel_cache_reuses_live_sources_and_captured_prompts_outlive_admission() {
        let (materializer, graph, node) = dynamic_fixture(&[Some("a"), Some("a")]);
        let variant = GraphPromptVariant::prepare(
            &graph,
            materializer.store.as_ref(),
            Some(("marker\n", "user")),
        )
        .unwrap();
        let inputs = BTreeMap::from([(
            "a".into(),
            channel(vec![serde_json::json!({"role":"user","content":"old"})]),
        )]);
        let mut first = materializer.build(&graph, &node, inputs.clone()).unwrap();
        let expected = reference(&first, Some(("marker\n", "user")));
        assert!(first.apply_variant(&variant).unwrap());
        let owner = first
            .variant
            .as_ref()
            .unwrap()
            .marked
            .as_ref()
            .unwrap()
            .1
            .clone();
        let mut again = materializer.build(&graph, &node, inputs).unwrap();
        assert!(again.apply_variant(&variant).unwrap());
        assert!(Rc::ptr_eq(
            &owner,
            &again.variant.as_ref().unwrap().marked.as_ref().unwrap().1
        ));
        let replacement = BTreeMap::from([(
            "a".into(),
            channel(vec![serde_json::json!({"role":"user","content":"new"})]),
        )]);
        let mut successor = materializer.build(&graph, &node, replacement).unwrap();
        assert!(successor.apply_variant(&variant).unwrap());
        assert_ne!(successor.message_array().unwrap().as_ref(), expected);
        drop(again);
        // The cache retains only the newest marked source for this channel;
        // the old in-flight prompt independently pins its earlier marked owner.
        assert_eq!(variant.marked_channels.borrow().len(), 1);
        materializer.prepare_graph(&GraphRecord::default());
        drop(variant);
        assert_eq!(first.message_array().unwrap().as_ref(), expected);
    }

    #[test]
    fn accepted_multi_value_fragments_match_whole_array_marker_semantics() {
        let (materializer, graph, node) = dynamic_fixture(&[Some("a"), Some("user"), Some("a")]);
        for raw in [
            Bytes::from_static(br#"null,{ "role":"user","content":null },{"role":"user","content":"later"}"#),
            Bytes::from_static(br#"42,{ "role":"user","content":7 },{"role":"user","content":"later"}"#),
            Bytes::from_static(br#"{"role":null},{"role":"user","content":"first"}"#),
            Bytes::from_static(br#"{"role":"assistant"},{"role":"system","content":[{"text":"marker","type":"text"}]}"#),
        ] {
            for role in ["user", "system"] {
                let source = Rc::new(ChanVal::encoded_messages(vec![(Value::Null, raw.clone())]));
                let mut prompt = materializer.build(&graph, &node, BTreeMap::from([("a".into(), source)])).unwrap();
                let direct = prompt.clone();
                let original = direct.message_array().unwrap();
                let expected = reference(&prompt, Some(("marker\n", role)));
                let variant = GraphPromptVariant::prepare(&graph, materializer.store.as_ref(), Some(("marker\n", role))).unwrap();
                assert!(prompt.apply_variant(&variant).unwrap());
                assert_eq!(prompt.message_array().unwrap().as_ref(), expected);
                assert_eq!(direct.message_array().unwrap(), original);
                assert_eq!(prompt.counts().unwrap().messages, serde_json::from_slice::<Vec<Value>>(&expected).unwrap().len() as u64);
            }
        }
    }

    #[test]
    fn malformed_dynamic_wires_fail_only_when_the_captured_variant_is_selected() {
        let (materializer, graph, node) = dynamic_fixture(&[Some("a"), Some("user")]);
        let variant = GraphPromptVariant::prepare(
            &graph,
            materializer.store.as_ref(),
            Some(("marker\n", "user")),
        )
        .unwrap();
        for raw in [
            Bytes::from_static(br#"{ "role":"user", broken }"#),
            Bytes::from_static(br#"{"role":"user"},,"#),
        ] {
            let inputs = BTreeMap::from([(
                "a".into(),
                Rc::new(ChanVal::encoded_messages(vec![(Value::Null, raw.clone())])),
            )]);
            let mut prompt = materializer.build(&graph, &node, inputs).unwrap();
            let original = prompt.message_array().unwrap();
            assert!(
                original
                    .windows(raw.len())
                    .any(|bytes| bytes == raw.as_ref())
            );
            let error = prompt.apply_variant(&variant).unwrap_err().to_string();
            assert!(error.contains("invalid graph prompt message wire"));
            assert_eq!(
                prompt.apply_variant(&variant).unwrap_err().to_string(),
                error
            );
            assert_eq!(prompt.message_array().unwrap(), original);
        }
        let mut valid = materializer
            .build(&graph, &node, Default::default())
            .unwrap();
        assert!(valid.apply_variant(&variant).unwrap());
    }

    #[test]
    fn unreachable_invalid_static_root_does_not_poison_valid_variant_admission() {
        let mut pool = LayeredSegmentBuilder::new();
        let good = intern_value(
            &mut pool,
            &serde_json::json!({"role":"user","content":"ok"}),
        )
        .unwrap();
        let bad = pool.intern_raw(Bytes::from_static(b"not-json")).unwrap();
        let (programs, ids) = crate::graph::materialize::archived_fixture_programs(
            &[
                vec![PromptItem::Seg(good)],
                vec![PromptItem::Seg(pool.view(bad).unwrap())],
            ],
            &pool,
        );
        let [good_id, bad_id] = ids.as_slice() else {
            panic!("fixture has two program roots");
        };
        let mut good_node: LlmNode =
            serde_json::from_value(serde_json::json!({"output":"good"})).unwrap();
        good_node.program = *good_id;
        let mut bad_node = good_node.clone();
        bad_node.program = *bad_id;
        let graph = GraphRecord {
            programs,
            nodes: BTreeMap::from([
                ("good".into(), good_node.clone().into()),
                ("unreached".into(), bad_node.clone().into()),
            ])
            .into(),
            ..GraphRecord::default()
        };
        let materializer = SegmentItemsMaterializer::new(Arc::new(pool.freeze().unwrap()));
        let variant =
            GraphPromptVariant::prepare(&graph, materializer.store.as_ref(), None).unwrap();
        let mut good = materializer
            .build(&graph, &good_node, Default::default())
            .unwrap();
        assert!(good.apply_variant(&variant).unwrap());
        let mut bad = materializer
            .build(&graph, &bad_node, Default::default())
            .unwrap();
        assert!(bad.apply_variant(&variant).is_err());
        assert_eq!(
            bad.message_array().unwrap(),
            Bytes::from_static(b"[not-json]")
        );
    }

    #[test]
    fn shared_arena_disjoint_roots_select_the_catalog_that_admitted_the_root() {
        let mut pool = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let mut nodes = BTreeMap::new();
        for name in ["warmup", "profile"] {
            let view = intern_value(
                &mut pool,
                &serde_json::json!({"role":"user", "content":name}),
            )
            .unwrap();
            let mut node: LlmNode =
                serde_json::from_value(serde_json::json!({"output":"out"})).unwrap();
            node.program = programs
                .node(None, &[PromptItem::Seg(view)], 0, 0, &pool)
                .unwrap();
            nodes.insert(name.into(), node.into());
        }
        let graph = GraphRecord {
            programs: programs.finish(),
            nodes: nodes.into(),
            ..GraphRecord::default()
        };
        let mut warmup = graph.clone();
        Arc::make_mut(&mut warmup.nodes).retain(|name, _| name == "warmup");
        let mut profile = graph.clone();
        Arc::make_mut(&mut profile.nodes).retain(|name, _| name == "profile");
        let materializer = SegmentItemsMaterializer::new(Arc::new(pool.freeze().unwrap()));
        let warmup_variant = GraphPromptVariant::prepare(
            &warmup,
            materializer.store.as_ref(),
            Some(("marker\n", "user")),
        )
        .unwrap();
        let profile_variant = GraphPromptVariant::prepare(
            &profile,
            materializer.store.as_ref(),
            Some(("marker\n", "user")),
        )
        .unwrap();
        let mut prompt = materializer
            .build(
                &profile,
                profile.nodes["profile"].as_llm().unwrap(),
                Default::default(),
            )
            .unwrap();
        let original = prompt.message_array().unwrap();
        assert!(!prompt.apply_variant(&warmup_variant).unwrap());
        assert_eq!(prompt.message_array().unwrap(), original);
        assert!(prompt.apply_variant(&profile_variant).unwrap());
        let mut expected: Vec<Value> = serde_json::from_slice(&original).unwrap();
        prepend_marker(&mut expected[0], "marker\n");
        assert_eq!(
            prompt.message_array().unwrap().as_ref(),
            serde_json::to_vec(&expected).unwrap()
        );
    }

    #[test]
    fn worker_census_counts_lowered_arenas_and_deduplicates_bound_catalogs() {
        let (materializer, graph, node) = dynamic_fixture(&[Some("a"), Some("user")]);
        let variant = GraphPromptVariant::prepare(
            &graph,
            materializer.store.as_ref(),
            Some(("marker\n", "user")),
        )
        .unwrap();
        let mut prompt = materializer
            .build(&graph, &node, Default::default())
            .unwrap();
        assert!(prompt.apply_variant(&variant).unwrap());
        let mut tracker = MemoryTracker::default();
        variant.record_worker_scope_memory(&mut tracker);
        prompt.record_worker_scope_memory(&mut tracker);
        let footprint = tracker.finish();
        assert!(
            footprint
                .untracked_owners
                .iter()
                .any(|owner| owner == "graph.variant.source_root_owned")
        );
        assert!(
            !footprint
                .components
                .iter()
                .any(|row| row.name == "graph.variant.source_owner"
                    || row.name == "graph.program_channels.names")
        );
        let programs = footprint
            .components
            .iter()
            .find(|row| row.name == "graph.variant.programs_owner")
            .unwrap();
        assert_eq!(programs.elements, 2);
        assert!(
            footprint
                .components
                .iter()
                .any(|row| row.name == "graph.variant.program_map" && row.accounted_bytes > 0)
        );
        assert!(
            footprint
                .components
                .iter()
                .any(|row| row.name == "graph.variant.binding_cursor" && row.accounted_bytes > 0)
        );
    }
}
