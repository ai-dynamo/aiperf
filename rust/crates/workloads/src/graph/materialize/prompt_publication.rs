// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Readiness-time publication for fragments requiring complete JSON composition.

use super::*;
use crate::graph::encoded_message_forms::CanonicalMessages;
use aiperf_core::segment_store::program::{ByteView, ProgramBuilder, PromptItem};
use std::sync::Arc;

pub(super) struct PromptPublication {
    source: Arc<ProgramArena>,
    names: Arc<Vec<String>>,
    program: ProgramId,
    canonical: Result<CanonicalMessages, String>,
    lowered: Result<(Rc<PromptCatalog>, ProgramId), String>,
}

impl PromptPublication {
    pub fn capture(prompt: &GraphPrompt, catalog: &PromptCatalog) -> Self {
        let canonical = prompt
            .message_array()
            .map_err(|error| error.to_string())
            .and_then(|bytes| {
                CanonicalMessages::from_framed_array(&bytes).map_err(|error| error.to_string())
            });
        let lowered = (|| -> SegmentResult<_> {
            let counts = catalog.programs.node(prompt.program)?.counts;
            let mut builder = ProgramBuilder::new();
            let program = builder.node(
                None,
                &[PromptItem::Splice(SpliceKey(0))],
                counts.tokens,
                counts.images,
                catalog.store.as_ref(),
            )?;
            let programs = builder.finish();
            let mut cursor = ProgramCursor::default();
            cursor.prepare(&programs);
            let catalog = Rc::new(PromptCatalog {
                programs,
                names: catalog.names.clone(),
                store: catalog.store.clone(),
                pin: catalog.pin.clone(),
                cursor: Rc::new(RefCell::new(cursor)),
                fragment_programs: None,
            });
            Ok((catalog, program))
        })()
        .map_err(|error| error.to_string());
        Self {
            source: catalog.programs.clone(),
            names: catalog.names.clone(),
            program: prompt.program,
            canonical,
            lowered,
        }
    }

    pub fn matches(&self, catalog: &PromptCatalog, program: ProgramId) -> bool {
        Arc::ptr_eq(&self.source, &catalog.programs)
            && Arc::ptr_eq(&self.names, &catalog.names)
            && self.program == program
    }

    pub fn canonical(&self) -> Result<&CanonicalMessages, GraphRequestMaterializationError> {
        self.canonical
            .as_ref()
            .map_err(|error| GraphRequestMaterializationError(error.clone()))
    }

    pub fn lowered(
        &self,
    ) -> Result<(&Rc<PromptCatalog>, ProgramId), GraphRequestMaterializationError> {
        self.lowered
            .as_ref()
            .map(|(catalog, program)| (catalog, *program))
            .map_err(|error| GraphRequestMaterializationError(error.clone()))
    }

    pub fn record_owner(owner: &Rc<Self>, tracker: &mut MemoryTracker) {
        if !tracker.enter_local(owner) {
            return;
        }
        tracker.inline_value("graph.prompt.publication_owner", owner.as_ref());
        tracker.unknown("graph.prompt.publication_source_root_owned");
        tracker.unknown("graph.prompt.publication_names_root_owned");
        match &owner.canonical {
            Ok(canonical) => canonical.record_memory(tracker),
            Err(error) => tracker.string("graph.prompt.publication_error", error),
        }
        match &owner.lowered {
            Ok((catalog, _)) if tracker.enter_local(catalog) => {
                tracker.inline_value("graph.prompt.catalog_owner", catalog.as_ref());
                record_cursor(&catalog.cursor, tracker);
                if tracker.enter_shared(&catalog.programs) {
                    tracker.inline_value(
                        "graph.prompt.publication_programs_owner",
                        catalog.programs.as_ref(),
                    );
                    catalog.programs.record_memory(tracker);
                }
                catalog.pin.record_worker_scope_memory(tracker);
                tracker.unknown("graph.prompt.publication_store_root_owned");
            }
            Err(error) => tracker.string("graph.prompt.publication_lowering_error", error),
            _ => {}
        }
    }
}

pub(super) fn needs_publication(prompt: &GraphPrompt, catalog: &PromptCatalog) -> bool {
    catalog
        .fragment_programs
        .as_ref()
        .and_then(|programs| programs.get(&prompt.program).copied())
        .unwrap_or(true)
        || prompt.inputs.as_deref().is_some_and(|inputs| {
            catalog
                .programs
                .splice_keys(prompt.program)
                .map_or(true, |keys| {
                    keys.into_iter().any(|key| {
                        match catalog
                            .names
                            .get(key.0 as usize)
                            .and_then(|name| inputs.get(name))
                            .map(Rc::as_ref)
                        {
                            Some(ChanVal::EncodedMessages { wires, forms, .. }) => {
                                forms.canonical().is_err()
                                    || forms.canonical().is_ok_and(|canonical| {
                                        !wires.is_empty() && canonical.wires().is_empty()
                                    })
                            }
                            _ => false,
                        }
                    })
                })
        })
}

/// Retained per-arena fragment classification.
///
/// `fragment_programs` classifies one program id at a time, and that
/// classification is a pure function of the admitted program arena and the
/// segment store: a program's prefix chain, its own items, and the JSON
/// validity of each of those wires. Only the *coverage* of the returned map
/// depends on which nodes the calling graph admits. Retaining the per-id
/// classification therefore lets every later admission of the same arena —
/// the flat fast path admits one trace per request, and each streaming window
/// extends an already-admitted arena — stop its chain walk at the first
/// classified id instead of re-walking the whole ancestor chain and re-parsing
/// every earlier turn's wires.
#[derive(Default)]
pub(super) struct FragmentMemo {
    programs: Option<Arc<ProgramArena>>,
    values: HashMap<ProgramId, bool>,
    /// Classifications actually computed, for the reuse test. Test-only.
    #[cfg(test)]
    computed: usize,
}

impl FragmentMemo {
    /// Admit the arena the next classification runs against.
    ///
    /// A successor snapshot of the same builder — a streaming window's
    /// `freeze_and_snapshot`, which publishes a fresh `Arc` over the same
    /// append-only layers — keeps every id's meaning, so a classification of
    /// `false` (the id resolves to a fragment-clean program) still holds. An id
    /// that was *absent* from the earlier snapshot was classified `true`
    /// (unknown programs require composition) and may now resolve to a program
    /// that does not, so the `true` entries are dropped and only the `false`
    /// ones carry over. Any other arena is a different lineage and drops the
    /// lot.
    fn admit(&mut self, programs: &Arc<ProgramArena>) {
        let same = self
            .programs
            .as_ref()
            .is_some_and(|known| Arc::ptr_eq(known, programs));
        if same {
            return;
        }
        let successor = self
            .programs
            .as_ref()
            .is_some_and(|known| programs.extends(known));
        if successor {
            self.values
                .retain(|_, requires_composition| !*requires_composition);
        } else {
            self.values.clear();
        }
        self.programs = Some(programs.clone());
    }

    fn get(&self, id: ProgramId) -> Option<bool> {
        self.values.get(&id).copied()
    }

    pub(super) fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.hash_map("graph.materializer.fragment_memo", &self.values);
    }
}

/// Compute inherited exceptional-static metadata for one admitted graph.
///
/// Classifications already established for the same arena are reused. The
/// returned map still carries an entry for every program this graph's nodes
/// select — the only keys prompt publication looks up — so callers observe the
/// same verdicts they always did.
pub(super) fn fragment_programs(
    graph: &GraphRecord,
    store: &dyn SegmentStore,
    memo: &mut FragmentMemo,
) -> Rc<HashMap<ProgramId, bool>> {
    memo.admit(&graph.programs);
    let mut results = HashMap::new();
    results.insert(ProgramId::EMPTY, false);
    let mut wires = HashMap::<ByteView, bool>::new();
    for node in graph.nodes.values().filter_map(|node| node.as_llm()) {
        let mut chain = Vec::new();
        let mut next = node.program;
        while !results.contains_key(&next) && memo.get(next).is_none() {
            chain.push(next);
            match graph.programs.node(next) {
                Ok(node) => next = node.prefix.unwrap_or_default(),
                Err(_) => {
                    // An unknown program requires composition; record the
                    // verdict and stop the walk. The id is already on `chain`,
                    // so the reverse walk below classifies it too — leave the
                    // probe count to that pass so it is counted once.
                    results.insert(next, true);
                    memo.values.insert(next, true);
                    break;
                }
            }
        }
        if chain.is_empty() {
            // The node's own program was already classified by this call or an
            // earlier one, so the walk stopped before it. Carry that value into
            // this graph's map: prompt publication looks the map up by the
            // node's program, and a missing entry would read as "publish".
            if let Some(value) = results.get(&next).copied().or_else(|| memo.get(next)) {
                results.insert(next, value);
            }
        }
        for id in chain.into_iter().rev() {
            let requires_composition = (|| -> SegmentResult<bool> {
                let node = graph.programs.node(id)?;
                let prefix = node.prefix.unwrap_or_default();
                let inherited = results.get(&prefix).copied().or_else(|| memo.get(prefix));
                if inherited.unwrap_or(true) {
                    return Ok(true);
                }
                for item in graph.programs.own_items(id)? {
                    let wire = match item {
                        PromptItem::Seg(wire) => *wire,
                        PromptItem::Patched { wire, holes, .. } if holes.is_empty() => *wire,
                        PromptItem::Splice(_) => continue,
                        _ => return Ok(true),
                    };
                    let invalid = *wires.entry(wire).or_insert_with(|| {
                        wire.bytes(store).map_or(true, |bytes| {
                            serde_json::from_slice::<serde_json::Value>(bytes).is_err()
                        })
                    });
                    if invalid {
                        return Ok(true);
                    }
                }
                Ok(false)
            })()
            .unwrap_or(true);
            results.insert(id, requires_composition);
            memo.values.insert(id, requires_composition);
            #[cfg(test)]
            {
                memo.computed += 1;
            }
        }
    }
    Rc::new(results)
}

pub(super) fn record_fragment_programs(
    programs: &Option<Rc<HashMap<ProgramId, bool>>>,
    tracker: &mut MemoryTracker,
) {
    if let Some(programs) = programs
        && tracker.enter_local(programs)
    {
        tracker.inline_value("graph.prompt.fragment_programs_owner", programs.as_ref());
        tracker.hash_map("graph.prompt.fragment_programs", programs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::materialize::GraphPromptVariant;
    use aiperf_core::segment_store::LayeredSegmentBuilder;
    use aiperf_core::segment_store::program::ProgramBuilder;
    use serde_json::{Value, json};

    fn dynamic_graph() -> (SegmentItemsMaterializer, GraphRecord, LlmNode) {
        let pool = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let program = programs
            .node(
                None,
                &[
                    PromptItem::Splice(SpliceKey(0)),
                    PromptItem::Splice(SpliceKey(1)),
                ],
                9,
                0,
                &pool,
            )
            .unwrap();
        let mut node: LlmNode = serde_json::from_value(json!({"output":"out"})).unwrap();
        node.program = program;
        let graph = GraphRecord {
            programs: programs.finish(),
            program_channels: Arc::new(vec!["a".into(), "b".into()]),
            nodes: BTreeMap::from([("n".into(), node.clone().into())]).into(),
            ..GraphRecord::default()
        };
        (
            SegmentItemsMaterializer::new(Arc::new(pool.freeze().unwrap())),
            graph,
            node,
        )
    }

    fn fragments(a: &'static [u8], b: Option<&'static [u8]>) -> ChannelSnapshot {
        [Some(("a", a)), b.map(|b| ("b", b))]
            .into_iter()
            .flatten()
            .map(|(name, bytes)| {
                (
                    name.to_string(),
                    Rc::new(ChanVal::encoded_messages(vec![(
                        Value::Null,
                        Bytes::from_static(bytes),
                    )])),
                )
            })
            .collect()
    }

    fn reference(prompt: &GraphPrompt, marker: &str) -> Vec<u8> {
        let mut values: Vec<Value> =
            serde_json::from_slice(&prompt.message_array().unwrap()).unwrap();
        if let Some(value) = values
            .iter_mut()
            .find(|value| value.get("role").and_then(Value::as_str) == Some("user"))
        {
            super::super::variants::prepend_marker(value, marker);
        }
        serde_json::to_vec(&values).unwrap()
    }

    #[test]
    fn fragment_classification_is_reused_across_admissions_of_one_arena() {
        let mut pool = LayeredSegmentBuilder::new();
        let handle = pool
            .intern_raw(Bytes::from_static(br#"{"role":"user","content":"seed"}"#))
            .unwrap();
        let wire = pool.view(handle).unwrap();
        let mut builder = ProgramBuilder::new();
        let base = builder
            .node(None, &[PromptItem::Seg(wire)], 1, 0, &pool)
            .unwrap();
        let leaf = builder
            .node(Some(base), &[PromptItem::Splice(SpliceKey(0))], 1, 0, &pool)
            .unwrap();
        let programs = builder.finish();
        let mut base_node: LlmNode = serde_json::from_value(json!({"output":"base"})).unwrap();
        base_node.program = base;
        let mut leaf_node: LlmNode = serde_json::from_value(json!({"output":"leaf"})).unwrap();
        leaf_node.program = leaf;
        let store = Arc::new(pool.freeze().unwrap());
        let full = GraphRecord {
            programs: programs.clone(),
            program_channels: Arc::new(vec!["a".into()]),
            nodes: BTreeMap::from([
                ("base".into(), base_node.into()),
                ("leaf".into(), leaf_node.clone().into()),
            ])
            .into(),
            ..GraphRecord::default()
        };
        // A later admission of the SAME arena that admits only the leaf node.
        let leaf_only = GraphRecord {
            programs,
            program_channels: Arc::new(vec!["a".into()]),
            nodes: BTreeMap::from([("leaf".into(), leaf_node.into())]).into(),
            ..GraphRecord::default()
        };

        let mut memo = FragmentMemo::default();
        let cold = fragment_programs(&full, store.as_ref(), &mut memo);
        assert_eq!(cold.get(&ProgramId::EMPTY), Some(&false));
        assert_eq!(cold.get(&base), Some(&false));
        assert_eq!(cold.get(&leaf), Some(&false));

        // The warm admission reuses the per-id classification, and still covers
        // its own node's program so prompt publication keeps the same verdict.
        let warm = fragment_programs(&leaf_only, store.as_ref(), &mut memo);
        assert_eq!(warm.get(&ProgramId::EMPTY), Some(&false));
        assert_eq!(warm.get(&leaf), cold.get(&leaf));
        assert_eq!(memo.get(leaf), cold.get(&leaf).copied());
    }

    #[test]
    fn fragment_classification_carries_across_snapshots_of_one_builder() {
        let mut pool = LayeredSegmentBuilder::new();
        let handle = pool
            .intern_raw(Bytes::from_static(br#"{"role":"user","content":"seed"}"#))
            .unwrap();
        let wire = pool.view(handle).unwrap();
        let store = Arc::new(pool.freeze().unwrap());
        let mut programs = ProgramBuilder::new();
        let base = programs
            .node(None, &[PromptItem::Seg(wire)], 1, 0, store.as_ref())
            .unwrap();
        // Window 1 publishes a snapshot; the builder keeps writing in a new layer.
        let first = programs.freeze_and_snapshot().unwrap();
        let next = programs.write_layer() + 1;
        programs.new_layer(next).unwrap();
        let leaf = programs
            .node(
                Some(base),
                &[PromptItem::Splice(SpliceKey(0))],
                1,
                0,
                store.as_ref(),
            )
            .unwrap();
        let second = programs.freeze_and_snapshot().unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        assert!(
            second.extends(&first),
            "a window snapshot must extend its predecessor"
        );

        let mut base_node: LlmNode = serde_json::from_value(json!({"output":"base"})).unwrap();
        base_node.program = base;
        let mut leaf_node: LlmNode = serde_json::from_value(json!({"output":"leaf"})).unwrap();
        leaf_node.program = leaf;
        let channels = Arc::new(vec!["a".into()]);
        let window = |programs: &Arc<ProgramArena>, node: &LlmNode| GraphRecord {
            programs: programs.clone(),
            program_channels: channels.clone(),
            nodes: BTreeMap::from([("n".into(), node.clone().into())]).into(),
            ..GraphRecord::default()
        };

        let mut memo = FragmentMemo::default();
        let first_map = fragment_programs(&window(&first, &base_node), store.as_ref(), &mut memo);
        assert_eq!(first_map.get(&base), Some(&false));
        assert_eq!(memo.computed, 1);

        // The second window's snapshot is a different `Arc` over the same
        // append-only layers, so the ancestor's classification is reused: only
        // the newly admitted program is classified, and the ancestor chain is
        // not re-walked or its wires re-parsed.
        let second_map = fragment_programs(&window(&second, &leaf_node), store.as_ref(), &mut memo);
        assert_eq!(second_map.get(&leaf), Some(&false));
        assert_eq!(memo.get(base), Some(false));
        assert_eq!(
            memo.computed, 2,
            "only the newly admitted program may be classified"
        );
    }

    #[test]
    fn fragment_classification_resets_when_the_arena_changes() {
        let (_, first, _) = dynamic_graph();
        let (_, second, _) = dynamic_graph();
        assert!(!Arc::ptr_eq(&first.programs, &second.programs));
        let mut memo = FragmentMemo::default();
        let store = aiperf_core::segment_store::LayeredSegmentStore::default();
        let _ = fragment_programs(&first, &store, &mut memo);
        assert!(Arc::ptr_eq(
            memo.programs.as_ref().unwrap(),
            &first.programs
        ));
        let _ = fragment_programs(&second, &store, &mut memo);
        assert!(Arc::ptr_eq(
            memo.programs.as_ref().unwrap(),
            &second.programs
        ));
    }

    #[test]
    fn cross_channel_split_fragments_publish_exact_whole_array_marker_semantics() {
        let (materializer, graph, node) = dynamic_graph();
        for (a, b) in [
            (
                br#"{"role":"user","content":["x""#.as_slice(),
                br#""y"]}"#.as_slice(),
            ),
            (
                br#"{"role":"user","content":null,"extra":["x""#.as_slice(),
                br#""y"]},{"role":"user","content":"later"}"#.as_slice(),
            ),
            (
                br#"{"role":"user","content":7,"extra":["x""#.as_slice(),
                br#""y"]},{"role":"user","content":"later"}"#.as_slice(),
            ),
        ] {
            let mut prompt = materializer
                .publish_snapshot(&graph, &node, fragments(a, Some(b)))
                .unwrap();
            let original = prompt.clone();
            let before = original.message_array().unwrap();
            let expected = reference(&prompt, "marker\n");
            let publication = prompt.publication.as_ref().unwrap().clone();
            let variant = GraphPromptVariant::prepare(
                &graph,
                materializer.store.as_ref(),
                Some(("marker\n", "user")),
            )
            .unwrap();
            assert!(prompt.apply_variant(&variant).unwrap());
            assert_eq!(prompt.message_array().unwrap().as_ref(), expected);
            assert_eq!(prompt.counts().unwrap().tokens, 9);
            assert_eq!(original.message_array().unwrap(), before);
            assert!(Rc::ptr_eq(
                &publication,
                prompt.publication.as_ref().unwrap()
            ));
            materializer.prepare_graph(&GraphRecord::default());
            drop(variant);
            for _ in 0..3 {
                assert_eq!(prompt.message_array().unwrap().as_ref(), expected);
            }
        }
    }

    #[test]
    fn cross_static_fragments_and_marker_idempotence_are_published_before_binding() {
        let mut pool = LayeredSegmentBuilder::new();
        let handles = [
            br#"{"role":"user","content":[{"text":"marker","type":"text"}"#.as_slice(),
            br#"{"type":"text","text":"body"}]}"#.as_slice(),
        ]
        .into_iter()
        .map(|bytes| pool.intern_raw(Bytes::from_static(bytes)).unwrap())
        .collect::<Vec<_>>();
        let items = handles
            .iter()
            .map(|handle| PromptItem::Seg(pool.view(*handle).unwrap()))
            .collect::<Vec<_>>();
        let (programs, ids) = crate::graph::materialize::archived_fixture_programs(&[items], &pool);
        let mut node: LlmNode = serde_json::from_value(json!({"output":"out"})).unwrap();
        node.program = ids[0];
        let graph = GraphRecord {
            programs,
            nodes: BTreeMap::from([("n".into(), node.clone().into())]).into(),
            ..GraphRecord::default()
        };
        let materializer = SegmentItemsMaterializer::new(Arc::new(pool.freeze().unwrap()));
        let mut prompt = materializer
            .publish_snapshot(&graph, &node, Default::default())
            .unwrap();
        let expected = reference(&prompt, "marker\n");
        assert!(prompt.publication.is_some());
        let variant = GraphPromptVariant::prepare(
            &graph,
            materializer.store.as_ref(),
            Some(("marker\n", "user")),
        )
        .unwrap();
        assert!(prompt.apply_variant(&variant).unwrap());
        assert_eq!(prompt.message_array().unwrap().as_ref(), expected);
        let parsed: Vec<Value> = serde_json::from_slice(&expected).unwrap();
        assert_eq!(parsed[0]["content"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn whitespace_and_malformed_compositions_keep_complete_array_acceptance_and_deferred_errors() {
        let (materializer, graph, node) = dynamic_graph();
        for (a, b) in [
            (b" ".as_slice(), None),
            (b" ".as_slice(), Some(b"null".as_slice())),
            (b"broken".as_slice(), None),
        ] {
            let mut prompt = materializer
                .publish_snapshot(&graph, &node, fragments(a, b))
                .unwrap();
            let original = prompt.message_array().unwrap();
            let old = serde_json::from_slice::<Vec<Value>>(&original);
            let variant = GraphPromptVariant::prepare(
                &graph,
                materializer.store.as_ref(),
                Some(("marker\n", "user")),
            )
            .unwrap();
            let selected = prompt.apply_variant(&variant);
            assert_eq!(selected.is_ok(), old.is_ok());
            if let Ok(old) = old {
                assert_eq!(
                    prompt.message_array().unwrap().as_ref(),
                    serde_json::to_vec(&old).unwrap()
                );
            } else {
                assert_eq!(prompt.message_array().unwrap(), original);
            }
        }
    }

    #[test]
    fn nonempty_live_holes_keep_the_original_selected_program_error() {
        use aiperf_core::segment_store::program::Hole;
        let mut pool = LayeredSegmentBuilder::new();
        let handle = pool
            .intern_raw(Bytes::from_static(br#"{"role":"tool","content":"result"}"#))
            .unwrap();
        let mut programs = ProgramBuilder::new();
        let program = programs
            .node(
                None,
                &[PromptItem::Patched {
                    wire: pool.view(handle).unwrap(),
                    holes: vec![Hole {
                        range: 0..1,
                        value: 0,
                    }]
                    .into_boxed_slice(),
                    from: SpliceKey(0),
                }],
                0,
                0,
                &pool,
            )
            .unwrap();
        let mut node: LlmNode = serde_json::from_value(json!({"output":"out"})).unwrap();
        node.program = program;
        let graph = GraphRecord {
            programs: programs.finish(),
            program_channels: Arc::new(vec!["calls".into()]),
            nodes: BTreeMap::from([("n".into(), node.clone().into())]).into(),
            ..GraphRecord::default()
        };
        let materializer = SegmentItemsMaterializer::new(Arc::new(pool.freeze().unwrap()));
        let mut prompt = materializer
            .publish_snapshot(&graph, &node, Default::default())
            .unwrap();
        let old = prompt.message_array().unwrap_err().to_string();
        let variant =
            GraphPromptVariant::prepare(&graph, materializer.store.as_ref(), None).unwrap();
        assert_eq!(prompt.apply_variant(&variant).unwrap_err().to_string(), old);
        assert!(old.contains("missing live tool-call replacement"));
    }

    #[test]
    fn publication_and_rc_snapshot_census_deduplicate_clones() {
        let (materializer, graph, node) = dynamic_graph();
        let prompt = materializer
            .publish_snapshot(
                &graph,
                &node,
                fragments(br#"{"role":"user","content":["x""#, Some(br#""y"]}"#)),
            )
            .unwrap();
        let mut tracker = MemoryTracker::default();
        prompt.record_worker_scope_memory(&mut tracker);
        prompt.clone().record_worker_scope_memory(&mut tracker);
        let report = tracker.finish();
        for name in [
            "graph.prompt.snapshot_owner",
            "graph.prompt.publication_owner",
        ] {
            assert_eq!(
                report
                    .components
                    .iter()
                    .find(|row| row.name == name)
                    .unwrap()
                    .elements,
                1
            );
        }
    }
}
