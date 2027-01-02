// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Validate endpoint-independent recorded message windows in the shared arena.

use std::collections::{HashMap, HashSet};

use aiperf_core::segment_store::program::{ProgramArena, ProgramId, PromptItem};
use aiperf_core::segment_store::{ContentKind, SegmentStore};

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::model::{Conversation, ConversationContextMode};

pub(super) fn validate_message_programs(
    conversations: &[Conversation],
    programs: &ProgramArena,
    store: &dyn SegmentStore,
    default_mode: ConversationContextMode,
) -> Result<()> {
    let mut validated = HashSet::new();
    let mut fragments = HashSet::new();
    for conversation in conversations {
        if conversation
            .turns
            .iter()
            .any(|turn| turn.message_window.is_some() && turn.message_program.is_none())
        {
            return Err(invalid("logical message windows require a source program"));
        }
        if !conversation
            .turns
            .iter()
            .any(|turn| turn.message_program.is_some())
        {
            continue;
        }
        if conversation.has_live_delta_rows
            || !matches!(
                conversation.context_mode.unwrap_or(default_mode),
                ConversationContextMode::DeltasWithResponses
                    | ConversationContextMode::MessageArrayWithResponses
            )
            || conversation.system.is_some()
            || conversation.user_context.is_some()
        {
            return Err(invalid(
                "message programs require self-contained recorded windows",
            ));
        }
        let mut previous_first = 0;
        for (turn_index, turn) in conversation.turns.iter().enumerate() {
            let root = turn.message_program.ok_or_else(|| {
                invalid("a recorded message-program conversation cannot mix prompt representations")
            })?;
            let window = turn
                .message_window
                .ok_or_else(|| invalid("message programs require an explicit logical window"))?;
            let first = conversation
                .turns
                .get(window.first_turn)
                .filter(|_| window.first_turn <= turn_index)
                .ok_or_else(|| invalid("logical message window starts after its consuming turn"))?;
            if first.message_program != Some(window.root) || first.message_window != Some(window) {
                return Err(invalid(
                    "logical message window disagrees with its first request",
                ));
            }
            if window.first_turn < previous_first {
                return Err(invalid(
                    "logical window cannot return to a replaced reply namespace",
                ));
            }
            previous_first = window.first_turn;
            if turn.reset_context
                || turn.raw_messages.is_some()
                || !turn.content.is_empty()
                || !turn.body.is_empty()
            {
                return Err(invalid(
                    "message programs cannot carry reset flags or other prompt bodies",
                ));
            }
            if turn.input_tokens != Some(programs.node(root)?.counts.tokens) {
                return Err(invalid(
                    "message-program token count must describe its complete window",
                ));
            }
            let mut cursor = Some(root);
            while let Some(id) = cursor {
                if !validated.insert(id) {
                    break;
                }
                let node = programs.node(id)?;
                for item in programs.own_items(id)? {
                    let PromptItem::Transcript(handle) = item else {
                        return Err(invalid(
                            "message programs admit only authored transcript fragments",
                        ));
                    };
                    if !fragments.insert(*handle) {
                        continue;
                    }
                    if store.required_node(*handle)?.kind() != ContentKind::Raw {
                        return Err(invalid(
                            "message-program fragments must be raw message arrays",
                        ));
                    }
                    let value: serde_json::Value =
                        serde_json::from_slice(store.bytes(store.view(*handle)?)?)?;
                    if !value
                        .as_array()
                        .is_some_and(|messages| messages.iter().all(serde_json::Value::is_object))
                    {
                        return Err(invalid(
                            "message-program fragments must contain JSON message objects",
                        ));
                    }
                    if let Some(field) = value
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(serde_json::Value::as_object)
                        .find_map(crate::dataset::request::invalid_tool_result_id_field)
                    {
                        return Err(DatasetError::Validation(format!(
                            "tool-result turn {turn_index} in conversation {:?} has a missing or invalid {field}",
                            conversation.session_id.as_str()
                        )));
                    }
                }
                cursor = node.prefix;
            }
        }
    }
    // No recorded message program reached the arena: the forest walk and the
    // per-turn window check below have nothing to visit. Row-oriented formats
    // take this path, so skip the traversal and its allocations entirely.
    if validated.is_empty() {
        return Ok(());
    }
    // One forest traversal checks every declared window without rewalking
    // shared histories for each turn or retaining expanded ancestor lists.
    let ranges = prefix_ranges(programs, &validated)?;
    for conversation in conversations {
        for turn in &conversation.turns {
            let (Some(root), Some(window)) = (turn.message_program, turn.message_window) else {
                continue;
            };
            let descendant = ranges
                .get(&root)
                .ok_or_else(|| invalid("source prefix forest is not rooted"))?;
            let ancestor = ranges
                .get(&window.root)
                .ok_or_else(|| invalid("logical message window has no source prefix"))?;
            if ancestor.0 > descendant.0 || descendant.1 > ancestor.1 {
                return Err(invalid(
                    "logical message window is not a source content prefix",
                ));
            }
        }
    }
    Ok(())
}

fn prefix_ranges(
    programs: &ProgramArena,
    reachable: &HashSet<ProgramId>,
) -> Result<HashMap<ProgramId, (usize, usize)>> {
    let mut children: HashMap<ProgramId, Vec<ProgramId>> = HashMap::new();
    for id in programs.ids().filter(|id| reachable.contains(id)) {
        let parent = programs.node(id)?.prefix.unwrap_or(ProgramId::EMPTY);
        children.entry(parent).or_default().push(id);
    }
    let mut ranges: HashMap<ProgramId, (usize, usize)> = HashMap::new();
    let mut pending = vec![(ProgramId::EMPTY, false)];
    let mut next = 0_usize;
    while let Some((id, leaving)) = pending.pop() {
        if leaving {
            let range = ranges
                .get_mut(&id)
                .ok_or_else(|| invalid("source prefix traversal lost its entry"))?;
            *range = (range.0, next);
        } else {
            ranges.insert(id, (next, next));
            next += 1;
            pending.push((id, true));
            if let Some(own) = children.get(&id) {
                pending.extend(own.iter().rev().map(|id| (*id, false)));
            }
        }
    }
    Ok(ranges)
}

fn invalid(message: &str) -> DatasetError {
    DatasetError::Validation(message.into())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use aiperf_core::segment_store::{LayeredSegmentBuilder, program::ProgramBuilder};

    use super::*;
    use crate::dataset::model::Turn;
    use crate::dataset::program_bindings::MessageWindow;
    use crate::dataset::runtime_dataset::Dataset;
    use crate::dataset::snapshot::PreparedDatasetSnapshot;

    fn dataset(fragments: &[&str], parents: &[Option<usize>]) -> Result<Dataset> {
        let mut store = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let mut conversation = Conversation::new("canonical");
        let mut roots = Vec::new();
        let mut windows = Vec::new();
        for (fragment, parent) in fragments.iter().zip(parents) {
            let handle = store.intern_raw(bytes::Bytes::copy_from_slice(fragment.as_bytes()))?;
            let root = programs.node(
                parent.map(|index| roots[index]),
                &[PromptItem::Transcript(handle)],
                1,
                0,
                &store,
            )?;
            let window = parent.map(|index| windows[index]).unwrap_or(MessageWindow {
                root,
                first_turn: conversation.turns.len(),
            });
            roots.push(root);
            windows.push(window);
            conversation.turns.push(Turn {
                message_program: Some(root),
                message_window: Some(window),
                input_tokens: Some(programs.arena().node(root)?.counts.tokens),
                ..Turn::default()
            });
        }
        let published = store.freeze_with_programs(&mut programs)?;
        Dataset::new(
            vec![conversation],
            published.store,
            published.programs,
            "sequential",
            ConversationContextMode::DeltasWithResponses,
        )
    }

    fn shared_windows() -> Dataset {
        shared_windows_with_turn_extra(None)
    }

    fn shared_windows_with_turn_extra(extra_body: Option<&str>) -> Dataset {
        use crate::dataset::program_bindings::{
            MessagePatchScope, MessageTextPatch, MessageTextTarget, TextEdge,
        };

        let mut store = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let mut roots = Vec::new();
        for (fragment, parent) in [
            (r#"[{"role":"system","content":"sys"}]"#, None),
            (r#"[{"role":"user","content":"one"}]"#, Some(0)),
            (r#"[{"role":"assistant","content":"recorded"}]"#, Some(1)),
            (r#"[{"role":"user","content":"next"}]"#, Some(1)),
        ] {
            let handle = store.intern_raw(fragment.as_bytes()).unwrap();
            let root = programs
                .node(
                    parent.map(|index| roots[index]),
                    &[PromptItem::Transcript(handle)],
                    1,
                    0,
                    &store,
                )
                .unwrap();
            roots.push(root);
        }
        let before = store
            .intern_raw(serde_json::to_vec("[warmup]\n\n").unwrap())
            .unwrap();
        let patch = MessageTextPatch {
            target: MessageTextTarget {
                node: roots[1],
                item: 0,
                message: 0,
            },
            edge: TextEdge::Prefix,
            before: Some(before),
            after: None,
            value: None,
            scope: MessagePatchScope::WarmupOnly,
        };
        let mut conversation = Conversation::new("canonical");
        for (content, window, first_turn) in [(1, 1, 0), (2, 1, 0), (1, 1, 2), (3, 3, 3), (3, 3, 3)]
        {
            let root = roots[content];
            conversation.turns.push(Turn {
                message_program: Some(root),
                message_window: Some(MessageWindow {
                    root: roots[window],
                    first_turn,
                }),
                message_patch: Some(patch),
                input_tokens: Some(programs.arena().node(root).unwrap().counts.tokens),
                max_tokens: Some(19),
                ..Turn::default()
            });
        }
        if let Some(extra_body) = extra_body {
            conversation.turns[0].extra_body =
                Some(store.intern_raw(extra_body.as_bytes()).unwrap());
        }
        let published = store.freeze_with_programs(&mut programs).unwrap();
        Dataset::new(
            vec![conversation],
            published.store,
            published.programs,
            "sequential",
            ConversationContextMode::DeltasWithResponses,
        )
        .unwrap()
    }

    #[test]
    fn shared_content_keeps_explicit_reset_lineage_and_body_views_after_snapshot() {
        use crate::dataset::model::SessionId;
        use crate::dataset::request::{ConversationSession, EndpointRequestMaterializer};
        use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
        use aiperf_core::model::exchange::credit::CreditPhase;
        use aiperf_core::model::exchange::endpoint::Overrides;
        use aiperf_core::registry::registry_id::RegistryId;

        let source = shared_windows();
        assert_eq!(source.programs.len(), 4);
        let bytes = PreparedDatasetSnapshot::from_dataset(&source)
            .unwrap()
            .encode()
            .unwrap();
        let mut restored = PreparedDatasetSnapshot::decode(&bytes)
            .unwrap()
            .restore()
            .unwrap();
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        restored.lower_programs(endpoint.as_ref(), "model").unwrap();
        let id = SessionId::from("canonical");
        let lineage = |index| {
            restored
                .request_program(&id, index)
                .unwrap()
                .0
                .lineage()
                .unwrap()
        };
        assert_eq!(lineage(0), lineage(1));
        assert_eq!(lineage(0).root(), lineage(2).root());
        assert_ne!(lineage(0), lineage(2));
        assert_eq!(lineage(2).first_turn(), 2);
        assert_ne!(lineage(2).root(), lineage(3).root());
        assert_eq!(lineage(3), lineage(4));
        assert_eq!(lineage(3).first_turn(), 3);
        let mut session = ConversationSession::new(Arc::new(restored), id).unwrap();
        for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
            for (index, expected) in [
                (0, vec!["sys", "one"]),
                (1, vec!["sys", "one", "recorded"]),
                (2, vec!["sys", "one"]),
                (3, vec!["sys", "one", "next"]),
                (4, vec!["sys", "one", "next"]),
            ] {
                session.seek_to(index).unwrap();
                let request = session
                    .materialize_prepared(
                        &EndpointRequestMaterializer,
                        endpoint.as_ref(),
                        "model",
                        phase,
                        &Overrides::new(),
                        None,
                    )
                    .unwrap();
                assert!(matches!(
                    request.body,
                    aiperf_core::segment_store::body_plan::RequestBody::Views(_)
                ));
                let body: serde_json::Value =
                    serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
                let actual: Vec<_> = body["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|message| message["content"].as_str().unwrap().to_owned())
                    .collect();
                let mut expected: Vec<_> = expected.into_iter().map(str::to_owned).collect();
                if phase == CreditPhase::Warmup {
                    expected[1] = format!("[warmup]\n\n{}", expected[1]);
                }
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn resident_no_work_pass_elision_matches_explicit_publication_for_source_mixed_and_ordinary() {
        use crate::dataset::request::{ConversationSession, EndpointRequestMaterializer};
        use crate::dataset::runtime_dataset::request_programs::CompileContext;
        use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpoint, RawEndpointConfig};
        use aiperf_core::model::exchange::credit::CreditPhase;
        use aiperf_core::model::exchange::endpoint::Overrides;
        use aiperf_core::registry::registry_id::RegistryId;

        // Reproduce the full pass boundary, including its complete paired
        // validation, so the reference does not share the early return.
        fn empty_pass(dataset: &mut Dataset, context: &mut CompileContext) {
            let mut store = LayeredSegmentBuilder::over(Arc::clone(&dataset.segments)).unwrap();
            context.builder.new_layer(store.write_layer()).unwrap();
            dataset.segments = store
                .freeze_with_programs(&mut context.builder)
                .unwrap()
                .store;
        }
        fn reference(
            mut dataset: Dataset,
            endpoint: &dyn PreparedEndpoint,
            source_only: bool,
        ) -> Dataset {
            let mut context = CompileContext::new(&dataset).unwrap();
            dataset
                .compile_message_programs(endpoint, "model", None, &mut context, None)
                .unwrap();
            if source_only {
                empty_pass(&mut dataset, &mut context);
            } else {
                dataset
                    .compile_delta_programs(endpoint, "model", None, &mut context, None)
                    .unwrap();
            }
            // Every fixture uses delta mode: the snapshot pass was always empty.
            empty_pass(&mut dataset, &mut context);
            dataset
                .compile_static_envelopes(endpoint, "model", &mut context)
                .unwrap();
            if source_only {
                empty_pass(&mut dataset, &mut context);
            } else {
                dataset
                    .compile_warmup_programs(endpoint, "model", &mut context, None)
                    .unwrap();
            }
            dataset
                .compile_request_programs(endpoint, "model", context, None)
                .unwrap();
            dataset
        }
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let media = dataset(
            &[
                r#"[{"role":"user","content":"first"}]"#,
                r#"[{"role":"user","content":[{"type":"text","text":"image"},{"type":"image_url","image_url":{"url":"https://example.invalid/image.png"}}]}]"#,
            ],
            &[None, Some(0)],
        ).unwrap();
        for source in [shared_windows(), media] {
            for kind in 0..3 {
                let mut rows = if kind == 2 {
                    Vec::new()
                } else {
                    source.conversations().to_vec()
                };
                if kind != 0 {
                    let root = source.conversations()[0].turns[0].message_program.unwrap();
                    let [PromptItem::Transcript(handle)] = source.programs.own_items(root).unwrap()
                    else {
                        panic!("one source atom")
                    };
                    let mut ordinary = Conversation::new("ordinary");
                    ordinary.turns = (0..2)
                        .map(|_| Turn {
                            raw_messages: Some(*handle),
                            input_tokens: Some(1),
                            max_tokens: Some(11),
                            ..Turn::default()
                        })
                        .collect();
                    rows.push(ordinary);
                }
                for authored in [false, true] {
                    let mut original = Dataset::new(
                        rows.clone(),
                        Arc::clone(source.segments()),
                        Arc::clone(source.programs()),
                        "sequential",
                        ConversationContextMode::DeltasWithResponses,
                    )
                    .unwrap();
                    if !authored {
                        original = original.without_authored_input_programs();
                    }
                    let expected = reference(original.clone(), endpoint.as_ref(), kind == 0);
                    let mut actual = original;
                    actual.lower_programs(endpoint.as_ref(), "model").unwrap();
                    assert_eq!(actual.conversations(), expected.conversations());
                    assert_eq!(
                        actual.segments.snapshot_layout(),
                        expected.segments.snapshot_layout()
                    );
                    let actual_programs = &actual.request_programs.as_ref().unwrap().arena;
                    let expected_programs = &expected.request_programs.as_ref().unwrap().arena;
                    assert_eq!(
                        actual_programs.ids().collect::<Vec<_>>(),
                        expected_programs.ids().collect::<Vec<_>>()
                    );
                    for id in actual_programs.ids() {
                        assert_eq!(
                            actual_programs.node(id).unwrap().counts,
                            expected_programs.node(id).unwrap().counts
                        );
                        assert_eq!(
                            actual_programs.own_items(id).unwrap(),
                            expected_programs.own_items(id).unwrap()
                        );
                    }
                    let actual = Arc::new(actual);
                    let expected = Arc::new(expected);
                    for conversation in actual.conversations() {
                        let mut left = ConversationSession::new(
                            Arc::clone(&actual),
                            conversation.session_id.clone(),
                        )
                        .unwrap();
                        let mut right = ConversationSession::new(
                            Arc::clone(&expected),
                            conversation.session_id.clone(),
                        )
                        .unwrap();
                        for (index, turn) in conversation.turns.iter().enumerate() {
                            left.seek_to(index).unwrap();
                            right.seek_to(index).unwrap();
                            for phase in [CreditPhase::Profiling, CreditPhase::Warmup] {
                                let left_request = left
                                    .materialize_prepared(
                                        &EndpointRequestMaterializer,
                                        endpoint.as_ref(),
                                        "model",
                                        phase,
                                        &Overrides::new(),
                                        None,
                                    )
                                    .unwrap();
                                let right_request = right
                                    .materialize_prepared(
                                        &EndpointRequestMaterializer,
                                        endpoint.as_ref(),
                                        "model",
                                        phase,
                                        &Overrides::new(),
                                        None,
                                    )
                                    .unwrap();
                                if turn.message_program.is_some() {
                                    assert!(matches!(
                                        left_request.body,
                                        aiperf_core::segment_store::body_plan::RequestBody::Views(
                                            _
                                        )
                                    ));
                                }
                                assert_eq!(
                                    left_request.body.to_wire().unwrap(),
                                    right_request.body.to_wire().unwrap()
                                );
                                assert_eq!(left_request.input_tokens, right_request.input_tokens);
                                assert_eq!(left_request.image_count, right_request.image_count);
                                assert_eq!(left_request.max_tokens, right_request.max_tokens);
                            }
                            match (
                                left.materialize_authored_input_prepared(
                                    endpoint.as_ref(),
                                    "model",
                                ),
                                right.materialize_authored_input_prepared(
                                    endpoint.as_ref(),
                                    "model",
                                ),
                            ) {
                                (Ok(left), Ok(right)) => {
                                    assert_eq!(left.to_wire().unwrap(), right.to_wire().unwrap())
                                }
                                (Err(left), Err(right)) => {
                                    assert_eq!(left.to_string(), right.to_string())
                                }
                                results => panic!("authored projection mismatch: {results:?}"),
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn authored_message_override_refusal_names_the_offending_extra() {
        use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
        use aiperf_core::registry::registry_id::RegistryId;
        use serde_json::{Map, json};

        let registry = EndpointRegistry::builtin().unwrap();
        let check = |config: RawEndpointConfig, turn_extra, expected: &str| {
            let endpoint = registry
                .prepare(&RegistryId::new("chat").unwrap(), config)
                .unwrap();
            let mut source = shared_windows_with_turn_extra(turn_extra);
            let error = source
                .lower_programs(endpoint.as_ref(), "model")
                .unwrap_err();
            let message = error.to_string();
            assert!(message.contains(expected), "{message}");
            for internal in [
                "source-program endpoint did not reserve its prompt",
                "source-program endpoint did not compile independent messages",
            ] {
                assert!(!message.contains(internal), "{message}");
            }
        };
        check(
            RawEndpointConfig {
                extra: Some(Map::from_iter([(
                    "messages".to_owned(),
                    json!([{"role":"user","content":"authored"}]),
                )])),
                ..RawEndpointConfig::default()
            },
            None,
            "--extra-inputs messages",
        );
        check(
            RawEndpointConfig::default(),
            Some(r#"{"messages":[{"role":"user","content":"authored"}]}"#),
            "extra_body.messages",
        );
    }

    #[test]
    fn source_binding_errors_still_fail_and_preserve_previous_resident_binding() {
        use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
        use aiperf_core::registry::registry_id::RegistryId;
        let registry = EndpointRegistry::builtin().unwrap();
        let chat = registry
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let unsupported = registry
            .prepare(
                &RegistryId::new("responses").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let mut source = shared_windows();
        source.lower_programs(chat.as_ref(), "model").unwrap();
        let store = Arc::clone(&source.segments);
        let binding = Arc::clone(source.request_programs.as_ref().unwrap());
        let conversations = source.conversations().to_vec();
        let error = source
            .lower_programs(unsupported.as_ref(), "model")
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("recorded source programs require independently compiled Chat messages")
        );
        assert!(Arc::ptr_eq(&store, &source.segments));
        assert!(Arc::ptr_eq(
            &binding,
            source.request_programs.as_ref().unwrap()
        ));
        assert_eq!(source.conversations(), conversations);
    }

    #[test]
    fn logical_windows_reject_invalid_roots_and_replaced_reply_namespaces() {
        for variant in 0..5 {
            let source = shared_windows();
            let mut conversations = source.conversations().to_vec();
            let turns = &mut conversations[0].turns;
            match variant {
                0 => turns[1].message_window = None,
                1 => turns[1].message_window.as_mut().unwrap().first_turn = 4,
                2 => turns[1].message_window.as_mut().unwrap().root = ProgramId::EMPTY,
                3 => {
                    let unrelated = MessageWindow {
                        root: turns[1].message_program.unwrap(),
                        first_turn: 1,
                    };
                    for index in [1, 2, 3, 4] {
                        turns[index].message_window = Some(unrelated);
                    }
                }
                4 => turns[4].message_window = turns[0].message_window,
                _ => panic!("unexpected test case"),
            }
            let error = Dataset::new(
                conversations,
                source.segments().clone(),
                source.programs().clone(),
                "sequential",
                ConversationContextMode::DeltasWithResponses,
            )
            .err()
            .unwrap();
            if variant == 3 {
                assert!(error.to_string().contains("not a source content prefix"));
            } else if variant == 4 {
                assert!(error.to_string().contains("replaced reply namespace"));
            }
        }
    }

    #[test]
    fn recorded_window_references_survive_snapshot_without_reset_flags() {
        let original = dataset(
            &[
                r#"[{"role":"user","content":"first"}]"#,
                r#"[{"role":"assistant","content":"recorded"}]"#,
                r#"[{"role":"user","content":"replacement"}]"#,
            ],
            &[None, Some(0), None],
        )
        .unwrap();
        let encoded = PreparedDatasetSnapshot::from_dataset(&original)
            .unwrap()
            .encode()
            .unwrap();
        drop(original);
        let restored = PreparedDatasetSnapshot::decode(&encoded)
            .unwrap()
            .restore()
            .unwrap();
        let turns = &restored.conversations()[0].turns;
        assert!(
            turns
                .iter()
                .all(|turn| !turn.reset_context && turn.raw_messages.is_none())
        );
        let roots: Vec<_> = turns
            .iter()
            .map(|turn| turn.message_program.unwrap())
            .collect();
        assert_eq!(
            restored.programs.node(roots[1]).unwrap().prefix,
            Some(roots[0])
        );
        assert_eq!(restored.programs.node(roots[2]).unwrap().prefix, None);
        assert_eq!(
            turns
                .iter()
                .map(|turn| turn.input_tokens.unwrap())
                .collect::<Vec<_>>(),
            [1, 2, 1]
        );
        assert_eq!(restored.programs.item_count(), 3);
    }

    #[test]
    fn restored_source_windows_seek_directly_to_program_body_views() {
        use crate::dataset::model::SessionId;
        use crate::dataset::request::{ConversationSession, EndpointRequestMaterializer};
        use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
        use aiperf_core::model::exchange::credit::CreditPhase;
        use aiperf_core::model::exchange::endpoint::Overrides;
        use aiperf_core::registry::registry_id::RegistryId;

        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let source = dataset(
            &[
                r#"[{"role":"user","content":"first"}]"#,
                r#"[{"role":"assistant","content":"recorded"}]"#,
                r#"[{"role":"user","content":"replacement"}]"#,
            ],
            &[None, Some(0), None],
        )
        .unwrap();
        let archive = PreparedDatasetSnapshot::from_dataset(&source)
            .unwrap()
            .encode()
            .unwrap();
        drop(source);
        let mut restored = PreparedDatasetSnapshot::decode(&archive)
            .unwrap()
            .restore()
            .unwrap();
        restored.lower_programs(endpoint.as_ref(), "model").unwrap();
        let mut session =
            ConversationSession::new(Arc::new(restored), SessionId::from("canonical")).unwrap();
        assert!(!session.should_capture_response());
        for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
            for (index, expected) in [
                (2, vec!["replacement"]),
                (1, vec!["first", "recorded"]),
                (0, vec!["first"]),
            ] {
                session.seek_to(index).unwrap();
                let request = session
                    .materialize_prepared(
                        &EndpointRequestMaterializer,
                        endpoint.as_ref(),
                        "model",
                        phase,
                        &Overrides::new(),
                        None,
                    )
                    .unwrap();
                assert!(matches!(
                    request.body,
                    aiperf_core::segment_store::body_plan::RequestBody::Views(_)
                ));
                assert_eq!(request.input_tokens, Some(expected.len() as u64));
                let body: serde_json::Value =
                    serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
                let contents: Vec<_> = body["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|message| message["content"].as_str().unwrap())
                    .collect();
                assert_eq!(contents, expected);
                let mut overrides = Overrides::new();
                overrides.insert("messages", body["messages"].clone());
                let replaced = session
                    .materialize_prepared(
                        &EndpointRequestMaterializer,
                        endpoint.as_ref(),
                        "model",
                        phase,
                        &overrides,
                        None,
                    )
                    .unwrap();
                assert_eq!(replaced.input_tokens, Some(expected.len() as u64));
            }
        }
    }

    #[test]
    fn unsupported_source_binding_fails_instead_of_history_fallback() {
        use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
        use aiperf_core::registry::registry_id::RegistryId;

        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("messages").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let mut source = dataset(&[r#"[{"role":"user","content":"x"}]"#], &[None]).unwrap();
        assert!(
            source
                .lower_programs(endpoint.as_ref(), "model")
                .unwrap_err()
                .to_string()
                .contains("independently compiled Chat messages")
        );
    }

    #[test]
    fn source_fragments_reject_malformed_tool_result_ids() {
        for fragment in [
            r#"[{"role":"tool","content":"x"}]"#,
            r#"[{"role":"tool","tool_call_id":null,"content":"x"}]"#,
            r#"[{"role":"tool","tool_call_id":"","content":"x"}]"#,
            r#"[{"role":"tool","tool_call_id":12,"content":"x"}]"#,
        ] {
            let error = dataset(&[fragment], &[None]).err().unwrap();
            assert!(
                error
                    .to_string()
                    .contains("missing or invalid tool_call_id")
            );
        }
    }

    #[test]
    fn recorded_tool_results_need_no_live_reply_capture() {
        use crate::dataset::model::SessionId;
        use crate::dataset::request::{ConversationSession, EndpointRequestMaterializer};
        use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
        use aiperf_core::model::exchange::credit::CreditPhase;
        use aiperf_core::model::exchange::endpoint::Overrides;
        use aiperf_core::registry::registry_id::RegistryId;

        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let mut source = dataset(
            &[r#"[{"role":"tool","tool_call_id":"recorded","content":"x"}]"#],
            &[None],
        )
        .unwrap();
        source.lower_programs(endpoint.as_ref(), "model").unwrap();
        let mut session =
            ConversationSession::new(Arc::new(source), SessionId::from("canonical")).unwrap();
        assert!(!session.should_capture_response());
        session.advance_to(0).unwrap();
        let request = session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                "model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap();
        let body: serde_json::Value =
            serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
        assert_eq!(body["messages"][0]["tool_call_id"], "recorded");
    }

    #[test]
    fn source_window_counts_and_tools_preserve_each_recorded_mode() {
        use crate::dataset::model::SessionId;
        use crate::dataset::request::{ConversationSession, EndpointRequestMaterializer};
        use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
        use aiperf_core::model::exchange::credit::CreditPhase;
        use aiperf_core::model::exchange::endpoint::Overrides;
        use aiperf_core::registry::registry_id::RegistryId;

        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let base = dataset(
            &[
                r#"[{"role":"user","content":"first"}]"#,
                r#"[{"role":"assistant","content":"recorded"}]"#,
                r#"[{"role":"user","content":"replacement"}]"#,
            ],
            &[None, Some(0), None],
        )
        .unwrap();
        let mut store = LayeredSegmentBuilder::over(Arc::clone(&base.segments)).unwrap();
        let tools = store.intern_raw(bytes::Bytes::from_static(
            br#"[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}]"#
        )).unwrap();
        let store: Arc<dyn SegmentStore> = Arc::new(store.freeze().unwrap());
        for mode in [
            ConversationContextMode::DeltasWithResponses,
            ConversationContextMode::MessageArrayWithResponses,
        ] {
            let inherited = mode == ConversationContextMode::DeltasWithResponses;
            let mut conversations = base.conversations().to_vec();
            conversations[0].turns[0].tools = Some(tools);
            conversations[0].turns[0].tool_tokens = 7;
            let mut source = Dataset::new(
                conversations,
                Arc::clone(&store),
                Arc::clone(&base.programs),
                "sequential",
                mode,
            )
            .unwrap();
            source.lower_programs(endpoint.as_ref(), "model").unwrap();
            let mut session =
                ConversationSession::new(Arc::new(source), SessionId::from("canonical")).unwrap();
            for (index, tokens) in [(1, 2), (2, 1)] {
                session.seek_to(index).unwrap();
                let request = session
                    .materialize_prepared(
                        &EndpointRequestMaterializer,
                        endpoint.as_ref(),
                        "model",
                        CreditPhase::Profiling,
                        &Overrides::new(),
                        None,
                    )
                    .unwrap();
                let body: serde_json::Value =
                    serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
                assert_eq!(body.get("tools").is_some(), inherited);
                let expected = Some(tokens + if inherited { 7 } else { 0 });
                assert_eq!(request.input_tokens, expected);
                let mut overrides = Overrides::new();
                overrides.insert("messages", body["messages"].clone());
                let replaced = session
                    .materialize_prepared(
                        &EndpointRequestMaterializer,
                        endpoint.as_ref(),
                        "model",
                        CreditPhase::Profiling,
                        &overrides,
                        None,
                    )
                    .unwrap();
                assert_eq!(replaced.input_tokens, expected);
            }
        }
    }

    #[test]
    fn rejects_non_message_fragment_shapes() {
        for fragment in [r#"{"role":"user"}"#, r#"[1]"#, r#"[null]"#] {
            assert!(dataset(&[fragment], &[None]).is_err());
        }
    }

    #[test]
    fn rejects_mixed_reset_and_reference_representations() {
        let original = dataset(&[r#"[{"role":"user","content":"x"}]"#], &[None]).unwrap();
        let mut conversations = original.conversations().to_vec();
        conversations[0].turns[0].reset_context = true;
        assert!(
            Dataset::new(
                conversations,
                Arc::clone(&original.segments),
                Arc::clone(&original.programs),
                "sequential",
                ConversationContextMode::DeltasWithResponses,
            )
            .is_err()
        );
    }
}
