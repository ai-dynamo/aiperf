// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::dataset::{DatasetSource, LoadConfig};
use crate::graph::dag_source::load_dag_jsonl_program;
use aiperf_core::tokenizers::TiktokenTokenizer;
use serde_json::json;

use super::*;

const NO_BUST: DagReplayOptions<'static> = DagReplayOptions {
    cache_bust_target: CacheBustTarget::None,
    system_prompt: None,
    ignore_eos: false,
    delay_cap_ms: None,
    root_limit: None,
};

/// Compile `rows`, defaulting each conversation to the recorded-history
/// `deltas_with_responses` mode the oracle accumulates without live replies.
async fn compile(mut rows: Value, options: &DagReplayOptions<'_>) -> Result<DagReplaySource> {
    for row in rows.as_array_mut().unwrap() {
        row.as_object_mut()
            .unwrap()
            .entry("context_mode")
            .or_insert_with(|| json!("deltas_with_responses"));
    }
    compile_rows(rows, options).await
}

async fn compile_rows(rows: Value, options: &DagReplayOptions<'_>) -> Result<DagReplaySource> {
    let program = load_dag_jsonl_program(&LoadConfig::new(DatasetSource::Inline(rows)))
        .await
        .map_err(|error| anyhow!(error))?;
    compile_dag_replay(&program, options, &TiktokenTokenizer::builtin())
}

fn decode(dataset: &Dataset, handle: Handle) -> Value {
    let store = dataset.segments();
    serde_json::from_slice(store.bytes(store.view(handle).unwrap()).unwrap()).unwrap()
}

/// The complete message array a turn's prompt program sends.
fn history(dataset: &Dataset, turn: &Turn) -> Vec<Value> {
    let mut chain = Vec::new();
    let mut cursor = turn.message_program;
    while let Some(id) = cursor {
        chain.push(id);
        cursor = dataset.programs().node(id).unwrap().prefix;
    }
    let mut messages = Vec::new();
    for id in chain.into_iter().rev() {
        for item in dataset.programs().own_items(id).unwrap() {
            let PromptItem::Transcript(handle) = item else {
                panic!("dag replay programs hold only transcripts");
            };
            let Value::Array(own) = decode(dataset, *handle) else {
                panic!("transcript fragments are message arrays");
            };
            messages.extend(own);
        }
    }
    messages
}

fn contents(messages: &[Value]) -> Vec<&str> {
    messages
        .iter()
        .map(|message| message["content"].as_str().unwrap())
        .collect()
}

fn conversation<'a>(source: &'a DagReplaySource, id: &str) -> (&'a Conversation, usize) {
    let index = source
        .dataset
        .conversations()
        .iter()
        .position(|conversation| conversation.session_id.as_str() == id)
        .unwrap();
    (&source.dataset.conversations()[index], index)
}

fn user(text: &str) -> Value {
    json!({"role": "user", "content": text})
}

#[tokio::test]
async fn fork_child_extends_the_parent_history_and_inherits_its_tools() {
    let tools = json!([{"type": "function", "function": {"name": "lookup"}}]);
    let source = compile(
        json!([
            {"session_id": "root", "turns": [
                {"messages": [{"role": "system", "content": "sys"}, user("r0")],
                 "tools": tools, "extra": {"temperature": 0.5}, "timestamp": 0},
                {"messages": [{"role": "assistant", "content": "a0"}, user("r1")],
                 "forks": ["fork"], "timestamp": 1000}
            ]},
            {"session_id": "fork", "turns": [
                {"messages": [user("f0")], "max_tokens": 9, "timestamp": 2000},
                {"messages": [user("f1")], "timestamp": 3000}
            ]}
        ]),
        &NO_BUST,
    )
    .await
    .unwrap();
    let (root, _) = conversation(&source, "root");
    let (fork, _) = conversation(&source, "fork");
    assert_eq!(
        contents(&history(&source.dataset, &root.turns[0])),
        ["sys", "r0"]
    );
    // Deltas without responses: recorded history only, no live reply slot.
    assert_eq!(
        contents(&history(&source.dataset, &root.turns[1])),
        ["sys", "r0", "a0", "r1"]
    );
    assert_eq!(
        contents(&history(&source.dataset, &fork.turns[0])),
        ["sys", "r0", "a0", "r1", "f0"]
    );
    assert_eq!(
        contents(&history(&source.dataset, &fork.turns[1])),
        ["sys", "r0", "a0", "r1", "f0", "f1"]
    );
    // The child's first node extends the parent's terminal node.
    let parent_tip = root.turns[1].message_program.unwrap();
    let child_first = fork.turns[0].message_program.unwrap();
    assert_eq!(
        source.dataset.programs().node(child_first).unwrap().prefix,
        Some(parent_tip)
    );
    // Tools are the most recent authored value on the history; extras,
    // output caps and models stay scoped to the authoring turn.
    for turn in root.turns.iter().chain(&fork.turns) {
        assert_eq!(decode(&source.dataset, turn.tools.unwrap()), tools);
    }
    assert_eq!(
        decode(&source.dataset, root.turns[0].extra_body.unwrap()),
        json!({"temperature": 0.5})
    );
    assert!(root.turns[1].extra_body.is_none());
    assert!(fork.turns[0].extra_body.is_none());
    assert_eq!(fork.turns[0].max_tokens, Some(9));
    assert_eq!(fork.turns[1].max_tokens, None);
    assert_eq!(fork.turns[0].timestamp_ms, Some(2000.0));
    // Token counts describe the complete window, inherited prefix included.
    assert_eq!(
        fork.turns[0].input_tokens,
        Some(
            source
                .dataset
                .programs()
                .node(child_first)
                .unwrap()
                .counts
                .tokens
        )
    );
    assert!(fork.turns[0].input_tokens > root.turns[1].input_tokens);

    let fork_meta = &source.conversations[1];
    assert_eq!(fork_meta.parent_conversation_id.as_deref(), Some("root"));
    assert_eq!(fork_meta.replay_scope_id, "root");
    let branch = &source.conversations[0].turns[1].spawn_branch[0];
    assert_eq!(branch.branch_id, "root:1");
    assert!(branch.mode_fork && !branch.background && !branch.overlaps_parent_issue);
    assert_eq!(branch.child_session_ids, ["fork"]);
}

#[tokio::test]
async fn background_fork_inherits_only_the_turns_through_its_fork_point() {
    let source = compile(
        json!([
            {"session_id": "root", "turns": [
                {"messages": [user("r0")], "forks": [{"child": "bg", "background": true}],
                 "timestamp": 0},
                {"messages": [user("r1")], "timestamp": 10}
            ]},
            {"session_id": "bg", "turns": [{"messages": [user("b0")], "timestamp": 5}]}
        ]),
        &NO_BUST,
    )
    .await
    .unwrap();
    let (bg, _) = conversation(&source, "bg");
    assert_eq!(
        contents(&history(&source.dataset, &bg.turns[0])),
        ["r0", "b0"]
    );
    let branch = &source.conversations[0].turns[0].spawn_branch[0];
    assert!(branch.mode_fork && branch.background);
    assert!(
        source.conversations[0].turns[1]
            .join_prerequisite
            .is_empty()
    );
}

#[tokio::test]
async fn spawn_and_pre_session_children_start_fresh_and_join_where_authored() {
    let source = compile(
        json!([
            {"session_id": "root", "pre_session_spawns": ["pre"], "turns": [
                {"messages": [user("r0")], "spawns": [{"children": ["s"], "join_at": 2}],
                 "tools": [{"type": "function"}], "timestamp": 0},
                {"messages": [user("r1")], "spawns": ["bare"], "timestamp": 10},
                {"messages": [user("r2")], "timestamp": 20}
            ]},
            {"session_id": "s", "turns": [{"messages": [user("s0")], "timestamp": 1}]},
            {"session_id": "bare", "turns": [{"messages": [user("x0")], "timestamp": 11}]},
            {"session_id": "pre", "turns": [{"messages": [user("p0")], "timestamp": 0}]}
        ]),
        &NO_BUST,
    )
    .await
    .unwrap();
    for (id, text) in [("s", "s0"), ("bare", "x0"), ("pre", "p0")] {
        let (child, _) = conversation(&source, id);
        assert_eq!(contents(&history(&source.dataset, &child.turns[0])), [text]);
        // A fresh session does not inherit the parent's tools.
        assert!(child.turns[0].tools.is_none(), "{id}");
    }
    let root = &source.conversations[0];
    let declared: Vec<_> = root
        .turns
        .iter()
        .flat_map(|turn| &turn.spawn_branch)
        .map(|branch| {
            (
                branch.branch_id.as_str(),
                branch.source_order,
                branch.mode_fork,
                branch.background,
                branch.overlaps_parent_issue,
            )
        })
        .collect();
    assert_eq!(
        declared,
        [
            ("root:pre", 0, false, false, true),
            ("root:0", 1, false, false, false),
            ("root:1", 2, false, false, false),
        ]
    );
    assert!(root.turns[0].spawn_branch[0].branch_id == "root:pre");
    let joins: Vec<Vec<_>> = root
        .turns
        .iter()
        .map(|turn| {
            turn.join_prerequisite
                .iter()
                .map(|join| (join.branch_id.as_str(), join.child_session_ids.clone()))
                .collect()
        })
        .collect();
    assert_eq!(
        joins,
        [
            vec![],
            vec![],
            vec![
                ("root:0", vec!["s".to_owned()]),
                ("root:1", vec!["bare".to_owned()])
            ],
        ]
    );
    for id in ["s", "bare", "pre"] {
        let meta = source
            .conversations
            .iter()
            .find(|conversation| conversation.session_id == id)
            .unwrap();
        assert_eq!(meta.parent_conversation_id.as_deref(), Some("root"));
        assert_eq!(meta.replay_scope_id, "root");
    }
    let trees = tree_roots_after_index_check(&source.conversations);
    assert_eq!(trees, ["root"]);
}

/// The shared session-tree index accepts the metadata (the engine's tree
/// builder runs the same index first).
fn tree_roots_after_index_check(conversations: &[ReconstructedConversation]) -> Vec<String> {
    crate::agentx::trajectory_snapshot::CanonicalTraceIndex::build(conversations).unwrap();
    conversations
        .iter()
        .filter(|conversation| conversation.parent_conversation_id.is_none())
        .map(|conversation| conversation.session_id.clone())
        .collect()
}

#[tokio::test]
async fn authored_request_fields_reach_each_turn_and_ignore_eos_defers_to_the_author() {
    let source = compile(
        json!([{"session_id": "root", "turns": [
            {"messages": [user("r0")], "model": "m-override", "streaming": false,
             "raw_system": [{"type": "text", "text": "vendor"}],
             "extra_headers": {"x-tenant": "t"}, "request_parameters": {"api-version": "1"},
             "extra": {"top_p": 0.1}, "delay": 250, "timestamp": 0},
            {"messages": [user("r1")], "extra": {"ignore_eos": false}, "delay": 5000}
        ]}]),
        &DagReplayOptions {
            ignore_eos: true,
            delay_cap_ms: Some(1000.0),
            ..NO_BUST
        },
    )
    .await
    .unwrap();
    let turns = &source.dataset.conversations()[0].turns;
    let dataset = &source.dataset;
    assert_eq!(turns[0].model.as_ref().unwrap().as_str(), "m-override");
    assert_eq!(turns[0].streaming, Some(false));
    assert_eq!(
        decode(dataset, turns[0].extra_headers.unwrap()),
        json!({"x-tenant": "t"})
    );
    assert_eq!(
        decode(dataset, turns[0].request_parameters.unwrap()),
        json!({"api-version": "1"})
    );
    assert_eq!(
        decode(dataset, turns[0].extra_body.unwrap()),
        json!({"top_p": 0.1, "ignore_eos": true})
    );
    assert_eq!(
        decode(dataset, turns[1].extra_body.unwrap()),
        json!({"ignore_eos": false})
    );
    // Vendor system blocks are conversation-level: the latest authored value.
    assert_eq!(
        decode(dataset, turns[1].raw_system.unwrap()),
        json!([{"type": "text", "text": "vendor"}])
    );
    assert!(turns[1].model.is_none() && turns[1].extra_headers.is_none());
    assert_eq!(turns[0].delay_ms, Some(250.0));
    assert_eq!(turns[1].delay_ms, Some(1000.0), "the delay cap applies");
    assert_eq!(turns[1].timestamp_ms, None, "absent timestamps stay absent");
    assert_eq!(source.conversations[0].turns[1].delay_ms, Some(1000.0));
}

#[tokio::test]
async fn cache_bust_marks_each_tree_root_once_and_forks_reuse_the_parent_marker() {
    let source = compile(
        json!([
            {"session_id": "root", "turns": [
                {"messages": [{"role": "system", "content": "sys"}, user("r0")],
                 "forks": ["fork"], "spawns": ["spawn"], "timestamp": 0}
            ]},
            {"session_id": "fork", "turns": [{"messages": [user("f0")]}]},
            {"session_id": "spawn", "turns": [{"messages": [user("s0")]}]}
        ]),
        &DagReplayOptions {
            cache_bust_target: CacheBustTarget::FirstTurnPrefix,
            ..NO_BUST
        },
    )
    .await
    .unwrap();
    let (root, _) = conversation(&source, "root");
    let (fork, _) = conversation(&source, "fork");
    let (spawn, _) = conversation(&source, "spawn");
    let root_patch = root.turns[0].message_patch.unwrap();
    // FIRST_TURN_PREFIX marks the first user message, not the system message.
    let carrier = root_patch.target.node;
    assert_eq!(
        decode(
            &source.dataset,
            match source.dataset.programs().own_items(carrier).unwrap() {
                [PromptItem::Transcript(handle)] => *handle,
                other => panic!("unexpected carrier items {other:?}"),
            }
        ),
        json!([user("r0")])
    );
    assert_eq!(fork.turns[0].message_patch, Some(root_patch));
    let spawn_patch = spawn.turns[0].message_patch.unwrap();
    assert_ne!(spawn_patch.target.node, carrier);
}

#[tokio::test]
async fn a_child_with_two_parents_and_a_zero_root_limit_fail_closed() {
    let error = compile(
        json!([
            {"session_id": "a", "turns": [{"messages": [user("a")], "spawns": ["c"]}]},
            {"session_id": "b", "turns": [{"messages": [user("b")], "spawns": ["c"]}]},
            {"session_id": "c", "turns": [{"messages": [user("c")]}]}
        ]),
        &NO_BUST,
    )
    .await
    .err()
    .expect("a shared SPAWN child must fail closed")
    .to_string();
    assert!(
        error.contains("SPAWN child of both") && error.contains("does not support"),
        "a shared SPAWN child is valid input the native engine cannot place: {error}"
    );

    let error = compile(
        json!([
            {"session_id": "a", "turns": [{"messages": [user("a")], "forks": ["c"]}]},
            {"session_id": "b", "turns": [{"messages": [user("b")], "spawns": ["c"]}]},
            {"session_id": "c", "turns": [{"messages": [user("c")]}]}
        ]),
        &NO_BUST,
    )
    .await
    .err()
    .expect("a FORK child with a second parent must fail closed")
    .to_string();
    assert!(error.contains("require a single parent"), "{error}");

    let error = compile(
        json!([{"session_id": "a", "turns": [{"messages": [user("a")]}]}]),
        &DagReplayOptions {
            root_limit: Some(0),
            ..NO_BUST
        },
    )
    .await
    .err()
    .expect("a zero root limit must fail closed")
    .to_string();
    assert!(error.contains("root limit"), "{error}");
}

#[tokio::test]
async fn root_limit_keeps_whole_trees_of_the_first_roots() {
    let source = compile(
        json!([
            {"session_id": "a", "turns": [{"messages": [user("a")], "spawns": ["a-child"]}]},
            {"session_id": "b", "turns": [{"messages": [user("b")], "spawns": ["b-child"]}]},
            {"session_id": "a-child", "turns": [{"messages": [user("ac")]}]},
            {"session_id": "b-child", "turns": [{"messages": [user("bc")]}]}
        ]),
        &DagReplayOptions {
            root_limit: Some(1),
            ..NO_BUST
        },
    )
    .await
    .unwrap();
    let ids: Vec<_> = source
        .conversations
        .iter()
        .map(|conversation| conversation.session_id.as_str())
        .collect();
    assert_eq!(ids, ["a", "a-child"]);
    assert_eq!(source.dataset.conversations().len(), 2);
}

fn lane_options() -> TrajectoryLaneOptions {
    TrajectoryLaneOptions {
        concurrency: 1,
        base_seed: 7,
        start_min_ratio: 0.0,
        start_max_ratio: 0.0,
        allow_dataset_wrap: true,
        cache_bust_enabled: false,
        expected_num_sessions: None,
        full_pass: false,
        total_expected_requests: None,
        expected_duration_sec: None,
    }
}

#[tokio::test]
async fn lane_selection_requires_timestamps_and_starts_at_the_recorded_origin() {
    let untimed = compile(
        json!([{"session_id": "root", "turns": [{"messages": [user("r0")]}]}]),
        &NO_BUST,
    )
    .await
    .unwrap();
    let error = select_dag_replay_lanes(&untimed.conversations, &lane_options(), false, None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("timestamp"), "{error}");

    // A tree whose only timestamps are on a child still has a timeline.
    let timed = compile(
        json!([
            {"session_id": "root", "turns": [
                {"messages": [user("r0")], "spawns": ["s"], "timestamp": 0},
                {"messages": [user("r1")], "timestamp": 100}
            ]},
            {"session_id": "s", "turns": [{"messages": [user("s0")], "timestamp": 50}]}
        ]),
        &NO_BUST,
    )
    .await
    .unwrap();
    let lanes =
        select_dag_replay_lanes(&timed.conversations, &lane_options(), false, None).unwrap();
    assert_eq!(lanes.lanes.len(), 1);
    assert_eq!(lanes.lanes[0].root_id, "root");
    assert_eq!(lanes.lanes[0].members[0].next_turn_index, 0);
    assert_eq!(lanes.recycle_roots, ["root"]);
}

#[tokio::test]
async fn live_response_context_modes_fail_closed() {
    for mode in [
        None,
        Some("deltas_without_responses"),
        Some("message_array_without_responses"),
    ] {
        let mut row = json!({"session_id": "root", "turns": [{"messages": [user("r0")]}]});
        if let Some(mode) = mode {
            row["context_mode"] = json!(mode);
        }
        let error = compile_rows(json!([row]), &NO_BUST)
            .await
            .err()
            .expect("live-response modes must fail closed")
            .to_string();
        assert!(
            error.contains("live server replies") && error.contains("deltas_with_responses"),
            "{mode:?}: {error}"
        );
    }
}

#[tokio::test]
async fn message_array_turns_send_only_their_own_array_and_tools() {
    let tools = json!([{"type": "function", "function": {"name": "lookup"}}]);
    let source = compile(
        json!([
            {"session_id": "root", "context_mode": "message_array_with_responses", "turns": [
                {"messages": [{"role": "system", "content": "sys"}, user("u0")],
                 "tools": tools, "timestamp": 0, "spawns": ["sub"]},
                {"messages": [{"role": "system", "content": "sys"}, user("u0"),
                              {"role": "assistant", "content": "a0"}, user("u1")],
                 "timestamp": 10},
                {"messages": [{"role": "system", "content": "sys2"}, user("v0")],
                 "timestamp": 20}
            ]},
            {"session_id": "sub", "turns": [{"messages": [user("s0")], "timestamp": 5}]}
        ]),
        &DagReplayOptions {
            cache_bust_target: CacheBustTarget::FirstTurnPrefix,
            ..NO_BUST
        },
    )
    .await
    .unwrap();
    let (root, _) = conversation(&source, "root");
    assert_eq!(
        root.context_mode,
        Some(ConversationContextMode::MessageArrayWithResponses)
    );
    assert_eq!(
        contents(&history(&source.dataset, &root.turns[0])),
        ["sys", "u0"]
    );
    assert_eq!(
        contents(&history(&source.dataset, &root.turns[1])),
        ["sys", "u0", "a0", "u1"]
    );
    assert_eq!(
        contents(&history(&source.dataset, &root.turns[2])),
        ["sys2", "v0"]
    );
    // An array extending the previous one extends its program; a divergent
    // array opens a fresh window. Tools are each turn's own.
    assert_eq!(
        source
            .dataset
            .programs()
            .node(root.turns[1].message_program.unwrap())
            .unwrap()
            .prefix
            .map(|_| root.turns[1].message_window.unwrap().first_turn),
        Some(0)
    );
    assert_eq!(root.turns[2].message_window.unwrap().first_turn, 2);
    assert!(root.turns[0].tools.is_some());
    assert!(root.turns[1].tools.is_none());
    for turn in &root.turns {
        assert_eq!(
            turn.input_tokens,
            Some(
                source
                    .dataset
                    .programs()
                    .node(turn.message_program.unwrap())
                    .unwrap()
                    .counts
                    .tokens
            )
        );
    }
    // The marker rides the first user message of each window.
    let carrier = |turn: &Turn| turn.message_patch.unwrap().target.node;
    assert_eq!(carrier(&root.turns[0]), carrier(&root.turns[1]));
    assert_ne!(carrier(&root.turns[1]), carrier(&root.turns[2]));

    let error = compile(
        json!([
            {"session_id": "root", "context_mode": "message_array_with_responses",
             "turns": [{"messages": [user("u0")], "forks": ["f"]}]},
            {"session_id": "f", "turns": [{"messages": [user("f0")]}]}
        ]),
        &NO_BUST,
    )
    .await
    .err()
    .expect("a message-array FORK parent must fail closed")
    .to_string();
    assert!(error.contains("FORK"), "{error}");
}

#[tokio::test]
async fn a_message_array_fork_child_fails_closed() {
    // Oracle `validate_fork_targets_not_payload_isolated`: the child's
    // isolated arrays would drop the context the FORK carries.
    let error = compile(
        json!([
            {"session_id": "root", "turns": [
                {"messages": [user("r0")], "forks": ["f"], "timestamp": 0}
            ]},
            {"session_id": "f", "context_mode": "message_array_with_responses",
             "turns": [{"messages": [user("f0")]}]}
        ]),
        &NO_BUST,
    )
    .await
    .err()
    .expect("a message-array FORK child must fail closed")
    .to_string();
    assert!(
        error.contains("\"f\" is a FORK target") && error.contains("SPAWN"),
        "{error}"
    );
    // The same child mode is valid on a SPAWN branch.
    compile(
        json!([
            {"session_id": "root", "turns": [
                {"messages": [user("r0")], "spawns": ["s"], "timestamp": 0}
            ]},
            {"session_id": "s", "context_mode": "message_array_with_responses",
             "turns": [{"messages": [user("s0")]}]}
        ]),
        &NO_BUST,
    )
    .await
    .expect("a message-array SPAWN child compiles");
}

#[tokio::test]
async fn the_run_system_prompt_heads_every_fresh_history() {
    let options = DagReplayOptions {
        system_prompt: Some("RUN"),
        ..NO_BUST
    };
    let rows = json!([
        {"session_id": "root", "turns": [
            {"messages": [{"role": "system", "content": "sys", "name": "x"}, user("r0")],
             "timestamp": 0},
            {"messages": [{"role": "assistant", "content": "a0"}, user("r1")],
             "forks": ["fork"], "spawns": ["spawn"], "timestamp": 1000}
        ]},
        {"session_id": "fork", "turns": [{"messages": [user("f0")]}]},
        {"session_id": "spawn", "turns": [{"messages": [user("s0")]}]},
        {"session_id": "parts", "turns": [
            {"messages": [{"role": "system", "content": [{"type": "text", "text": "p"}]},
                          user("q0")], "timestamp": 0}
        ]},
        {"session_id": "blank", "turns": [
            {"messages": [{"role": "system", "content": ""}, user("b0")], "timestamp": 0}
        ]}
    ]);
    let plain = compile(rows.clone(), &NO_BUST).await.unwrap();
    let source = compile(rows, &options).await.unwrap();
    let (root, _) = conversation(&source, "root");
    let (fork, _) = conversation(&source, "fork");
    let (spawn, _) = conversation(&source, "spawn");
    let (parts, _) = conversation(&source, "parts");
    let (blank, _) = conversation(&source, "blank");
    // Merged into the authored leading system message, keeping its members
    // and their order.
    let merged = json!({"role": "system", "content": "RUN\n\nsys", "name": "x"});
    assert_eq!(history(&source.dataset, &root.turns[0])[0], merged);
    assert_eq!(
        serde_json::to_string(&history(&source.dataset, &root.turns[0])[0]).unwrap(),
        r#"{"role":"system","content":"RUN\n\nsys","name":"x"}"#
    );
    assert_eq!(
        contents(&history(&source.dataset, &root.turns[1]))[1..],
        ["r0", "a0", "r1"]
    );
    // A FORK child continues the parent's headed history: one head, no copy.
    let forked = history(&source.dataset, &fork.turns[0]);
    assert_eq!(forked[0], merged);
    assert_eq!(contents(&forked)[1..], ["r0", "a0", "r1", "f0"]);
    // A fresh SPAWN history without a system message gains one.
    assert_eq!(
        history(&source.dataset, &spawn.turns[0]),
        [json!({"role": "system", "content": "RUN"}), user("s0")]
    );
    assert_eq!(
        history(&source.dataset, &parts.turns[0])[0],
        json!({"role": "system", "content": [
            {"type": "text", "text": "RUN"}, {"type": "text", "text": "p"}
        ]})
    );
    assert_eq!(
        history(&source.dataset, &blank.turns[0])[0],
        json!({"role": "system", "content": "RUN"})
    );
    // The prompt's tokens count toward every headed history.
    let (plain_root, _) = conversation(&plain, "root");
    let (plain_spawn, _) = conversation(&plain, "spawn");
    assert!(root.turns[0].input_tokens > plain_root.turns[0].input_tokens);
    assert!(root.turns[1].input_tokens > plain_root.turns[1].input_tokens);
    assert!(spawn.turns[0].input_tokens > plain_spawn.turns[0].input_tokens);
    for turn in root.turns.iter().chain(&fork.turns).chain(&spawn.turns) {
        assert_eq!(
            turn.input_tokens,
            Some(
                source
                    .dataset
                    .programs()
                    .node(turn.message_program.unwrap())
                    .unwrap()
                    .counts
                    .tokens
            )
        );
    }
    // No conversation-level system prompt: the program carries it.
    assert!(root.system.is_none() && spawn.system.is_none());
}

#[tokio::test]
async fn the_run_system_prompt_heads_each_message_array_request() {
    let source = compile(
        json!([{"session_id": "root", "context_mode": "message_array_with_responses",
                "turns": [
            {"messages": [user("u0")], "timestamp": 0},
            {"messages": [user("u0"), {"role": "assistant", "content": "a0"}, user("u1")],
             "timestamp": 10},
            {"messages": [{"role": "system", "content": "s2"}, user("v0")], "timestamp": 20}
        ]}]),
        &DagReplayOptions {
            system_prompt: Some("RUN"),
            ..NO_BUST
        },
    )
    .await
    .unwrap();
    let (root, _) = conversation(&source, "root");
    assert_eq!(
        contents(&history(&source.dataset, &root.turns[0])),
        ["RUN", "u0"]
    );
    assert_eq!(
        contents(&history(&source.dataset, &root.turns[1])),
        ["RUN", "u0", "a0", "u1"]
    );
    assert_eq!(
        contents(&history(&source.dataset, &root.turns[2])),
        ["RUN\n\ns2", "v0"]
    );
    // An extending array still extends the previous program.
    assert_eq!(root.turns[1].message_window.unwrap().first_turn, 0);
    assert_eq!(root.turns[2].message_window.unwrap().first_turn, 2);
}

#[tokio::test]
async fn system_cache_bust_targets_mark_the_run_system_prompt() {
    let source = compile(
        json!([
            {"session_id": "root", "turns": [
                {"messages": [user("r0")], "forks": ["fork"], "timestamp": 0}
            ]},
            {"session_id": "fork", "turns": [{"messages": [user("f0")]}]}
        ]),
        &DagReplayOptions {
            cache_bust_target: CacheBustTarget::SystemPrefix,
            system_prompt: Some("RUN"),
            ..NO_BUST
        },
    )
    .await
    .unwrap();
    let (root, _) = conversation(&source, "root");
    let (fork, _) = conversation(&source, "fork");
    let patch = root.turns[0].message_patch.unwrap();
    assert_eq!(
        decode(
            &source.dataset,
            match source
                .dataset
                .programs()
                .own_items(patch.target.node)
                .unwrap()
            {
                [PromptItem::Transcript(handle)] => *handle,
                other => panic!("unexpected carrier items {other:?}"),
            }
        ),
        json!([{"role": "system", "content": "RUN"}]),
        "oracle sub-path 2: the marker rides the run system prompt"
    );
    assert_eq!(fork.turns[0].message_patch, Some(patch));
}

/// The single-walk FORK ordering reproduces the layered repeated-pass order
/// (each pass compiles, in source order, every pending session whose FORK
/// parent is already compiled), so interned segment and program order is
/// unchanged; output order stays the source order and every child extends its
/// parent's forking tip.
#[tokio::test]
async fn fork_compile_order_matches_the_layered_pass_order_and_keeps_parent_tips() {
    fn layered(
        program: &DagJsonlProgram,
        selected: &[usize],
        edges: &HashMap<&str, ChildEdge<'_>>,
    ) -> Vec<usize> {
        let mut done: HashSet<&str> = HashSet::new();
        let mut order = Vec::new();
        let mut pending = selected.to_vec();
        while !pending.is_empty() {
            let mut deferred = Vec::new();
            for index in pending {
                let id = program.conversations[index].session_id.as_str();
                match edges.get(id) {
                    Some(edge) if edge.fork_turn.is_some() && !done.contains(edge.parent) => {
                        deferred.push(index);
                    }
                    _ => {
                        done.insert(id);
                        order.push(index);
                    }
                }
            }
            pending = deferred;
        }
        order
    }
    let session = |id: &str, forks: &[&str]| {
        let mut turn = json!({"messages": [user(&format!("{id}0"))], "timestamp": 0});
        if !forks.is_empty() {
            turn["forks"] = json!(forks);
        }
        json!({"session_id": id, "context_mode": "deltas_with_responses", "turns": [turn]})
    };
    // A three-deep FORK chain a -> b -> c, a sibling fork d of a, and an
    // unrelated root r, in several source orders.
    let sessions = [
        session("a", &["b", "d"]),
        session("b", &["c"]),
        session("c", &[]),
        session("d", &[]),
        session("r", &[]),
    ];
    for permutation in [
        [0, 1, 2, 3, 4],
        [2, 1, 0, 3, 4],
        [2, 4, 3, 1, 0],
        [1, 2, 4, 0, 3],
        [3, 2, 1, 4, 0],
    ] {
        let rows = Value::Array(permutation.iter().map(|&i| sessions[i].clone()).collect());
        let program = load_dag_jsonl_program(&LoadConfig::new(DatasetSource::Inline(rows.clone())))
            .await
            .unwrap();
        let edges = child_edges(&program).unwrap();
        let selected: Vec<usize> = (0..program.conversations.len()).collect();
        assert_eq!(
            fork_compile_order(&program, &selected, &edges).unwrap(),
            layered(&program, &selected, &edges),
            "{permutation:?}"
        );

        let source = compile_rows(rows, &NO_BUST).await.unwrap();
        let ids: Vec<&str> = source
            .dataset
            .conversations()
            .iter()
            .map(|conversation| conversation.session_id.as_str())
            .collect();
        let expected: Vec<&str> = permutation
            .iter()
            .map(|&i| ["a", "b", "c", "d", "r"][i])
            .collect();
        assert_eq!(ids, expected, "output keeps the source order");
        let (c, _) = conversation(&source, "c");
        assert_eq!(
            contents(&history(&source.dataset, &c.turns[0])),
            ["a0", "b0", "c0"]
        );
        for (child, parent) in [("b", "a"), ("c", "b"), ("d", "a")] {
            let (child, _) = conversation(&source, child);
            let (parent, _) = conversation(&source, parent);
            assert_eq!(
                source
                    .dataset
                    .programs()
                    .node(child.turns[0].message_program.unwrap())
                    .unwrap()
                    .prefix,
                parent.turns[0].message_program,
                "a FORK child extends its parent's forking tip"
            );
        }
    }
}

/// Oracle sub-path 1, as on the native linear route: an authored `raw_system`
/// anywhere in the session carries a `system_*` marker, so no message is
/// marked; a prefix marker still rides a run system prompt at the head.
#[tokio::test]
async fn system_cache_bust_targets_mark_an_authored_raw_system() {
    let rows = || {
        json!([
            {"session_id": "root", "turns": [
                {"messages": [{"role": "system", "content": "SYS"}, user("r0")],
                 "timestamp": 0},
                {"messages": [user("r1")], "forks": ["fork"],
                 "raw_system": [{"type": "text", "text": "VENDOR"}]}
            ]},
            {"session_id": "fork", "turns": [{"messages": [user("f0")]}]}
        ])
    };
    for target in [
        CacheBustTarget::SystemPrefix,
        CacheBustTarget::SystemSuffix,
        CacheBustTarget::WarmupIsolationSystem,
    ] {
        let source = compile(
            rows(),
            &DagReplayOptions {
                cache_bust_target: target,
                ..NO_BUST
            },
        )
        .await
        .unwrap();
        for conversation in source.dataset.conversations() {
            for turn in &conversation.turns {
                assert_eq!(turn.message_patch, None, "{target:?}");
            }
        }
    }
    // A suffix marker lands on the trailing system bytes: still raw_system.
    let suffix = compile(
        rows(),
        &DagReplayOptions {
            cache_bust_target: CacheBustTarget::SystemSuffix,
            system_prompt: Some("RUN"),
            ..NO_BUST
        },
    )
    .await
    .unwrap();
    let (root, _) = conversation(&suffix, "root");
    assert_eq!(root.turns[0].message_patch, None);
    // A prefix marker lands on the leading system bytes: the run prompt head.
    let prefix = compile(
        rows(),
        &DagReplayOptions {
            cache_bust_target: CacheBustTarget::SystemPrefix,
            system_prompt: Some("RUN"),
            ..NO_BUST
        },
    )
    .await
    .unwrap();
    let (root, _) = conversation(&prefix, "root");
    let (fork, _) = conversation(&prefix, "fork");
    let patch = root.turns[0].message_patch.unwrap();
    assert_eq!(fork.turns[0].message_patch, Some(patch));
    // Without raw_system the leading authored system message carries it.
    let plain = compile(
        json!([{"session_id": "root", "turns": [
            {"messages": [{"role": "system", "content": "SYS"}, user("r0")], "timestamp": 0}
        ]}]),
        &DagReplayOptions {
            cache_bust_target: CacheBustTarget::SystemSuffix,
            ..NO_BUST
        },
    )
    .await
    .unwrap();
    assert!(
        conversation(&plain, "root").0.turns[0]
            .message_patch
            .is_some()
    );
}

/// AgentPerf v2 authors no `max_tokens` on any turn. Such a turn sends no cap
/// on its profiling request, as the oracle's chat formatter omits an absent
/// `max_tokens`, while the agentic one-token primer still binds the dialect's
/// active generation field (oracle `max_tokens_override`).
#[tokio::test]
async fn uncapped_turns_send_no_cap_but_primers_cap_at_one_token() {
    use crate::dataset::{ConversationSession, EndpointRequestMaterializer};
    use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
    use aiperf_core::model::exchange::credit::CreditPhase;
    use aiperf_core::model::exchange::endpoint::Overrides;
    use std::num::NonZeroU32;
    use std::sync::Arc;

    let tools = json!([{"type": "function", "function": {"name": "lookup"}}]);
    for legacy in [false, true] {
        let source = compile(
            json!([
                {"session_id": "root", "turns": [
                    {"messages": [{"role": "system", "content": "sys"}, user("r0")],
                     "tools": tools, "timestamp": 0, "delay": 0},
                    {"messages": [{"role": "assistant", "content": "a0"}, user("r1")],
                     "spawns": ["child"], "timestamp": 1000, "delay": 0}
                ]},
                {"session_id": "child", "turns": [
                    {"messages": [user("c0")], "timestamp": 1500, "delay": 0}
                ]}
            ]),
            &NO_BUST,
        )
        .await
        .unwrap();
        assert!(
            source
                .dataset
                .conversations()
                .iter()
                .flat_map(|conversation| &conversation.turns)
                .all(|turn| turn.max_tokens.is_none())
        );
        let field = if legacy {
            "max_tokens"
        } else {
            "max_completion_tokens"
        };
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &aiperf_core::registry::EndpointId::new("chat").unwrap(),
                RawEndpointConfig {
                    streaming: true,
                    use_legacy_max_tokens: legacy,
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let mut dataset = source.dataset;
        dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        let dataset = Arc::new(dataset);
        for (id, turns) in [("root", 2), ("child", 1)] {
            let mut session = ConversationSession::new(Arc::clone(&dataset), id.into()).unwrap();
            for turn in 0..turns {
                session.seek_to(turn).unwrap();
                for (phase, limit) in [
                    (CreditPhase::Warmup, NonZeroU32::new(1)),
                    (CreditPhase::Profiling, None),
                ] {
                    let request = session
                        .materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint.as_ref(),
                            "model",
                            phase,
                            &Overrides::new(),
                            limit,
                        )
                        .unwrap_or_else(|error| panic!("{id}[{turn}] {phase:?}: {error}"));
                    let body: Value =
                        serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
                    let expected = limit.map(NonZeroU32::get);
                    assert_eq!(request.max_tokens, expected, "{id}[{turn}] {phase:?}");
                    assert_eq!(
                        body.get(field).and_then(Value::as_u64),
                        expected.map(u64::from),
                        "{id}[{turn}] {phase:?}: {body}"
                    );
                    for other in ["max_tokens", "max_completion_tokens", "max_output_tokens"]
                        .into_iter()
                        .filter(|other| *other != field)
                    {
                        assert!(body.get(other).is_none(), "{body}");
                    }
                    // Tools ride the root's history; a spawn starts fresh.
                    if id == "root" {
                        assert_eq!(body["tools"], tools, "{body}");
                    } else {
                        assert!(body.get("tools").is_none(), "{body}");
                    }
                }
            }
        }
    }
}
