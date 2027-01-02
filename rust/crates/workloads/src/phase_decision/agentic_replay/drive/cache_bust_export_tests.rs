// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cache-bust marker provenance for the raw export: the agentic driver's
//! stamp of the retained minted marker text and snake target onto built turns
//! (oracle `Credit.cache_bust_marker`/`cache_bust_target`), target gating, and
//! handoff/resume mint continuity. Capture/observer/record-row hops are covered
//! by the sibling controls in `execute/capture.rs`, `metrics/observer.rs`,
//! and `records/writers.rs`.

use crate::agentx::handoff::WarmupHandoffMode;
use crate::agentx::loader::SpawnBranch;
use crate::agentx::synth::ChatMessage;
use crate::agentx::trajectory_snapshot::CanonicalTraceIndex;
use crate::dataset::model::ConversationContextMode;
use crate::dataset::program_bindings::{
    MessagePatchScope, MessageTextPatch, MessageTextTarget, MessageWindow, SessionTextValue,
    TextEdge, session_value_key,
};
use crate::phase_decision::agentic_replay::instance::InstanceBook;
use crate::phase_decision::agentic_replay::ledger::AgenticBranchLedger;
use crate::scheduling::scheduled::TurnDispatcher;
use crate::timing::StopConfig;
use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::cache_bust::build_cache_bust_marker;
use aiperf_core::model::exchange::cache_bust::rid_digest;
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::model::exchange::measure::observe::CompletionError;
use aiperf_core::registry::EndpointId;
use async_trait::async_trait;
use bytes::Bytes;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use uuid::Uuid;
use {crate::agentx::loader::ReconstructedConversation, crate::agentx::loader::ReconstructedTurn};
use {
    crate::multiturn::ConversationSource, crate::multiturn::NativeDatasetConversationSource,
    crate::multiturn::PreparedEndpointTableResolver, crate::multiturn::prepare_resident_dataset,
};
use {
    crate::phase_decision::agentic_replay::AgenticPhase,
    crate::phase_decision::agentic_replay::AgenticReplayConfig,
    crate::phase_decision::agentic_replay::new_warmup_handoff_carrier,
};
use {
    crate::phase_decision::agentic_replay::drive::DriveConfig,
    crate::phase_decision::agentic_replay::drive::Driver,
};
use {
    crate::scheduling::agentic_tree::AgenticLanePlan,
    crate::scheduling::agentic_tree::build_tree_specs,
};
use {aiperf_core::dispatch::turn::TurnBuildOptions, aiperf_core::dispatch::turn::TurnToSend};
use {
    aiperf_core::endpoints::EndpointRegistry, aiperf_core::endpoints::PreparedEndpointTable,
    aiperf_core::endpoints::RawEndpointConfig,
};

struct NoopDispatch;

#[async_trait(?Send)]
impl TurnDispatcher for NoopDispatch {
    async fn dispatch_turn(
        &self,
        _turn: TurnToSend,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        Ok(TurnDispatchOutcome {
            completion_error: CompletionError::Absent,
            start_ns: 0,
            end_ns: 1,
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Completed,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            chat_capture: None,
            prompt_tokens: None,
            completion_tokens: Some(0),
            http: Default::default(),
        })
    }
}

fn turn(timestamp_ms: f64, content: &str) -> ReconstructedTurn {
    ReconstructedTurn {
        timestamp_ms: Some(timestamp_ms),
        delay_ms: None,
        api_time_ms: Some(0.0),
        source_trace_id: "trace".into(),
        source_outer_idx: 0,
        source_inner_idx: None,
        source_kind: "weka_main".into(),
        model: "test-model".into(),
        max_tokens: 4,
        raw_messages: vec![ChatMessage::plain("user", content)],
        reset_context: false,
        theoretical_prefix_cache_hit_blocks: 0,
        theoretical_prefix_cache_total_blocks: 1,
        input_kind: None,
        spawn_branch: Vec::new(),
        join_prerequisite: Vec::new(),
    }
}

fn conversation(id: &str, timestamps: &[f64]) -> ReconstructedConversation {
    ReconstructedConversation {
        session_id: id.into(),
        replay_scope_id: id.into(),
        parent_conversation_id: None,
        turns: timestamps
            .iter()
            .enumerate()
            .map(|(index, ts)| turn(*ts, &format!("{id} q{index}")))
            .collect(),
    }
}

fn source(
    conversations: &[ReconstructedConversation],
    target: CacheBustTarget,
    media_uuids: bool,
) -> Box<dyn ConversationSource> {
    let dataset = if media_uuids {
        let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
        let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
        let mut parent_root = None;
        let mut inherited_patch = None;
        let mut dataset_conversations = Vec::new();
        for conversation in conversations {
            let is_parent = conversation.session_id == "root";
            let uuid = if is_parent {
                "parent-media"
            } else {
                "child-media"
            };
            let messages = vec![serde_json::json!({
                "role": "user",
                "content": [{
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AA=="},
                    "uuid": uuid,
                }]
            })];
            let fragment = store
                .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
                .unwrap();
            let root = programs
                .node(
                    parent_root,
                    &[aiperf_core::segment_store::program::PromptItem::Transcript(
                        fragment,
                    )],
                    1,
                    0,
                    &store,
                )
                .unwrap();
            if is_parent {
                inherited_patch = Some(MessageTextPatch {
                    target: MessageTextTarget {
                        node: root,
                        item: 0,
                        message: 0,
                    },
                    edge: TextEdge::Prefix,
                    before: Some(
                        store
                            .intern_raw(Bytes::from(serde_json::to_vec("[rid:").unwrap()))
                            .unwrap(),
                    ),
                    after: Some(
                        store
                            .intern_raw(Bytes::from(serde_json::to_vec("]").unwrap()))
                            .unwrap(),
                    ),
                    value: Some(SessionTextValue {
                        key: session_value_key(0).unwrap(),
                        width: 12,
                    }),
                    scope: MessagePatchScope::All,
                });
            }
            let mut model =
                crate::dataset::model::Conversation::new(conversation.session_id.clone());
            model.turns.push(crate::dataset::model::Turn {
                message_program: Some(root),
                message_window: Some(MessageWindow {
                    root,
                    first_turn: 0,
                }),
                message_patch: inherited_patch,
                timestamp_ms: Some(0.0),
                input_tokens: Some(if is_parent { 1 } else { 2 }),
                ..Default::default()
            });
            dataset_conversations.push(model);
            parent_root = Some(root);
        }
        let published = store.freeze_with_programs(&mut programs).unwrap();
        crate::dataset::Dataset::new(
            dataset_conversations,
            published.store,
            published.programs,
            "sequential",
            ConversationContextMode::DeltasWithResponses,
        )
        .unwrap()
    } else {
        crate::agentx::source_programs::compile_dataset(
            conversations,
            true,
            false,
            target,
            crate::agentx::source_programs::SourceInputCounts::Client(&str::len),
        )
        .unwrap()
    };
    let endpoint_id = EndpointId::new("chat").unwrap();
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &endpoint_id,
            RawEndpointConfig {
                streaming: true,
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let mut table = PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let resolver = Rc::new(
        PreparedEndpointTableResolver::single(
            Rc::new(table),
            PreparedEndpointReference { key, endpoint_id },
        )
        .unwrap(),
    );
    let resident = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        "test-model",
        &crate::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    Box::new(
        NativeDatasetConversationSource::sequential_with_prepared_resolver(
            crate::dataset::ResidentDatasetView::full(resident),
            "test-model",
            1,
            resolver,
        )
        .unwrap()
        .with_cache_bust_media_uuids(media_uuids),
    )
}

/// A one-lane driver whose book mints with `target` (mirroring production,
/// which passes the same configured target to the compile and the mint).
fn driver_with_target(
    rows: &[ReconstructedConversation],
    phase: AgenticPhase,
    target: CacheBustTarget,
) -> Rc<Driver> {
    driver_with_media(rows, phase, target, false)
}

fn driver_with_media(
    rows: &[ReconstructedConversation],
    phase: AgenticPhase,
    target: CacheBustTarget,
    media_uuids: bool,
) -> Rc<Driver> {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let runtime = crate::scheduling::test_util::scheduled_runtime(
        clock,
        0,
        Rc::new(NoopDispatch),
        StopConfig::default(),
        false,
        match phase {
            AgenticPhase::Warmup => crate::timing::Phase::Warmup,
            AgenticPhase::Profiling => crate::timing::Phase::Profiling,
        },
    );
    let trees = Rc::new(build_tree_specs(rows).unwrap());
    let snapshot = CanonicalTraceIndex::build(rows)
        .unwrap()
        .snapshot_at("root", 0.0)
        .unwrap()
        .unwrap();
    let config = AgenticReplayConfig {
        phase,
        system_idle_gap_cap_ms: None,
        burst_phase_starts: false,
        benchmark_id: "cache-bust-export".into(),
        cache_bust_target: target,
        trees,
        concurrency: 1,
        lanes: Arc::new(AgenticLanePlan {
            lanes: vec![snapshot],
            recycle_roots: vec!["root".into()],
            sampler_draws: 1,
            loop_layout: None,
        }),
        cache_warmup_duration_s: None,
        warmup_requests_per_lane: None,
        max_tokens_override: None,
        warmup_handoff: new_warmup_handoff_carrier(),
        root_idle_gap_cap_seconds: None,
    };
    let (shapes, roots) =
        crate::phase_decision::agentic_replay::phase::build_shapes(&config.trees).unwrap();
    let book = Rc::new(RefCell::new(
        InstanceBook::realize_plan(
            &config.lanes,
            &shapes,
            &roots,
            config.benchmark_id.clone(),
            target,
            aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
        )
        .unwrap(),
    ));
    let ledger = Rc::new(RefCell::new(AgenticBranchLedger::default()));
    crate::phase_decision::agentic_replay::phase::register_phase_members(&book, &shapes, &ledger);
    let gate = super::prepare_replay_gate(
        &book.borrow(),
        super::prepare_predecessors(&shapes),
        (phase == AgenticPhase::Profiling)
            .then_some(config.root_idle_gap_cap_seconds)
            .flatten(),
        false,
    )
    .unwrap();
    let driver = Driver::new(
        runtime,
        Rc::new(RefCell::new(source(rows, target, media_uuids))),
        book,
        Rc::new(shapes),
        config.lanes.clone(),
        None,
        DriveConfig {
            phase,
            priming: false,
            chain: false,
            zero_idle: false,
            build_options: TurnBuildOptions {
                phase: match phase {
                    AgenticPhase::Warmup => CreditPhase::Warmup,
                    AgenticPhase::Profiling => CreditPhase::Profiling,
                },
                ..TurnBuildOptions::default()
            },
            quota_per_lane: None,
            recycle_on_drain: false,
            gate_active: false,
            fail_fast: false,
        },
        ledger,
        gate,
    );
    driver.open_leases();
    driver
}

fn request_body(turn: &TurnToSend) -> serde_json::Value {
    serde_json::from_slice(
        &turn
            .request_body
            .as_ref()
            .expect("materialized request body")
            .to_wire()
            .unwrap(),
    )
    .unwrap()
}

fn body_media_uuids(body: &serde_json::Value) -> Vec<String> {
    let mut uuids = Vec::new();
    for message in body["messages"].as_array().into_iter().flatten() {
        for part in message["content"].as_array().into_iter().flatten() {
            if let Some(uuid) = part["uuid"].as_str() {
                uuids.push(uuid.to_owned());
            }
        }
    }
    uuids
}

#[test]
fn stamp_carries_minted_marker_text_snake_target_and_matching_digest() {
    let rows = vec![conversation("root", &[0.0, 10.0])];
    let driver = driver_with_target(
        &rows,
        AgenticPhase::Warmup,
        CacheBustTarget::FirstTurnPrefix,
    );
    let turn = driver.build_next(0, 0).expect("turn builds");
    let text = turn.cache_bust_marker.as_deref().expect("marker stamped");
    assert!(
        text.starts_with("[rid:") && text.ends_with("]\n\n"),
        "{text:?}"
    );
    assert_eq!(turn.cache_bust_target.as_deref(), Some("first_turn_prefix"));
    assert_eq!(turn.credit_phase, CreditPhase::Warmup);
    assert_eq!(
        request_body(&turn)["messages"],
        serde_json::json!([{"role": "user", "content": format!("{text}root q0")}])
    );
    // The stamped text IS the mint retained on the instance, and the bound
    // session scalar is extracted from this text (never the reverse).
    let book = driver.book.borrow();
    let instance = book.lanes[0].as_ref().unwrap();
    assert_eq!(instance.marker_text.as_deref(), Some(text));
    assert_eq!(instance.marker_hex.as_deref(), Some(&text[5..17]));
    drop(book);
    // The mint is untouched: text equals the pure deterministic builder output.
    assert_eq!(
        text,
        build_cache_bust_marker(
            "cache-bust-export",
            0,
            0,
            "root",
            CacheBustTarget::FirstTurnPrefix
        )
        .unwrap()
    );
    // The credit seam chains both fields verbatim.
    let credit = turn.to_issued_credit(1, driver.runtime.now_ns(), None);
    assert_eq!(credit.cache_bust_marker.as_deref(), Some(text));
    assert_eq!(
        credit.cache_bust_target.as_deref(),
        Some("first_turn_prefix")
    );
}

#[test]
fn fork_child_reuses_the_parent_media_digest() {
    let mut parent = conversation("root", &[0.0]);
    parent.turns[0].spawn_branch.push(SpawnBranch {
        branch_id: "fork".into(),
        source_order: 0,
        child_session_ids: vec!["child".into()],
        background: false,
        mode_fork: true,
        start_timestamp_ms: Some(0.0),
        overlaps_parent_issue: false,
    });
    let mut child = conversation("child", &[0.0]);
    child.parent_conversation_id = Some("root".into());
    let rows = vec![parent, child];
    let driver = driver_with_media(
        &rows,
        AgenticPhase::Profiling,
        CacheBustTarget::FirstTurnPrefix,
        true,
    );

    let parent_turn = driver.build_next(0, 0).expect("parent turn builds");
    let child_turn = driver.build_next(0, 1).expect("fork child turn builds");
    let marker = parent_turn
        .cache_bust_marker
        .as_deref()
        .expect("parent marker");
    let digest = rid_digest(marker).unwrap();
    assert!(!digest.is_empty());
    assert_eq!(child_turn.cache_bust_marker.as_deref(), Some(marker));
    let parent_body = request_body(&parent_turn);
    assert_eq!(
        body_media_uuids(&parent_body),
        [format!("parent-media-{digest}")],
        "parent body: {parent_body}"
    );
    let child_body = request_body(&child_turn);
    let parent_messages = parent_body["messages"].as_array().unwrap();
    let child_messages = child_body["messages"].as_array().unwrap();
    assert_eq!(parent_messages.len(), 1, "parent body: {parent_body}");
    assert_eq!(child_messages.len(), 2, "child body: {child_body}");
    assert_eq!(
        parent_messages[0],
        serde_json::json!({
            "role": "user",
            "content": [
                {"type": "text", "text": format!("[rid:{digest}]")},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AA=="},
                    "uuid": format!("parent-media-{digest}"),
                },
            ],
        }),
        "parent body: {parent_body}"
    );
    assert_eq!(
        child_messages[0], parent_messages[0],
        "FORK must retain the complete parent message unchanged: {child_body}"
    );
    assert_eq!(
        child_messages[1],
        serde_json::json!({
            "role": "user",
            "content": [{
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,AA=="},
                "uuid": format!("child-media-{digest}"),
            }],
        }),
        "child body: {child_body}"
    );
    assert_eq!(
        body_media_uuids(&child_body),
        [
            format!("parent-media-{digest}"),
            format!("child-media-{digest}")
        ],
        "child body: {child_body}"
    );
}

#[test]
fn target_none_stamps_no_cache_bust_fields() {
    let rows = vec![conversation("root", &[0.0, 10.0])];
    let driver = driver_with_target(&rows, AgenticPhase::Warmup, CacheBustTarget::None);
    let turn = driver.build_next(0, 0).expect("turn builds");
    assert_eq!(turn.credit_phase, CreditPhase::Warmup);
    assert_eq!(turn.cache_bust_marker, None);
    assert_eq!(turn.cache_bust_target, None);
    assert_eq!(
        request_body(&turn)["messages"],
        serde_json::json!([{"role": "user", "content": "root q0"}])
    );
}

#[test]
fn warmup_isolation_marker_stamps_warmup_turns_only() {
    let rows = vec![conversation("root", &[0.0, 10.0])];
    let warmup = driver_with_target(
        &rows,
        AgenticPhase::Warmup,
        CacheBustTarget::WarmupIsolationFirstTurn,
    );
    let turn = warmup.build_next(0, 0).expect("warmup turn builds");
    assert_eq!(turn.credit_phase, CreditPhase::Warmup);
    assert_eq!(
        request_body(&turn)["messages"],
        serde_json::json!([{"role": "user", "content": "[warmup]\n\nroot q0"}])
    );
    assert_eq!(turn.cache_bust_marker.as_deref(), Some("[warmup]\n\n"));
    assert_eq!(
        turn.cache_bust_target.as_deref(),
        Some("warmup_isolation_first_turn")
    );
    let profiling = driver_with_target(
        &rows,
        AgenticPhase::Profiling,
        CacheBustTarget::WarmupIsolationFirstTurn,
    );
    let turn = profiling.build_next(0, 0).expect("profiling turn builds");
    assert_eq!(turn.credit_phase, CreditPhase::Profiling);
    assert_eq!(
        request_body(&turn)["messages"],
        serde_json::json!([{"role": "user", "content": "root q0"}])
    );
    assert_eq!(turn.cache_bust_marker, None);
    assert_eq!(turn.cache_bust_target, None);
}

#[test]
fn handoff_resume_preserves_marker_text_digest_and_mint_pass() {
    let rows = vec![conversation("root", &[0.0, 10.0])];
    let driver = driver_with_target(
        &rows,
        AgenticPhase::Warmup,
        CacheBustTarget::FirstTurnPrefix,
    );
    let _ = driver.build_next(0, 0).expect("turn builds");
    let trees = Rc::new(build_tree_specs(&rows).unwrap());
    let (shapes, roots) =
        crate::phase_decision::agentic_replay::phase::build_shapes(&trees).unwrap();
    let handoff = {
        let book = driver.book.borrow();
        book.to_handoff(
            &shapes,
            |instance| instance.recorded_prefixes.clone(),
            WarmupHandoffMode::Pressure,
        )
    };
    let handed = handoff.lanes[&0].clone();
    let minted = handed.marker_text.clone().expect("marker text handed off");
    assert_eq!(handed.marker_hex.as_deref(), Some(&minted[5..17]));
    // Resume carries text and digest verbatim (no re-mint, no reconstruction).
    let mut resumed = InstanceBook::resume(
        &handoff,
        &shapes,
        &roots,
        1,
        "cache-bust-export".into(),
        CacheBustTarget::FirstTurnPrefix,
        aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
    )
    .unwrap();
    let instance = resumed.lanes[0].as_ref().unwrap();
    assert_eq!(instance.marker_text.as_deref(), Some(minted.as_str()));
    assert_eq!(instance.marker_hex.as_deref(), handed.marker_hex.as_deref());
    // Mint-pass continuity: the handoff's pass ledger is preserved, so a fresh
    // tree on the same base trace mints pass 1, never replaying pass 0.
    assert_eq!(resumed.recycle_pass.get("root").copied(), Some(0));
    resumed
        .realize_recycle(0, "root", Uuid::new_v4(), &shapes, &roots)
        .unwrap();
    let recycled = resumed.lanes[0].as_ref().unwrap();
    let expected = build_cache_bust_marker(
        "cache-bust-export",
        1,
        0,
        "root",
        CacheBustTarget::FirstTurnPrefix,
    )
    .unwrap();
    assert_eq!(recycled.marker_text.as_deref(), Some(expected.as_str()));
    assert_eq!(recycled.marker_hex.as_deref(), Some(&expected[5..17]));
    assert_eq!(resumed.recycle_pass.get("root").copied(), Some(1));
}
