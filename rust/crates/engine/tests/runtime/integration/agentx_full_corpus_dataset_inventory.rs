// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct authored-corpus inventory, separate from endpoint body serialization.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufWriter, Write};
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::cache_bust::base_trace_id;
use aiperf_core::model::exchange::cache_bust::build_cache_bust_marker;
use aiperf_core::segment_store::program::{ProgramId, PromptItem};
use aiperf_workloads::dataset::Dataset;
use aiperf_workloads::dataset::model::Turn;
use aiperf_workloads::dataset::program_bindings::{MessagePatchScope, TextEdge};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::agentx_full_corpus::{
    BENCHMARK_ID, MODEL, create_output, marked_session, required_path, restore_dataset,
};

fn canonical(value: &Value) -> Value {
    match value {
        Value::Object(fields) => {
            let mut keys: Vec<_> = fields.keys().collect();
            keys.sort();
            Value::Object(
                keys.into_iter()
                    .map(|key| (key.clone(), canonical(&fields[key])))
                    .collect(),
            )
        }
        Value::Array(values) => Value::Array(values.iter().map(canonical).collect()),
        _ => value.clone(),
    }
}

fn fingerprint(value: &Value) -> Result<String> {
    Ok(format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&canonical(value))?)
    ))
}

fn messages(dataset: &Dataset, turn: &Turn) -> Result<Vec<Value>> {
    let arena = dataset.programs();
    let mut chain = Vec::new();
    let mut next = turn
        .message_program
        .context("authored turn has no message program")?;
    while next != ProgramId::EMPTY {
        chain.push(next);
        next = arena.node(next)?.prefix.unwrap_or(ProgramId::EMPTY);
    }
    let mut messages = Vec::new();
    let mut declared_carrier = None;
    for node in chain.into_iter().rev() {
        for (item_index, item) in arena.own_items(node)?.iter().enumerate() {
            let PromptItem::Transcript(handle) = item else {
                anyhow::bail!("authored message program contains a non-transcript item");
            };
            let fragment: Vec<Value> = serde_json::from_slice(
                dataset
                    .segments()
                    .bytes(dataset.segments().view(*handle)?)?,
            )?;
            if let Some(patch) = turn.message_patch
                && patch.target.node == node
                && usize::try_from(patch.target.item)? == item_index
            {
                let index = usize::try_from(patch.target.message)?;
                ensure!(
                    index < fragment.len(),
                    "declared carrier is outside its source fragment"
                );
                ensure!(
                    declared_carrier.is_none(),
                    "duplicate source carrier declaration"
                );
                declared_carrier = Some(messages.len() + index);
                ensure!(
                    patch.edge == TextEdge::Prefix && patch.scope == MessagePatchScope::All,
                    "first-turn-prefix carrier has the wrong edge or phase scope"
                );
            }
            messages.extend(fragment);
        }
    }
    let independently_selected = messages
        .iter()
        .position(|message| message.get("role").and_then(Value::as_str) == Some("user"));
    ensure!(
        declared_carrier == independently_selected,
        "compiled carrier does not select the first authored user message"
    );
    Ok(messages)
}

fn carrier(messages: &[Value]) -> Result<Value> {
    let Some((ordinal, message)) = messages
        .iter()
        .enumerate()
        .find(|(_, message)| message.get("role").and_then(Value::as_str) == Some("user"))
    else {
        return Ok(Value::Null);
    };
    let content = message.get("content").unwrap_or(&Value::Null);
    let kind = match content {
        Value::String(_) => "string",
        Value::Array(_) => "parts",
        Value::Null => "null",
        _ => "other",
    };
    Ok(json!({"ordinal": ordinal, "content_kind": kind, "content_sha256": fingerprint(content)?}))
}

fn append(rows: &mut Vec<u8>, row: &Value, total: &AtomicUsize) -> Result<()> {
    let encoded = serde_json::to_vec(row)?;
    let size = encoded.len() + 1;
    let previous = total.fetch_add(size, Ordering::Relaxed);
    ensure!(
        previous + size <= 1024 * 1024 * 1024,
        "dataset inventory exceeds 1 GiB"
    );
    rows.extend_from_slice(&encoded);
    rows.push(b'\n');
    Ok(())
}

fn expected_marker_for_lane(root: &str, pass: i64, lane: usize) -> String {
    let digest = format!(
        "{:x}",
        Sha256::digest(format!("{BENCHMARK_ID}:{pass}:{lane}:{root}").as_bytes())
    );
    format!("[rid:{}]\n\n", &digest[..12])
}

fn expected_marker(root: &str, pass: i64) -> String {
    expected_marker_for_lane(root, pass, 0)
}

fn check_lane_marker_inputs(
    prepared: &aiperf_workloads::input::dataset_input::PreparedDatasetInput,
) -> Result<Value> {
    let mut markers = HashSet::new();
    let mut passes = HashMap::<&str, i64>::new();
    let mut grid_hash = Sha256::new();
    let mut initial_hash = Sha256::new();
    let mut lanes_without_child = 0;
    for (lane, snapshot) in prepared.agentic_lanes.lanes.iter().enumerate() {
        let root = snapshot.root_id.as_str();
        ensure!(
            prepared.agentic_trees.iter().any(|tree| tree.root == root),
            "lane root lacks canonical tree ownership"
        );
        let child = snapshot
            .members
            .iter()
            .find(|member| member.agent_depth > 0);
        if let Some(child) = child {
            ensure!(
                base_trace_id(&child.template_id) == root,
                "lane child marker root disagrees with explicit snapshot root"
            );
        } else {
            lanes_without_child += 1;
        }
        for pass in [0, 1] {
            let expected = expected_marker_for_lane(root, pass, lane);
            let production = build_cache_bust_marker(
                BENCHMARK_ID,
                pass,
                i64::try_from(lane)?,
                root,
                CacheBustTarget::FirstTurnPrefix,
            )
            .context("lane marker is absent")?;
            ensure!(
                production == expected,
                "lane marker differs from independent expected bytes"
            );
            ensure!(
                Some(production.clone())
                    == build_cache_bust_marker(
                        BENCHMARK_ID,
                        pass,
                        i64::try_from(lane)?,
                        root,
                        CacheBustTarget::FirstTurnPrefix
                    ),
                "lane marker is unstable"
            );
            ensure!(
                markers.insert(production),
                "lane/pass marker collision in actual snapshot grid"
            );
            grid_hash.update(serde_json::to_vec(&json!([lane, pass, root, expected]))?);
            grid_hash.update(b"\n");
        }
        // This separately checks the initial per-root pass sequence, not a
        // claim that controlled passes 0/1 are every lane's actual first pass.
        let pass = passes.entry(root).or_default();
        let expected = expected_marker_for_lane(root, *pass, lane);
        ensure!(
            Some(expected.clone())
                == build_cache_bust_marker(
                    BENCHMARK_ID,
                    *pass,
                    i64::try_from(lane)?,
                    root,
                    CacheBustTarget::FirstTurnPrefix
                ),
            "initial pass marker formula differs"
        );
        initial_hash.update(serde_json::to_vec(&json!([lane, *pass, root, expected]))?);
        initial_hash.update(b"\n");
        *pass += 1;
    }
    Ok(json!({
        "scope":"formula and normalization checks over actual lane inputs; not scheduler propagation",
        "lanes":prepared.agentic_lanes.lanes.len(), "controlled_grid_checks":markers.len(),
        "initial_pass_formula_checks":prepared.agentic_lanes.lanes.len(), "lanes_without_selected_child":lanes_without_child,
        "controlled_grid_sha256":format!("{:x}", grid_hash.finalize()),
        "initial_pass_formula_sha256":format!("{:x}", initial_hash.finalize())
    }))
}

fn select_recorded_turn(
    session: &mut aiperf_workloads::dataset::request::ConversationSession,
    turn_index: usize,
) -> Result<()> {
    for index in 0..=turn_index {
        session.advance_to(index)?;
    }
    Ok(())
}

fn check_cache_bust_witnesses(
    prepared: &mut aiperf_workloads::input::dataset_input::PreparedDatasetInput,
    witnesses: &BTreeMap<&str, (String, usize)>,
) -> Result<Value> {
    use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
    use aiperf_core::model::exchange::credit::CreditPhase;
    use aiperf_core::model::exchange::endpoint::Overrides;
    use aiperf_core::registry::registry_id::RegistryId;
    use aiperf_workloads::dataset::request::EndpointRequestMaterializer;

    let endpoint = EndpointRegistry::builtin()?.prepare(
        &RegistryId::new("chat")?,
        RawEndpointConfig {
            streaming: true,
            use_server_token_count: true,
            per_chunk_usage: false,
            ..RawEndpointConfig::default()
        },
    )?;
    Arc::get_mut(&mut prepared.dataset)
        .context("dataset unexpectedly shared before witness binding")?
        .lower_programs(endpoint.as_ref(), MODEL)?;
    let dataset = &prepared.dataset;
    let view = aiperf_workloads::dataset::ResidentDatasetView::full(dataset.clone());
    let mut checks = 0;
    for (category, (id, turn_index)) in witnesses {
        let conversation = dataset
            .conversations()
            .iter()
            .find(|conversation| conversation.session_id.as_str() == id)
            .context("witness conversation missing")?;
        let turn = &conversation.turns[*turn_index];
        let pristine = messages(dataset, turn)?;
        let before = fingerprint(&Value::Array(pristine.clone()))?;
        let mut retained = Vec::new();
        for pass in [0, 1] {
            let marker = expected_marker(base_trace_id(id), pass);
            let mut expected = pristine.clone();
            if let Some(message) = expected
                .iter_mut()
                .find(|message| message.get("role").and_then(Value::as_str) == Some("user"))
            {
                match message.get_mut("content") {
                    Some(Value::String(text)) => text.insert_str(0, &marker),
                    Some(Value::Array(parts)) => {
                        parts.insert(0, json!({"type":"text", "text":marker.trim()}))
                    }
                    _ => {}
                }
            }
            for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
                let mut session = marked_session(&view, conversation.session_id.clone(), &marker)?;
                select_recorded_turn(&mut session, *turn_index)?;
                let request = session.materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    MODEL,
                    phase,
                    &Overrides::new(),
                    if phase == CreditPhase::Warmup {
                        NonZeroU32::new(1)
                    } else {
                        None
                    },
                )?;
                let wire = request.body.to_wire()?;
                let actual: Value = serde_json::from_slice(&wire)?;
                ensure!(
                    actual.get("messages") == Some(&Value::Array(expected.clone())),
                    "cache-bust witness {category} differs from independently patched pristine messages"
                );
                let repeat = session.materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    MODEL,
                    phase,
                    &Overrides::new(),
                    if phase == CreditPhase::Warmup {
                        NonZeroU32::new(1)
                    } else {
                        None
                    },
                )?;
                ensure!(
                    repeat.body.to_wire()? == wire,
                    "cache-bust witness {category} accumulated on repeated materialization"
                );
                retained.push((request.body, wire));
                checks += 1;
            }
        }
        for (body, wire) in retained {
            ensure!(
                body.to_wire()? == wire,
                "later phase/pass mutated a retained body"
            );
        }
        ensure!(
            fingerprint(&Value::Array(messages(dataset, turn)?))? == before,
            "cache-bust witness changed the immutable source"
        );
    }
    let categories = [
        "root",
        "child",
        "descendant",
        "continuation",
        "reset",
        "empty_reset",
        "deferred_user",
    ];
    Ok(json!({
        "coordinates":witnesses, "phase_pass_checks":checks,
        "absent_categories":categories.into_iter().filter(|category| !witnesses.contains_key(category)).collect::<Vec<_>>()
    }))
}

#[test]
fn canonical_message_fingerprint_preserves_array_order_and_content() -> Result<()> {
    let first = json!([{"role":"user", "content":"é\n[rid:authored]"}, {"role":"assistant", "content":"answer"}]);
    let reordered_keys: Value = serde_json::from_str(
        "[{\"content\":\"é\\n[rid:authored]\",\"role\":\"user\"},{\"content\":\"answer\",\"role\":\"assistant\"}]",
    )?;
    ensure!(fingerprint(&first)? == fingerprint(&reordered_keys)?);
    let mut reversed = first.as_array().unwrap().clone();
    reversed.reverse();
    ensure!(fingerprint(&first)? != fingerprint(&Value::Array(reversed))?);
    ensure!(expected_marker_for_lane("root", 0, 0) != expected_marker_for_lane("root", 0, 1));
    ensure!(expected_marker_for_lane("root", 0, 0) != expected_marker_for_lane("root", 1, 0));
    Ok(())
}

#[test]
fn fresh_witness_selects_nonzero_continuation_and_reset() -> Result<()> {
    use aiperf_workloads::agentx::loader::{ReconstructedConversation, ReconstructedTurn};
    use aiperf_workloads::agentx::source_programs::{SourceInputCounts, compile_dataset};
    use aiperf_workloads::agentx::synth::ChatMessage;
    use aiperf_workloads::dataset::request::ConversationSession;

    let turn = |index: i64, reset_context, text: &str| ReconstructedTurn {
        timestamp_ms: Some(index as f64),
        delay_ms: None,
        api_time_ms: None,
        source_trace_id: "witness".into(),
        source_outer_idx: index,
        source_inner_idx: None,
        source_kind: "weka_main".into(),
        model: MODEL.into(),
        max_tokens: 4,
        raw_messages: vec![ChatMessage::plain("user", text)],
        reset_context,
        theoretical_prefix_cache_hit_blocks: 0,
        theoretical_prefix_cache_total_blocks: 1,
        input_kind: None,
        spawn_branch: Vec::new(),
        join_prerequisite: Vec::new(),
    };
    let mut continuation = turn(1, false, "second");
    continuation
        .raw_messages
        .insert(0, ChatMessage::plain("assistant", "recorded answer"));
    let conversation = ReconstructedConversation {
        session_id: "witness".into(),
        replay_scope_id: "witness".into(),
        parent_conversation_id: None,
        turns: vec![
            turn(0, false, "first"),
            continuation,
            turn(2, true, "replacement"),
        ],
    };
    let mut dataset = compile_dataset(
        &[conversation],
        true,
        false,
        CacheBustTarget::FirstTurnPrefix,
        SourceInputCounts::Client(&str::len),
    )?;
    let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()?.prepare(
        &aiperf_core::registry::registry_id::RegistryId::new("chat")?,
        aiperf_core::endpoints::RawEndpointConfig {
            streaming: true,
            use_server_token_count: true,
            per_chunk_usage: false,
            ..Default::default()
        },
    )?;
    dataset.lower_programs(endpoint.as_ref(), MODEL)?;
    let dataset = Arc::new(dataset);
    let view = aiperf_workloads::dataset::ResidentDatasetView::full(dataset.clone());
    for (index, expected) in [
        (
            1,
            json!([{"role":"user", "content":"first"}, {"role":"assistant", "content":"recorded answer"}, {"role":"user", "content":"second"}]),
        ),
        (2, json!([{"role":"user", "content":"replacement"}])),
    ] {
        let mut session = ConversationSession::new(dataset.clone(), "witness".into())?;
        select_recorded_turn(&mut session, index)?;
        ensure!(session.current_turn() == Some(index));
        ensure!(
            Value::Array(messages(
                &dataset,
                &dataset.conversations()[0].turns[index]
            )?) == expected,
            "nonzero witness lost recorded history or reset selection"
        );
        for pass in [0, 1] {
            let marker = expected_marker("witness", pass);
            let mut patched = expected.clone();
            let text = patched[0]["content"]
                .as_str()
                .context("first user text missing")?;
            patched[0]["content"] = json!(format!("{marker}{text}"));
            for phase in [
                aiperf_core::model::exchange::credit::CreditPhase::Warmup,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            ] {
                let mut session = marked_session(&view, "witness".into(), &marker)?;
                select_recorded_turn(&mut session, index)?;
                let request = session.materialize_prepared(
                    &aiperf_workloads::dataset::request::EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    MODEL,
                    phase,
                    &aiperf_core::model::exchange::endpoint::Overrides::new(),
                    None,
                )?;
                let actual: Value = serde_json::from_slice(&request.body.to_wire()?)?;
                ensure!(
                    actual["messages"] == patched,
                    "compiled scalar marker differs on continuation/reset"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a pinned full-corpus prepared archive and fresh inventory paths"]
fn export_dataset_inventory_from_canonical_snapshot() -> Result<()> {
    let started = Instant::now();
    let archive = required_path("AIPERF_AGENTX_BODY_ARCHIVE")?;
    let output_path = required_path("AIPERF_AGENTX_DATASET_INVENTORY")?;
    let summary_path = required_path("AIPERF_AGENTX_DATASET_SUMMARY")?;
    let mut output = BufWriter::new(create_output(&output_path)?);
    let mut summary = create_output(&summary_path)?;
    let (mut prepared, config_digest) = restore_dataset(&archive, started)?;
    let lane_marker_checks = check_lane_marker_inputs(&prepared)?;
    let dataset = &prepared.dataset;
    let mut owners = HashMap::new();
    for tree in prepared.agentic_trees.iter() {
        for (id, lineage) in &tree.lineage {
            ensure!(
                owners.insert(id.as_str(), (tree, lineage)).is_none(),
                "conversation belongs to multiple trees"
            );
        }
    }
    ensure!(
        owners.len() == dataset.conversations().len(),
        "tree membership differs from dataset membership"
    );
    let total_bytes = AtomicUsize::new(0);
    let completed = AtomicUsize::new(0);
    let mut records = Vec::new();
    let mut seen_markers = HashSet::new();
    for tree in prepared.agentic_trees.iter() {
        for pass in [0_i64, 1] {
            let expected = expected_marker(&tree.root, pass);
            let production = build_cache_bust_marker(
                BENCHMARK_ID,
                pass,
                0,
                &tree.root,
                CacheBustTarget::FirstTurnPrefix,
            )
            .context("production marker is absent")?;
            ensure!(
                production == expected,
                "production marker differs from independent SHA-256 expectation"
            );
            ensure!(
                seen_markers.insert(expected.clone()),
                "marker collision across actual roots or passes"
            );
            append(
                &mut records,
                &json!({"kind":"cache_bust", "root_conversation_id": tree.root, "recycle_pass":pass, "marker":expected}),
                &total_bytes,
            )?;
        }
        for branch in &tree.branches {
            let mut row = serde_json::to_value(branch)?;
            row.as_object_mut()
                .unwrap()
                .insert("kind".into(), json!("branch"));
            append(&mut records, &row, &total_bytes)?;
        }
        for join in &tree.joins {
            let mut row = serde_json::to_value(join)?;
            row.as_object_mut()
                .unwrap()
                .insert("kind".into(), json!("join"));
            append(&mut records, &row, &total_bytes)?;
        }
    }
    let mut conversations: Vec<_> = dataset.conversations().iter().collect();
    conversations.sort_by(|a, b| a.session_id.cmp(&b.session_id));
    let mut witnesses = BTreeMap::new();
    for conversation in &conversations {
        let id = conversation.session_id.as_str();
        let (_, lineage) = owners.get(id).context("witness lineage missing")?;
        for (index, turn) in conversation.turns.iter().enumerate() {
            let window = turn.message_window.context("witness window missing")?;
            let reset = index > 0 && window.first_turn == index;
            let empty = dataset
                .programs()
                .node(turn.message_program.context("witness program missing")?)?
                .counts
                .messages
                == 0;
            let deferred = index > window.first_turn
                && turn.message_patch.is_some()
                && conversation.turns[index - 1].message_patch.is_none();
            for (category, selected) in [
                ("root", lineage.parent.is_none()),
                ("child", lineage.parent.is_some()),
                ("descendant", lineage.depth > 1),
                ("continuation", index > window.first_turn),
                ("reset", reset),
                ("empty_reset", reset && empty),
                ("deferred_user", deferred),
            ] {
                if selected {
                    witnesses
                        .entry(category)
                        .or_insert_with(|| (id.to_owned(), index));
                }
            }
        }
    }
    let next = AtomicUsize::new(0);
    let workers = 32_usize.min(conversations.len());
    let mut chunks = std::thread::scope(|scope| -> Result<Vec<(usize, Vec<u8>)>> {
        let handles: Vec<_> = (0..workers).map(|_| scope.spawn(|| -> Result<Vec<(usize, Vec<u8>)>> {
            let mut chunks = Vec::new();
            loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(conversation) = conversations.get(index) else { break; };
                let id = conversation.session_id.as_str();
                let (tree, lineage) = owners.get(id).context("conversation is absent from tree lineage")?;
                ensure!(base_trace_id(id) == tree.root, "marker root normalization disagrees with explicit tree membership");
                let blocks = tree.prefix_cache_blocks_by_member.get(id).context("conversation lacks source block counts")?;
                ensure!(blocks.len() == conversation.turns.len(), "source block vector does not cover authored turns");
                let mut rows = Vec::new();
                append(&mut rows, &json!({
                    "kind":"conversation", "conversation_id":id,
                    "root_conversation_id":tree.root, "parent_conversation_id":lineage.parent,
                    "agent_depth":lineage.depth, "context_mode":dataset.context_mode(conversation), "turn_count":conversation.turns.len()
                }), &total_bytes)?;
                for (turn_index, turn) in conversation.turns.iter().enumerate() {
                    let source = turn.replay_source.as_ref().context("turn lacks original source coordinates")?;
                    let pristine = messages(dataset, turn)?;
                    let message_count = pristine.len();
                    let selected_carrier = carrier(&pristine)?;
                    let messages_hash = fingerprint(&Value::Array(pristine))?;
                    let window = turn.message_window.context("turn lacks explicit recorded window")?;
                    append(&mut rows, &json!({
                        "kind":"turn", "conversation_id":id, "turn_index":turn_index,
                        "source_trace_id":source.trace_id, "source_outer_idx":source.outer_index,
                        "source_inner_idx":source.inner_index, "source_kind":source.kind,
                        "timestamp_ms":turn.timestamp_ms, "delay_ms":turn.delay_ms,
                        "api_time_ms":turn.recorded_outcome.as_ref().and_then(|outcome| outcome.duration_e2e_ms),
                        "max_tokens":turn.max_tokens, "effective_model":turn.model.as_ref().map(|model| model.as_str()).unwrap_or(MODEL),
                        "prefix_hit_blocks":blocks[turn_index].hit_blocks, "prefix_total_blocks":blocks[turn_index].total_blocks,
                        "window_start_turn":window.first_turn, "messages_sha256":messages_hash,
                        "message_count":message_count, "carrier":selected_carrier
                    }), &total_bytes)?;
                    let count = completed.fetch_add(1, Ordering::Relaxed) + 1;
                    if count.is_multiple_of(1_000) {
                        eprintln!("agentx dataset inventory: turns={count} elapsed={:?}", started.elapsed());
                    }
                }
                chunks.push((index, rows));
            }
            Ok(chunks)
        })).collect();
        let mut chunks = Vec::new();
        for handle in handles {
            chunks.extend(
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("dataset inventory worker panicked"))??,
            );
        }
        Ok(chunks)
    })?;
    chunks.sort_by_key(|(index, _)| *index);
    ensure!(
        chunks.len() == conversations.len(),
        "inventory omitted conversations"
    );
    let mut hash = Sha256::new();
    let mut row_count = records.iter().filter(|&&byte| byte == b'\n').count();
    output.write_all(&records)?;
    hash.update(&records);
    drop(records);
    for (expected, (index, rows)) in chunks.into_iter().enumerate() {
        ensure!(
            index == expected,
            "inventory duplicates or skips a conversation"
        );
        row_count += rows.iter().filter(|&&byte| byte == b'\n').count();
        output.write_all(&rows)?;
        hash.update(&rows);
    }
    let turns: usize = conversations
        .iter()
        .map(|conversation| conversation.turns.len())
        .sum();
    ensure!(
        completed.load(Ordering::Relaxed) == turns,
        "inventory omitted authored turns"
    );
    output.flush()?;
    output.get_ref().sync_all()?;
    let conversation_count = conversations.len();
    let zero_turn_conversations = conversations
        .iter()
        .filter(|conversation| conversation.turns.is_empty())
        .count();
    drop(conversations);
    drop(owners);
    let cache_bust_witnesses = check_cache_bust_witnesses(&mut prepared, &witnesses)?;
    serde_json::to_writer_pretty(
        &mut summary,
        &json!({
            "scope":"actual reconstructed dataset inventory; not a parity verdict",
            "inventory_sha256":format!("{:x}", hash.finalize()), "rows":row_count,
            "conversations":conversation_count, "authored_turns":turns,
            "zero_turn_conversations":zero_turn_conversations, "cache_bust_witnesses":cache_bust_witnesses,
            "lane_marker_checks":lane_marker_checks,
            "materialization_config_blake3":config_digest, "workers":workers,
            "cache_bust_marker_checks":seen_markers.len(), "carrier_declaration_checks":turns,
            "elapsed_seconds":started.elapsed().as_secs_f64()
        }),
    )?;
    summary.write_all(b"\n")?;
    summary.sync_all()?;
    Ok(())
}
