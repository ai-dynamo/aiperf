// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Agentic replay of authored `dag_jsonl` programs.
//!
//! The pinned oracle replays a `dag_jsonl` source under `agentic_replay` with
//! each conversation's context mode. The recorded-response modes send only
//! authored content: `deltas_with_responses` accumulates the session's authored
//! turns (recorded assistant turns included) and `message_array_with_responses`
//! sends each turn's own complete array. FORK children are seeded with their
//! parent's accumulated turns; SPAWN and pre-session children start fresh.
//! The `dag_jsonl` default, `deltas_without_responses`, threads live server
//! replies into the history, which the native agentic engine does not do, so
//! it fails closed here. This module compiles one validated
//! [`DagJsonlProgram`] into that shape for the native agentic replay engine:
//!
//! - [`compile_dag_replay`] lowers every conversation to prompt-program turns.
//!   Each authored message becomes one transcript node extending the session's
//!   previous node, and a FORK child's first node extends its parent's node at
//!   the forking turn, so the child's requests reproduce the parent's exact
//!   prefix. Alongside the dataset it returns metadata-only
//!   [`ReconstructedConversation`]s describing the session trees.
//! - [`select_dag_replay_lanes`] is the separate lane-selection step over that
//!   metadata.

use std::collections::{HashMap, HashSet};

use crate::dataset::Dataset;
use crate::dataset::model::{Conversation, ConversationContextMode, ModelId, Turn};
use crate::dataset::program_bindings::{MessageTextPatch, MessageTextTarget, MessageWindow};
use crate::graph::dag_source::{
    DagJsonlConversation, DagJsonlProgram, dag_jsonl_turn_token_counts,
};
use crate::graph::input::{
    DagJsonlTurnTokenCount, dag_jsonl_branch_id, dag_jsonl_program_token_counts,
    validate_dag_jsonl_topology,
};
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::{ProgramBuilder, ProgramId, PromptItem};
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::value::RawValue;
use serde_json::{Map, Value};

use crate::agentx::loader::{
    JoinPrerequisite, ReconstructedConversation, ReconstructedTurn, SpawnBranch,
};
use crate::agentx::scenario::LoopRules;
use crate::agentx::weka_dataset::{
    TrajectoryLaneOptions, TrajectoryLanes, select_finite_trajectory_lanes,
    select_loop_trajectory_lanes, select_trajectory_lanes,
};

/// Run policy applied while compiling a `dag_jsonl` program for agentic replay.
#[derive(Debug, Clone, Copy)]
pub struct DagReplayOptions<'a> {
    /// Cache-bust marker placement for each session tree.
    pub cache_bust_target: CacheBustTarget,
    /// Verbatim run system prompt (`--system-prompt` / `dataset.system_prompt`)
    /// placed at the head of every session's history, as the oracle's Chat
    /// endpoint places its conversation-level `system_message`.
    pub system_prompt: Option<&'a str>,
    /// Send `ignore_eos: true` unless a turn's authored `extra` sets it.
    pub ignore_eos: bool,
    /// Authored `inter_turn_delay_cap_seconds`, in milliseconds.
    pub delay_cap_ms: Option<f64>,
    /// Keep only the session trees of the first `n` authored roots.
    pub root_limit: Option<usize>,
}

/// A compiled `dag_jsonl` corpus ready for the agentic replay engine.
pub struct DagReplaySource {
    /// Prompt-program turns, one conversation per authored session, in
    /// authored order.
    pub dataset: Dataset,
    /// Session-tree metadata in the same order, with empty message bodies.
    pub conversations: Vec<ReconstructedConversation>,
}

/// Session state after one compiled turn: what a FORK child inherits.
#[derive(Clone, Copy, Default)]
struct SessionTip {
    node: Option<ProgramId>,
    patch: Option<MessageTextPatch>,
    tools: Option<(Handle, u64)>,
    raw_system: Option<Handle>,
    /// The session tree's marker is carried by an authored `raw_system`, so
    /// no message carries one.
    marked_raw_system: bool,
    has_messages: bool,
}

/// One declared child edge, used to give every child exactly one parent.
struct ChildEdge<'a> {
    parent: &'a str,
    fork_turn: Option<usize>,
}

/// Compile a validated `dag_jsonl` program into agentic replay inputs.
///
/// Request bodies follow the oracle's agentic replay of `dag_jsonl`: messages
/// accumulate the session's authored turns (and, for a FORK child, its
/// parent's turns through the forking turn); `tools` and vendor `raw_system`
/// carry the most recent value authored on that history; `model`,
/// `max_tokens`, `extra`, `extra_headers`, `request_parameters`, `endpoint` and
/// `streaming` apply only to the turn that authors them.
///
/// A run system prompt joins the head of every session's history the way the
/// oracle's Chat endpoint renders its conversation-level `system_message`
/// (`ChatEndpoint._format_messages`): merged into an authored leading system
/// message, or sent as a new leading system message. A FORK child inherits
/// the parent's head unchanged.
///
/// Fails closed when a child is declared by more than one parent, because a
/// replayed session tree gives each session one owner; when a conversation
/// uses a live-response context mode; when a FORK child uses
/// `message_array_with_responses`, whose isolated arrays would drop the
/// inherited parent context (the oracle refuses this pairing,
/// `validate_fork_targets_not_payload_isolated`); and when a
/// `message_array_with_responses` conversation forks, because its turns carry
/// no accumulated context to seed a child with (a native-only refusal).
pub fn compile_dag_replay(
    program: &DagJsonlProgram,
    options: &DagReplayOptions<'_>,
    tokenizer: &dyn TextTokenizer,
) -> Result<DagReplaySource> {
    validate_dag_jsonl_topology(program).map_err(|error| anyhow!(error))?;
    ensure!(
        options.root_limit != Some(0),
        "dag_jsonl root limit must be positive when configured"
    );
    let by_id: HashMap<&str, (usize, &DagJsonlConversation)> = program
        .conversations
        .iter()
        .enumerate()
        .map(|(index, conversation)| (conversation.session_id.as_str(), (index, conversation)))
        .collect();
    // `validate_dag_jsonl_topology` refuses a payload-isolated FORK target.
    let edges = child_edges(program)?;
    let roots: Vec<&str> = program
        .conversations
        .iter()
        .map(|conversation| conversation.session_id.as_str())
        .filter(|id| !edges.contains_key(id))
        .collect();
    ensure!(
        !roots.is_empty(),
        "dag_jsonl source contains no unreferenced root conversations"
    );
    let kept_roots = &roots[..options.root_limit.unwrap_or(roots.len()).min(roots.len())];
    let root_of = tree_roots(program, &edges);
    let kept: HashSet<&str> = kept_roots.iter().copied().collect();
    let selected: Vec<usize> = program
        .conversations
        .iter()
        .enumerate()
        .filter(|(_, conversation)| {
            root_of
                .get(conversation.session_id.as_str())
                .is_some_and(|root| kept.contains(root))
        })
        .map(|(index, _)| index)
        .collect();

    for &index in &selected {
        let conversation = &program.conversations[index];
        let mode = context_mode(conversation)?;
        ensure!(
            mode != ConversationContextMode::MessageArrayWithResponses
                || conversation.turns.iter().all(|turn| turn.forks.is_empty()),
            "dag_jsonl conversation {:?} forks under context_mode \
             message_array_with_responses, whose turns carry no accumulated context to seed a \
             FORK child with; native agentic_replay refuses this pairing, so use \
             deltas_with_responses for a forking conversation",
            conversation.session_id
        );
    }

    let counts = dag_jsonl_program_token_counts(program, tokenizer);
    let mut store = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let layout =
        crate::agentx::source_programs::marker_layout(options.cache_bust_target, &mut store)?;
    let ignore_eos = options
        .ignore_eos
        .then(|| store.intern_raw(br#"{"ignore_eos":true}"#))
        .transpose()?;

    // Compile parents before their FORK children: a child's first node
    // extends the parent's node at the forking turn.
    let mut tips: HashMap<&str, Vec<SessionTip>> = HashMap::new();
    let mut compiled: HashMap<&str, Conversation> = HashMap::new();
    for index in fork_compile_order(program, &selected, &edges)? {
        let conversation = &program.conversations[index];
        let id = conversation.session_id.as_str();
        let seed = match edges.get(id) {
            Some(ChildEdge {
                parent,
                fork_turn: Some(turn),
            }) => tips
                .get(parent)
                .ok_or_else(|| anyhow!("dag_jsonl FORK child {id:?} compiled before its parent"))?
                [*turn],
            _ => SessionTip::default(),
        };
        let (output, session_tips) = compile_conversation(
            conversation,
            &counts[index],
            seed,
            options,
            tokenizer,
            layout,
            ignore_eos,
            &mut store,
            &mut programs,
        )?;
        tips.insert(id, session_tips);
        compiled.insert(id, output);
    }

    let mut conversations = Vec::with_capacity(selected.len());
    let mut reconstructed = Vec::with_capacity(selected.len());
    for index in selected {
        let conversation = &program.conversations[index];
        let id = conversation.session_id.as_str();
        conversations.push(
            compiled
                .remove(id)
                .ok_or_else(|| anyhow!("dag_jsonl session {id:?} was not compiled"))?,
        );
        reconstructed.push(reconstruct(
            conversation,
            &conversations[conversations.len() - 1],
            edges.get(id).map(|edge| edge.parent),
            root_of[id],
            &by_id,
        ));
    }
    let published = store.finish_with_programs(programs)?;
    let dataset = Dataset::new(
        conversations,
        published.store,
        published.programs,
        "sequential",
        ConversationContextMode::DeltasWithResponses,
    )
    .map_err(|error| anyhow!(error.to_string()))?;
    Ok(DagReplaySource {
        dataset,
        conversations: reconstructed,
    })
}

/// Select the initial agentic replay lanes over compiled `dag_jsonl` sessions.
///
/// This is the lane-placement step, kept apart from compilation so another
/// placement policy can replace it over the same metadata. Every session tree
/// must author at least one turn `timestamp`. This path requires timestamped
/// lane placement; silently skipping an untimed tree would replay a
/// different corpus than the one authored.
///
/// `loop_rules` selects loop placement (`select_loop_trajectory_lanes`):
/// lanes sit evenly along the sessions laid end to end and recycle along that
/// loop, and the returned lanes carry the loop layout the runtime reads.
pub fn select_dag_replay_lanes(
    conversations: &[ReconstructedConversation],
    options: &TrajectoryLaneOptions,
    finite_replay: bool,
    loop_rules: Option<&LoopRules>,
) -> Result<TrajectoryLanes> {
    let mut stamped_scopes = HashSet::new();
    for conversation in conversations {
        if conversation
            .turns
            .iter()
            .any(|turn| turn.timestamp_ms.is_some_and(f64::is_finite))
        {
            stamped_scopes.insert(conversation.replay_scope_id.as_str());
        }
    }
    if let Some(root) = conversations.iter().find(|conversation| {
        conversation.parent_conversation_id.is_none()
            && !stamped_scopes.contains(conversation.replay_scope_id.as_str())
    }) {
        bail!(
            "dag_jsonl agentic_replay needs a turn `timestamp` in every session tree, but root \
             {:?} and its children author none; add per-turn timestamps (milliseconds on the \
             dataset timeline) or replay the source without agentic_replay",
            root.session_id
        );
    }
    let lanes = if let Some(rules) = loop_rules {
        ensure!(
            !finite_replay,
            "a loop scenario recycles every lane along its loop; finite replay contradicts it"
        );
        select_loop_trajectory_lanes(conversations, rules, options)
    } else if finite_replay {
        select_finite_trajectory_lanes(conversations, options)
    } else {
        select_trajectory_lanes(conversations, options)
    }
    .map_err(|error| anyhow!(error))?;
    Ok(lanes)
}

/// The conversation's replayable context mode.
///
/// Native agentic replay sends recorded content only, so the live-response
/// modes fail closed instead of replaying without the server's replies.
fn context_mode(conversation: &DagJsonlConversation) -> Result<ConversationContextMode> {
    let mode = conversation
        .context_mode
        .unwrap_or(ConversationContextMode::DeltasWithoutResponses);
    match mode {
        ConversationContextMode::DeltasWithResponses
        | ConversationContextMode::MessageArrayWithResponses => Ok(mode),
        ConversationContextMode::DeltasWithoutResponses
        | ConversationContextMode::MessageArrayWithoutResponses => bail!(
            "dag_jsonl conversation {:?} uses context_mode {} (the dag_jsonl default is \
             deltas_without_responses), which threads live server replies into its history; \
             native agentic_replay replays recorded history only. Author \
             \"context_mode\": \"deltas_with_responses\" (turns are deltas that include the \
             recorded assistant turns) or \"message_array_with_responses\" (each turn is its \
             complete request), or replay the source without agentic_replay",
            conversation.session_id,
            mode.wire_name()
        ),
    }
}

/// Map every referenced child to its single declaring parent.
fn child_edges(program: &DagJsonlProgram) -> Result<HashMap<&str, ChildEdge<'_>>> {
    let mut edges: HashMap<&str, ChildEdge<'_>> = HashMap::new();
    for conversation in &program.conversations {
        let parent = conversation.session_id.as_str();
        let declared = conversation
            .pre_session_spawns
            .iter()
            .map(|child| (child.as_str(), None))
            .chain(
                conversation
                    .turns
                    .iter()
                    .enumerate()
                    .flat_map(|(turn_index, turn)| {
                        turn.forks
                            .iter()
                            .map(move |fork| (fork.child.as_str(), Some(turn_index)))
                            .chain(turn.spawns.iter().flat_map(|spawn| {
                                spawn.children.iter().map(|child| (child.as_str(), None))
                            }))
                    }),
            );
        for (child, fork_turn) in declared {
            if let Some(previous) = edges.insert(child, ChildEdge { parent, fork_turn }) {
                if previous.fork_turn.is_some() || fork_turn.is_some() {
                    bail!(
                        "dag_jsonl session {child:?} is a FORK child declared by both {:?} and \
                         {parent:?}; FORK-mode children require a single parent",
                        previous.parent
                    );
                }
                // The oracle instantiates a shared SPAWN child once per parent.
                // A replayed session tree gives each session one owner and one
                // lane, so the native engine cannot place such a child.
                bail!(
                    "dag_jsonl session {child:?} is a SPAWN child of both {:?} and {parent:?}. \
                     The format allows a shared SPAWN child, but native agentic_replay gives \
                     each session one parent and does not support it; author a separate copy \
                     of the child (with its own session_id) for each parent",
                    previous.parent
                );
            }
        }
    }
    Ok(edges)
}

/// Each conversation's tree root, following the single-parent edges upward.
fn tree_roots<'a>(
    program: &'a DagJsonlProgram,
    edges: &HashMap<&'a str, ChildEdge<'a>>,
) -> HashMap<&'a str, &'a str> {
    program
        .conversations
        .iter()
        .map(|conversation| {
            let mut current = conversation.session_id.as_str();
            // The topology validator rejected cycles, so this walk ends.
            while let Some(edge) = edges.get(current) {
                current = edge.parent;
            }
            (conversation.session_id.as_str(), current)
        })
        .collect()
}

/// The order `selected` compiles in so every FORK child follows its parent.
///
/// This is the stable layered order of repeated in-order passes over the
/// pending sessions, each compiling a session once its FORK parent is
/// compiled (earlier in the same pass included), computed in one walk: a
/// session compiles in its parent's pass when it follows the parent in
/// `selected`, otherwise in the next pass. Interned segment and program order
/// therefore stays independent of how children and parents are interleaved
/// in the source beyond that rule. SPAWN children and roots need no parent.
fn fork_compile_order(
    program: &DagJsonlProgram,
    selected: &[usize],
    edges: &HashMap<&str, ChildEdge<'_>>,
) -> Result<Vec<usize>> {
    let position: HashMap<&str, usize> = selected
        .iter()
        .enumerate()
        .map(|(position, &index)| (program.conversations[index].session_id.as_str(), position))
        .collect();
    let fork_parent = |position: usize| -> Option<&str> {
        let id = program.conversations[selected[position]]
            .session_id
            .as_str();
        edges
            .get(id)
            .filter(|edge| edge.fork_turn.is_some())
            .map(|edge| edge.parent)
    };
    let unordered = || anyhow!("dag_jsonl FORK children could not be ordered after their parents");
    let mut pass: Vec<Option<usize>> = vec![None; selected.len()];
    for start in 0..selected.len() {
        // Walk up the FORK chain to the first session with a known pass.
        let mut chain = Vec::new();
        let mut current = start;
        let mut base = loop {
            if let Some(known) = pass[current] {
                break known;
            }
            let Some(parent) = fork_parent(current) else {
                pass[current] = Some(0);
                break 0;
            };
            chain.push(current);
            if chain.len() > selected.len() {
                return Err(unordered());
            }
            current = *position.get(parent).ok_or_else(unordered)?;
        };
        // Assign passes back down the chain, parent before child.
        let mut parent = current;
        while let Some(child) = chain.pop() {
            base += usize::from(parent > child);
            pass[child] = Some(base);
            parent = child;
        }
    }
    let mut order: Vec<usize> = (0..selected.len()).collect();
    order.sort_by_key(|&position| (pass[position], position));
    Ok(order
        .into_iter()
        .map(|position| selected[position])
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn compile_conversation(
    conversation: &DagJsonlConversation,
    counts: &[DagJsonlTurnTokenCount],
    seed: SessionTip,
    options: &DagReplayOptions<'_>,
    tokenizer: &dyn TextTokenizer,
    layout: Option<MessageTextPatch>,
    ignore_eos: Option<Handle>,
    store: &mut LayeredSegmentBuilder,
    programs: &mut ProgramBuilder,
) -> Result<(Conversation, Vec<SessionTip>)> {
    let id = conversation.session_id.as_str();
    let mode = context_mode(conversation)?;
    // Each `message_array_with_responses` turn is its complete request: tools
    // and vendor system blocks never carry over, and a FORK seed is unused.
    // When a turn's array extends the previous one, it extends the previous
    // program so shared history stays one prefix; a divergent or shrinking
    // array opens a fresh window.
    let is_message_array = mode == ConversationContextMode::MessageArrayWithResponses;
    let mut output = Conversation::new(id.to_owned());
    output.context_mode = Some(mode);
    let mut tip = if is_message_array {
        SessionTip::default()
    } else {
        seed
    };
    let mut tips = Vec::with_capacity(conversation.turns.len());
    let mut window = None;
    // Oracle sub-path 1 and the native linear contract
    // (`request::cache_bust`): an authored `raw_system` carries a `system_*`
    // marker, except that a prefix marker lands on the run system prompt at
    // the head of the history when there is one. No message carries a marker
    // then: the session's `raw_system` is the carrier, and an endpoint that
    // sends `raw_system` carries it there.
    let raw_system_carrier = layout.is_some()
        && !options.cache_bust_target.marks_first_user_turn()
        && !(options.system_prompt.is_some()
            && !matches!(options.cache_bust_target, CacheBustTarget::SystemSuffix))
        && ((!is_message_array && tip.raw_system.is_some())
            || conversation
                .turns
                .iter()
                .any(|turn| turn.raw_system.is_some()));
    // The previous message-array turn as authored, and how many messages it
    // sent once the run system prompt joined its head.
    let mut previous: Vec<&RawValue> = Vec::new();
    let mut previous_sent = 0;
    for (turn_index, (authored, count)) in conversation.turns.iter().zip(counts).enumerate() {
        let (input_tokens, tool_tokens) = count
            .as_ref()
            .map_err(|error| anyhow!("dag_jsonl session {id:?} turn {turn_index}: {error}"))?;
        let authored_messages: Vec<&RawValue> = serde_json::from_slice(&authored.messages)
            .with_context(|| format!("dag_jsonl session {id:?} turn {turn_index} messages"))?;
        // The run system prompt heads every fresh history: each request of a
        // message-array conversation, and the first turn of a deltas session
        // that does not continue a FORK parent's (already headed) history.
        let head = options
            .system_prompt
            .filter(|_| is_message_array || !tip.has_messages)
            .map(|prompt| system_head(prompt, authored_messages.first().copied()))
            .transpose()
            .with_context(|| {
                format!("dag_jsonl session {id:?} turn {turn_index} run system prompt")
            })?;
        let (messages, turn_tokens) = match &head {
            None => (
                std::borrow::Cow::Borrowed(authored_messages.as_slice()),
                input_tokens.unwrap_or(0),
            ),
            Some(head) => {
                let messages: Vec<&RawValue> = std::iter::once(&*head.message)
                    .chain(
                        authored_messages
                            .iter()
                            .skip(usize::from(head.replaces_first))
                            .copied(),
                    )
                    .collect();
                let tokens = message_tokens(&messages, authored.tools.as_deref(), tokenizer)
                    .with_context(|| format!("dag_jsonl session {id:?} turn {turn_index}"))?;
                (std::borrow::Cow::Owned(messages), tokens)
            }
        };
        // Messages already present in the program this turn extends, and the
        // tokens this turn adds on top of it.
        let (retained, added_tokens) = if is_message_array {
            tip.tools = None;
            tip.raw_system = None;
            let prior_tokens = tip
                .node
                .map(|node| programs.arena().node(node).map(|node| node.counts.tokens))
                .transpose()?
                .unwrap_or(0);
            // The head is a function of the first authored message, so an
            // authored array extending the previous one still extends it once
            // both carry the head.
            let extends = tip.node.is_some()
                && authored_messages.len() >= previous.len()
                && authored_messages
                    .iter()
                    .zip(&previous)
                    .all(|(current, prior)| current.get() == prior.get())
                && turn_tokens >= prior_tokens;
            if extends {
                (previous_sent, turn_tokens - prior_tokens)
            } else {
                tip = SessionTip::default();
                window = None;
                (0, turn_tokens)
            }
        } else {
            (0, turn_tokens)
        };
        // Oracle cache-bust carrier: the first system message of a fresh
        // session for system targets, otherwise its first user message. A FORK
        // child inherits its parent's marked prefix and never places its own.
        if raw_system_carrier && tip.patch.is_none() {
            tip.marked_raw_system = true;
        }
        let carrier = if tip.patch.is_none() && !tip.marked_raw_system && layout.is_some() {
            if !options.cache_bust_target.marks_first_user_turn()
                && !tip.has_messages
                && messages
                    .first()
                    .is_some_and(|message| has_role(message, "system"))
            {
                Some(0)
            } else {
                messages
                    .iter()
                    .skip(retained)
                    .position(|message| has_role(message, "user"))
                    .map(|position| position + retained)
            }
        } else {
            None
        };
        let mut node = tip.node;
        let mut carrier_node = None;
        for (position, message) in messages.iter().enumerate().skip(retained) {
            let mut fragment = Vec::with_capacity(message.get().len() + 2);
            fragment.push(b'[');
            fragment.extend_from_slice(message.get().as_bytes());
            fragment.push(b']');
            let handle = store.intern_raw(&fragment)?;
            // The turn's added count rides its last message node, so every
            // node's cumulative count is exact at turn boundaries.
            let tokens = if position + 1 == messages.len() {
                added_tokens
            } else {
                0
            };
            node =
                Some(programs.node(node, &[PromptItem::Transcript(handle)], tokens, 0, store)?);
            if carrier == Some(position) {
                carrier_node = node;
            }
        }
        if retained == messages.len() && added_tokens > 0 {
            // An identical array whose count grew keeps its exact total on an
            // empty transcript extension.
            let handle = store.intern_raw(b"[]")?;
            node = Some(programs.node(
                node,
                &[PromptItem::Transcript(handle)],
                added_tokens,
                0,
                store,
            )?);
        }
        let root = node.ok_or_else(|| {
            anyhow!("dag_jsonl session {id:?} turn {turn_index} authored no message")
        })?;
        if let (Some(layout), Some(node)) = (layout, carrier_node) {
            tip.patch = Some(MessageTextPatch {
                target: MessageTextTarget {
                    node,
                    item: 0,
                    message: 0,
                },
                ..layout
            });
        }
        let window = *window.get_or_insert(MessageWindow {
            root,
            first_turn: turn_index,
        });
        if let Some(tools) = &authored.tools {
            tip.tools = Some((store.intern_raw(tools)?, *tool_tokens));
        }
        if let Some(raw_system) = &authored.raw_system {
            tip.raw_system = Some(store.intern_raw(raw_system)?);
        }
        tip.node = Some(root);
        tip.has_messages = true;
        if is_message_array {
            previous_sent = messages.len();
            previous = authored_messages;
        }
        output.turns.push(Turn {
            model: authored.model.clone().map(ModelId::from),
            endpoint: authored.endpoint.clone(),
            max_tokens: authored.max_tokens,
            streaming: authored.streaming,
            input_tokens: Some(programs.arena().node(root)?.counts.tokens),
            tool_tokens: tip.tools.map_or(0, |(_, tokens)| tokens),
            timestamp_ms: authored.timestamp_ms,
            delay_ms: Some(
                options
                    .delay_cap_ms
                    .map_or(authored.delay_ms, |cap| authored.delay_ms.min(cap)),
            ),
            message_program: Some(root),
            message_window: Some(window),
            message_patch: tip.patch,
            tools: tip.tools.map(|(handle, _)| handle),
            raw_system: tip.raw_system,
            extra_body: extra_body(authored.extra.as_deref(), ignore_eos, store)?,
            extra_headers: authored
                .extra_headers
                .as_ref()
                .map(|wire| store.intern_raw(wire))
                .transpose()?,
            request_parameters: authored
                .request_parameters
                .as_ref()
                .map(|wire| store.intern_raw(wire))
                .transpose()?,
            ..Turn::default()
        });
        tips.push(tip);
    }
    Ok((output, tips))
}

/// The run system prompt's message at the head of a history.
struct SystemHead {
    /// The message sent first.
    message: Box<RawValue>,
    /// Whether it replaces the authored leading system message.
    replaces_first: bool,
}

/// Place the run system prompt ahead of `first`, the history's first authored
/// message, as the oracle's `ChatEndpoint._format_messages` does: an authored
/// leading system message keeps its other members and gains the prompt ahead
/// of its content (`_prepend_system_text`: a content-part list gains a leading
/// text part, non-empty text joins with a blank line, anything else becomes
/// the prompt); otherwise a new `{"role":"system"}` message leads.
fn system_head(prompt: &str, first: Option<&RawValue>) -> Result<SystemHead> {
    let Some(first) = first.filter(|message| has_role(message, "system")) else {
        let message = serde_json::to_string(&serde_json::json!({
            "role": "system",
            "content": prompt,
        }))?;
        return Ok(SystemHead {
            message: RawValue::from_string(message)?,
            replaces_first: false,
        });
    };
    let mut merged: Map<String, Value> = serde_json::from_str(first.get())?;
    let content = match merged.get("content") {
        Some(Value::Array(parts)) => Value::Array(
            std::iter::once(serde_json::json!({"type": "text", "text": prompt}))
                .chain(parts.iter().cloned())
                .collect(),
        ),
        Some(Value::String(text)) if !text.is_empty() => {
            Value::String(format!("{prompt}\n\n{text}"))
        }
        _ => Value::String(prompt.to_owned()),
    };
    merged.insert("content".to_owned(), content);
    Ok(SystemHead {
        message: RawValue::from_string(serde_json::to_string(&merged)?)?,
        replaces_first: true,
    })
}

/// Input tokens of a turn's messages after the run system prompt joined them,
/// counted exactly as the loader counts authored turns.
fn message_tokens(
    messages: &[&RawValue],
    tools: Option<&[u8]>,
    tokenizer: &dyn TextTokenizer,
) -> Result<u64> {
    let mut wire = Vec::new();
    wire.push(b'[');
    for (index, message) in messages.iter().enumerate() {
        if index > 0 {
            wire.push(b',');
        }
        wire.extend_from_slice(message.get().as_bytes());
    }
    wire.push(b']');
    let (input_tokens, _) = dag_jsonl_turn_token_counts(&wire, tools, tokenizer)
        .map_err(|error| anyhow!(error.to_string()))?;
    Ok(input_tokens.unwrap_or(0))
}

fn has_role(message: &RawValue, role: &str) -> bool {
    aiperf_core::model::graph::segment::message_role(message.get())
        .ok()
        .flatten()
        .is_some_and(|authored| authored == role)
}

/// The turn's authored `extra` object, with `ignore_eos` added when the run
/// requires it and the author did not set it (authored extras win, as the
/// oracle merges them last).
fn extra_body(
    authored: Option<&[u8]>,
    ignore_eos: Option<Handle>,
    store: &mut LayeredSegmentBuilder,
) -> Result<Option<Handle>> {
    match (authored, ignore_eos) {
        (None, ignore_eos) => Ok(ignore_eos),
        (Some(wire), None) => Ok(Some(store.intern_raw(wire)?)),
        (Some(wire), Some(_)) => {
            let mut extra: Map<String, Value> = serde_json::from_slice(wire)?;
            if extra.contains_key("ignore_eos") {
                return Ok(Some(store.intern_raw(wire)?));
            }
            extra.insert("ignore_eos".into(), Value::Bool(true));
            Ok(Some(store.intern_raw(serde_json::to_vec(&extra)?)?))
        }
    }
}

/// Session-tree metadata for one compiled conversation, in the oracle's
/// branch order: the pre-session branch, then per turn the foreground FORK,
/// background FORK and SPAWN groups.
fn reconstruct(
    conversation: &DagJsonlConversation,
    compiled: &Conversation,
    parent: Option<&str>,
    root: &str,
    by_id: &HashMap<&str, (usize, &DagJsonlConversation)>,
) -> ReconstructedConversation {
    let id = conversation.session_id.as_str();
    let mut turns: Vec<ReconstructedTurn> = compiled
        .turns
        .iter()
        .enumerate()
        .map(|(index, turn)| ReconstructedTurn {
            timestamp_ms: turn.timestamp_ms,
            delay_ms: turn.delay_ms,
            api_time_ms: None,
            source_trace_id: id.to_owned(),
            source_outer_idx: index as i64,
            source_inner_idx: None,
            source_kind: String::new(),
            model: turn
                .model
                .as_ref()
                .map(|model| model.as_str().to_owned())
                .unwrap_or_default(),
            max_tokens: i64::from(turn.max_tokens.unwrap_or(1)),
            raw_messages: Vec::new(),
            reset_context: false,
            theoretical_prefix_cache_hit_blocks: 0,
            theoretical_prefix_cache_total_blocks: 0,
            input_kind: None,
            spawn_branch: Vec::new(),
            join_prerequisite: Vec::new(),
        })
        .collect();
    let known = |children: &[String]| -> Vec<String> {
        children
            .iter()
            .filter(|child| by_id.contains_key(child.as_str()))
            .cloned()
            .collect()
    };
    let mut source_order = 0;
    let mut branch = |turn: &mut ReconstructedTurn,
                      branch_id: String,
                      children: &[String],
                      background: bool,
                      mode_fork: bool,
                      overlaps_parent_issue: bool| {
        turn.spawn_branch.push(SpawnBranch {
            branch_id,
            source_order,
            child_session_ids: known(children),
            background,
            mode_fork,
            start_timestamp_ms: None,
            overlaps_parent_issue,
        });
        source_order += 1;
    };
    // Pre-session children dispatch with root turn zero: the native engine has
    // no phase-start pre-dispatch, so the branch fires as turn zero issues.
    if !conversation.pre_session_spawns.is_empty() {
        branch(
            &mut turns[0],
            format!("{id}:pre"),
            &conversation.pre_session_spawns,
            false,
            false,
            true,
        );
    }
    let mut joins: Vec<Vec<JoinPrerequisite>> = vec![Vec::new(); turns.len()];
    for (turn_index, authored) in conversation.turns.iter().enumerate() {
        let mixed = !authored.forks.is_empty() && !authored.spawns.is_empty();
        let split_forks = authored.forks.iter().any(|fork| fork.background)
            && authored.forks.iter().any(|fork| !fork.background);
        for (background, suffix) in [(false, "fork"), (true, "bg_fork")] {
            let children: Vec<String> = authored
                .forks
                .iter()
                .filter(|fork| fork.background == background)
                .map(|fork| fork.child.clone())
                .collect();
            if children.is_empty() {
                continue;
            }
            let branch_id =
                dag_jsonl_branch_id(id, turn_index, (mixed || split_forks).then_some(suffix));
            branch(
                &mut turns[turn_index],
                branch_id,
                &children,
                background,
                true,
                false,
            );
        }
        let spawn_count = authored.spawns.len();
        for (group_index, spawn) in authored.spawns.iter().enumerate() {
            let suffix = (mixed || spawn_count > 1).then(|| {
                if group_index == 0 {
                    "spawn".to_owned()
                } else {
                    format!("spawn{group_index}")
                }
            });
            let branch_id = dag_jsonl_branch_id(id, turn_index, suffix.as_deref());
            branch(
                &mut turns[turn_index],
                branch_id.clone(),
                &spawn.children,
                false,
                false,
                false,
            );
            // A bare SPAWN joins at the next turn; a SPAWN on the last turn
            // has no later request to gate.
            let join_at = spawn.join_at.unwrap_or(turn_index + 1);
            if let Some(gated) = joins.get_mut(join_at) {
                gated.push(JoinPrerequisite {
                    branch_id,
                    child_session_ids: known(&spawn.children),
                });
            }
        }
    }
    for (turn, gated) in turns.iter_mut().zip(joins) {
        turn.join_prerequisite = gated;
    }
    ReconstructedConversation {
        session_id: id.to_owned(),
        replay_scope_id: root.to_owned(),
        parent_conversation_id: parent.map(str::to_owned),
        turns,
    }
}

#[cfg(test)]
#[path = "dag_replay_tests.rs"]
mod tests;
