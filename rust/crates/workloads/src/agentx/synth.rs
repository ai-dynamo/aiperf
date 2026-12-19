// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! LCP-driven conversation reconstructor for byte-exact Weka trace replay.
//!
//! The "synthesis buffer" is the multi-segment in-progress chat tile maintained
//! across turns. [`ConversationReconstructor`] walks a conversation's turns,
//! truncating at the longest common prefix of hash ids and re-attributing the
//! new region to assistant/user [`RoleSegment`]s, preserving two invariants:
//! `sum(seg.tokens) == in_tokens` for each turn, and byte-identical token
//! content for any given `hash_id` across every segment it appears in.
//!
//! Token generation is injected through [`TokenSynth`] (three callbacks in the
//! Python original) so this module holds only reconstruction state and never a
//! tokenizer directly.
//!
//! Segment and message text are shared immutable atoms (`Arc<str>`): a segment's
//! content never changes in place (truncation re-decodes into a fresh atom), so
//! full-window reset re-emissions clone pointers, not bytes.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Token-generation seam for the reconstructor (Python's three callables).
///
/// - `decode_block_tokens(hash_ids)` returns the deterministic token sequence
///   for the given blocks (exactly `hash_ids.len() * block_size` tokens).
/// - `sample_partial_tail_tokens(n, seed)` returns `n` deterministic tokens
///   from a position-keyed seed.
/// - `decode_tokens_to_text(tokens)` decodes tokens to text with no
///   special-token insertion.
pub trait TokenSynth {
    /// Deterministic token sequence for `hash_ids` (`len * block_size` tokens).
    fn decode_block_tokens(&mut self, hash_ids: &[i128]) -> Vec<u32>;
    /// `n` deterministic tokens from the position-keyed `seed`.
    fn sample_partial_tail_tokens(&mut self, n: usize, seed: &str) -> Vec<u32>;
    /// Decode tokens to text (no special tokens).
    fn decode_tokens_to_text(&self, tokens: &[u32]) -> String;
}

/// A conversation role. Serializes to the OpenAI wire strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// `"system"`.
    System,
    /// `"user"`.
    User,
    /// `"assistant"`.
    Assistant,
}

impl Role {
    /// The OpenAI wire string for this role.
    pub fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }
}

/// One role-tagged segment of the reconstructed conversation.
///
/// Segments tile the request's token positions `[0, in_tokens)` in order.
/// Global block `b` holds positions `[b * bs, (b + 1) * bs)`, and a segment may
/// start or end inside a block. Every hashed position holds that hash's decoded
/// token at the same offset; only positions without a recorded hash use filler.
#[derive(Debug, Clone)]
pub struct RoleSegment {
    /// Segment role.
    pub role: Role,
    /// Token position of the first token.
    pub start: i64,
    /// Exact token IDs for this segment.
    pub tokens: Vec<u32>,
    /// Decoded text of `tokens`.
    pub content: Arc<str>,
    /// Set on a user segment whose content is the tool output answering the
    /// immediately-preceding assistant tool call; holds the turn index the
    /// segment was created on (keys the deterministic synthetic call id).
    pub tool_result_turn: Option<i64>,
}

impl RoleSegment {
    /// Token position past the last token.
    pub fn end(&self) -> i64 {
        self.start + self.tokens.len() as i64
    }
}

/// One synthetic OpenAI tool call attached to an assistant message during
/// tool-shaping. `function.name`/`arguments` are fixed placeholders; the `id`
/// keys the paired tool result.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ToolCall {
    /// Deterministic call id (`call_turn_<n>`).
    pub id: String,
    /// Synthetic tool name (`recorded_tool`).
    pub name: String,
    /// Synthetic arguments (`{}`).
    pub arguments: String,
}

/// One OpenAI-style chat message. `tool_calls`/`tool_call_id` are populated only
/// by tool-shaping (see [`crate::agentx::tool_shape`]); otherwise `None`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    /// Role wire string (`system`/`user`/`assistant`/`tool`).
    pub role: String,
    /// Message content.
    pub content: Arc<str>,
    /// Number of source token IDs decoded into this message, when reconstructed.
    /// This is authored geometry, not a tokenizer measurement of the wire text.
    /// Wire serialization deliberately excludes it.
    pub authored_tokens: Option<usize>,
    /// Synthetic tool calls (assistant messages, tool-shaped only).
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Paired call id (tool messages, tool-shaped only).
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    /// A plain `{role, content}` message with no tool fields.
    pub fn plain(role: impl Into<String>, content: impl Into<Arc<str>>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            authored_tokens: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }
}

/// Per-turn emission for delta-encoded reconstruction (Python `TurnDelta`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnDelta {
    /// Messages to emit for this turn.
    pub delta_messages: Vec<ChatMessage>,
    /// Whether the emission resets the previously-sent context.
    pub reset_context: bool,
}

/// Raised by [`ConversationReconstructor::init_turn_0`] when the recorded
/// hash-id prefix is too truncated to reconstruct the system/tool prefix
/// without faking cache structure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixTooTruncated {
    /// Blocks the system prefix requires.
    pub required_blocks: i64,
    /// Blocks actually recorded.
    pub recorded_blocks: i64,
}

impl std::fmt::Display for PrefixTooTruncated {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "weka trace turn-0 system prefix requires {} hash blocks but only {} were recorded; \
             the hash_ids list is too truncated to reconstruct the prefix",
            self.required_blocks, self.recorded_blocks
        )
    }
}

impl std::error::Error for PrefixTooTruncated {}

/// One message boundary inherited from a parent turn (Python `LayoutSegment`).
///
/// A segment ends where the next one starts, which may be inside a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayoutSegment {
    /// Message role of the parent segment.
    pub role: Role,
    /// Token position of the message's first token.
    pub start: i64,
    /// Tool-result turn the parent segment was created on, when it is a tool
    /// result answering an assistant call.
    pub tool_result_turn: Option<i64>,
}

/// One parent turn's message layout, for a child's turn 0
/// (Python `ParentPrefix`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParentPrefix {
    /// The parent request's hash ids.
    pub hash_ids: Vec<i128>,
    /// The parent request's token count.
    pub in_tokens: i64,
    /// Message boundaries over the parent's token positions.
    pub segments: Vec<LayoutSegment>,
    /// First tool-call id number past the parent's, so child ids never collide.
    pub next_tool_turn: i64,
}

impl ParentPrefix {
    /// Each segment with the token position where it ends (the next segment's
    /// `start`, or `in_tokens`).
    pub fn spans(&self) -> Vec<(LayoutSegment, i64)> {
        if self.segments.is_empty() {
            return Vec::new();
        }
        let mut ends: Vec<i64> = self.segments[1..].iter().map(|seg| seg.start).collect();
        ends.push(self.in_tokens);
        self.segments.iter().copied().zip(ends).collect()
    }
}

/// Parent turn layouts that child turn 0s need, keyed by `(session_id, turn)`.
///
/// Shared by the serial and parallel reconstruction paths so both capture the
/// same layouts at the same point (Python `ParentPrefixes`).
#[derive(Debug, Default, Clone)]
pub struct ParentPrefixes {
    /// Turns some child forks from; only these are captured.
    pub wanted: HashSet<(String, i64)>,
    /// Captured layouts.
    pub layouts: HashMap<(String, i64), ParentPrefix>,
}

impl ParentPrefixes {
    /// Build the wanted set from every child's fork source.
    pub fn from_sources(sources: impl IntoIterator<Item = Option<(String, i64)>>) -> Self {
        let wanted = sources.into_iter().flatten().collect();
        Self {
            wanted,
            layouts: HashMap::new(),
        }
    }

    /// Capture `recon`'s current layout when some child forks from this turn.
    pub fn capture(
        &mut self,
        session_id: &str,
        turn: i64,
        recon: &ConversationReconstructor,
        hash_ids: &[i128],
    ) {
        let key = (session_id.to_owned(), turn);
        if self.wanted.contains(&key) {
            self.layouts.insert(key, recon.parent_prefix(hash_ids));
        }
    }

    /// The captured layout for a fork source, if present.
    pub fn get(&self, source: Option<&(String, i64)>) -> Option<&ParentPrefix> {
        source.and_then(|key| self.layouts.get(key))
    }
}

/// Walks a conversation's turns, maintaining synth_buf segments. Byte-exact port
/// of Python `ConversationReconstructor`.
pub struct ConversationReconstructor {
    block_size: i64,
    tool_shaped_messages: bool,
    segments: Vec<RoleSegment>,
    emitted_segment_count: usize,
    last_disturbance_at: Option<usize>,
    turn_index: i64,
    /// Tool-call id offset inherited from a parent turn-0 layout, so a child's
    /// synthetic call ids never collide with the parent's.
    tool_turn_offset: i64,
    trailing_non_user_turns: Vec<i64>,
}

impl ConversationReconstructor {
    /// Construct with the trace's block size. `tool_shaped_messages` mirrors the
    /// Python flag (OpenAI tool-call wire shaping in `turn_delta`).
    pub fn new(block_size: i64, tool_shaped_messages: bool) -> Self {
        Self {
            block_size,
            tool_shaped_messages,
            segments: Vec::new(),
            emitted_segment_count: 0,
            last_disturbance_at: None,
            turn_index: 0,
            tool_turn_offset: 0,
            trailing_non_user_turns: Vec::new(),
        }
    }

    /// Current segments (read-only), for the loader/snapshot paths.
    pub fn segments(&self) -> &[RoleSegment] {
        &self.segments
    }

    /// Turn indices that could not be made to end with a user segment.
    pub fn trailing_non_user_turns(&self) -> &[i64] {
        &self.trailing_non_user_turns
    }

    /// Initialize segments for turn 0 from a tool+system / user prefix split.
    /// Returns `Err` only when even the system/tool prefix cannot
    /// be filled from `hash_ids`.
    ///
    /// With `parent_prefix`, a forked child keeps the parent's message layout
    /// over their shared hash prefix (see [`Self::init_turn_0_from_parent`]);
    /// `turn_0_pullbacks` comes from [`compute_asst_block_caps`].
    #[allow(clippy::too_many_arguments)]
    pub fn init_turn_0(
        &mut self,
        synth: &mut dyn TokenSynth,
        hash_ids: &[i128],
        in_tokens: i64,
        tool_tokens: i64,
        system_tokens: i64,
        seed: &str,
        is_tool_result: bool,
        parent_prefix: Option<&ParentPrefix>,
        turn_0_pullbacks: &[i64],
    ) -> Result<(), PrefixTooTruncated> {
        let tokens = request_tokens(synth, hash_ids, in_tokens, 0, self.block_size, seed);
        if let Some(parent) = parent_prefix
            && self.init_turn_0_from_parent(
                synth,
                parent,
                hash_ids,
                in_tokens,
                &tokens,
                is_tool_result,
                turn_0_pullbacks,
            )
        {
            return Ok(());
        }
        let bs = self.block_size;
        let mut cursor = 0;
        let mut segs = Vec::new();

        if tool_tokens > 0 || system_tokens > 0 {
            let prefix_tokens = tool_tokens + system_tokens;
            let mut prefix_blocks = div_ceil(prefix_tokens, bs);
            if prefix_blocks > 0 {
                if prefix_blocks > hash_ids.len() as i64 {
                    return Err(PrefixTooTruncated {
                        required_blocks: prefix_blocks,
                        recorded_blocks: hash_ids.len() as i64,
                    });
                }
                prefix_blocks = prefix_blocks.min(full_blocks(hash_ids, in_tokens, bs));
            }
            if prefix_blocks > 0 {
                cursor = prefix_blocks * bs;
                segs.push(segment(
                    synth,
                    Role::System,
                    0,
                    &tokens[..cursor as usize],
                    None,
                ));
            }
        }

        if tokens.len() as i64 > cursor || segs.is_empty() {
            segs.push(segment(
                synth,
                Role::User,
                cursor,
                &tokens[cursor as usize..],
                None,
            ));
        }

        self.turn_index = 0;
        self.tool_turn_offset = 0;
        self.segments = segs;
        self.emitted_segment_count = 0;
        self.last_disturbance_at = None;
        self.assert_trailing_user();
        Ok(())
    }

    /// Split turn 0 into the parent's messages over the shared token prefix.
    /// Only roles and message starts come from the parent; the tokens are this
    /// request's own, including any hash-derived partial block.
    #[allow(clippy::too_many_arguments)]
    fn init_turn_0_from_parent(
        &mut self,
        synth: &mut dyn TokenSynth,
        parent: &ParentPrefix,
        hash_ids: &[i128],
        in_tokens: i64,
        tokens: &[u32],
        is_tool_result: bool,
        turn_0_pullbacks: &[i64],
    ) -> bool {
        let mut shared = turn_cut(
            &parent.hash_ids,
            parent.in_tokens,
            hash_ids,
            in_tokens,
            self.block_size,
        );
        let mut tool_turn = None;
        if self.tool_shaped_messages {
            let answers_call =
                is_tool_result && in_tokens > shared && !turn_0_pullbacks.contains(&shared);
            let (adjusted, call) = shared_without_split_tool_pair(parent, shared, answers_call);
            shared = adjusted;
            tool_turn = call;
        }
        if shared <= first_message_end(parent) {
            return false;
        }
        if turn_0_pullbacks.iter().any(|&target| {
            target > 0 && target <= shared && role_at(parent, target - 1) != Role::User
        }) {
            return false;
        }

        let mut segs = inherited_segments(synth, parent, tokens, shared);
        if in_tokens == shared && segs.last().is_none_or(|seg| seg.role != Role::User) {
            return false;
        }
        if in_tokens > shared {
            segs.push(segment(
                synth,
                Role::User,
                shared,
                &tokens[shared as usize..],
                tool_turn,
            ));
        }
        self.segments = segs;
        self.turn_index = 0;
        self.tool_turn_offset = parent.next_tool_turn;
        self.emitted_segment_count = 0;
        self.last_disturbance_at = None;
        true
    }

    /// Capture the current turn's layout for a child's turn 0. Call after
    /// [`Self::turn_delta`], so tool-result marks are in the state they were sent with.
    pub fn parent_prefix(&self, hash_ids: &[i128]) -> ParentPrefix {
        ParentPrefix {
            hash_ids: hash_ids.to_vec(),
            in_tokens: self.segments.last().map_or(0, RoleSegment::end),
            segments: self
                .segments
                .iter()
                .map(|seg| LayoutSegment {
                    role: seg.role,
                    start: seg.start,
                    tool_result_turn: seg.tool_result_turn,
                })
                .collect(),
            next_tool_turn: self.turn_index + self.tool_turn_offset + 1,
        }
    }

    /// Advance synth_buf to turn `k` via LCP-driven symmetric attribution.
    /// `max_asst_blocks` is the optional Pass-1 planning cap.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_turn(
        &mut self,
        synth: &mut dyn TokenSynth,
        prev_hash_ids: &[i128],
        prev_in_tokens: i64,
        prev_out_tokens: i64,
        curr_hash_ids: &[i128],
        curr_in_tokens: i64,
        seed: &str,
        is_tool_result: bool,
        max_asst_blocks: Option<i64>,
    ) {
        let bs = self.block_size;
        let cut = turn_cut(
            prev_hash_ids,
            prev_in_tokens,
            curr_hash_ids,
            curr_in_tokens,
            bs,
        );
        self.last_disturbance_at = truncate_segments_at(&mut self.segments, cut, synth);
        let region = request_tokens(synth, curr_hash_ids, curr_in_tokens, cut, bs, seed);

        self.turn_index += 1;
        let first = cut / bs;
        let mut asst_blocks = if prev_out_tokens > 0 {
            div_ceil(cut + prev_out_tokens, bs) - first
        } else {
            0
        };
        if !self.segments.iter().any(|seg| seg.role == Role::User) {
            asst_blocks = 0;
        }
        asst_blocks =
            asst_blocks.min((full_blocks(curr_hash_ids, curr_in_tokens, bs) - first).max(0));
        if let Some(cap) = max_asst_blocks {
            asst_blocks = asst_blocks.min(cap);
        }
        if asst_blocks > 0 && (first + asst_blocks) * bs >= curr_in_tokens {
            asst_blocks -= 1;
        }
        let asst_n = ((first + asst_blocks) * bs - cut).max(0);

        if asst_n > 0 {
            self.segments.push(segment(
                synth,
                Role::Assistant,
                cut,
                &region[..asst_n as usize],
                None,
            ));
        }
        if region.len() as i64 > asst_n {
            self.segments.push(segment(
                synth,
                Role::User,
                cut + asst_n,
                &region[asst_n as usize..],
                if is_tool_result {
                    Some(self.turn_index + self.tool_turn_offset)
                } else {
                    None
                },
            ));
        }
        self.assert_trailing_user();
    }

    /// Record (and note) when the segment list does not end with a user segment.
    fn assert_trailing_user(&mut self) {
        match self.segments.last() {
            None => {}
            Some(seg) if seg.role == Role::User => {}
            Some(_) => self.trailing_non_user_turns.push(self.turn_index),
        }
    }

    /// Compute the messages to emit for the just-completed turn (Python
    /// `turn_delta`). Tool-shaping is applied when `tool_shaped_messages` is set.
    pub fn turn_delta(&mut self) -> TurnDelta {
        let disturbed_emitted = matches!(
            self.last_disturbance_at,
            Some(d) if d < self.emitted_segment_count
        );
        // Case 4 (`unchanged_retry`): a turn appended zero new segments and
        // disturbed nothing already emitted. Python still re-emits the FULL
        // segment list with `reset_context=True` — an empty delta would
        // otherwise render as an invalid empty user message instead of the
        // recorded repeated request.
        let unchanged_retry = self.emitted_segment_count > 0
            && self.emitted_segment_count == self.segments.len()
            && !disturbed_emitted;
        // Case 1 (first emission) / case 3 (a previously-emitted segment was
        // disturbed) / case 4 (unchanged retry): emit the whole buffer;
        // `reset` in cases 3 and 4. Case 2 (strict append): emit the tail
        // past the emitted count, no reset.
        let full_window = self.emitted_segment_count == 0 || disturbed_emitted || unchanged_retry;
        let reset = self.emitted_segment_count != 0 && (disturbed_emitted || unchanged_retry);
        let start = if full_window {
            0
        } else {
            self.emitted_segment_count
        };

        let mut messages: Vec<ChatMessage> = self.segments[start..]
            .iter()
            .map(|segment| ChatMessage {
                authored_tokens: Some(segment.tokens.len()),
                ..ChatMessage::plain(segment.role.as_str(), segment.content.clone())
            })
            .collect();
        if self.tool_shaped_messages {
            // A mark that cannot pair in THIS window ships plain and must stay
            // plain on every later re-emission — demote it now (in place on the
            // reconstructor's own segments) so reset full re-emits cannot
            // retroactively shape already-sent context.
            let window = &mut self.segments[start..];
            crate::agentx::tool_shape::demote_unpaired_tool_marks(window);
            messages = crate::agentx::tool_shape::tool_shape_segment_messages(messages, window);
        }

        self.emitted_segment_count = self.segments.len();
        self.last_disturbance_at = None;
        TurnDelta {
            delta_messages: messages,
            reset_context: reset,
        }
    }

    /// The current synth_buf as OpenAI-style chat messages (full prefix).
    pub fn snapshot_messages(&self) -> Vec<ChatMessage> {
        self.segments
            .iter()
            .map(|segment| ChatMessage {
                authored_tokens: Some(segment.tokens.len()),
                ..ChatMessage::plain(segment.role.as_str(), segment.content.clone())
            })
            .collect()
    }
}

/// Ceiling division for non-negative `n` by positive `d` (matches Python
/// `math.ceil(n / d)` on the integer domain used here).
fn div_ceil(n: i64, d: i64) -> i64 {
    if n <= 0 { 0 } else { (n + d - 1) / d }
}

/// Index of the first differing element of the two sequences (Python
/// `longest_common_prefix`).
pub fn longest_common_prefix(prev_hash_ids: &[i128], curr_hash_ids: &[i128]) -> i64 {
    let n = prev_hash_ids.len().min(curr_hash_ids.len());
    for i in 0..n {
        if prev_hash_ids[i] != curr_hash_ids[i] {
            return i as i64;
        }
    }
    n as i64
}

/// End of the parent's first non-system message (Python `_first_message_end`).
fn first_message_end(parent: &ParentPrefix) -> i64 {
    for (seg, end) in parent.spans() {
        if seg.role != Role::System {
            return end;
        }
    }
    parent.in_tokens
}

/// Move `shared` back to the start of an assistant segment it cuts or ends at,
/// when the next segment is that assistant's tool result (Python
/// `_shared_without_split_tool_pair`).
fn shared_without_split_tool_pair(
    parent: &ParentPrefix,
    shared: i64,
    answers_call: bool,
) -> (i64, Option<i64>) {
    let spans = parent.spans();
    for pair in spans.windows(2) {
        let (seg, end) = pair[0];
        let (next, _) = pair[1];
        if seg.start < shared && shared <= end {
            if seg.role == Role::Assistant && next.tool_result_turn.is_some() {
                if answers_call && shared == end {
                    return (shared, next.tool_result_turn);
                }
                return (seg.start, None);
            }
            break;
        }
    }
    (shared, None)
}

/// Role covering token `position`, defaulting to user (Python `_role_at`).
fn role_at(parent: &ParentPrefix, position: i64) -> Role {
    for (seg, end) in parent.spans() {
        if seg.start <= position && position < end {
            return seg.role;
        }
    }
    Role::User
}

/// Segments with the parent's roles that tile token positions `[0, shared)`.
fn inherited_segments(
    synth: &mut dyn TokenSynth,
    parent: &ParentPrefix,
    tokens: &[u32],
    shared: i64,
) -> Vec<RoleSegment> {
    let mut segs = Vec::new();
    let mut cursor = 0;
    for (seg, end) in parent.spans() {
        if cursor >= shared {
            break;
        }
        let stop = end.min(shared);
        if stop == cursor {
            continue;
        }
        segs.push(segment(
            synth,
            seg.role,
            cursor,
            &tokens[cursor as usize..stop as usize],
            seg.tool_result_turn,
        ));
        cursor = stop;
    }
    segs
}

/// Construct one role segment and decode its exact tokens to text.
fn segment(
    synth: &dyn TokenSynth,
    role: Role,
    start: i64,
    tokens: &[u32],
    tool_result_turn: Option<i64>,
) -> RoleSegment {
    RoleSegment {
        role,
        start,
        tokens: tokens.to_vec(),
        content: synth.decode_tokens_to_text(tokens).into(),
        tool_result_turn,
    }
}

/// The request's tokens from position `start` to `in_tokens`.
///
/// Each hashed block holds its own decoding, including the first `in_tokens % bs`
/// tokens of a hashed partial last block. Only positions without a hash use filler.
fn request_tokens(
    synth: &mut dyn TokenSynth,
    hash_ids: &[i128],
    in_tokens: i64,
    start: i64,
    block_size: i64,
    seed: &str,
) -> Vec<u32> {
    let bs = block_size;
    let first = start / bs;
    let hashed_end = in_tokens.min(hash_ids.len() as i64 * bs);
    let mut tokens = if start < hashed_end {
        let last = div_ceil(hashed_end, bs);
        let decoded = synth.decode_block_tokens(&hash_ids[first as usize..last as usize]);
        decoded[(start - first * bs) as usize..(hashed_end - first * bs) as usize].to_vec()
    } else {
        Vec::new()
    };
    let filler = in_tokens - start.max(hashed_end);
    if filler > 0 {
        tokens.extend(synth.sample_partial_tail_tokens(filler as usize, seed));
    }
    tokens
}

/// Blocks of the request that are full and have a recorded hash.
fn full_blocks(hash_ids: &[i128], in_tokens: i64, block_size: i64) -> i64 {
    (hash_ids.len() as i64).min(in_tokens / block_size)
}

/// Token position that one turn transition keeps the buffer up to.
pub fn turn_cut(
    prev_hash_ids: &[i128],
    prev_in_tokens: i64,
    curr_hash_ids: &[i128],
    curr_in_tokens: i64,
    block_size: i64,
) -> i64 {
    (longest_common_prefix(prev_hash_ids, curr_hash_ids) * block_size)
        .min(prev_in_tokens)
        .min(curr_in_tokens)
}

/// Pass-1 planner: per-turn upper bounds on assistant block count (Python
/// `compute_asst_block_caps`). `turns` is one borrowed `(hash_ids, in_tokens)`
/// per turn; the planner never copies the hash lists. When
/// `turn_0_pullbacks` is given, a later turn that cuts back to exactly turn 0's
/// end (adding nothing) records that block position so a forked turn 0 does not
/// leave an inherited assistant there.
pub fn compute_asst_block_caps(
    turns: &[(&[i128], i64)],
    block_size: i64,
    mut turn_0_pullbacks: Option<&mut Vec<i64>>,
) -> Vec<Option<i64>> {
    let n_turns = turns.len();
    let mut caps: Vec<Option<i64>> = vec![None; n_turns];
    let bs = block_size;
    // Owner turn of each token range: range i is [starts[i], starts[i + 1]).
    let mut starts = Vec::<i64>::new();
    let mut owners = Vec::<usize>::new();
    let mut cuts = vec![0; n_turns];

    for k in 0..n_turns {
        let (hash_ids, in_tokens) = turns[k];
        let cut = if k == 0 {
            0
        } else {
            turn_cut(turns[k - 1].0, turns[k - 1].1, hash_ids, in_tokens, bs)
        };
        cuts[k] = cut;
        if cut == in_tokens
            && cut >= 1
            && let Some(owner_index) = starts.partition_point(|&start| start < cut).checked_sub(1)
        {
            // A pull-back below every live range has no owner left to cap. The
            // truncation below still drops those ranges before recording this turn.
            let owner = owners[owner_index];
            if owner != 0 {
                let bound = (cut - 1) / bs - cuts[owner] / bs;
                if bound >= 0 {
                    caps[owner] = Some(caps[owner].map_or(bound, |previous| previous.min(bound)));
                }
            } else if let Some(pullbacks) = turn_0_pullbacks.as_mut() {
                pullbacks.push(cut);
            }
        }

        let delete_at = starts.partition_point(|&start| start < cut);
        starts.truncate(delete_at);
        owners.truncate(delete_at);
        if in_tokens > cut {
            starts.push(cut);
            owners.push(k);
        }
    }
    caps
}

/// Truncate `segments` so they hold token positions `[0, cut)`, returning the
/// earliest segment whose content was sliced or removed.
pub fn truncate_segments_at(
    segments: &mut Vec<RoleSegment>,
    cut: i64,
    synth: &dyn TokenSynth,
) -> Option<usize> {
    if cut <= 0 {
        let had_segments = !segments.is_empty();
        segments.clear();
        return if had_segments { Some(0) } else { None };
    }
    for i in 0..segments.len() {
        if segments[i].end() < cut {
            continue;
        }
        if segments[i].end() > cut {
            let keep = cut - segments[i].start;
            segments[i].tokens.truncate(keep as usize);
            segments[i].content = synth.decode_tokens_to_text(&segments[i].tokens).into();
            segments.truncate(i + 1);
            return Some(i);
        }
        let deleted = i + 1 < segments.len();
        segments.truncate(i + 1);
        return if deleted { Some(i + 1) } else { None };
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::agentx::prompt::compose_weka_prompt_tokens;
    use crate::agentx::test_synth::StubSynth;

    fn all_tokens(recon: &ConversationReconstructor) -> Vec<u32> {
        recon
            .segments()
            .iter()
            .flat_map(|segment| segment.tokens.iter().copied())
            .collect()
    }

    fn assert_hash_layout(
        recon: &ConversationReconstructor,
        hash_ids: &[i128],
        in_tokens: i64,
        block_size: i64,
    ) {
        let tokens = all_tokens(recon);
        assert_eq!(tokens.len() as i64, in_tokens);
        let mut cursor = 0;
        for segment in recon.segments() {
            assert_eq!(segment.start, cursor);
            cursor = segment.end();
        }
        assert_eq!(cursor, in_tokens);
        let hashed_end = in_tokens.min(hash_ids.len() as i64 * block_size);
        for (position, token) in tokens.iter().enumerate().take(hashed_end as usize) {
            let position = position as i64;
            let hash = hash_ids[(position / block_size) as usize] as u32;
            assert_eq!(*token, hash * 1000 + (position % block_size) as u32);
        }
        assert!(
            tokens[(hashed_end as usize)..]
                .iter()
                .all(|token| *token >= 900_000)
        );
    }

    fn init(
        recon: &mut ConversationReconstructor,
        synth: &mut StubSynth,
        hashes: &[i128],
        input: i64,
        parent: Option<&ParentPrefix>,
        pullbacks: &[i64],
        tool_result: bool,
    ) {
        recon
            .init_turn_0(
                synth,
                hashes,
                input,
                0,
                0,
                "turn-0",
                tool_result,
                parent,
                pullbacks,
            )
            .unwrap();
    }

    #[allow(clippy::too_many_arguments)]
    fn advance(
        recon: &mut ConversationReconstructor,
        synth: &mut StubSynth,
        previous_hashes: &[i128],
        previous_input: i64,
        previous_output: i64,
        hashes: &[i128],
        input: i64,
        cap: Option<i64>,
        tool_result: bool,
    ) {
        recon.advance_turn(
            synth,
            previous_hashes,
            previous_input,
            previous_output,
            hashes,
            input,
            "next-turn",
            tool_result,
            cap,
        );
    }

    #[test]
    fn request_tokens_match_the_prompt_composer() {
        let bs = 4;
        for hash_count in 0..=6 {
            let hashes: Vec<i128> = (1..=hash_count).collect();
            for input in 0..=6 * bs {
                let mut block_synth = StubSynth { bs };
                let mut tail_synth = StubSynth { bs };
                let expected = compose_weka_prompt_tokens(
                    &hashes,
                    input,
                    |ids| block_synth.decode_block_tokens(ids),
                    |count, seed| tail_synth.sample_partial_tail_tokens(count, seed),
                    "seed",
                );
                let mut actual_synth = StubSynth { bs };
                let actual = request_tokens(&mut actual_synth, &hashes, input, 0, bs, "seed");
                assert_eq!(actual, expected, "hashes={hashes:?} input={input}");
            }
        }
    }

    #[test]
    fn hashed_partial_block_uses_its_own_hash_and_continues_on_reuse() {
        let bs = 4;
        let mut synth = StubSynth { bs };
        let mut recon = ConversationReconstructor::new(bs, false);
        init(&mut recon, &mut synth, &[1, 2, 3], 10, None, &[], false);
        assert_hash_layout(&recon, &[1, 2, 3], 10, bs);
        assert_eq!(recon.segments()[0].tokens[8..], [3000, 3001]);
        recon.turn_delta();

        advance(
            &mut recon,
            &mut synth,
            &[1, 2, 3],
            10,
            4,
            &[1, 2, 3, 4],
            16,
            None,
            false,
        );
        assert_hash_layout(&recon, &[1, 2, 3, 4], 16, bs);
        assert_eq!(
            recon
                .segments()
                .iter()
                .map(|segment| (segment.role, segment.start, segment.tokens.len()))
                .collect::<Vec<_>>(),
            [
                (Role::User, 0, 10),
                (Role::Assistant, 10, 2),
                (Role::User, 12, 4)
            ]
        );
        assert_eq!(recon.segments()[1].tokens, [3002, 3003]);
        assert!(!recon.turn_delta().reset_context);
    }

    #[test]
    fn missing_hashes_alone_receive_filler() {
        let bs = 4;
        let mut synth = StubSynth { bs };
        let mut recon = ConversationReconstructor::new(bs, false);
        init(&mut recon, &mut synth, &[7, 8], 15, None, &[], false);
        assert_hash_layout(&recon, &[7, 8], 15, bs);
        assert_eq!(
            all_tokens(&recon)[8..],
            (900_000..900_007).collect::<Vec<_>>()
        );
    }

    #[test]
    fn planner_caps_a_cut_inside_a_shared_partial_block() {
        let bs = 4;
        let turns: [(&[i128], i64); 3] = [(&[1, 2, 3], 10), (&[1, 2, 3, 4], 16), (&[1, 2, 3], 12)];
        let caps = compute_asst_block_caps(&turns, bs, None);
        assert_eq!(caps[1], Some(0));

        let mut synth = StubSynth { bs };
        let mut recon = ConversationReconstructor::new(bs, false);
        init(
            &mut recon,
            &mut synth,
            turns[0].0,
            turns[0].1,
            None,
            &[],
            false,
        );
        advance(
            &mut recon, &mut synth, turns[0].0, turns[0].1, 4, turns[1].0, turns[1].1, caps[1],
            false,
        );
        assert_eq!(recon.segments().last().unwrap().role, Role::User);
        advance(
            &mut recon, &mut synth, turns[1].0, turns[1].1, 4, turns[2].0, turns[2].1, caps[2],
            false,
        );
        assert_hash_layout(&recon, turns[2].0, turns[2].1, bs);
        assert_eq!(recon.segments().last().unwrap().role, Role::User);
        assert!(recon.trailing_non_user_turns().is_empty());
    }

    #[test]
    fn planner_tolerates_pullbacks_below_every_live_range_and_retries() {
        let bs = 4;
        let pullback: [(&[i128], i64); 3] = [(&[0, 1], 8), (&[0, 1, 2], 12), (&[0], 4)];
        assert_eq!(compute_asst_block_caps(&pullback, bs, None), [None; 3]);

        let retries: [(&[i128], i64); 3] = [(&[0, 1], 8), (&[0, 1], 8), (&[0, 1], 8)];
        assert_eq!(compute_asst_block_caps(&retries, bs, None), [None; 3]);
    }

    #[test]
    fn planner_preserves_an_older_owner_below_the_newest_growth_range() {
        let bs = 4;
        let turns: [(&[i128], i64); 4] = [
            (&[0, 1], 8),
            (&[0, 1, 2, 3], 16),
            (&[0, 1, 2, 3, 4, 5], 24),
            (&[0, 1, 2], 12),
        ];
        let caps = compute_asst_block_caps(&turns, bs, None);
        // Before turn 3 the live starts are [0, 8, 16]: truncating at turn 2's
        // cut of 16 keeps both earlier owners. Token 11 therefore selects turn 1.
        assert_eq!(caps, [None, Some(0), None, None]);

        let mut synth = StubSynth { bs };
        let mut recon = ConversationReconstructor::new(bs, false);
        init(
            &mut recon,
            &mut synth,
            turns[0].0,
            turns[0].1,
            None,
            &[],
            false,
        );
        recon.turn_delta();
        for turn in 1..turns.len() {
            advance(
                &mut recon,
                &mut synth,
                turns[turn - 1].0,
                turns[turn - 1].1,
                4,
                turns[turn].0,
                turns[turn].1,
                caps[turn],
                false,
            );
            recon.turn_delta();
        }
        assert_hash_layout(&recon, turns[3].0, turns[3].1, bs);
        assert_eq!(recon.segments().last().unwrap().role, Role::User);
        assert!(recon.trailing_non_user_turns().is_empty());
    }

    #[test]
    fn child_prefix_splits_at_parent_token_positions() {
        for tool_shaped in [false, true] {
            let bs = 4;
            let mut synth = StubSynth { bs };
            let mut parent = ConversationReconstructor::new(bs, tool_shaped);
            init(&mut parent, &mut synth, &[1, 2, 3], 10, None, &[], false);
            let mut parent_messages = parent.turn_delta().delta_messages;
            advance(
                &mut parent,
                &mut synth,
                &[1, 2, 3],
                10,
                4,
                &[1, 2, 3, 4],
                16,
                None,
                tool_shaped,
            );
            parent_messages.extend(parent.turn_delta().delta_messages);
            let prefix = parent.parent_prefix(&[1, 2, 3, 4]);
            assert_eq!(prefix.in_tokens, 16);
            assert_eq!(
                prefix
                    .segments
                    .iter()
                    .map(|segment| segment.start)
                    .collect::<Vec<_>>(),
                [0, 10, 12]
            );

            let mut child = ConversationReconstructor::new(bs, tool_shaped);
            init(
                &mut child,
                &mut synth,
                &[1, 2, 3, 4, 5],
                20,
                Some(&prefix),
                &[],
                tool_shaped,
            );
            assert_hash_layout(&child, &[1, 2, 3, 4, 5], 20, bs);
            assert_eq!(
                child
                    .segments()
                    .iter()
                    .map(|segment| (segment.start, segment.tokens.len()))
                    .collect::<Vec<_>>(),
                [(0, 10), (10, 2), (12, 4), (16, 4)]
            );
            assert_eq!(
                &child.turn_delta().delta_messages[..3],
                &parent_messages[..3]
            );
        }
    }

    #[test]
    fn truncation_can_cut_inside_a_block() {
        let bs = 4;
        let mut synth = StubSynth { bs };
        let mut recon = ConversationReconstructor::new(bs, false);
        init(&mut recon, &mut synth, &[1, 2, 3], 10, None, &[], false);
        assert_eq!(
            truncate_segments_at(&mut recon.segments, 9, &synth),
            Some(0)
        );
        assert_eq!(recon.segments()[0].start, 0);
        assert_eq!(recon.segments()[0].end(), 9);
        assert_eq!(recon.segments()[0].tokens[8], 3000);
        assert_eq!(
            recon.segments()[0].content.as_ref(),
            synth.decode_tokens_to_text(&recon.segments()[0].tokens)
        );
    }

    #[test]
    fn randomized_turns_keep_exact_lengths_and_hash_content_in_every_mode() {
        let bs = 4;
        for fork_parent in [false, true] {
            for tool_shaped in [false, true] {
                let mut state = 0x3652_u64;
                for case in 0..24 {
                    let mut synth = StubSynth { bs };
                    let mut recon = ConversationReconstructor::new(bs, tool_shaped);
                    let mut hashes = vec![1 + case];
                    let mut next_hash = hashes[0] + 1;
                    let mut input = 10;
                    let pullbacks = Vec::new();
                    init(
                        &mut recon, &mut synth, &hashes, input, None, &pullbacks, false,
                    );
                    assert_hash_layout(&recon, &hashes, input, bs);
                    recon.turn_delta();

                    for _ in 1..6 {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let previous_hashes = hashes.clone();
                        let previous_input = input;
                        let previous_output = ((state >> 32) % 7) as i64;
                        let append = 1 + ((state >> 16) % 2) as usize;
                        hashes.extend((0..append).map(|_| {
                            let hash = next_hash;
                            next_hash += 1;
                            hash
                        }));
                        input = (hashes.len() as i64 * bs - ((state >> 8) % 5) as i64).max(1);
                        let cap_input: Vec<(&[i128], i64)> =
                            std::iter::once((previous_hashes.as_slice(), previous_input))
                                .chain(std::iter::once((hashes.as_slice(), input)))
                                .collect();
                        let caps = compute_asst_block_caps(&cap_input, bs, None);
                        advance(
                            &mut recon,
                            &mut synth,
                            &previous_hashes,
                            previous_input,
                            previous_output,
                            &hashes,
                            input,
                            caps[1],
                            tool_shaped,
                        );
                        assert_hash_layout(&recon, &hashes, input, bs);
                        recon.turn_delta();

                        if fork_parent {
                            let prefix = recon.parent_prefix(&hashes);
                            let mut child = ConversationReconstructor::new(bs, tool_shaped);
                            init(
                                &mut child,
                                &mut synth,
                                &hashes,
                                input,
                                Some(&prefix),
                                &[],
                                tool_shaped,
                            );
                            assert_hash_layout(&child, &hashes, input, bs);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn unchanged_retry_still_reemits_the_full_window() {
        let bs = 4;
        let mut synth = StubSynth { bs };
        let mut recon = ConversationReconstructor::new(bs, false);
        init(&mut recon, &mut synth, &[1, 2], 8, None, &[], false);
        let first = recon.turn_delta();
        advance(
            &mut recon,
            &mut synth,
            &[1, 2],
            8,
            0,
            &[1, 2],
            8,
            None,
            false,
        );
        let retry = recon.turn_delta();
        assert!(retry.reset_context);
        assert_eq!(retry.delta_messages, first.delta_messages);
    }

    #[test]
    fn upstream_truncation_disturbance_matrix() {
        let bs = 16;
        let mut synth = StubSynth { bs };
        fn make(synth: &mut StubSynth, lengths: &[(Role, i64)]) -> Vec<RoleSegment> {
            let mut start = 0;
            lengths
                .iter()
                .map(|(role, len)| {
                    let tokens = vec![1; *len as usize];
                    let result = segment(synth, *role, start, &tokens, None);
                    start += len;
                    result
                })
                .collect::<Vec<_>>()
        }

        let mut segments = make(&mut synth, &[(Role::User, 32), (Role::Assistant, 16)]);
        assert_eq!(truncate_segments_at(&mut segments, 32, &synth), Some(1));
        assert_eq!(segments.len(), 1);

        let mut segments = make(&mut synth, &[(Role::User, 32)]);
        assert_eq!(truncate_segments_at(&mut segments, 32, &synth), None);
        assert_eq!(segments[0].tokens.len(), 32);

        let mut segments = make(
            &mut synth,
            &[(Role::User, 32), (Role::Assistant, 16), (Role::User, 16)],
        );
        assert_eq!(truncate_segments_at(&mut segments, 48, &synth), Some(2));
        assert_eq!(segments.len(), 2);

        let mut segments = make(&mut synth, &[(Role::System, 32), (Role::User, 64)]);
        assert_eq!(truncate_segments_at(&mut segments, 64, &synth), Some(1));

        let mut segments = make(&mut synth, &[(Role::User, 16)]);
        assert_eq!(truncate_segments_at(&mut segments, 0, &synth), Some(0));
        assert!(segments.is_empty());
        assert_eq!(truncate_segments_at(&mut segments, 0, &synth), None);
    }

    #[test]
    fn upstream_turn_delta_reset_context_matrix() {
        let bs = 16;
        // Baseline and system-prefix baseline emit the complete window without reset.
        let mut synth = StubSynth { bs };
        let mut recon = ConversationReconstructor::new(bs, false);
        init(&mut recon, &mut synth, &[1, 2], 32, None, &[], false);
        let baseline = recon.turn_delta();
        assert!(!baseline.reset_context);
        assert_eq!(baseline.delta_messages, recon.snapshot_messages());

        let mut recon = ConversationReconstructor::new(bs, false);
        recon
            .init_turn_0(
                &mut synth,
                &[1, 2, 3, 4],
                64,
                16,
                0,
                "t:0",
                false,
                None,
                &[],
            )
            .unwrap();
        let baseline = recon.turn_delta();
        assert!(!baseline.reset_context);
        assert_eq!(
            baseline
                .delta_messages
                .iter()
                .map(|message| message.role.as_str())
                .collect::<Vec<_>>(),
            ["system", "user"]
        );

        // A strict append emits only the new assistant/user segments.
        let mut recon = ConversationReconstructor::new(bs, false);
        init(&mut recon, &mut synth, &[1, 2], 32, None, &[], false);
        let d0 = recon.turn_delta();
        advance(
            &mut recon,
            &mut synth,
            &[1, 2],
            32,
            16,
            &[1, 2, 3, 4, 5],
            80,
            None,
            false,
        );
        let d1 = recon.turn_delta();
        assert!(!d1.reset_context);
        assert_eq!(
            d1.delta_messages
                .iter()
                .map(|message| message.role.as_str())
                .collect::<Vec<_>>(),
            ["assistant", "user"]
        );
        assert_eq!(
            [d0.delta_messages, d1.delta_messages].concat(),
            recon.snapshot_messages()
        );

        // Three strict appends concatenate to the same full snapshot.
        let mut recon = ConversationReconstructor::new(bs, false);
        init(&mut recon, &mut synth, &[1, 2], 32, None, &[], false);
        let d0 = recon.turn_delta();
        advance(
            &mut recon,
            &mut synth,
            &[1, 2],
            32,
            16,
            &[1, 2, 3, 4],
            64,
            None,
            false,
        );
        let d1 = recon.turn_delta();
        advance(
            &mut recon,
            &mut synth,
            &[1, 2, 3, 4],
            64,
            16,
            &[1, 2, 3, 4, 5, 6],
            96,
            None,
            false,
        );
        let d2 = recon.turn_delta();
        assert!(!d1.reset_context && !d2.reset_context);
        assert_eq!(
            [d0.delta_messages, d1.delta_messages, d2.delta_messages].concat(),
            recon.snapshot_messages()
        );

        // Cutting away an emitted unhashed tail resets the complete window.
        let mut recon = ConversationReconstructor::new(bs, false);
        init(&mut recon, &mut synth, &[1, 2], 37, None, &[], false);
        recon.turn_delta();
        advance(
            &mut recon,
            &mut synth,
            &[1, 2],
            37,
            16,
            &[1, 2, 3, 4, 5],
            80,
            None,
            false,
        );
        let delta = recon.turn_delta();
        assert!(delta.reset_context);
        assert_eq!(delta.delta_messages, recon.snapshot_messages());

        // Reusing a hashed partial block is a true append with no reset.
        let mut recon = ConversationReconstructor::new(bs, false);
        init(&mut recon, &mut synth, &[1, 2, 3], 37, None, &[], false);
        let d0 = recon.turn_delta();
        let before = recon.segments()[0].tokens.clone();
        advance(
            &mut recon,
            &mut synth,
            &[1, 2, 3],
            37,
            16,
            &[1, 2, 3, 4, 5],
            80,
            None,
            false,
        );
        assert_eq!(recon.segments()[0].tokens, before);
        assert_eq!(recon.segments()[1].start, 37);
        let d1 = recon.turn_delta();
        assert!(!d1.reset_context);
        assert_eq!(
            [d0.delta_messages, d1.delta_messages].concat(),
            recon.snapshot_messages()
        );

        // A mid-segment LCP cut resets and re-emits the current full window.
        let mut recon = ConversationReconstructor::new(bs, false);
        init(
            &mut recon,
            &mut synth,
            &[1, 2, 3, 4, 5],
            80,
            None,
            &[],
            false,
        );
        recon.turn_delta();
        advance(
            &mut recon,
            &mut synth,
            &[1, 2, 3, 4, 5],
            80,
            16,
            &[1, 2, 99, 100, 101],
            80,
            None,
            false,
        );
        let delta = recon.turn_delta();
        assert!(delta.reset_context);
        assert_eq!(delta.delta_messages, recon.snapshot_messages());

        // Disjoint hashes clear the emitted buffer and force a reset.
        let mut recon = ConversationReconstructor::new(bs, false);
        init(&mut recon, &mut synth, &[1, 2], 32, None, &[], false);
        recon.turn_delta();
        advance(
            &mut recon,
            &mut synth,
            &[1, 2],
            32,
            16,
            &[97, 98, 99],
            48,
            None,
            false,
        );
        let delta = recon.turn_delta();
        assert!(delta.reset_context);
        assert!(!delta.delta_messages.is_empty());
        assert_eq!(delta.delta_messages, recon.snapshot_messages());

        // A boundary cut that deletes already-emitted segments also resets.
        let mut recon = ConversationReconstructor::new(bs, false);
        init(&mut recon, &mut synth, &[1, 2, 3], 48, None, &[], false);
        recon.turn_delta();
        advance(
            &mut recon,
            &mut synth,
            &[1, 2, 3],
            48,
            16,
            &[1, 2, 3, 4, 5],
            80,
            None,
            false,
        );
        assert!(!recon.turn_delta().reset_context);
        advance(
            &mut recon,
            &mut synth,
            &[1, 2, 3, 4, 5],
            80,
            16,
            &[1, 2, 3, 88, 99],
            80,
            None,
            false,
        );
        let delta = recon.turn_delta();
        assert!(delta.reset_context);
        assert_eq!(delta.delta_messages, recon.snapshot_messages());

        // Deleting only unemitted segments remains a strict append.
        let mut recon = ConversationReconstructor::new(bs, false);
        init(&mut recon, &mut synth, &[1, 2], 32, None, &[], false);
        recon.turn_delta();
        advance(
            &mut recon,
            &mut synth,
            &[1, 2],
            32,
            16,
            &[1, 2, 3, 4, 5],
            80,
            None,
            false,
        );
        advance(
            &mut recon,
            &mut synth,
            &[1, 2, 3, 4, 5],
            80,
            16,
            &[1, 2, 77, 88, 99],
            80,
            None,
            false,
        );
        let delta = recon.turn_delta();
        assert!(!delta.reset_context);
        assert_eq!(delta.delta_messages.len(), recon.segments().len() - 1);

        // Losing every user segment suppresses a leading assistant on the reset window.
        let mut recon = ConversationReconstructor::new(bs, false);
        recon
            .init_turn_0(&mut synth, &[1, 2, 3, 4], 64, 16, 0, "s0", false, None, &[])
            .unwrap();
        recon.turn_delta();
        advance(
            &mut recon,
            &mut synth,
            &[1, 2, 3, 4],
            64,
            20,
            &[1, 90, 91],
            48,
            None,
            false,
        );
        let delta = recon.turn_delta();
        assert!(delta.reset_context);
        assert_eq!(
            delta
                .delta_messages
                .iter()
                .map(|message| message.role.as_str())
                .collect::<Vec<_>>(),
            ["system", "user"]
        );

        // A system-only baseline grows with a user-only delta and no reset.
        let mut recon = ConversationReconstructor::new(bs, false);
        recon
            .init_turn_0(&mut synth, &[1, 2], 32, 0, 32, "s0", false, None, &[])
            .unwrap();
        assert_eq!(recon.turn_delta().delta_messages[0].role, "system");
        advance(
            &mut recon,
            &mut synth,
            &[1, 2],
            32,
            20,
            &[1, 2, 9],
            48,
            None,
            false,
        );
        let delta = recon.turn_delta();
        assert!(!delta.reset_context);
        assert_eq!(delta.delta_messages[0].role, "user");

        // A tail-only segment is replaced by a reset without slicing the surviving assistant.
        let mut recon = ConversationReconstructor::new(bs, false);
        init(&mut recon, &mut synth, &[1, 2, 3], 48, None, &[], false);
        recon.turn_delta();
        advance(
            &mut recon,
            &mut synth,
            &[1, 2, 3],
            48,
            200,
            &[1, 2, 3, 4, 5],
            80,
            None,
            false,
        );
        recon.turn_delta();
        advance(
            &mut recon,
            &mut synth,
            &[1, 2, 3, 4, 5],
            80,
            10,
            &[1, 2, 3, 4, 5],
            92,
            None,
            true,
        );
        recon.turn_delta();
        advance(
            &mut recon,
            &mut synth,
            &[1, 2, 3, 4, 5],
            92,
            8,
            &[1, 2, 3, 4, 99],
            80,
            None,
            false,
        );
        let delta = recon.turn_delta();
        assert!(delta.reset_context);
        assert_eq!(recon.segments()[1].role, Role::Assistant);
        assert_eq!(recon.segments()[1].tokens, synth.decode_block_tokens(&[4]));
        assert_eq!(all_tokens(&recon).len(), 80);
        assert_eq!(delta.delta_messages, recon.snapshot_messages());

        // A surviving user keeps normal assistant attribution on the reset window.
        let mut recon = ConversationReconstructor::new(bs, false);
        recon
            .init_turn_0(&mut synth, &[1, 2, 3, 4], 64, 16, 0, "s0", false, None, &[])
            .unwrap();
        recon.turn_delta();
        advance(
            &mut recon,
            &mut synth,
            &[1, 2, 3, 4],
            64,
            20,
            &[1, 2, 90, 91, 92],
            80,
            None,
            false,
        );
        let delta = recon.turn_delta();
        assert!(delta.reset_context);
        assert_eq!(
            delta
                .delta_messages
                .iter()
                .map(|message| message.role.as_str())
                .collect::<Vec<_>>(),
            ["system", "user", "assistant", "user"]
        );
    }

    #[test]
    fn empty_parent_layout_falls_back_to_the_flat_split() {
        let bs = 4;
        let empty = ParentPrefix {
            hash_ids: Vec::new(),
            in_tokens: 0,
            segments: Vec::new(),
            next_tool_turn: 1,
        };
        assert!(empty.spans().is_empty());
        let mut synth = StubSynth { bs };
        let mut child = ConversationReconstructor::new(bs, false);
        init(&mut child, &mut synth, &[1, 2], 8, Some(&empty), &[], false);
        assert_eq!(child.segments().len(), 1);
        assert_hash_layout(&child, &[1, 2], 8, bs);
    }

    fn fork_layout(recon: &ConversationReconstructor) -> Vec<(Role, i64, i64)> {
        recon
            .segments()
            .iter()
            .map(|segment| (segment.role, segment.start, segment.tokens.len() as i64))
            .collect()
    }

    fn fork_parent(
        synth: &mut StubSynth,
        first: (&[i128], i64),
        tail: (&[i128], i64),
        tool_shaped: bool,
        system_tokens: i64,
    ) -> ConversationReconstructor {
        fork_parent_with_output(synth, first, tail, tool_shaped, system_tokens, 4)
    }

    fn fork_parent_with_output(
        synth: &mut StubSynth,
        first: (&[i128], i64),
        tail: (&[i128], i64),
        tool_shaped: bool,
        system_tokens: i64,
        previous_output: i64,
    ) -> ConversationReconstructor {
        let mut parent = ConversationReconstructor::new(synth.bs, tool_shaped);
        parent
            .init_turn_0(
                synth,
                first.0,
                first.1,
                0,
                system_tokens,
                "p0",
                false,
                None,
                &[],
            )
            .unwrap();
        parent.turn_delta();
        advance(
            &mut parent,
            synth,
            first.0,
            first.1,
            previous_output,
            tail.0,
            tail.1,
            None,
            tool_shaped,
        );
        parent.turn_delta();
        parent
    }

    fn fork_child(
        parent: &ConversationReconstructor,
        synth: &mut StubSynth,
        hashes: &[i128],
        input: i64,
        pullbacks: &[i64],
        tool_result: bool,
    ) -> ConversationReconstructor {
        fork_child_with_prefix(
            parent,
            synth,
            &[1, 2, 3, 4, 5],
            hashes,
            input,
            pullbacks,
            tool_result,
        )
    }

    fn fork_child_with_prefix(
        parent: &ConversationReconstructor,
        synth: &mut StubSynth,
        prefix_hashes: &[i128],
        hashes: &[i128],
        input: i64,
        pullbacks: &[i64],
        tool_result: bool,
    ) -> ConversationReconstructor {
        let prefix = parent.parent_prefix(prefix_hashes);
        let mut child = ConversationReconstructor::new(synth.bs, parent.tool_shaped_messages);
        init(
            &mut child,
            synth,
            hashes,
            input,
            Some(&prefix),
            pullbacks,
            tool_result,
        );
        child
    }

    #[test]
    fn forked_child_drops_synthesized_missing_blocks() {
        let bs = 4;
        let mut synth = StubSynth { bs };
        let parent = fork_parent(&mut synth, (&[1, 2], 8), (&[1, 2, 3, 4], 24), false, 0);
        let child = fork_child_with_prefix(
            &parent,
            &mut synth,
            &[1, 2, 3, 4],
            &[1, 2, 3, 4, 90],
            32,
            &[],
            false,
        );
        assert_eq!(
            fork_layout(&child),
            [
                (Role::User, 0, 8),
                (Role::Assistant, 8, 4),
                (Role::User, 12, 4),
                (Role::User, 16, 16),
            ]
        );
        assert_eq!(child.segments()[2].tokens, synth.decode_block_tokens(&[4]));
        assert_hash_layout(&child, &[1, 2, 3, 4, 90], 32, bs);
    }

    #[test]
    fn forked_child_cut_inside_later_message_keeps_roles_to_cut() {
        let bs = 4;
        let mut synth = StubSynth { bs };
        let parent = fork_parent(&mut synth, (&[1, 2], 8), (&[1, 2, 3, 4, 5], 20), false, 0);
        let child = fork_child(&parent, &mut synth, &[1, 2, 3, 4, 80], 20, &[], false);
        assert_eq!(
            fork_layout(&child),
            [
                (Role::User, 0, 8),
                (Role::Assistant, 8, 4),
                (Role::User, 12, 4),
                (Role::User, 16, 4),
            ]
        );
        assert_eq!(child.segments()[2].tokens, synth.decode_block_tokens(&[4]));
    }

    #[test]
    fn forked_child_turn_0_falls_back_to_flat_split() {
        let bs = 4;
        for (hashes, input, tool_shaped, previous_output) in [
            (vec![1, 2, 60], 12, false, 4),
            (vec![1, 2, 3], 12, false, 4),
            (vec![70, 71], 8, false, 4),
            (vec![1, 2, 3, 4, 90], 20, true, 8),
            (vec![1, 2, 3, 91, 92], 20, true, 8),
        ] {
            let mut synth = StubSynth { bs };
            let parent = fork_parent_with_output(
                &mut synth,
                (&[1, 2], 8),
                (&[1, 2, 3, 4, 5, 6], 24),
                tool_shaped,
                0,
                previous_output,
            );
            let mut child = fork_child(&parent, &mut synth, &hashes, input, &[], false);
            let mut flat = ConversationReconstructor::new(bs, tool_shaped);
            init(&mut flat, &mut synth, &hashes, input, None, &[], false);
            assert_eq!(child.turn_delta(), flat.turn_delta(), "{hashes:?}");
        }
    }

    #[test]
    fn parent_prefix_is_a_layout_copy_not_a_token_owner() {
        let bs = 4;
        let mut synth = StubSynth { bs };
        let mut parent = fork_parent(&mut synth, (&[1, 2], 8), (&[1, 2, 3, 4, 5], 20), false, 0);
        let prefix = parent.parent_prefix(&[1, 2, 3, 4, 5]);
        let starts = prefix
            .segments
            .iter()
            .map(|segment| segment.start)
            .collect::<Vec<_>>();
        assert_eq!(starts, [0, 8, 12]);
        advance(
            &mut parent,
            &mut synth,
            &[1, 2, 3, 4, 5],
            20,
            4,
            &[1, 2, 3],
            12,
            None,
            false,
        );
        assert_eq!(
            prefix
                .segments
                .iter()
                .map(|segment| segment.start)
                .collect::<Vec<_>>(),
            starts
        );
    }

    #[test]
    fn forked_child_keeps_declared_system_message() {
        let bs = 4;
        let mut synth = StubSynth { bs };
        let parent = fork_parent(&mut synth, (&[1, 2], 8), (&[1, 2, 3, 4, 5], 20), false, 4);
        let parent_messages = parent.snapshot_messages();
        let mut child = fork_child(&parent, &mut synth, &[1, 2, 3, 4, 5, 90], 24, &[], false);
        let messages = child.turn_delta().delta_messages;
        assert_eq!(
            messages
                .iter()
                .map(|message| message.role.as_str())
                .collect::<Vec<_>>(),
            ["system", "user", "assistant", "user", "user"]
        );
        assert_eq!(messages[..4], parent_messages[..4]);
    }

    #[test]
    fn forked_child_later_pullback_falls_back_instead_of_ending_on_assistant() {
        let bs = 4;
        let mut synth = StubSynth { bs };
        let parent = fork_parent(&mut synth, (&[1, 2], 8), (&[1, 2, 3, 4, 5], 20), false, 0);
        let first = (vec![1, 2, 3, 4, 5, 90], 24);
        let later = (vec![1, 2, 3], 12);
        let mut pullbacks = Vec::new();
        compute_asst_block_caps(
            &[(first.0.as_slice(), first.1), (later.0.as_slice(), later.1)],
            bs,
            Some(&mut pullbacks),
        );
        assert!(!pullbacks.is_empty());
        let mut child = fork_child(&parent, &mut synth, &first.0, first.1, &pullbacks, false);
        advance(
            &mut child, &mut synth, &first.0, first.1, 4, &later.0, later.1, None, false,
        );
        assert_eq!(child.segments().last().unwrap().role, Role::User);
        assert!(child.trailing_non_user_turns().is_empty());
    }

    #[test]
    fn forked_child_later_turn_uses_fresh_tool_call_ids() {
        let bs = 4;
        let mut synth = StubSynth { bs };
        let parent = fork_parent(&mut synth, (&[1, 2], 8), (&[1, 2, 3, 4, 5], 20), true, 0);
        let first = (vec![1, 2, 3, 4, 5, 90], 24);
        let mut child = fork_child(&parent, &mut synth, &first.0, first.1, &[], false);
        let turn_0 = child.turn_delta().delta_messages;
        assert_eq!(
            turn_0
                .iter()
                .map(|message| message.role.as_str())
                .collect::<Vec<_>>(),
            ["user", "assistant", "tool", "user"]
        );
        assert_eq!(turn_0[1].tool_calls.as_ref().unwrap()[0].id, "call_turn_1");
        assert_eq!(turn_0[2].tool_call_id.as_deref(), Some("call_turn_1"));
        advance(
            &mut child,
            &mut synth,
            &first.0,
            first.1,
            4,
            &[1, 2, 3, 4, 5, 90, 91, 92],
            32,
            None,
            true,
        );
        let turn_1 = child.turn_delta();
        assert_eq!(
            turn_1
                .delta_messages
                .iter()
                .map(|message| message.role.as_str())
                .collect::<Vec<_>>(),
            ["assistant", "tool"]
        );
        assert_eq!(
            turn_1.delta_messages[1].tool_call_id.as_deref(),
            Some("call_turn_3")
        );
        assert!(!turn_1.reset_context);
    }

    #[test]
    fn tool_result_child_answers_inherited_assistant() {
        let bs = 4;
        let mut synth = StubSynth { bs };
        let parent = fork_parent(&mut synth, (&[1, 2], 8), (&[1, 2, 3, 4, 5], 20), true, 0);
        let mut child = fork_child(&parent, &mut synth, &[1, 2, 3, 91, 92], 24, &[], true);
        let messages = child.turn_delta().delta_messages;
        assert_eq!(
            messages
                .iter()
                .map(|message| message.role.as_str())
                .collect::<Vec<_>>(),
            ["user", "assistant", "tool"]
        );
        assert_eq!(
            messages[1].tool_calls.as_ref().unwrap()[0].id,
            "call_turn_1"
        );
        assert_eq!(messages[2].tool_call_id.as_deref(), Some("call_turn_1"));
        assert_hash_layout(&child, &[1, 2, 3, 91, 92], 24, bs);
    }
}
