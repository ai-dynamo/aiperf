// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ground-truth block tags, heuristic token layouts, and content-addressed emission.

use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use serde::Serialize;

use super::{RecordedRequest, TrieNode};
use crate::graph::recorded_trace::BlockHash;
use crate::graph::recorded_trace::RecordedTraceError;
use crate::graph::recorded_trace::content::{
    OverrideMessage, RecordedContentSynthesizer, assemble_message_tokens,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Role {
    Assistant,
    User,
    System,
    Tool,
    Tools,
}

impl Role {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Assistant => "assistant",
            Self::User => "user",
            Self::System => "system",
            Self::Tool => "tool",
            Self::Tools => "tools",
        }
    }

    /// Map an authored role string to a `Role`. Unknown roles fall back to
    /// `User`. Used by the `aiperf_trace` adapter's explicit-tag path; the
    /// WEKA/Dynamo heuristic only ever produces `User`/`Assistant`.
    fn from_authored(role: &str) -> Self {
        match role {
            "assistant" => Self::Assistant,
            "system" => Self::System,
            "tool" => Self::Tool,
            "tools" | "tool_defs" => Self::Tools,
            _ => Self::User,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockTag {
    role: Role,
    starts_message: bool,
}

impl BlockTag {
    /// Construct a ground-truth tag from an authored role string (adapter side).
    pub fn from_authored(role: &str, starts_message: bool) -> Self {
        Self {
            role: Role::from_authored(role),
            starts_message,
        }
    }
}

/// One heuristic prompt message over exact token positions.
///
/// Unlike a block tag, a segment may begin or end inside a cache block. The
/// token range is resolved against the request's hashes; only positions past
/// the recorded hash coverage use deterministic filler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptSegment {
    pub(super) role: Role,
    pub(super) start: usize,
    pub(super) end: usize,
}

/// Owned prompt layout produced by the trie passes.
#[derive(Clone)]
pub enum PromptLayout {
    /// Ground-truth per-block roles and lengths.
    BlockTags(Vec<BlockTag>),
    /// Heuristic token-position message ranges.
    TokenSegments(Vec<PromptSegment>),
}

/// Borrowed prompt layout consumed by serial and parallel emission.
#[derive(Clone, Copy, Debug)]
pub enum PromptInput<'a> {
    /// Ground-truth per-block roles and lengths.
    BlockTags(&'a [BlockTag]),
    /// Heuristic token-position message ranges.
    TokenSegments(&'a [PromptSegment]),
}

impl PromptLayout {
    pub(super) fn as_input(&self) -> PromptInput<'_> {
        match self {
            Self::BlockTags(tags) => PromptInput::BlockTags(tags),
            Self::TokenSegments(segments) => PromptInput::TokenSegments(segments),
        }
    }
}

/// De-duplication key for a single prompt message within one trace's lowering.
///
/// A block message is determined by its role and recorded `(hash, length)`
/// pairs. A token-range message instead keys its role, intra-block start offset,
/// covered hashes, hashed/filler lengths, and filler seed. Block content is a
/// pure function of `(hash, scope, block_size)` and token filler is seeded by
/// position; the scope is fixed for the whole build. Interning either exact key
/// is a `LayeredSegmentBuilder` dedup no-op, so caching the resulting handle lets
/// every shared-prefix message reuse the content-parent's segment verbatim
/// instead of re-decoding (tokenizer) and re-hashing (blake3) it per node. This
/// preserves byte-identical store output in linear time.
pub(super) enum PromptMessageKey {
    Blocks {
        role: Role,
        hashes: Box<[(crate::graph::recorded_trace::BlockHash, usize)]>,
    },
    Tokens {
        role: Role,
        start_offset: usize,
        hashed_len: usize,
        filler_len: usize,
        filler_seed: String,
        hashes: Box<[crate::graph::recorded_trace::BlockHash]>,
    },
}

impl PromptMessageKey {
    /// Does this key describe `role` over `blocks` of `hash_ids`?
    fn describes_blocks(
        &self,
        role: Role,
        hash_ids: &[crate::graph::recorded_trace::BlockHash],
        block_len: impl Fn(usize) -> usize,
        blocks: std::ops::Range<usize>,
    ) -> bool {
        let Self::Blocks {
            role: key_role,
            hashes,
        } = self
        else {
            return false;
        };
        key_role == &role
            && hashes.len() == blocks.len()
            && hashes.iter().enumerate().all(|(offset, (hash, len))| {
                let block = blocks.start + offset;
                hash_ids[block] == *hash && block_len(block) == *len
            })
    }

    fn describes_tokens(
        &self,
        request: &RecordedRequest,
        segment: &PromptSegment,
        block_size: usize,
        tail_scope: &str,
    ) -> bool {
        let Self::Tokens {
            role,
            start_offset,
            hashed_len,
            filler_len,
            filler_seed,
            hashes,
        } = self
        else {
            return false;
        };
        let geometry = TokenSegmentGeometry::new(request, segment, block_size, tail_scope);
        *role == segment.role
            && *start_offset == geometry.start_offset
            && *hashed_len == geometry.hashed_len
            && *filler_len == geometry.filler_len
            && filler_seed == &geometry.filler_seed
            && hashes.as_ref() == geometry.covered_hashes(request)
    }
}

/// Per-trace prompt-message reuse cache consumed by [`emit_prompt`].
///
/// Keyed by a precomputed fingerprint of the full block or token-range key so
/// a cache hit allocates nothing: the lowering probes this once per message per
/// node, and materializing an owned key before every probe cost one allocation
/// per probe even when the message was already interned. Each bucket retains
/// the exact key, so a fingerprint collision costs a comparison and never
/// yields a wrong handle.
#[derive(Default)]
pub(super) struct PromptMessageCache {
    entries: rustc_hash::FxHashMap<u64, Vec<(PromptMessageKey, Handle)>>,
}

impl PromptMessageCache {
    /// Handle already interned for the message `blocks` describes, if any.
    fn get(
        &self,
        fingerprint: u64,
        role: Role,
        hash_ids: &[crate::graph::recorded_trace::BlockHash],
        block_len: impl Fn(usize) -> usize,
        blocks: std::ops::Range<usize>,
    ) -> Option<Handle> {
        self.entries.get(&fingerprint).and_then(|bucket| {
            bucket
                .iter()
                .find(|(key, _)| key.describes_blocks(role, hash_ids, &block_len, blocks.clone()))
                .map(|(_, handle)| *handle)
        })
    }

    /// Record the handle interned for the message `blocks` describes.
    fn insert(
        &mut self,
        fingerprint: u64,
        role: Role,
        hash_ids: &[crate::graph::recorded_trace::BlockHash],
        block_len: impl Fn(usize) -> usize,
        blocks: std::ops::Range<usize>,
        handle: Handle,
    ) {
        let key = PromptMessageKey::Blocks {
            role,
            hashes: blocks
                .map(|block| (hash_ids[block], block_len(block)))
                .collect(),
        };
        self.entries
            .entry(fingerprint)
            .or_default()
            .push((key, handle));
    }

    fn get_token(
        &self,
        fingerprint: u64,
        request: &RecordedRequest,
        segment: &PromptSegment,
        block_size: usize,
        tail_scope: &str,
    ) -> Option<Handle> {
        self.entries.get(&fingerprint).and_then(|bucket| {
            bucket
                .iter()
                .find(|(key, _)| key.describes_tokens(request, segment, block_size, tail_scope))
                .map(|(_, handle)| *handle)
        })
    }

    fn insert_token(
        &mut self,
        fingerprint: u64,
        request: &RecordedRequest,
        segment: &PromptSegment,
        block_size: usize,
        tail_scope: &str,
        handle: Handle,
    ) {
        let geometry = TokenSegmentGeometry::new(request, segment, block_size, tail_scope);
        let covered_hashes = geometry.covered_hashes(request).to_vec().into_boxed_slice();
        let key = PromptMessageKey::Tokens {
            role: segment.role,
            start_offset: geometry.start_offset,
            hashed_len: geometry.hashed_len,
            filler_len: geometry.filler_len,
            filler_seed: geometry.filler_seed,
            hashes: covered_hashes,
        };
        self.entries
            .entry(fingerprint)
            .or_default()
            .push((key, handle));
    }

    /// Number of interned messages retained by this cache.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.values().map(Vec::len).sum()
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Fingerprint of one message group: its role and every `(hash, length)` pair.
fn message_fingerprint(
    role: Role,
    hash_ids: &[crate::graph::recorded_trace::BlockHash],
    block_len: impl Fn(usize) -> usize,
    blocks: std::ops::Range<usize>,
) -> u64 {
    use std::hash::{Hash, Hasher};

    let mut hasher = rustc_hash::FxHasher::default();
    role.hash(&mut hasher);
    for block in blocks {
        hash_ids[block].hash(&mut hasher);
        block_len(block).hash(&mut hasher);
    }
    hasher.finish()
}

struct TokenSegmentGeometry {
    first: usize,
    last: usize,
    start_offset: usize,
    hashed_len: usize,
    filler_len: usize,
    filler_seed: String,
}

impl TokenSegmentGeometry {
    fn new(
        request: &RecordedRequest,
        segment: &PromptSegment,
        block_size: usize,
        tail_scope: &str,
    ) -> Self {
        let first = segment.start / block_size;
        let hashed_end = segment
            .end
            .min(request.hash_ids.len().saturating_mul(block_size));
        let last = if segment.start < hashed_end {
            hashed_end.div_ceil(block_size)
        } else {
            first
        };
        let hashed_len = hashed_end.saturating_sub(segment.start);
        let filler_len = segment.end - segment.start.max(hashed_end);
        let filler_seed = if filler_len > 0 {
            format!("{tail_scope}:{}:partial_tail", request.node_id)
        } else {
            String::new()
        };
        Self {
            first,
            last,
            start_offset: segment.start - first * block_size,
            hashed_len,
            filler_len,
            filler_seed,
        }
    }

    fn covered_hashes<'a>(
        &self,
        request: &'a RecordedRequest,
    ) -> &'a [crate::graph::recorded_trace::BlockHash] {
        // A filler-only segment may begin beyond the recorded hash vector. Both
        // endpoints still clamp to an empty in-bounds slice; `first` itself stays
        // unclamped for the segment's intra-block offset and exact cache key.
        let start = self.first.min(request.hash_ids.len());
        let end = self.last.min(request.hash_ids.len());
        &request.hash_ids[start..end]
    }
}

fn token_message_fingerprint(
    request: &RecordedRequest,
    segment: &PromptSegment,
    block_size: usize,
    tail_scope: &str,
) -> u64 {
    use std::hash::{Hash, Hasher};

    let geometry = TokenSegmentGeometry::new(request, segment, block_size, tail_scope);
    let mut hasher = rustc_hash::FxHasher::default();
    segment.role.hash(&mut hasher);
    geometry.start_offset.hash(&mut hasher);
    geometry.hashed_len.hash(&mut hasher);
    geometry.filler_len.hash(&mut hasher);
    geometry.filler_seed.hash(&mut hasher);
    geometry.covered_hashes(request).hash(&mut hasher);
    hasher.finish()
}

/// Resolve one token-position message from its own hashes and keyed filler.
pub(super) fn assemble_token_segment(
    content: &mut dyn RecordedContentSynthesizer,
    request: &RecordedRequest,
    segment: &PromptSegment,
    block_size: usize,
    hash_scope: Option<&str>,
    tail_scope: &str,
) -> Result<Vec<u32>, RecordedTraceError> {
    let geometry = TokenSegmentGeometry::new(request, segment, block_size, tail_scope);
    let mut tokens = if geometry.hashed_len > 0 {
        let full = assemble_message_tokens(
            content,
            geometry.covered_hashes(request),
            None,
            block_size,
            hash_scope,
        )?;
        full[geometry.start_offset..geometry.start_offset + geometry.hashed_len].to_vec()
    } else {
        Vec::new()
    };
    if geometry.filler_len > 0 {
        tokens.extend(content.tail_tokens(geometry.filler_len, &geometry.filler_seed));
    }
    let expected = segment.end - segment.start;
    if tokens.len() != expected {
        return Err(RecordedTraceError(format!(
            "node {:?}: token segment [{}, {}) synthesized {} tokens",
            request.node_id,
            segment.start,
            segment.end,
            tokens.len()
        )));
    }
    Ok(tokens)
}

fn longest_common_prefix(
    previous: &[crate::graph::recorded_trace::BlockHash],
    current: &[crate::graph::recorded_trace::BlockHash],
) -> usize {
    previous
        .iter()
        .zip(current)
        .take_while(|(left, right)| left == right)
        .count()
}

/// Token position shared by a content parent and its child.
fn turn_cut(
    previous: &[crate::graph::recorded_trace::BlockHash],
    previous_input: usize,
    current: &[crate::graph::recorded_trace::BlockHash],
    current_input: usize,
    block_size: usize,
) -> usize {
    (longest_common_prefix(previous, current) * block_size)
        .min(previous_input)
        .min(current_input)
}

fn full_blocks(
    hashes: &[crate::graph::recorded_trace::BlockHash],
    input_tokens: usize,
    block_size: usize,
) -> usize {
    hashes.len().min(input_tokens / block_size)
}

/// Retain parent messages through `cut`, slicing a message that crosses it.
fn truncate_layout(parent: &[PromptSegment], cut: usize) -> Vec<PromptSegment> {
    let mut output = Vec::new();
    for segment in parent {
        if segment.start >= cut {
            break;
        }
        output.push(PromptSegment {
            end: segment.end.min(cut),
            ..*segment
        });
        if segment.end >= cut {
            break;
        }
    }
    output
}

fn flat_user_layout(input_tokens: usize) -> Vec<PromptSegment> {
    if input_tokens == 0 {
        Vec::new()
    } else {
        vec![PromptSegment {
            role: Role::User,
            start: 0,
            end: input_tokens,
        }]
    }
}

/// Pass-1 trailing-user planner over token ranges in the content-parent tree.
fn compute_asst_caps_tree(nodes: &[TrieNode], block_size: usize) -> Vec<Option<usize>> {
    let mut caps = vec![None; nodes.len()];
    let mut cuts = vec![0_usize; nodes.len()];
    for index in 0..nodes.len() {
        let node = &nodes[index];
        let Some(parent) = node.content_parent else {
            continue;
        };
        let parent_request = &nodes[parent].request;
        let request = &node.request;
        let cut = turn_cut(
            &parent_request.hash_ids,
            parent_request.input_tokens,
            &request.hash_ids,
            request.input_tokens,
            block_size,
        );
        cuts[index] = cut;
        if cut != request.input_tokens || cut == 0 {
            continue;
        }
        let owner = lineage_owner(nodes, &cuts, parent, cut - 1);
        // Any owner with a content parent can own an assistant segment,
        // including a reset-created turn 0 that took the linear split.
        if nodes[owner].content_parent.is_some() {
            let bound = (cut - 1) / block_size - cuts[owner] / block_size;
            caps[owner] = Some(caps[owner].map_or(bound, |current: usize| current.min(bound)));
        }
    }
    caps
}

/// Owning node of token `position` in `node_index`'s lineage.
fn lineage_owner(
    nodes: &[TrieNode],
    cuts: &[usize],
    mut node_index: usize,
    position: usize,
) -> usize {
    loop {
        if position >= cuts[node_index] {
            return node_index;
        }
        match nodes[node_index].content_parent {
            Some(parent) => node_index = parent,
            None => return node_index,
        }
    }
}

type BlockTagAssignment = (Vec<Vec<PromptLayout>>, Vec<usize>, Vec<Option<usize>>);

/// Assign ground-truth block tags or heuristic token-position message ranges.
pub(super) fn assign_block_tags(
    nodes: &[TrieNode],
    block_size: usize,
    fork_parent_message_layout: bool,
) -> Result<BlockTagAssignment, RecordedTraceError> {
    let mut all_layouts: Vec<Vec<PromptLayout>> = vec![Vec::new(); nodes.len()];
    let mut inherited_by_node = vec![0_usize; nodes.len()];
    let caps = compute_asst_caps_tree(nodes, block_size);
    for index in 0..nodes.len() {
        let node = &nodes[index];
        let request = &node.request;
        if let Some(explicit) = &request.explicit_tags {
            if explicit.len() != request.hash_ids.len() {
                return Err(RecordedTraceError(format!(
                    "node {:?}: explicit tag count {} differs from block count {}",
                    request.node_id,
                    explicit.len(),
                    request.hash_ids.len()
                )));
            }
            let parent_hashes = node
                .content_parent
                .map_or(&[][..], |parent| nodes[parent].request.hash_ids.as_slice());
            inherited_by_node[index] = longest_common_prefix(parent_hashes, &request.hash_ids)
                .min(explicit.len())
                * block_size;
            all_layouts[index] = vec![PromptLayout::BlockTags(explicit.clone())];
            continue;
        }

        let Some(parent) = node.content_parent else {
            all_layouts[index] = vec![PromptLayout::TokenSegments(flat_user_layout(
                request.input_tokens,
            ))];
            continue;
        };
        let parent_request = &nodes[parent].request;
        let cut = turn_cut(
            &parent_request.hash_ids,
            parent_request.input_tokens,
            &request.hash_ids,
            request.input_tokens,
            block_size,
        );
        inherited_by_node[index] = cut;
        let parent_segments: &[PromptSegment] = match all_layouts[parent].as_slice() {
            [PromptLayout::TokenSegments(segments)] => segments,
            _ => &[],
        };

        // Only an explicit forked child inherits its parent's message layout.
        // A reset-created turn 0 has no causal parent and uses the linear split.
        if fork_parent_message_layout
            && request.turn_index == 0
            && request.causal_parent_id.is_some()
            && !node.causal_parent_from_content
        {
            let first_message_end = parent_segments.first().map_or(0, |segment| segment.end);
            let inherited = truncate_layout(parent_segments, cut);
            let can_inherit = cut > first_message_end
                && (request.input_tokens > cut
                    || inherited
                        .last()
                        .is_some_and(|segment| segment.role == Role::User));
            let layout = if can_inherit {
                let mut layout = inherited;
                if request.input_tokens > cut {
                    layout.push(PromptSegment {
                        role: Role::User,
                        start: cut,
                        end: request.input_tokens,
                    });
                }
                layout
            } else {
                flat_user_layout(request.input_tokens)
            };
            all_layouts[index] = vec![PromptLayout::TokenSegments(layout)];
            continue;
        }

        let mut layout = truncate_layout(parent_segments, cut);
        let first = cut / block_size;
        let mut assistant_blocks = if parent_request.output_tokens > 0 {
            (cut + parent_request.output_tokens).div_ceil(block_size) - first
        } else {
            0
        };
        if !layout.iter().any(|segment| segment.role == Role::User) {
            assistant_blocks = 0;
        }
        assistant_blocks = assistant_blocks.min(
            full_blocks(&request.hash_ids, request.input_tokens, block_size).saturating_sub(first),
        );
        if let Some(cap) = caps[index] {
            assistant_blocks = assistant_blocks.min(cap);
        }
        if assistant_blocks > 0 && (first + assistant_blocks) * block_size >= request.input_tokens {
            assistant_blocks -= 1;
        }
        let assistant_tokens = ((first + assistant_blocks) * block_size)
            .saturating_sub(cut)
            .min(request.input_tokens.saturating_sub(cut));
        if assistant_tokens > 0 {
            layout.push(PromptSegment {
                role: Role::Assistant,
                start: cut,
                end: cut + assistant_tokens,
            });
        }
        if request.input_tokens > cut + assistant_tokens {
            layout.push(PromptSegment {
                role: Role::User,
                start: cut + assistant_tokens,
                end: request.input_tokens,
            });
        }
        all_layouts[index] = vec![PromptLayout::TokenSegments(layout)];
    }
    Ok((all_layouts, inherited_by_node, caps))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_prompt(
    request: &RecordedRequest,
    prompt: PromptInput<'_>,
    block_size: usize,
    hash_scope: Option<&str>,
    tail_scope: &str,
    content: &mut dyn RecordedContentSynthesizer,
    store: &mut LayeredSegmentBuilder,
    cache: &mut PromptMessageCache,
    timers: &mut super::NodeLoopTimers,
) -> Result<Vec<Handle>, RecordedTraceError> {
    if let Some(messages) = content.message_override(&request.node_id) {
        return messages
            .into_iter()
            .map(|message| {
                store
                    .intern_message(
                        &message.role,
                        message.wire,
                        message.tokens.into_boxed_slice(),
                    )
                    .map_err(Into::into)
            })
            .collect();
    }
    match prompt {
        PromptInput::BlockTags(tags) => emit_block_prompt(
            request, tags, block_size, hash_scope, tail_scope, content, store, cache, timers,
        ),
        PromptInput::TokenSegments(segments) => emit_token_prompt(
            request, segments, block_size, hash_scope, tail_scope, content, store, cache, timers,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_block_prompt(
    request: &RecordedRequest,
    tags: &[BlockTag],
    block_size: usize,
    hash_scope: Option<&str>,
    tail_scope: &str,
    content: &mut dyn RecordedContentSynthesizer,
    store: &mut LayeredSegmentBuilder,
    cache: &mut PromptMessageCache,
    timers: &mut super::NodeLoopTimers,
) -> Result<Vec<Handle>, RecordedTraceError> {
    if tags.is_empty() && request.input_tokens > 0 {
        let tokens = content.tail_tokens(
            request.input_tokens,
            &format!("{tail_scope}:{}:tiny", request.node_id),
        );
        let text = content.decode(&tokens)?;
        return Ok(vec![intern_message(
            store,
            "user",
            &text,
            &tokens,
            Some(&mut *timers),
        )?]);
    }

    // Message groups are contiguous block runs, so each group is a half-open
    // `[start, end)` range: one allocation for the whole list instead of one
    // inner `Vec` per message on every node.
    let mut groups = Vec::<(Role, usize, usize)>::new();
    for (index, tag) in tags.iter().copied().enumerate() {
        if tag.starts_message || groups.is_empty() {
            groups.push((tag.role, index, index + 1));
        } else if let Some(last) = groups.last_mut() {
            // Unreachable `None`: the guard above already handled the empty case.
            last.2 = index + 1;
        }
    }
    // Per-block token lengths: `block_size` for every block by default, or the
    // adapter's ground-truth lengths when supplied — where a message's final
    // block carries its exact partial-tail length. Truncating the deterministic
    // full block to that length is prefix-stable (a given block id always resolves
    // to the same first-N tokens), so shared-prefix messages stay byte-identical
    // and reuse the cache.
    let block_lens = request.block_lens.as_deref();
    let block_len = |block: usize| block_lens.map_or(block_size, |lens| lens[block]);
    let mut handles = Vec::with_capacity(groups.len());
    let mut assembled = 0_usize;
    for (role, start, end) in groups {
        let blocks = start..end;
        let group_tokens: usize = blocks.clone().map(block_len).sum();
        assembled = assembled.saturating_add(group_tokens);
        if !timers.suppress_preparation_timing {
            crate::graph::recorded_trace::lower_stats::count(
                crate::graph::recorded_trace::lower_stats::Count::Messages,
                1,
            );
        }
        let lookup_timer = crate::graph::recorded_trace::lower_stats::Timer::new(
            crate::graph::recorded_trace::lower_stats::Phase::EmitPromptLookup,
            timers.suppress_preparation_timing,
        );
        let fingerprint = message_fingerprint(role, &request.hash_ids, block_len, blocks.clone());
        let cached = cache.get(
            fingerprint,
            role,
            &request.hash_ids,
            block_len,
            blocks.clone(),
        );
        drop(lookup_timer);
        let handle = match cached {
            Some(cached) => {
                if !timers.suppress_preparation_timing {
                    crate::graph::recorded_trace::lower_stats::count(
                        crate::graph::recorded_trace::lower_stats::Count::MessageHits,
                        1,
                    );
                }
                if timers.enabled {
                    timers.prompt_hits += 1;
                }
                cached
            }
            None => {
                let intern_timer = crate::graph::recorded_trace::lower_stats::Timer::new(
                    crate::graph::recorded_trace::lower_stats::Phase::EmitPromptIntern,
                    timers.suppress_preparation_timing,
                );
                if timers.enabled {
                    timers.prompt_misses += 1;
                    timers.prompt_tokens += group_tokens;
                }
                // A group is a contiguous block run, so both slices are borrowed
                // straight out of the request instead of being collected per
                // message.
                let handle = intern_block_message_timed(
                    store,
                    content,
                    role.as_str(),
                    &request.hash_ids[blocks.clone()],
                    block_lens.map(|lens| &lens[blocks.clone()]),
                    block_size,
                    hash_scope,
                    timers,
                )?;
                cache.insert(
                    fingerprint,
                    role,
                    &request.hash_ids,
                    block_len,
                    blocks,
                    handle,
                );
                drop(intern_timer);
                handle
            }
        };
        handles.push(handle);
        if timers.enabled {
            timers.prompt_groups += 1;
        }
    }
    // With ground-truth `block_lens`, the reconstruction must total the real input
    // length (`Σ block_lens == input_tokens`); otherwise it totals the covered
    // block count times `block_size` (the WEKA/Dynamo tail lives outside the trie).
    let expected = if block_lens.is_some() {
        request.input_tokens
    } else {
        tags.len().saturating_mul(block_size)
    };
    if assembled != expected {
        return Err(RecordedTraceError(format!(
            "node {:?}: reconstructed {assembled} tokens, expected {expected}",
            request.node_id
        )));
    }
    Ok(handles)
}

#[allow(clippy::too_many_arguments)]
fn emit_token_prompt(
    request: &RecordedRequest,
    segments: &[PromptSegment],
    block_size: usize,
    hash_scope: Option<&str>,
    tail_scope: &str,
    content: &mut dyn RecordedContentSynthesizer,
    store: &mut LayeredSegmentBuilder,
    cache: &mut PromptMessageCache,
    timers: &mut super::NodeLoopTimers,
) -> Result<Vec<Handle>, RecordedTraceError> {
    let mut handles = Vec::with_capacity(segments.len());
    let mut assembled = 0_usize;
    for segment in segments {
        let count = segment.end - segment.start;
        assembled += count;
        if !timers.suppress_preparation_timing {
            crate::graph::recorded_trace::lower_stats::count(
                crate::graph::recorded_trace::lower_stats::Count::Messages,
                1,
            );
        }
        let lookup_timer = crate::graph::recorded_trace::lower_stats::Timer::new(
            crate::graph::recorded_trace::lower_stats::Phase::EmitPromptLookup,
            timers.suppress_preparation_timing,
        );
        let fingerprint = token_message_fingerprint(request, segment, block_size, tail_scope);
        let cached = cache.get_token(fingerprint, request, segment, block_size, tail_scope);
        drop(lookup_timer);
        let handle = match cached {
            Some(cached) => {
                if !timers.suppress_preparation_timing {
                    crate::graph::recorded_trace::lower_stats::count(
                        crate::graph::recorded_trace::lower_stats::Count::MessageHits,
                        1,
                    );
                }
                if timers.enabled {
                    timers.prompt_hits += 1;
                }
                cached
            }
            None => {
                let intern_timer = crate::graph::recorded_trace::lower_stats::Timer::new(
                    crate::graph::recorded_trace::lower_stats::Phase::EmitPromptIntern,
                    timers.suppress_preparation_timing,
                );
                if timers.enabled {
                    timers.prompt_misses += 1;
                    timers.prompt_tokens += count;
                }
                let tokens = assemble_token_segment(
                    content, request, segment, block_size, hash_scope, tail_scope,
                )?;
                let handle = intern_tokens_timed(
                    store,
                    content,
                    segment.role.as_str(),
                    &tokens,
                    Some(&mut *timers),
                )?;
                cache.insert_token(
                    fingerprint,
                    request,
                    segment,
                    block_size,
                    tail_scope,
                    handle,
                );
                drop(intern_timer);
                handle
            }
        };
        handles.push(handle);
        if timers.enabled {
            timers.prompt_groups += 1;
        }
    }
    if assembled != request.input_tokens {
        return Err(RecordedTraceError(format!(
            "node {:?}: reconstructed {assembled} tokens, expected {}",
            request.node_id, request.input_tokens
        )));
    }
    Ok(handles)
}

#[derive(Serialize)]
struct MessageWire<'a> {
    role: &'a str,
    content: &'a str,
}

/// Intern the message one run of consecutive blocks produces.
///
/// This is the single implementation of the message rule: concatenate each
/// block's full realization — truncated to its recorded length when the caller
/// supplies one — decode the result through the run tokenizer, and intern the
/// wire object. [`emit_prompt`] calls it once per message group, and a caller
/// that must pre-populate a pinned base layer calls it directly, so the bytes it
/// stores are the bytes lowering will later look up.
///
/// `block_lens`, when present, is the recorded length of each block in `hashes`
/// (the adapter's ground truth); `None` means every block contributes
/// `block_size` tokens. Hosted acquisition sets `suppress_preparation_timing`
/// so aggregate diagnostics cannot start a clock during shared-prefix interning.
#[allow(clippy::too_many_arguments)]
pub fn intern_block_message(
    store: &mut LayeredSegmentBuilder,
    content: &mut dyn RecordedContentSynthesizer,
    role: &str,
    hashes: &[BlockHash],
    block_lens: Option<&[usize]>,
    block_size: usize,
    hash_scope: Option<&str>,
    suppress_preparation_timing: bool,
) -> Result<Handle, RecordedTraceError> {
    let mut timers = super::NodeLoopTimers {
        suppress_preparation_timing,
        ..super::NodeLoopTimers::default()
    };
    intern_block_message_inner(
        store,
        content,
        role,
        hashes,
        block_lens,
        block_size,
        hash_scope,
        Some(&mut timers),
    )
}

/// [`intern_block_message`] with optional sub-phase attribution.
#[allow(clippy::too_many_arguments)]
fn intern_block_message_timed(
    store: &mut LayeredSegmentBuilder,
    content: &mut dyn RecordedContentSynthesizer,
    role: &str,
    hashes: &[BlockHash],
    block_lens: Option<&[usize]>,
    block_size: usize,
    hash_scope: Option<&str>,
    timers: &mut super::NodeLoopTimers,
) -> Result<Handle, RecordedTraceError> {
    intern_block_message_inner(
        store,
        content,
        role,
        hashes,
        block_lens,
        block_size,
        hash_scope,
        Some(timers),
    )
}

#[allow(clippy::too_many_arguments)]
fn intern_block_message_inner(
    store: &mut LayeredSegmentBuilder,
    content: &mut dyn RecordedContentSynthesizer,
    role: &str,
    hashes: &[BlockHash],
    block_lens: Option<&[usize]>,
    block_size: usize,
    hash_scope: Option<&str>,
    mut timers: Option<&mut super::NodeLoopTimers>,
) -> Result<Handle, RecordedTraceError> {
    let suppress_preparation_timing = timers
        .as_ref()
        .is_some_and(|timers| timers.suppress_preparation_timing);
    if block_lens.is_some_and(|lens| lens.len() != hashes.len()) {
        return Err(RecordedTraceError(
            "block lengths must cover every block of the message".into(),
        ));
    }
    let block_tokens_timer = crate::graph::recorded_trace::lower_stats::Timer::new(
        crate::graph::recorded_trace::lower_stats::Phase::EmitBlockTokens,
        suppress_preparation_timing,
    );
    let mark = timers
        .as_ref()
        .and_then(|t| t.enabled.then(std::time::Instant::now));
    let tokens = crate::graph::recorded_trace::content::assemble_message_tokens(
        content, hashes, block_lens, block_size, hash_scope,
    )?;
    drop(block_tokens_timer);
    if let (Some(mark), Some(timers)) = (mark, timers.as_deref_mut()) {
        timers.block_tokens += mark.elapsed();
    }
    intern_tokens_timed(store, content, role, &tokens, timers)
}

fn intern_tokens_timed(
    store: &mut LayeredSegmentBuilder,
    content: &mut dyn RecordedContentSynthesizer,
    role: &str,
    tokens: &[u32],
    mut timers: Option<&mut super::NodeLoopTimers>,
) -> Result<Handle, RecordedTraceError> {
    let suppress_preparation_timing = timers
        .as_ref()
        .is_some_and(|timers| timers.suppress_preparation_timing);
    if !suppress_preparation_timing {
        crate::graph::recorded_trace::lower_stats::count(
            crate::graph::recorded_trace::lower_stats::Count::PromptTokens,
            u64::try_from(tokens.len()).unwrap_or(u64::MAX),
        );
    }
    let decode_timer = crate::graph::recorded_trace::lower_stats::Timer::new(
        crate::graph::recorded_trace::lower_stats::Phase::EmitDecode,
        suppress_preparation_timing,
    );
    let mark = timers
        .as_ref()
        .and_then(|t| t.enabled.then(std::time::Instant::now));
    let text = content.decode(tokens)?;
    drop(decode_timer);
    if let (Some(mark), Some(timers)) = (mark, timers.as_deref_mut()) {
        timers.prompt_decode += mark.elapsed();
    }
    let store_timer = crate::graph::recorded_trace::lower_stats::Timer::new(
        crate::graph::recorded_trace::lower_stats::Phase::EmitStoreIntern,
        suppress_preparation_timing,
    );
    let mark = timers
        .as_ref()
        .and_then(|t| t.enabled.then(std::time::Instant::now));
    let handle = intern_message(store, role, &text, tokens, timers.as_deref_mut())?;
    drop(store_timer);
    if let (Some(mark), Some(timers)) = (mark, timers) {
        timers.prompt_intern += mark.elapsed();
    }
    Ok(handle)
}

pub(super) fn intern_message(
    store: &mut LayeredSegmentBuilder,
    role: &str,
    content: &str,
    tokens: &[u32],
    mut timers: Option<&mut super::NodeLoopTimers>,
) -> Result<Handle, RecordedTraceError> {
    let mark = timers
        .as_ref()
        .and_then(|t| t.enabled.then(std::time::Instant::now));
    // The rendered object is at least the role, the content and the fixed
    // `{"role":"","content":""}` envelope, so one allocation covers the common
    // case instead of the serializer's geometric regrowth from its 128-byte
    // seed. Escaping can only make the real output longer, which the
    // serializer handles by growing once.
    let mut wire = Vec::with_capacity(role.len() + content.len() + 24);
    serde_json::to_writer(&mut wire, &MessageWire { role, content })?;
    if let (Some(mark), Some(timers)) = (mark, timers.as_deref_mut()) {
        timers.json_ser += mark.elapsed();
    }
    let mark = timers
        .as_ref()
        .and_then(|t| t.enabled.then(std::time::Instant::now));
    // The store copies the ids into its packed arena, so lending the slice
    // avoids the intermediate owned copy a `to_vec()` would allocate per
    // interned message.
    let handle: Handle = store
        .intern_message(role, wire, tokens)
        .map_err(RecordedTraceError::from)?;
    if let (Some(mark), Some(timers)) = (mark, timers) {
        timers.store_intern += mark.elapsed();
        timers.interned_messages += 1;
        timers.interned_tokens += tokens.len();
    }
    Ok(handle)
}

/// One contiguous block run that becomes one prompt message.
#[derive(Clone, Copy)]
pub(super) struct GroupSpec {
    pub(super) role: Role,
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) fingerprint: u64,
}

/// A node's prompt, planned but not yet interned.
///
/// Planning is pure: it resolves the message grouping, the recorded block
/// lengths and the dedup fingerprint from the request alone. The content work
/// (block sampling and tokenizer decode) happens later, which is what lets the
/// caller run it on a parallel fan-out.
pub(super) enum PromptPlan {
    /// The content source supplies the messages out of band.
    Override(Vec<OverrideMessage>),
    /// No blocks; one exact-count tail window, wrapping the corpus as needed.
    Tiny { count: usize, seed: String },
    /// Block-derived message groups.
    Groups {
        groups: Vec<GroupSpec>,
        assembled: usize,
        expected: usize,
    },
    /// Heuristic token-position message ranges.
    TokenSegments {
        groups: Vec<GroupSpec>,
        assembled: usize,
        expected: usize,
    },
}

/// Plan one node's prompt without touching content.
pub(super) fn plan_prompt(
    request: &RecordedRequest,
    prompt: PromptInput<'_>,
    block_size: usize,
    tail_scope: &str,
    override_messages: Option<Vec<OverrideMessage>>,
) -> PromptPlan {
    if let Some(messages) = override_messages {
        return PromptPlan::Override(messages);
    }
    match prompt {
        PromptInput::BlockTags(tags) => plan_block_prompt(request, tags, block_size, tail_scope),
        PromptInput::TokenSegments(segments) => {
            let mut assembled = 0_usize;
            let groups = segments
                .iter()
                .map(|segment| {
                    assembled += segment.end - segment.start;
                    GroupSpec {
                        role: segment.role,
                        start: segment.start,
                        end: segment.end,
                        fingerprint: token_message_fingerprint(
                            request, segment, block_size, tail_scope,
                        ),
                    }
                })
                .collect();
            PromptPlan::TokenSegments {
                groups,
                assembled,
                expected: request.input_tokens,
            }
        }
    }
}

fn plan_block_prompt(
    request: &RecordedRequest,
    tags: &[BlockTag],
    block_size: usize,
    tail_scope: &str,
) -> PromptPlan {
    if tags.is_empty() && request.input_tokens > 0 {
        return PromptPlan::Tiny {
            count: request.input_tokens,
            seed: format!("{tail_scope}:{}:tiny", request.node_id),
        };
    }
    // Message groups are contiguous block runs, so each group is a half-open
    // `[start, end)` range: one allocation for the whole list instead of one
    // inner `Vec` per message on every node.
    let mut groups = Vec::<(Role, usize, usize)>::new();
    for (index, tag) in tags.iter().copied().enumerate() {
        if tag.starts_message || groups.is_empty() {
            groups.push((tag.role, index, index + 1));
        } else if let Some(last) = groups.last_mut() {
            // Unreachable `None`: the guard above already handled the empty case.
            last.2 = index + 1;
        }
    }
    let block_lens = request.block_lens.as_deref();
    let block_len = |block: usize| block_lens.map_or(block_size, |lens| lens[block]);
    let mut assembled = 0_usize;
    let mut specs = Vec::with_capacity(groups.len());
    for (role, start, end) in groups {
        assembled = assembled.saturating_add((start..end).map(block_len).sum::<usize>());
        let fingerprint = message_fingerprint(role, &request.hash_ids, block_len, start..end);
        specs.push(GroupSpec {
            role,
            start,
            end,
            fingerprint,
        });
    }
    // With ground-truth `block_lens`, the reconstruction must total the real
    // input length (`Σ block_lens == input_tokens`); otherwise it totals the
    // covered block count times `block_size` (the WEKA/Dynamo tail lives
    // outside the trie).
    let expected = if block_lens.is_some() {
        request.input_tokens
    } else {
        tags.len().saturating_mul(block_size)
    };
    PromptPlan::Groups {
        groups: specs,
        assembled,
        expected,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GroupKind {
    Blocks,
    Tokens,
}

/// One distinct prompt message across a trace, before its payload is computed.
pub(super) struct DistinctGroup {
    pub(super) role: Role,
    pub(super) node_index: usize,
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) kind: GroupKind,
}

/// Trace-wide dedup of prompt messages, keyed by the same fingerprint the
/// serial [`PromptMessageCache`] uses.
///
/// A distinct index is collision-free: a fingerprint hit is confirmed against
/// the exact block `(role, hash, length)` key or token-range geometry key, so
/// two different messages never share an index. The association is a pure
/// function of the message content, so it is independent of visitation order.
#[derive(Default)]
pub(super) struct GroupTable {
    entries: rustc_hash::FxHashMap<u64, Vec<(PromptMessageKey, usize)>>,
    pub(super) groups: Vec<DistinctGroup>,
}

impl GroupTable {
    /// Resolve `spec` for `request` to a distinct index, reusing an existing
    /// entry when the identical message was already seen.
    pub(super) fn intern(
        &mut self,
        spec: &GroupSpec,
        node_index: usize,
        hash_ids: &[BlockHash],
        block_lens: Option<&[usize]>,
        block_size: usize,
    ) -> usize {
        let block_len = |block: usize| block_lens.map_or(block_size, |lens| lens[block]);
        if let Some(bucket) = self.entries.get(&spec.fingerprint)
            && let Some((_, index)) = bucket.iter().find(|(key, _)| {
                key.describes_blocks(spec.role, hash_ids, block_len, spec.start..spec.end)
            })
        {
            return *index;
        }
        let index = self.groups.len();
        self.groups.push(DistinctGroup {
            role: spec.role,
            node_index,
            start: spec.start,
            end: spec.end,
            kind: GroupKind::Blocks,
        });
        let key = PromptMessageKey::Blocks {
            role: spec.role,
            hashes: (spec.start..spec.end)
                .map(|block| (hash_ids[block], block_len(block)))
                .collect(),
        };
        self.entries
            .entry(spec.fingerprint)
            .or_default()
            .push((key, index));
        index
    }

    pub(super) fn intern_token(
        &mut self,
        spec: &GroupSpec,
        node_index: usize,
        request: &RecordedRequest,
        block_size: usize,
        tail_scope: &str,
    ) -> usize {
        let segment = PromptSegment {
            role: spec.role,
            start: spec.start,
            end: spec.end,
        };
        if let Some(bucket) = self.entries.get(&spec.fingerprint)
            && let Some((_, index)) = bucket
                .iter()
                .find(|(key, _)| key.describes_tokens(request, &segment, block_size, tail_scope))
        {
            return *index;
        }
        let index = self.groups.len();
        self.groups.push(DistinctGroup {
            role: spec.role,
            node_index,
            start: spec.start,
            end: spec.end,
            kind: GroupKind::Tokens,
        });
        let geometry = TokenSegmentGeometry::new(request, &segment, block_size, tail_scope);
        let covered_hashes = geometry.covered_hashes(request).to_vec().into_boxed_slice();
        let key = PromptMessageKey::Tokens {
            role: spec.role,
            start_offset: geometry.start_offset,
            hashed_len: geometry.hashed_len,
            filler_len: geometry.filler_len,
            filler_seed: geometry.filler_seed,
            hashes: covered_hashes,
        };
        self.entries
            .entry(spec.fingerprint)
            .or_default()
            .push((key, index));
        index
    }
}

/// A message's fully synthesized content: exact token ids and decoded text.
pub(super) struct PreparedPayload {
    pub(super) role: Role,
    pub(super) tokens: Vec<u32>,
    pub(super) text: String,
}

/// A node's prompt with its content already synthesized.
pub(super) enum PreparedPrompt {
    Override(Vec<OverrideMessage>),
    Tiny(PreparedPayload),
    Groups {
        indices: Vec<usize>,
        assembled: usize,
        expected: usize,
    },
    TokenSegments {
        indices: Vec<usize>,
        assembled: usize,
        expected: usize,
    },
}

/// Intern a planned prompt from pre-synthesized payloads.
///
/// `handles` is the per-distinct-group handle table: the first node that
/// references a distinct message interns it and every later node reuses the
/// handle, which is exactly the dedup the serial [`PromptMessageCache`]
/// performs, but keyed by the collision-free distinct index.
pub(super) fn intern_planned_prompt(
    node_id: &str,
    prompt: &PreparedPrompt,
    group_payloads: &mut [PreparedPayload],
    handles: &mut [Option<Handle>],
    store: &mut LayeredSegmentBuilder,
    mut timers: Option<&mut super::NodeLoopTimers>,
) -> Result<Vec<Handle>, RecordedTraceError> {
    match prompt {
        PreparedPrompt::Override(messages) => messages
            .iter()
            .map(|message| {
                store
                    .intern_message(
                        &message.role,
                        message.wire.clone(),
                        message.tokens.clone().into_boxed_slice(),
                    )
                    .map_err(Into::into)
            })
            .collect(),
        PreparedPrompt::Tiny(payload) => Ok(vec![intern_message(
            store,
            payload.role.as_str(),
            &payload.text,
            &payload.tokens,
            timers.as_deref_mut(),
        )?]),
        PreparedPrompt::Groups {
            indices,
            assembled,
            expected,
        }
        | PreparedPrompt::TokenSegments {
            indices,
            assembled,
            expected,
        } => {
            if assembled != expected {
                return Err(RecordedTraceError(format!(
                    "node {node_id:?}: reconstructed {assembled} tokens, expected {expected}"
                )));
            }
            let mut out = Vec::with_capacity(indices.len());
            if let Some(timers) = timers.as_deref_mut()
                && timers.enabled
            {
                timers.prompt_groups += indices.len();
            }
            for &index in indices {
                if let Some(handle) = handles[index] {
                    if let Some(timers) = timers.as_deref_mut()
                        && timers.enabled
                    {
                        timers.prompt_hits += 1;
                    }
                    out.push(handle);
                } else {
                    let payload = &mut group_payloads[index];
                    let role = payload.role;
                    let handle = intern_message(
                        store,
                        role.as_str(),
                        &payload.text,
                        &payload.tokens,
                        timers.as_deref_mut(),
                    )?;
                    if let Some(timers) = timers.as_deref_mut()
                        && timers.enabled
                    {
                        timers.prompt_misses += 1;
                        timers.prompt_tokens += payload.tokens.len();
                    }
                    // The store now owns this content; release the pre-pass copy
                    // so the fan-out's payload table does not double peak memory.
                    payload.tokens = Vec::new();
                    payload.text = String::new();
                    handles[index] = Some(handle);
                    out.push(handle);
                }
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod parity_tests {
    use std::collections::{BTreeMap, HashSet};

    use aiperf_core::segment_store::SegmentStore;

    use super::*;
    use crate::graph::recorded_trace::BlockHash;
    use crate::graph::recorded_trace::content::RecordedContentSynthesizer;
    use crate::graph::recorded_trace::trie::RecordedRequest;

    struct FixedContent;

    impl RecordedContentSynthesizer for FixedContent {
        fn block_tokens(
            &mut self,
            hashes: &[BlockHash],
            block_size: usize,
            _trace_scope: Option<&str>,
        ) -> Result<Vec<u32>, RecordedTraceError> {
            let mut output = Vec::new();
            for hash in hashes {
                let token = hash.to_string().parse::<u32>().unwrap();
                output.extend(std::iter::repeat_n(token, block_size));
            }
            Ok(output)
        }

        fn tail_tokens(&self, count: usize, _seed: &str) -> Vec<u32> {
            vec![999; count]
        }

        fn decode(&self, tokens: &[u32]) -> Result<String, RecordedTraceError> {
            Ok(tokens
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(","))
        }
    }

    fn node(id: &str, order: usize, hashes: &[i64], input: usize, output: usize) -> TrieNode {
        TrieNode {
            request: RecordedRequest {
                node_id: id.into(),
                chain_id: "chain".into(),
                turn_index: order,
                order,
                hash_ids: hashes.iter().copied().map(i128::from).collect(),
                input_tokens: input,
                output_tokens: output,
                start_seconds: order as f64,
                duration_seconds: 1.0,
                model: None,
                streaming: false,
                ttft_seconds: None,
                causal_parent_id: None,
                async_ancestors: HashSet::new(),
                max_tokens: output.max(1),
                extra_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
                adapter_metadata: BTreeMap::new(),
                explicit_tags: None,
                block_lens: None,
            },
            admission_order: order,
            content_parent: None,
            causal_content_candidates: Vec::new(),
            causal_parent_from_content: false,
            warped_start: order as f64,
            rank: order,
        }
    }

    #[test]
    fn shared_hash_with_distinct_partial_lengths_keeps_exact_message_bytes() {
        let mut short = node("short", 0, &[1], 3, 1);
        short.request.block_lens = Some(vec![3]);
        let mut long = node("long", 1, &[1], 7, 1);
        long.request.block_lens = Some(vec![7]);
        let tags = [BlockTag::from_authored("user", true)];
        let mut content = FixedContent;
        let mut store = LayeredSegmentBuilder::new();
        let mut cache = PromptMessageCache::default();
        let mut paths = Vec::new();
        for request in [&short, &long, &short] {
            paths.push(
                emit_prompt(
                    &request.request,
                    PromptInput::BlockTags(&tags),
                    16,
                    None,
                    "trace",
                    &mut content,
                    &mut store,
                    &mut cache,
                    &mut super::super::NodeLoopTimers::default(),
                )
                .unwrap(),
            );
        }
        assert_ne!(paths[0], paths[1]);
        assert_eq!(paths[0], paths[2]);
        assert_eq!(
            store.required_node(paths[0][0]).unwrap().token_count(),
            Some(3)
        );
        assert_eq!(
            store.required_node(paths[1][0]).unwrap().token_count(),
            Some(7)
        );
        assert_eq!(cache.len(), 2);
        let store = store.freeze().unwrap();
        for (path, expected) in [
            (&paths[0], r#"{"role":"user","content":"1,1,1"}"#),
            (&paths[1], r#"{"role":"user","content":"1,1,1,1,1,1,1"}"#),
        ] {
            let wire =
                aiperf_core::segment_store::materialize::message_wire(&store, path[0]).unwrap();
            assert_eq!(wire.as_ref(), expected.as_bytes());
        }
    }

    #[test]
    fn presized_wire_is_byte_identical_to_serde_json_to_vec() {
        // The presized buffer must produce exactly the bytes `to_vec` produced,
        // including the escape expansion that can make the wire longer than its
        // content. Covers quotes, backslashes, every short escape, a control
        // character, and multi-byte UTF-8.
        for (role, content) in [
            ("user", "plain text"),
            ("assistant", r#"a "quoted" \ backslash"#),
            ("tool", "tab\tnewline\nreturn\rform\x0cback\x08"),
            ("system", "control \u{1} and \u{1f}"),
            ("user", "unicode: héllo — 世界 🚀"),
            ("user", ""),
        ] {
            let expected = serde_json::to_vec(&MessageWire { role, content }).unwrap();
            let mut store = LayeredSegmentBuilder::new();
            let handle = intern_message(&mut store, role, content, &[7, 8, 9], None).unwrap();
            let store = store.freeze().unwrap();
            let wire =
                aiperf_core::segment_store::materialize::message_wire(&store, handle).unwrap();
            assert_eq!(
                wire.as_ref(),
                expected.as_slice(),
                "role {role} content {content:?}"
            );
        }
    }

    #[test]
    fn tail_truncation_matches_per_block_truncation_for_every_shape() {
        // A run whose only partial block is the last one is truncated by
        // shortening the untruncated buffer; any other shape still has to be
        // rebuilt block by block. Both must produce the same tokens and the same
        // wire as truncating each block independently.
        let block_size = 4;
        let hashes: Vec<BlockHash> = [1_i128, 2, 3].into_iter().collect();
        for lens in [
            vec![4_usize, 4, 2], // tail only: the in-place prefix path
            vec![2, 4, 3],       // partial first block: the per-block rebuild
            vec![4, 4, 4],       // no truncation at all
            vec![1, 1, 1],       // every block partial
        ] {
            let mut content = FixedContent;
            let mut store = LayeredSegmentBuilder::new();
            let handle = intern_block_message(
                &mut store,
                &mut content,
                "user",
                &hashes,
                Some(&lens),
                block_size,
                None,
                false,
            )
            .unwrap();

            // Reference: concatenate each block's own first `lens[i]` tokens.
            let mut expected_tokens = Vec::new();
            for (index, hash) in hashes.iter().enumerate() {
                let block = content
                    .block_tokens(std::slice::from_ref(hash), block_size, None)
                    .unwrap();
                expected_tokens.extend_from_slice(&block[..lens[index]]);
            }
            let expected_text = content.decode(&expected_tokens).unwrap();

            let node = store.required_node(handle).unwrap();
            assert_eq!(node.token_count(), Some(expected_tokens.len()));
            let store = store.freeze().unwrap();
            let wire =
                aiperf_core::segment_store::materialize::message_wire(&store, handle).unwrap();
            let expected_wire = format!(r#"{{"role":"user","content":"{expected_text}"}}"#);
            assert_eq!(
                wire.as_ref(),
                expected_wire.as_bytes(),
                "block_lens {lens:?}"
            );
        }
    }

    struct OffsetContent;

    impl RecordedContentSynthesizer for OffsetContent {
        fn block_tokens(
            &mut self,
            hashes: &[BlockHash],
            block_size: usize,
            _trace_scope: Option<&str>,
        ) -> Result<Vec<u32>, RecordedTraceError> {
            Ok(hashes
                .iter()
                .flat_map(|hash| {
                    let base = u32::try_from(*hash).unwrap() * 1000;
                    (0..block_size).map(move |offset| base + offset as u32)
                })
                .collect())
        }

        fn tail_tokens(&self, count: usize, _seed: &str) -> Vec<u32> {
            vec![999; count]
        }

        fn decode(&self, tokens: &[u32]) -> Result<String, RecordedTraceError> {
            Ok(tokens
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(","))
        }
    }

    struct ShortTailContent;

    impl RecordedContentSynthesizer for ShortTailContent {
        fn block_tokens(
            &mut self,
            _hashes: &[BlockHash],
            _block_size: usize,
            _trace_scope: Option<&str>,
        ) -> Result<Vec<u32>, RecordedTraceError> {
            Ok(Vec::new())
        }

        fn tail_tokens(&self, count: usize, _seed: &str) -> Vec<u32> {
            vec![999; count.min(2)]
        }

        fn decode(&self, _tokens: &[u32]) -> Result<String, RecordedTraceError> {
            Ok(String::new())
        }
    }

    #[test]
    fn token_assembly_rejects_an_undersized_filler_window() {
        let request = node("short-filler", 0, &[], 10, 1);
        let segment = PromptSegment {
            role: Role::User,
            start: 0,
            end: 10,
        };
        let error = assemble_token_segment(
            &mut ShortTailContent,
            &request.request,
            &segment,
            4,
            None,
            "trace",
        )
        .unwrap_err();
        assert!(error.0.contains("synthesized 2 tokens"), "{error}");
    }

    #[test]
    fn filler_beyond_all_recorded_blocks_uses_an_empty_in_bounds_hash_slice() {
        let request = node("filler-past-hashes", 0, &[1, 2], 16, 1);
        let segment = PromptSegment {
            role: Role::User,
            start: 12,
            end: 16,
        };
        let fingerprint = token_message_fingerprint(&request.request, &segment, 4, "trace");
        let tokens = assemble_token_segment(
            &mut OffsetContent,
            &request.request,
            &segment,
            4,
            None,
            "trace",
        )
        .unwrap();
        assert_eq!(tokens, [999; 4]);

        let mut groups = GroupTable::default();
        let spec = GroupSpec {
            role: Role::User,
            start: segment.start,
            end: segment.end,
            fingerprint,
        };
        assert_eq!(
            groups.intern_token(&spec, 0, &request.request, 4, "trace"),
            0
        );
    }

    fn emit_layout(
        request: &RecordedRequest,
        layout: &[PromptLayout],
        content: &mut dyn RecordedContentSynthesizer,
        store: &mut LayeredSegmentBuilder,
        cache: &mut PromptMessageCache,
    ) -> Vec<Handle> {
        emit_prompt(
            request,
            layout[0].as_input(),
            4,
            None,
            "trace",
            content,
            store,
            cache,
            &mut super::super::NodeLoopTimers::default(),
        )
        .unwrap()
    }

    fn stored_tokens(store: &LayeredSegmentBuilder, handles: &[Handle]) -> Vec<u32> {
        handles
            .iter()
            .flat_map(|handle| {
                store
                    .required_node(*handle)
                    .unwrap()
                    .token_ids()
                    .unwrap()
                    .to_vec()
            })
            .collect()
    }

    #[test]
    fn heuristic_prompt_shapes_have_exact_length_and_hash_content() {
        let cases = [
            (
                "partial remainder",
                vec![1, 2, 3],
                10,
                vec![1000, 1001, 1002, 1003, 2000, 2001, 2002, 2003, 3000, 3001],
            ),
            (
                "missing hashes",
                vec![1, 2],
                15,
                vec![
                    1000, 1001, 1002, 1003, 2000, 2001, 2002, 2003, 999, 999, 999, 999, 999, 999,
                    999,
                ],
            ),
            ("zero hashes", vec![], 7, vec![999; 7]),
            ("below one block", vec![7], 3, vec![7000, 7001, 7002]),
        ];
        for (name, hashes, input, expected) in cases {
            let nodes = vec![node(name, 0, &hashes, input, 1)];
            let (layouts, _, _) = assign_block_tags(&nodes, 4, false).unwrap();
            let mut content = OffsetContent;
            let mut store = LayeredSegmentBuilder::new();
            let mut cache = PromptMessageCache::default();
            let handles = emit_layout(
                &nodes[0].request,
                &layouts[0],
                &mut content,
                &mut store,
                &mut cache,
            );
            assert_eq!(stored_tokens(&store, &handles), expected, "{name}");
            assert_eq!(
                stored_tokens(&store, &handles).len(),
                input,
                "{name} exact input length"
            );
        }
    }

    #[test]
    fn partial_block_reuse_preserves_messages_and_continues_its_own_hash() {
        let mut nodes = vec![
            node("parent", 0, &[1, 2, 3], 10, 4),
            node("child", 1, &[1, 2, 3, 4], 16, 1),
        ];
        nodes[1].content_parent = Some(0);
        let (layouts, inherited, _) = assign_block_tags(&nodes, 4, false).unwrap();
        assert_eq!(inherited[1], 10);
        let child_segments = match layouts[1][0].as_input() {
            PromptInput::TokenSegments(segments) => segments,
            _ => panic!("heuristic layout"),
        };
        assert_eq!(
            child_segments
                .iter()
                .map(|segment| (segment.role, segment.start, segment.end))
                .collect::<Vec<_>>(),
            [
                (Role::User, 0, 10),
                (Role::Assistant, 10, 12),
                (Role::User, 12, 16)
            ]
        );

        let mut content = OffsetContent;
        let mut store = LayeredSegmentBuilder::new();
        let mut cache = PromptMessageCache::default();
        let parent = emit_layout(
            &nodes[0].request,
            &layouts[0],
            &mut content,
            &mut store,
            &mut cache,
        );
        let child = emit_layout(
            &nodes[1].request,
            &layouts[1],
            &mut content,
            &mut store,
            &mut cache,
        );
        assert_eq!(parent[0], child[0], "shared partial message is reused");
        assert_eq!(
            stored_tokens(&store, &child),
            (1000..1004)
                .chain(2000..2004)
                .chain(3000..3004)
                .chain(4000..4004)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            store.required_node(child[1]).unwrap().token_ids().unwrap(),
            &[3002, 3003]
        );
    }

    #[test]
    fn forked_child_inherits_parent_token_boundaries() {
        let mut nodes = vec![
            node("p0", 0, &[1, 2, 3], 10, 4),
            node("p1", 1, &[1, 2, 3, 4], 16, 4),
            node("c0", 2, &[1, 2, 3, 4, 5], 20, 1),
        ];
        nodes[1].content_parent = Some(0);
        nodes[2].content_parent = Some(1);
        nodes[2].request.turn_index = 0;
        nodes[2].request.causal_parent_id = Some("p1".into());
        let (layouts, inherited, _) = assign_block_tags(&nodes, 4, true).unwrap();
        assert_eq!(inherited[2], 16);
        let segments = match layouts[2][0].as_input() {
            PromptInput::TokenSegments(segments) => segments,
            _ => panic!("heuristic layout"),
        };
        assert_eq!(
            segments
                .iter()
                .map(|segment| (segment.start, segment.end))
                .collect::<Vec<_>>(),
            [(0, 10), (10, 12), (12, 16), (16, 20)]
        );
    }

    #[test]
    fn reset_root_uses_linear_assistant_split_not_fork_layout() {
        let mut nodes = vec![
            node("root", 0, &[1, 2, 3], 10, 4),
            node("reset", 1, &[1, 2, 9, 10, 11], 20, 1),
        ];
        nodes[1].content_parent = Some(0);
        nodes[1].request.turn_index = 0;
        let (layouts, inherited, _) = assign_block_tags(&nodes, 4, true).unwrap();
        assert_eq!(inherited[1], 8);
        let segments = match layouts[1][0].as_input() {
            PromptInput::TokenSegments(segments) => segments,
            _ => panic!("heuristic layout"),
        };
        assert_eq!(
            segments
                .iter()
                .map(|segment| (segment.role, segment.start, segment.end))
                .collect::<Vec<_>>(),
            [
                (Role::User, 0, 8),
                (Role::Assistant, 8, 12),
                (Role::User, 12, 20)
            ]
        );
    }

    #[test]
    fn reset_root_pullback_caps_the_assistant_owner() {
        let mut nodes = vec![
            node("root", 0, &[1, 2, 3], 10, 4),
            node("reset", 1, &[1, 2, 9, 10, 11], 20, 1),
            node("pull", 2, &[1, 2, 9], 10, 1),
        ];
        nodes[1].content_parent = Some(0);
        nodes[1].request.turn_index = 0;
        nodes[2].content_parent = Some(1);
        nodes[2].request.turn_index = 0;
        let (layouts, _, caps) = assign_block_tags(&nodes, 4, true).unwrap();
        assert_eq!(caps[1], Some(0));
        for (index, expected) in [
            (1, vec![(Role::User, 0, 8), (Role::User, 8, 20)]),
            (2, vec![(Role::User, 0, 8), (Role::User, 8, 10)]),
        ] {
            let segments = match layouts[index][0].as_input() {
                PromptInput::TokenSegments(segments) => segments,
                _ => panic!("heuristic layout"),
            };
            assert_eq!(
                segments
                    .iter()
                    .map(|segment| (segment.role, segment.start, segment.end))
                    .collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[test]
    fn planner_cut_inside_a_partial_block_keeps_a_trailing_user() {
        let mut nodes = vec![
            node("p0", 0, &[1, 2, 3], 10, 4),
            node("p1", 1, &[1, 2, 3, 4], 16, 4),
            node("pull", 2, &[1, 2, 3], 12, 1),
        ];
        nodes[1].content_parent = Some(0);
        nodes[2].content_parent = Some(1);
        let (layouts, _, caps) = assign_block_tags(&nodes, 4, false).unwrap();
        assert_eq!(caps[1], Some(0));
        let segments = match layouts[2][0].as_input() {
            PromptInput::TokenSegments(segments) => segments,
            _ => panic!("heuristic layout"),
        };
        assert_eq!(segments.last().unwrap().role, Role::User);
        assert_eq!(segments.last().unwrap().end, 12);
    }

    #[test]
    fn empty_ground_truth_tags_keep_the_tiny_fallback() {
        let node = node("tiny", 0, &[], 7, 1);
        let mut content = FixedContent;
        let mut store = LayeredSegmentBuilder::new();
        let mut cache = PromptMessageCache::default();
        let handles = emit_prompt(
            &node.request,
            PromptInput::BlockTags(&[]),
            16,
            None,
            "trace",
            &mut content,
            &mut store,
            &mut cache,
            &mut super::super::NodeLoopTimers::default(),
        )
        .unwrap();
        assert_eq!(handles.len(), 1);
        assert_eq!(
            store.required_node(handles[0]).unwrap().token_ids(),
            Some(&[999; 7][..])
        );
    }
}
