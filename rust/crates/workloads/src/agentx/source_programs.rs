// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Session-neutral WEKA source programs over canonical reconstructed conversations.

use crate::dataset::Dataset;
use crate::dataset::model::{Conversation, ConversationContextMode, Turn};
use crate::dataset::program_bindings::{
    MessagePatchScope, MessageTextPatch, MessageTextTarget, MessageWindow, SessionTextValue,
    TextEdge, session_value_key,
};
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem};
use anyhow::{Context, Result};
use rayon::prelude::*;
use std::hash::{Hash, Hasher};

use crate::agentx::loader::{ReconstructedConversation, ReconstructedTurn};
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;

// Bound staged source references and per-message scalar counts, not tokenizer
// allocations: a single authored fragment can still be arbitrarily large.
const TOKEN_COUNT_BATCH_TURNS: usize = 256;
const TOKEN_COUNT_TASK_TURNS: usize = 16;
/// Upper bound on the staged-count worker width.
///
/// The count is memory-bandwidth bound well before the host's core count, and
/// each worker's tokenizer scratch retains its high-water mark for the process
/// lifetime, so a wider fan-out buys little throughput and costs peak RSS.
/// Measured on a 128-core node over 693 MB of distinct text: the base
/// sixteen-worker count ran at 48 MB/s and the compile fell 15 %, 25 % and 33 %
/// at widths 32, 64 and 128, against a peak-RSS cost of 2.3 %, 5.7 % and 7.5 %.
/// Sixty-four keeps most of the win and caps the per-worker scratch at a width
/// that does not grow with the host.
const TOKEN_COUNT_MAX_TASKS: usize = 64;
/// Upper bound on the compile-scoped, content-keyed count cache.
///
/// The cache is correct without a bound, but its worst case is one entry per
/// distinct text: a low-redundancy corpus that never repeats a message retains
/// an entry for every message. At 2^19 hashbrown buckets of 25 bytes (a 24-byte
/// `(&str, u64)` entry plus one control byte) this cap keeps the cache near
/// 13 MiB. Reaching it only stops adding entries
/// — a text already cached still hits, and an uncached text is simply counted
/// again in a later batch — so the cap costs reuse, never a count.
const CONTENT_COUNT_CACHE_MAX_ENTRIES: usize = 1 << 18;

/// One staged message's token-count source: an already-cached content count, or
/// the index of this batch's distinct miss that is about to be counted.
enum CountSlot {
    Cached(u64),
    Unique(usize),
}

/// Accumulated sub-regions of the staged token count, published once.
#[derive(Default)]
struct CountSubNanos {
    collect: u64,
    backend: u64,
    expand: u64,
    texts: u64,
    unique: u64,
    unique_bytes: u64,
}

impl CountSubNanos {
    fn publish(&self, timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>) {
        if let Some(timing) = timing {
            timing.record_accumulated("legacy_weka_count_collect", self.collect);
            timing.record_accumulated("legacy_weka_count_backend", self.backend);
            timing.record_accumulated("legacy_weka_count_expand", self.expand);
            timing.record_counters(&[
                ("weka_count_texts", self.texts),
                ("weka_count_unique", self.unique),
                ("weka_count_unique_bytes", self.unique_bytes),
            ]);
        }
    }
}

fn count_batch<'a>(
    sources: &[&'a ReconstructedTurn],
    count_tokens: &dyn aiperf_core::model::exchange::PreparationCountSource,
    prepared: Option<&mut aiperf_core::model::exchange::PreparedContentCounts<'a>>,
    content_counts: &mut rustc_hash::FxHashMap<&'a str, u64>,
    timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    sub: &mut CountSubNanos,
) -> Vec<Vec<u64>> {
    if let Some(prepared) = prepared {
        let clock = timing.filter(|timing| timing.timing_active());
        // Only explicitly authorized immutable backends take this stage prepass.
        // Arbitrary callbacks retain the strict per-turn short circuit below.
        let collect_start = clock.map(|timing| timing.mark());
        let texts: Vec<&'a str> = sources
            .iter()
            .flat_map(|&source| {
                source
                    .raw_messages
                    .iter()
                    .map(|message| message.content.as_ref())
            })
            .collect();
        // The success table is keyed by allocation address, so equal text
        // reconstructed into a fresh `Arc` is a miss and is tokenized again.
        // The corpus repeats a small set of message texts across traces, turns
        // and conversations, so cache the count by content for the whole
        // compile and tokenize each distinct text once. The staged per-message
        // counts, and therefore the whole-array compiler's result, are
        // unchanged. Only successful counts enter the cache: a failed text
        // stays a miss, so its next occurrence invokes the backend again, as
        // the preparation failure policy requires, and this occurrence alone
        // maps its error to zero below.
        let mut unique: Vec<&'a str> = Vec::new();
        let mut slot_of: rustc_hash::FxHashMap<&'a str, usize> = rustc_hash::FxHashMap::default();
        let mut slots: Vec<CountSlot> = Vec::with_capacity(texts.len());
        for &text in &texts {
            if let Some(&count) = content_counts.get(text) {
                slots.push(CountSlot::Cached(count));
                continue;
            }
            let next = unique.len();
            let slot = *slot_of.entry(text).or_insert(next);
            if slot == next {
                unique.push(text);
                sub.unique_bytes += text.len() as u64;
            }
            slots.push(CountSlot::Unique(slot));
        }
        if let (Some(timing), Some(start)) = (clock, collect_start) {
            sub.collect += timing.mark().saturating_sub(start);
        }
        sub.texts += texts.len() as u64;
        sub.unique += unique.len() as u64;
        let backend_start = clock.map(|timing| timing.mark());
        let counts = prepared.count_batch_with_parallelism(
            &unique,
            rayon::current_num_threads().min(TOKEN_COUNT_MAX_TASKS),
        );
        if let (Some(timing), Some(start)) = (clock, backend_start) {
            sub.backend += timing.mark().saturating_sub(start);
        }
        debug_assert_eq!(counts.len(), unique.len());
        let expand_start = clock.map(|timing| timing.mark());
        // Error-to-zero belongs to this caller, outside success provenance.
        // Only a successful count becomes a cache entry: caching the zero a
        // failure maps to would pin a transient backend failure to zero for
        // every later occurrence in the compile and skip the documented retry.
        let mut per_unique = Vec::with_capacity(counts.len());
        for (text, count) in unique.iter().zip(counts) {
            match count {
                Ok(count) => {
                    let count = count as u64;
                    if content_counts.len() < CONTENT_COUNT_CACHE_MAX_ENTRIES {
                        content_counts.insert(*text, count);
                    }
                    per_unique.push(count);
                }
                Err(_) => per_unique.push(0),
            }
        }
        // Reshape without changing original conversation/turn/message order.
        let mut per_text = slots.into_iter().map(|slot| match slot {
            CountSlot::Cached(count) => count,
            CountSlot::Unique(index) => per_unique[index],
        });
        let out: Vec<Vec<u64>> = sources
            .iter()
            .map(|source| per_text.by_ref().take(source.raw_messages.len()).collect())
            .collect();
        if let (Some(timing), Some(start)) = (clock, expand_start) {
            sub.expand += timing.mark().saturating_sub(start);
        }
        return out;
    }
    sources
        .par_chunks(TOKEN_COUNT_TASK_TURNS)
        .map(|chunk| {
            chunk
                .iter()
                .map(|source| {
                    let mut total = Some(0_u64);
                    source
                        .raw_messages
                        .iter()
                        .map(|message| {
                            // Unverified sources and scalar callbacks retain the
                            // final joint compiler's strict overflow short circuit.
                            let Some(previous) = total else { return 0 };
                            let count = count_tokens.count(&message.content).unwrap_or(0) as u64;
                            total = previous.checked_add(count);
                            count
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        })
        // Indexed collection keeps per-message counts in original source order.
        // They are consumed only at the original serial program-interning
        // position, where the per-turn checked sum preserves the joint
        // compiler's overflow error text and ordering.
        .collect::<Vec<_>>()
        .into_iter()
        .flatten()
        .collect()
}

/// Compiler-local atom memo key: one reconstructed message's exact wire content
/// — role, content bytes, tool calls and paired call id — and nothing else.
///
/// Content is compared by value, never by allocation. Reconstruction decodes
/// each trace's text into fresh `Arc<str>` atoms, so equal text in two traces is
/// two allocations; a pointer-keyed memo misses every one of those and
/// re-serializes and re-interns the same bytes. Every field that changes the
/// serialized wire bytes is part of the key, so a hit is byte identity and never
/// an approximation of it.
#[derive(PartialEq, Eq)]
struct AtomKey<'a> {
    content: &'a str,
    role: &'a str,
    tool_calls: Option<&'a [crate::agentx::synth::ToolCall]>,
    tool_call_id: Option<&'a str>,
}

impl Hash for AtomKey<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.role.hash(state);
        self.content.hash(state);
        self.tool_calls.hash(state);
        self.tool_call_id.hash(state);
    }
}

/// Source-program input accounting selected by the endpoint's count authority.
#[derive(Clone, Copy)]
pub enum SourceInputCounts<'a> {
    /// Retain client-mode preparation counts and their existing error behavior.
    Client(&'a dyn aiperf_core::model::exchange::PreparationCountSource),
    /// Use reconstructed token-ID geometry, never tokenizing decoded messages.
    /// These lengths are authored hints, not client measurements or a fallback
    /// when authoritative server usage is absent.
    ServerAuthored,
}

/// Compile full canonical conversations without sampled copies or session markers.
///
/// Replacement boundaries terminate the immutable prefix chain during preparation.
/// Runtime realization binds scalar slot zero before selecting an original cursor.
/// This compiler does not select lanes, allocate UUIDs, or implement phase scheduling.
/// Client counts use bounded parallel staging. Explicit immutable tokenizer
/// bindings reuse successful whole-message counts across this preparation's
/// stages; scalar callbacks and unverified backends remain uncached. Individual
/// client count errors map to zero outside provenance. Server-authoritative
/// runs require recorded message geometry and never invoke a preparation counter.
/// Segment/program interning remains serial in original source order.
///
/// Each authored message is one singleton-array transcript node: identical
/// message atoms hash-cons across turns, windows, and conversations, so a
/// full-window reset re-links shared content nodes instead of re-serializing
/// the window, and `Turn::message_window` carries the logical replacement
/// lineage (first original request root + first turn index) explicitly.
pub fn compile_dataset<'a>(
    conversations: &'a [ReconstructedConversation],
    streaming: bool,
    ignore_eos: bool,
    target: CacheBustTarget,
    input_counts: SourceInputCounts<'a>,
) -> Result<Dataset> {
    compile_dataset_with_timing(
        conversations,
        streaming,
        ignore_eos,
        target,
        input_counts,
        None,
    )
}

/// [`compile_dataset`] with an optional phase recorder.
///
/// The recorder splits the one serial `legacy_weka_compile` span into the
/// regions that decide whether a fan-out can help: token-count staging
/// (already parallel per batch), the atom-memo probe, message serialization,
/// segment interning, program-node allocation, and the remaining scaffold.
/// Every region is accumulated locally and published once, so an unmeasured
/// run reads no clock. The content-keyed count cache and the count-path
/// fast-path publication are always on, measured or not: they change how often
/// the backend counts, never the counts it returns.
pub fn compile_dataset_with_timing<'a>(
    conversations: &'a [ReconstructedConversation],
    streaming: bool,
    ignore_eos: bool,
    target: CacheBustTarget,
    input_counts: SourceInputCounts<'a>,
    timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
) -> Result<Dataset> {
    let clock = timing.filter(|timing| timing.timing_active());
    let compile_start = clock.map(|timing| timing.mark());
    // Accumulated per-region nanoseconds. Each is a sum of short serial
    // regions, published once through `record_accumulated`; the enclosing
    // `legacy_weka_compile` span stays the wall-clock authority.
    let mut count_ns = 0_u64;
    let mut memo_ns = 0_u64;
    let mut serialize_ns = 0_u64;
    let mut intern_ns = 0_u64;
    let mut node_ns = 0_u64;
    let mut memo_hits = 0_u64;
    let mut memo_misses = 0_u64;
    let mut messages_total = 0_u64;
    let mut turns_total = 0_u64;
    let mut count_sources = conversations
        .iter()
        .flat_map(|conversation| &conversation.turns);
    let mut token_counts = Vec::new().into_iter();
    let mut store = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let layout = marker_layout(target, &mut store)?;
    let extra_body = ignore_eos
        .then(|| store.intern_raw(bytes::Bytes::from_static(b"{\"ignore_eos\":true}")))
        .transpose()?;
    // Serialization/handle memo over source atoms only: a hit skips the serde
    // and interner hash work for a repeated message; a miss serializes and
    // interns exactly as before. Keyed on content bytes rather than the content
    // allocation, so equal text reconstructed into a different `Arc` reuses one
    // atom. Dropped before the consuming publication.
    let mut atom_memo: rustc_hash::FxHashMap<
        AtomKey<'_>,
        aiperf_core::model::exchange::endpoint::Handle,
    > = rustc_hash::FxHashMap::default();
    // One reusable wire buffer for the whole compile: the direct serializer
    // writes into it and the interner copies out of it, so a message costs no
    // intermediate `Value` tree and no per-message serialization buffer.
    let mut wire_scratch = Vec::new();
    // The whole count corpus is known before the first staged batch, so state
    // it once: a tokenizer with a linear-time count path pays its one-time
    // derivation here instead of leaving every message count on the pinned
    // path. State the corpus the count will actually run over — the distinct
    // message texts, not every occurrence — because the content-keyed cache
    // below collapses occurrences and a pre-dedup total would overstate the
    // bytes the backend can repay its derivation against. State the width the
    // count will actually use, not the process-wide pool.
    if let SourceInputCounts::Client(counter) = input_counts {
        let mut distinct = rustc_hash::FxHashSet::default();
        let mut distinct_bytes = 0_usize;
        for message in conversations
            .iter()
            .flat_map(|conversation| &conversation.turns)
            .flat_map(|turn| &turn.raw_messages)
        {
            if distinct.insert(message.content.as_ref()) {
                distinct_bytes += message.content.len();
            }
        }
        counter.prepare_count_path(
            distinct_bytes,
            rayon::current_num_threads().min(TOKEN_COUNT_MAX_TASKS),
        );
    }
    // One immutable tokenizer binding and success table for the entire compile.
    // Reconstructed Arc content owners stay alive across every staged batch.
    let mut prepared_counts = match input_counts {
        SourceInputCounts::Client(counter) => counter.prepare_counts(),
        SourceInputCounts::ServerAuthored => None,
    };
    // Compile-scoped content-keyed count cache for the Client path. The corpus
    // repeats a small set of message texts across traces, turns and
    // conversations, so this collapses the staged counts to one tokenization
    // per distinct text. Unused on the server-authored path.
    let mut content_counts: rustc_hash::FxHashMap<&'a str, u64> = rustc_hash::FxHashMap::default();
    let mut count_sub = CountSubNanos::default();
    // The staged count sub-regions and text counters exist only on the client
    // path. Publishing zeros on the server-authored path would read as "no
    // messages" rather than "no client count ran".
    let client_counts = matches!(input_counts, SourceInputCounts::Client(_));
    let mut compiled = Vec::with_capacity(conversations.len());
    for conversation in conversations {
        let mut output = Conversation::new(conversation.session_id.clone());
        let mut prefix = None;
        let mut window = None;
        let mut patch = None;
        let mut has_messages = false;
        for (turn_index, source) in conversation.turns.iter().enumerate() {
            turns_total += 1;
            if token_counts.len() == 0 {
                let count_start = clock.map(|timing| timing.mark());
                let batch: Vec<_> = count_sources
                    .by_ref()
                    .take(TOKEN_COUNT_BATCH_TURNS)
                    .collect();
                token_counts = match input_counts {
                    SourceInputCounts::Client(counter) => count_batch(
                        &batch,
                        counter,
                        prepared_counts.as_mut(),
                        &mut content_counts,
                        timing,
                        &mut count_sub,
                    ),
                    SourceInputCounts::ServerAuthored => batch
                        .iter()
                        .map(|turn| {
                            turn.raw_messages
                                .iter()
                                .map(|message| {
                                    let count = message.authored_tokens.context(
                                        "WEKA server-count source message lacks authored token geometry",
                                    )?;
                                    u64::try_from(count)
                                        .context("WEKA authored token geometry exceeds u64")
                                })
                                .collect::<Result<Vec<_>>>()
                        })
                        .collect::<Result<Vec<_>>>()?,
                }
                .into_iter();
                if let (Some(timing), Some(start)) = (clock, count_start) {
                    count_ns += timing.mark().saturating_sub(start);
                }
            }
            // The staged per-message counts are consumed only on authoring
            // paths, after serialization/interning and before node creation —
            // the whole-array compiler's exact error precedence.
            let message_counts = token_counts
                .next()
                .context("WEKA source token count staging lost a turn")?;
            if source.reset_context {
                prefix = None;
                window = None;
                patch = None;
                has_messages = false;
            }
            // Carrier selection is a pure function of this turn's authored
            // messages and the pre-turn marker state, so identical window
            // content selects the identical shared message node.
            let carrier_index = if patch.is_none() && layout.is_some() {
                if !target.marks_first_user_turn()
                    && !has_messages
                    && source
                        .raw_messages
                        .first()
                        .is_some_and(|message| message.role == "system")
                {
                    Some(0)
                } else {
                    source
                        .raw_messages
                        .iter()
                        .position(|message| message.role == "user")
                }
            } else {
                None
            };
            let mut carrier_node = None;
            let root = if source.raw_messages.is_empty() && prefix.is_some() {
                prefix.context("empty extension requires a preceding program")?
            } else if source.raw_messages.is_empty() {
                // First-turn empty window: author the empty array as one node,
                // exactly as the whole-array compiler did.
                let handle = store.intern_raw(b"[]")?;
                let _turn_tokens = message_counts.iter().try_fold(0_u64, |total, count| {
                    total
                        .checked_add(*count)
                        .context("WEKA source token count overflow")
                })?;
                programs.node(None, &[PromptItem::Transcript(handle)], 0, 0, &store)?
            } else {
                debug_assert_eq!(message_counts.len(), source.raw_messages.len());
                // Serialize and intern every singleton BEFORE evaluating the
                // turn's count sum, matching the whole-array compiler's error
                // precedence (serialization/store errors ahead of the count
                // overflow, which precedes any builder diagnostic). Only
                // handles are staged — no wire retention.
                let mut handles = Vec::with_capacity(source.raw_messages.len());
                for message in &source.raw_messages {
                    messages_total += 1;
                    let key = AtomKey {
                        content: &message.content,
                        role: message.role.as_str(),
                        tool_calls: message.tool_calls.as_deref(),
                        tool_call_id: message.tool_call_id.as_deref(),
                    };
                    let memo_start = clock.map(|timing| timing.mark());
                    let memo_hit = atom_memo.get(&key).copied();
                    if let (Some(timing), Some(start)) = (clock, memo_start) {
                        memo_ns += timing.mark().saturating_sub(start);
                    }
                    let handle = match memo_hit {
                        Some(handle) => {
                            memo_hits += 1;
                            handle
                        }
                        None => {
                            memo_misses += 1;
                            wire_scratch.clear();
                            let serialize_start = clock.map(|timing| timing.mark());
                            crate::agentx::wire::write_singleton_message_array(
                                &mut wire_scratch,
                                message,
                            )?;
                            if let (Some(timing), Some(start)) = (clock, serialize_start) {
                                serialize_ns += timing.mark().saturating_sub(start);
                            }
                            let intern_start = clock.map(|timing| timing.mark());
                            let handle = store.intern_raw(&wire_scratch)?;
                            atom_memo.insert(key, handle);
                            if let (Some(timing), Some(start)) = (clock, intern_start) {
                                intern_ns += timing.mark().saturating_sub(start);
                            }
                            handle
                        }
                    };
                    handles.push(handle);
                }
                let _turn_tokens = message_counts.iter().try_fold(0_u64, |total, count| {
                    total
                        .checked_add(*count)
                        .context("WEKA source token count overflow")
                })?;
                // One singleton-array transcript item per authored message:
                // identical atoms hash-cons across turns, windows, and
                // conversations, and each node carries its own message count.
                let mut tip = prefix;
                let node_start = clock.map(|timing| timing.mark());
                for (index, (handle, count)) in
                    handles.iter().zip(message_counts.iter()).enumerate()
                {
                    tip = Some(programs.node(
                        tip,
                        &[PromptItem::Transcript(*handle)],
                        *count,
                        0,
                        &store,
                    )?);
                    if carrier_index == Some(index) {
                        carrier_node = tip;
                    }
                }
                if let (Some(timing), Some(start)) = (clock, node_start) {
                    node_ns += timing.mark().saturating_sub(start);
                }
                tip.context("WEKA source authored no message node")?
            };
            if window.is_none() {
                window = Some(MessageWindow {
                    root,
                    first_turn: turn_index,
                });
            }
            if let (Some(layout), Some(node)) = (layout, carrier_node) {
                patch = Some(MessageTextPatch {
                    target: MessageTextTarget {
                        node,
                        item: 0,
                        message: 0,
                    },
                    ..layout
                });
            }
            let input_tokens = programs.arena().node(root)?.counts.tokens;
            output.turns.push(Turn {
                message_program: Some(root),
                message_window: window,
                message_patch: patch,
                input_tokens: Some(input_tokens),
                max_tokens: Some(
                    u32::try_from(source.max_tokens.max(1))
                        .context("WEKA output limit exceeds the prepared numeric slot")?,
                ),
                streaming: Some(streaming),
                timestamp_ms: source.timestamp_ms.filter(|value| value.is_finite()),
                delay_ms: source.delay_ms.filter(|value| value.is_finite()),
                // Recorded source API elapsed only, never a current replay measurement.
                recorded_outcome: source.api_time_ms.filter(|value| value.is_finite()).map(
                    |duration| crate::dataset::model::RecordedOutcome {
                        duration_e2e_ms: Some(duration),
                        ..Default::default()
                    },
                ),
                source_kind: Some(source.source_kind.clone()),
                replay_source: Some(aiperf_core::model::exchange::replay_source::ReplaySource {
                    trace_id: source.source_trace_id.clone(),
                    outer_index: source.source_outer_idx,
                    inner_index: source.source_inner_idx,
                    kind: source.source_kind.clone(),
                }),
                extra_body,
                ..Turn::default()
            });
            prefix = Some(root);
            has_messages |= !source.raw_messages.is_empty();
        }
        compiled.push(output);
    }
    // Publish the region split before the publication work below. `scaffold`
    // is the remainder of the enclosing span: conversation/turn construction,
    // carrier selection, count consumption and the final store freeze are not
    // separately attributed, so a reader can always reconcile the parts with
    // the `legacy_weka_compile` wall span.
    if let (Some(timing), Some(start)) = (clock, compile_start) {
        let total_ns = timing.mark().saturating_sub(start);
        let measured = count_ns
            .saturating_add(memo_ns)
            .saturating_add(serialize_ns)
            .saturating_add(intern_ns)
            .saturating_add(node_ns);
        timing.record_accumulated("legacy_weka_compile_count", count_ns);
        timing.record_accumulated("legacy_weka_compile_memo", memo_ns);
        timing.record_accumulated("legacy_weka_compile_serialize", serialize_ns);
        timing.record_accumulated("legacy_weka_compile_intern", intern_ns);
        timing.record_accumulated("legacy_weka_compile_node", node_ns);
        timing.record_accumulated(
            "legacy_weka_compile_scaffold",
            total_ns.saturating_sub(measured),
        );
        timing.record_counters(&[
            ("weka_compile_conversations", conversations.len() as u64),
            ("weka_compile_turns", turns_total),
            ("weka_compile_messages", messages_total),
            ("weka_compile_memo_hits", memo_hits),
            ("weka_compile_memo_misses", memo_misses),
        ]);
        if client_counts {
            count_sub.publish(Some(timing));
        }
    }
    // The atom memo borrows reconstructed message metadata; it must not
    // outlive the consuming publication.
    drop(atom_memo);
    if let Some(counts) = &prepared_counts {
        tracing::debug!(
            successful_content_atoms = counts.retained_successes(),
            count_table_entry_capacity = counts.success_table_capacity(),
            copied_content_bytes = 0,
            "prepared whole-message count provenance"
        );
    }
    drop(prepared_counts);
    let published = store.finish_with_programs(programs)?;
    Dataset::new(
        compiled,
        published.store,
        published.programs,
        "sequential",
        ConversationContextMode::DeltasWithResponses,
    )
    .map_err(|error| anyhow::anyhow!(error.to_string()))
}

pub(crate) fn marker_layout(
    target: CacheBustTarget,
    store: &mut LayeredSegmentBuilder,
) -> Result<Option<MessageTextPatch>> {
    if target == CacheBustTarget::None {
        return Ok(None);
    }
    let isolation = matches!(
        target,
        CacheBustTarget::WarmupIsolationSystem | CacheBustTarget::WarmupIsolationFirstTurn
    );
    let suffix = matches!(
        target,
        CacheBustTarget::SystemSuffix | CacheBustTarget::FirstTurnSuffix
    );
    let (before, after) = if isolation {
        ("[warmup]\n\n", None)
    } else if suffix {
        ("\n\n[rid:", Some("]"))
    } else {
        ("[rid:", Some("]\n\n"))
    };
    let before = Some(store.intern_raw(serde_json::to_vec(before)?)?);
    let after = if let Some(text) = after {
        Some(store.intern_raw(serde_json::to_vec(text)?)?)
    } else {
        None
    };
    Ok(Some(MessageTextPatch {
        target: MessageTextTarget {
            node: Default::default(),
            item: 0,
            message: 0,
        },
        edge: if suffix {
            TextEdge::Suffix
        } else {
            TextEdge::Prefix
        },
        before,
        after,
        value: if isolation {
            None
        } else {
            Some(SessionTextValue {
                key: session_value_key(0)?,
                width: 12,
            })
        },
        scope: if isolation {
            MessagePatchScope::WarmupOnly
        } else {
            MessagePatchScope::All
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agentx::loader::ReconstructedTurn;
    use crate::agentx::synth::ChatMessage;
    use aiperf_core::model::exchange::TextTokenizer;

    fn turn(messages: &[(&str, &str)], reset_context: bool) -> ReconstructedTurn {
        ReconstructedTurn {
            timestamp_ms: Some(123.0),
            delay_ms: Some(5.0),
            api_time_ms: Some(2.0),
            source_trace_id: "t".into(),
            source_outer_idx: 7,
            source_inner_idx: None,
            source_kind: "weka_main".into(),
            model: "recorded".into(),
            max_tokens: 19,
            raw_messages: messages
                .iter()
                .map(|(role, content)| ChatMessage::plain(*role, *content))
                .collect(),
            reset_context,
            theoretical_prefix_cache_hit_blocks: 0,
            theoretical_prefix_cache_total_blocks: 0,
            input_kind: None,
            spawn_branch: Vec::new(),
            join_prerequisite: Vec::new(),
        }
    }

    #[test]
    fn server_authored_counts_skip_client_work_and_preserve_window_bytes() {
        use crate::dataset::snapshot::PreparedDatasetSnapshot;
        use std::sync::atomic::{AtomicUsize, Ordering};

        fn window_bytes(
            dataset: &Dataset,
            mut root: aiperf_core::segment_store::program::ProgramId,
        ) -> Vec<u8> {
            let mut chain = Vec::new();
            loop {
                chain.push(root);
                let Some(prefix) = dataset.programs().node(root).unwrap().prefix else {
                    break;
                };
                root = prefix;
            }
            let mut messages = Vec::new();
            for id in chain.into_iter().rev() {
                for item in dataset.programs().own_items(id).unwrap() {
                    let PromptItem::Transcript(handle) = item else {
                        panic!("transcript")
                    };
                    let bytes = dataset
                        .segments()
                        .bytes(dataset.segments().view(*handle).unwrap())
                        .unwrap();
                    let mut fragment: Vec<serde_json::Value> =
                        serde_json::from_slice(bytes).unwrap();
                    messages.append(&mut fragment);
                }
            }
            serde_json::to_vec(&messages).unwrap()
        }

        let mut input = ReconstructedConversation {
            session_id: "counts".into(),
            replay_scope_id: "counts".into(),
            parent_conversation_id: None,
            turns: vec![
                turn(&[("user", "first")], false),
                turn(&[], false),
                turn(&[("user", "reset")], true),
                turn(&[("user", "n")], false),
            ],
        };
        for message in input
            .turns
            .iter_mut()
            .flat_map(|turn| &mut turn.raw_messages)
        {
            // Deliberately different from the client tokenizer result.
            message.authored_tokens = Some(message.content.len() + 17);
        }
        let inputs = [input];
        for target in [
            CacheBustTarget::None,
            CacheBustTarget::FirstTurnPrefix,
            CacheBustTarget::FirstTurnSuffix,
            CacheBustTarget::SystemPrefix,
            CacheBustTarget::SystemSuffix,
            CacheBustTarget::WarmupIsolationFirstTurn,
            CacheBustTarget::WarmupIsolationSystem,
        ] {
            let calls = AtomicUsize::new(0);
            let counter = |text: &str| {
                calls.fetch_add(1, Ordering::Relaxed);
                text.len()
            };
            let client = compile_dataset(
                &inputs,
                true,
                true,
                target,
                SourceInputCounts::Client(&counter),
            )
            .unwrap();
            assert_eq!(calls.swap(0, Ordering::Relaxed), 3);
            // The server arm has no counter capability, including no prepare_counts hook.
            let server = compile_dataset(
                &inputs,
                true,
                true,
                target,
                SourceInputCounts::ServerAuthored,
            )
            .unwrap();
            assert_eq!(calls.load(Ordering::Relaxed), 0);
            let archive = PreparedDatasetSnapshot::from_dataset(&server)
                .unwrap()
                .encode()
                .unwrap();
            let restored = PreparedDatasetSnapshot::decode(&archive)
                .unwrap()
                .restore()
                .unwrap();
            for (index, (client_turn, server_turn)) in client.conversations()[0]
                .turns
                .iter()
                .zip(&restored.conversations()[0].turns)
                .enumerate()
            {
                assert_eq!(server_turn.input_tokens, Some([22, 22, 22, 40][index]));
                assert_eq!(client_turn.input_tokens, Some([5, 5, 5, 6][index]));
                assert_eq!(
                    client_turn.message_window.unwrap().first_turn,
                    server_turn.message_window.unwrap().first_turn
                );
                assert_eq!(
                    window_bytes(&client, client_turn.message_program.unwrap()),
                    window_bytes(&restored, server_turn.message_program.unwrap())
                );
            }
        }
    }

    #[test]
    fn server_authored_counts_reject_missing_geometry_without_tokenizer_fallback() {
        let input = ReconstructedConversation {
            session_id: "missing".into(),
            replay_scope_id: "missing".into(),
            parent_conversation_id: None,
            turns: vec![turn(&[("user", "not counted")], false)],
        };
        let error = compile_dataset(
            &[input],
            false,
            false,
            CacheBustTarget::None,
            SourceInputCounts::ServerAuthored,
        )
        .err()
        .unwrap();
        assert_eq!(
            error.to_string(),
            "WEKA server-count source message lacks authored token geometry"
        );
    }

    fn fixture_count(text: &str) -> Result<usize> {
        match text {
            "failed" => anyhow::bail!("fixture error"),
            "overflow" => Ok(usize::MAX),
            _ => Ok(text.len()),
        }
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn count_staging_stops_backend_calls_after_each_turn_overflow() {
        let overflowing = turn(
            &[("user", "overflow"), ("user", "x"), ("user", "unreachable")],
            false,
        );
        let next = turn(&[("user", "x")], false);
        let counts = count_batch(
            &[&overflowing, &next],
            &|text: &str| match text {
                "overflow" => usize::MAX,
                "unreachable" => panic!("counting must stop at the earlier overflow"),
                _ => 1,
            },
            None,
            &mut rustc_hash::FxHashMap::default(),
            None,
            &mut CountSubNanos::default(),
        );
        assert_eq!(counts, [vec![u64::MAX, 1, 0], vec![1]]);
        assert!(
            counts[0]
                .iter()
                .try_fold(0_u64, |sum, count| sum.checked_add(*count))
                .is_none()
        );
        let source = ReconstructedConversation {
            session_id: "overflow".into(),
            replay_scope_id: "overflow".into(),
            parent_conversation_id: None,
            turns: vec![overflowing],
        };
        let error = compile_dataset(
            &[source],
            false,
            false,
            CacheBustTarget::None,
            SourceInputCounts::Client(&|text: &str| match text {
                "overflow" => usize::MAX,
                "unreachable" => panic!("counting must stop at the earlier overflow"),
                _ => 1,
            }),
        )
        .err()
        .unwrap();
        assert_eq!(error.to_string(), "WEKA source token count overflow");
    }

    #[test]
    fn bounded_parallel_counts_match_serial_contract_across_batch_and_context_boundaries() {
        use std::sync::atomic::Ordering;

        // 325 turns crosses staging mid-conversation, retaining its prefix/marker.
        let source: Vec<_> = (0..65)
            .map(|index| {
                let mut turns = vec![
                    turn(&[("user", &format!("first-{index}"))], false),
                    turn(&[], false),
                    turn(&[("user", "failed"), ("assistant", "recorded")], true),
                    turn(&[("user", "next")], false),
                    turn(&[], false),
                ];
                for (position, turn) in turns.iter_mut().enumerate() {
                    turn.source_trace_id = format!("t{index}");
                    turn.source_outer_idx = position as i64;
                }
                ReconstructedConversation {
                    session_id: format!("t{index}"),
                    replay_scope_id: format!("t{index}"),
                    parent_conversation_id: None,
                    turns,
                }
            })
            .collect();
        let compile = |threads| {
            let calls = std::sync::atomic::AtomicUsize::new(0);
            let dataset = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    compile_dataset(
                        &source,
                        true,
                        true,
                        CacheBustTarget::FirstTurnPrefix,
                        SourceInputCounts::Client(&|text: &str| {
                            calls.fetch_add(1, Ordering::Relaxed);
                            // Same per-message Err-to-zero policy as the live lowerer.
                            fixture_count(text).unwrap_or(0)
                        }),
                    )
                })
                .unwrap();
            assert_eq!(calls.load(Ordering::Relaxed), 260);
            dataset
        };
        let serial = compile(1);
        let parallel = compile(4);
        assert_eq!(parallel.conversations().len(), source.len());
        for (index, ((original, left), right)) in source
            .iter()
            .zip(serial.conversations())
            .zip(parallel.conversations())
            .enumerate()
        {
            assert_eq!(left.session_id.as_str(), format!("t{index}"));
            assert_eq!(left.session_id, right.session_id);
            assert_eq!(left.turns.len(), 5);
            assert_eq!(right.turns.len(), 5);
            let first = format!("first-{index}").len() as u64;
            // Independent serial reference: failed MESSAGE counts as zero, not
            // the whole fragment; replacement discards the preceding prefix.
            for (position, ((left, right), expected)) in left
                .turns
                .iter()
                .zip(&right.turns)
                .zip([first, first, 8, 12, 12])
                .enumerate()
            {
                assert_eq!(left.input_tokens, Some(expected));
                assert_eq!(right.input_tokens, Some(expected));
                assert_eq!(left.message_program, right.message_program);
                assert_eq!(left.message_patch, right.message_patch);
                assert_eq!(left.message_window, right.message_window);
                // Replacement at position 2 starts a new logical window: the
                // content root may be shared, the original-turn namespace is not.
                let expected_window = if position < 2 {
                    MessageWindow {
                        root: parallel.conversations()[index].turns[0]
                            .message_program
                            .unwrap(),
                        first_turn: 0,
                    }
                } else {
                    MessageWindow {
                        root: parallel.conversations()[index].turns[2]
                            .message_program
                            .unwrap(),
                        first_turn: 2,
                    }
                };
                assert_eq!(right.message_window, Some(expected_window));
                assert_eq!(
                    right.replay_source.as_ref().unwrap().trace_id,
                    format!("t{index}")
                );
                assert_eq!(
                    right.replay_source.as_ref().unwrap().outer_index,
                    position as i64
                );
                let root = right.message_program.unwrap();
                // Collect this turn's per-message chain: walk prefixes from the
                // root, stopping at the previous turn's root (prior turns own
                // their own messages) or at the window base.
                let mut chain = vec![root];
                while let Some(parent) = parallel
                    .programs()
                    .node(*chain.last().unwrap())
                    .unwrap()
                    .prefix
                {
                    if position > 0
                        && Some(parent)
                            == parallel.conversations()[index].turns[position - 1].message_program
                    {
                        break;
                    }
                    chain.push(parent);
                }
                let base = *chain.last().unwrap();
                if position == 0 || position == 2 {
                    assert_eq!(parallel.programs().node(base).unwrap().prefix, None);
                    let patch_target = right.message_patch.unwrap().target.node;
                    // The carrier is the window's first marked message, which is
                    // its own per-message node: the root for a single-message
                    // turn, the chain base for a multi-message one.
                    assert_eq!(patch_target, base);
                } else if position == 1 {
                    assert_eq!(
                        right.message_program,
                        parallel.conversations()[index].turns[0].message_program
                    );
                } else {
                    assert_eq!(
                        parallel.programs().node(root).unwrap().prefix,
                        parallel.conversations()[index].turns[2].message_program
                    );
                }
                assert_eq!(
                    serial
                        .programs()
                        .canonical_id(left.message_program.unwrap(), serial.segments().as_ref())
                        .unwrap(),
                    parallel
                        .programs()
                        .canonical_id(root, parallel.segments().as_ref())
                        .unwrap(),
                );
                if !original.turns[position].raw_messages.is_empty() {
                    // Each chain node's own item is one singleton-array
                    // transcript of the corresponding authored message.
                    let mut singletons = Vec::new();
                    for cursor in chain.iter().rev() {
                        let [PromptItem::Transcript(handle)] =
                            parallel.programs().own_items(*cursor).unwrap()
                        else {
                            panic!("one authored message atom")
                        };
                        singletons.push(
                            parallel
                                .segments()
                                .bytes(parallel.segments().view(*handle).unwrap())
                                .unwrap(),
                        );
                    }
                    let messages = &original.turns[position].raw_messages;
                    assert_eq!(singletons.len(), messages.len());
                    for (actual, message) in singletons.into_iter().zip(messages) {
                        let expected =
                            serde_json::to_vec(&crate::agentx::wire::chat_messages_array(
                                std::slice::from_ref(message),
                                None,
                                false,
                            ))
                            .unwrap();
                        assert_eq!(actual, expected.as_slice());
                        assert!(!String::from_utf8_lossy(actual).contains("[rid:"));
                    }
                }
            }
        }
    }

    #[test]
    fn content_keyed_atoms_share_one_handle_across_distinct_allocations() {
        // Reconstruction decodes each trace's text into its own `Arc<str>`, so
        // equal text in two traces is two allocations. The atom memo must key
        // on the bytes, not the allocation, or every cross-trace duplicate is
        // re-serialized and re-interned.
        let text = "shared across traces";
        let left = turn(&[("user", text)], false);
        let right = turn(&[("user", text)], false);
        assert_ne!(
            left.raw_messages[0].content.as_ptr(),
            right.raw_messages[0].content.as_ptr(),
            "fixture must hold two distinct content allocations"
        );
        let conversations: Vec<_> = ["a", "b"]
            .into_iter()
            .zip([left, right])
            .map(|(session_id, turn)| ReconstructedConversation {
                session_id: session_id.into(),
                replay_scope_id: session_id.into(),
                parent_conversation_id: None,
                turns: vec![turn],
            })
            .collect();
        let dataset = compile_dataset(
            &conversations,
            false,
            false,
            CacheBustTarget::None,
            SourceInputCounts::Client(&str::len),
        )
        .unwrap();
        let handle = |index: usize| {
            let root = dataset.conversations()[index].turns[0]
                .message_program
                .unwrap();
            match dataset.programs().own_items(root).unwrap() {
                [PromptItem::Transcript(handle)] => *handle,
                _ => panic!("one authored message atom"),
            }
        };
        assert_eq!(handle(0), handle(1));
        // The shared atom is the direct serializer's bytes, not a re-encoding.
        let mut expected = Vec::new();
        crate::agentx::wire::write_singleton_message_array(
            &mut expected,
            &conversations[0].turns[0].raw_messages[0],
        )
        .unwrap();
        assert_eq!(
            dataset
                .segments()
                .bytes(dataset.segments().view(handle(0)).unwrap())
                .unwrap(),
            expected.as_slice()
        );
    }

    #[test]
    fn content_keyed_atoms_do_not_share_across_wire_differences() {
        // Every field that changes the serialized bytes must discriminate.
        let text = "identical content";
        let call = |id: &str| crate::agentx::synth::ToolCall {
            id: id.into(),
            name: "recorded_tool".into(),
            arguments: "{}".into(),
        };
        let variants = vec![
            ChatMessage::plain("user", text),
            ChatMessage::plain("assistant", text),
            ChatMessage {
                role: "user".into(),
                content: text.into(),
                authored_tokens: None,
                tool_calls: None,
                tool_call_id: Some("call-1".into()),
            },
            ChatMessage {
                role: "user".into(),
                content: text.into(),
                authored_tokens: None,
                tool_calls: Some(vec![call("call-1")]),
                tool_call_id: None,
            },
            ChatMessage {
                role: "user".into(),
                content: text.into(),
                authored_tokens: None,
                tool_calls: Some(vec![call("call-2")]),
                tool_call_id: None,
            },
        ];
        let conversations: Vec<_> = variants
            .into_iter()
            .enumerate()
            .map(|(index, message)| {
                let mut source = turn(&[], false);
                source.raw_messages = vec![message];
                ReconstructedConversation {
                    session_id: format!("v{index}"),
                    replay_scope_id: format!("v{index}"),
                    parent_conversation_id: None,
                    turns: vec![source],
                }
            })
            .collect();
        let dataset = compile_dataset(
            &conversations,
            false,
            false,
            CacheBustTarget::None,
            SourceInputCounts::Client(&str::len),
        )
        .unwrap();
        let handles: Vec<_> = (0..conversations.len())
            .map(|index| {
                let root = dataset.conversations()[index].turns[0]
                    .message_program
                    .unwrap();
                match dataset.programs().own_items(root).unwrap() {
                    [PromptItem::Transcript(handle)] => *handle,
                    _ => panic!("one authored message atom"),
                }
            })
            .collect();
        for (left, left_handle) in handles.iter().enumerate() {
            for (right, right_handle) in handles.iter().enumerate().skip(left + 1) {
                assert_ne!(
                    left_handle, right_handle,
                    "variants {left} and {right} serialize differently and must not share an atom"
                );
            }
        }
    }

    #[test]
    fn run_scoped_count_provenance_matches_uncached_joint_source_semantics() {
        use aiperf_core::model::exchange::PreparationCountSource;
        use aiperf_core::model::exchange::PreparedContentCounts;
        use aiperf_core::model::exchange::TextTokenizer;
        use aiperf_core::model::exchange::TokenizerResult;
        use aiperf_core::tokenizers::HuggingFaceTokenizer;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct Source<'a> {
            tokenizer: &'a HuggingFaceTokenizer,
            preparations: AtomicUsize,
            direct_calls: AtomicUsize,
        }
        impl PreparationCountSource for Source<'_> {
            fn count(&self, text: &str) -> TokenizerResult<usize> {
                self.direct_calls.fetch_add(1, Ordering::Relaxed);
                self.tokenizer.count(text)
            }
            fn prepare_counts(&self) -> Option<PreparedContentCounts<'_>> {
                self.preparations.fetch_add(1, Ordering::Relaxed);
                self.tokenizer.create_preparation_counts()
            }
        }
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("tokenizer.json");
        std::fs::write(
            &path,
            r#"{"version":"1.0","truncation":null,"padding":null,
                "added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},
                "post_processor":null,"decoder":null,"model":{"type":"WordLevel",
                "vocab":{"hello":0,"world":1,"next":2},"unk_token":"[MISSING_UNK]"}}"#,
        )
        .unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file(path).unwrap();
        let hello: Arc<str> = "hello".into();
        let unknown: Arc<str> = "unknown".into();
        let world: Arc<str> = "world".into();
        let next: Arc<str> = "next".into();
        // Retain the same immutable Arc atoms across tasks and the 256-turn edge.
        let conversations: Vec<_> = (0..65)
            .map(|index| {
                let mut first = turn(&[], false);
                first.raw_messages = vec![
                    ChatMessage::plain("user", hello.clone()),
                    ChatMessage::plain("assistant", hello.clone()),
                ];
                let mut reset = turn(&[], true);
                reset.raw_messages = vec![
                    ChatMessage::plain("user", unknown.clone()),
                    ChatMessage::plain("assistant", world.clone()),
                ];
                let mut continuation = turn(&[], false);
                continuation.raw_messages = vec![ChatMessage::plain("user", next.clone())];
                ReconstructedConversation {
                    session_id: format!("t{index}"),
                    replay_scope_id: format!("t{index}"),
                    parent_conversation_id: None,
                    turns: vec![
                        first,
                        turn(&[], false),
                        reset,
                        continuation,
                        turn(&[], false),
                    ],
                }
            })
            .collect();
        let direct = |text: &str| tokenizer.count(text).unwrap_or(0);
        for target in [
            CacheBustTarget::None,
            CacheBustTarget::FirstTurnPrefix,
            CacheBustTarget::WarmupIsolationSystem,
        ] {
            let baseline = compile_dataset(
                &conversations,
                true,
                true,
                target,
                SourceInputCounts::Client(&direct),
            )
            .unwrap();
            for threads in [1, 4] {
                let source = Source {
                    tokenizer: &tokenizer,
                    preparations: AtomicUsize::new(0),
                    direct_calls: AtomicUsize::new(0),
                };
                let cached = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        compile_dataset(
                            &conversations,
                            true,
                            true,
                            target,
                            SourceInputCounts::Client(&source),
                        )
                    })
                    .unwrap();
                assert_eq!(source.preparations.load(Ordering::Relaxed), 1);
                assert_eq!(source.direct_calls.load(Ordering::Relaxed), 0);
                assert_eq!(cached.conversations(), baseline.conversations());
                for (left, right) in baseline.conversations().iter().zip(cached.conversations()) {
                    assert_eq!(
                        right
                            .turns
                            .iter()
                            .map(|turn| turn.input_tokens.unwrap())
                            .collect::<Vec<_>>(),
                        [2, 2, 1, 2, 2]
                    );
                    for (left, right) in left.turns.iter().zip(&right.turns) {
                        let left_id = left.message_program.unwrap();
                        let right_id = right.message_program.unwrap();
                        assert_eq!(
                            baseline
                                .programs()
                                .canonical_id(left_id, baseline.segments().as_ref())
                                .unwrap(),
                            cached
                                .programs()
                                .canonical_id(right_id, cached.segments().as_ref())
                                .unwrap()
                        );
                        assert_eq!(
                            baseline.programs().own_items(left_id).unwrap(),
                            cached.programs().own_items(right_id).unwrap()
                        );
                        for (left_item, right_item) in baseline
                            .programs()
                            .own_items(left_id)
                            .unwrap()
                            .iter()
                            .zip(cached.programs().own_items(right_id).unwrap())
                        {
                            let (
                                PromptItem::Transcript(left_handle),
                                PromptItem::Transcript(right_handle),
                            ) = (left_item, right_item)
                            else {
                                panic!("source message transcripts")
                            };
                            assert_eq!(
                                baseline
                                    .segments()
                                    .bytes(baseline.segments().view(*left_handle).unwrap())
                                    .unwrap(),
                                cached
                                    .segments()
                                    .bytes(cached.segments().view(*right_handle).unwrap())
                                    .unwrap()
                            );
                        }
                    }
                }
            }
        }
    }

    /// A test tokenizer that counts backend invocations and can fail one text a
    /// fixed number of times before succeeding.
    struct CountingTokenizer {
        calls: std::sync::atomic::AtomicUsize,
        flaky: &'static str,
        failures_left: std::sync::atomic::AtomicUsize,
    }

    impl CountingTokenizer {
        fn new(flaky: &'static str, failures: usize) -> Self {
            Self {
                calls: std::sync::atomic::AtomicUsize::new(0),
                flaky,
                failures_left: std::sync::atomic::AtomicUsize::new(failures),
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    impl aiperf_core::model::exchange::TextTokenizer for CountingTokenizer {
        fn encode(&self, _text: &str) -> aiperf_core::model::exchange::TokenizerResult<Vec<u32>> {
            Ok(Vec::new())
        }

        fn count(&self, text: &str) -> aiperf_core::model::exchange::TokenizerResult<usize> {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if text == self.flaky
                && self
                    .failures_left
                    .load(std::sync::atomic::Ordering::Relaxed)
                    > 0
            {
                self.failures_left
                    .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                return Err(aiperf_core::model::exchange::TokenizerError::Encode(
                    "transient fixture failure".into(),
                ));
            }
            Ok(text.len())
        }

        fn decode(
            &self,
            _token_ids: &[u32],
        ) -> aiperf_core::model::exchange::TokenizerResult<String> {
            Ok(String::new())
        }

        fn bos_token_id(&self) -> Option<u32> {
            None
        }

        fn eos_token_id(&self) -> Option<u32> {
            None
        }

        fn name(&self) -> &str {
            "counting-fixture"
        }

        fn create_preparation_counts(
            &self,
        ) -> Option<aiperf_core::model::exchange::PreparedContentCounts<'_>> {
            Some(aiperf_core::model::exchange::PreparedContentCounts::new(
                self,
            ))
        }
    }

    struct CountingSource<'a>(&'a CountingTokenizer);

    impl aiperf_core::model::exchange::PreparationCountSource for CountingSource<'_> {
        fn count(&self, text: &str) -> aiperf_core::model::exchange::TokenizerResult<usize> {
            self.0.count(text)
        }

        fn prepare_counts(
            &self,
        ) -> Option<aiperf_core::model::exchange::PreparedContentCounts<'_>> {
            self.0.create_preparation_counts()
        }
    }

    /// The crux premise of the content-keyed cache: equal bytes in two distinct
    /// allocations are one backend count.
    ///
    /// Reconstruction decodes each trace's text into its own `Arc<str>`, so the
    /// address-keyed preparation table misses every cross-trace duplicate. This
    /// is the one test that fails if the compile-scoped cache is reverted to
    /// address keying (it would invoke the backend twice).
    #[test]
    fn content_keyed_count_cache_tokenizes_equal_bytes_once_across_allocations() {
        use aiperf_core::model::exchange::PreparationCountSource;

        let text = "equal bytes, distinct allocations";
        let left = turn(&[("user", text)], false);
        let right = turn(&[("user", text)], false);
        assert_ne!(
            left.raw_messages[0].content.as_ptr(),
            right.raw_messages[0].content.as_ptr(),
            "fixture must hold two distinct content allocations"
        );

        let tokenizer = CountingTokenizer::new("", 0);
        let source = CountingSource(&tokenizer);
        let mut prepared = source.prepare_counts();
        let mut sub = CountSubNanos::default();
        let counts = count_batch(
            &[&left, &right],
            &source,
            prepared.as_mut(),
            &mut rustc_hash::FxHashMap::default(),
            None,
            &mut sub,
        );

        assert_eq!(
            tokenizer.calls(),
            1,
            "one distinct text must reach the backend exactly once"
        );
        // The sub-phase counters report the staged occurrences and the distinct
        // corpus that actually reached the backend.
        assert_eq!(sub.texts, 2);
        assert_eq!(sub.unique, 1);
        assert_eq!(sub.unique_bytes, text.len() as u64);
        assert_eq!(
            counts,
            vec![vec![text.len() as u64], vec![text.len() as u64]],
            "both occurrences must receive the one successful count"
        );
    }

    /// The compile-scoped cache must survive the staged-batch boundary.
    ///
    /// Within one batch the local `slot_of` map already collapses equal texts,
    /// so a single-batch test cannot see the `content_counts` lookup at all.
    /// Only a second batch proves the compile-wide hit: without it every staged
    /// batch of 256 turns re-tokenizes its texts, which is the whole win.
    #[test]
    fn content_keyed_count_cache_hits_across_staged_batches() {
        use aiperf_core::model::exchange::PreparationCountSource;

        let text = "equal bytes, distinct allocations";
        let first = turn(&[("user", text)], false);
        let second = turn(&[("user", text)], false);
        assert_ne!(
            first.raw_messages[0].content.as_ptr(),
            second.raw_messages[0].content.as_ptr(),
            "fixture must hold two distinct content allocations"
        );

        let tokenizer = CountingTokenizer::new("", 0);
        let source = CountingSource(&tokenizer);
        let mut prepared = source.prepare_counts();
        let mut content_counts = rustc_hash::FxHashMap::default();

        let first_counts = count_batch(
            &[&first],
            &source,
            prepared.as_mut(),
            &mut content_counts,
            None,
            &mut CountSubNanos::default(),
        );
        assert_eq!(first_counts, vec![vec![text.len() as u64]]);
        assert_eq!(tokenizer.calls(), 1);

        // A later staged batch presents the same content in a fresh allocation.
        // The address-keyed preparation table misses it; only the content-keyed
        // compile cache can keep the backend invocation count at one.
        let second_counts = count_batch(
            &[&second],
            &source,
            prepared.as_mut(),
            &mut content_counts,
            None,
            &mut CountSubNanos::default(),
        );
        assert_eq!(second_counts, vec![vec![text.len() as u64]]);
        assert_eq!(
            tokenizer.calls(),
            1,
            "a successful text must not reach the backend again in a later batch"
        );
    }

    /// The documented failure policy: failures are not cached, and a later
    /// occurrence invokes the backend again.
    ///
    /// A cache that stored the error-to-zero would pin a transient failure to
    /// zero for the rest of the compile and never retry.
    #[test]
    fn failed_counts_stay_a_miss_and_are_retried_on_the_next_batch() {
        use aiperf_core::model::exchange::PreparationCountSource;

        let left = turn(&[("user", "flaky")], false);
        // A later occurrence in a different allocation, as a later staged batch
        // would present it.
        let right = turn(&[("user", "flaky")], false);
        assert_ne!(
            left.raw_messages[0].content.as_ptr(),
            right.raw_messages[0].content.as_ptr()
        );

        let tokenizer = CountingTokenizer::new("flaky", 1);
        let source = CountingSource(&tokenizer);
        let mut prepared = source.prepare_counts();
        let mut content_counts = rustc_hash::FxHashMap::default();

        let first = count_batch(
            &[&left],
            &source,
            prepared.as_mut(),
            &mut content_counts,
            None,
            &mut CountSubNanos::default(),
        );
        assert_eq!(first, vec![vec![0]]);
        assert_eq!(tokenizer.calls(), 1);
        assert!(
            content_counts.is_empty(),
            "a failed count must not enter the content cache"
        );

        let second = count_batch(
            &[&right],
            &source,
            prepared.as_mut(),
            &mut content_counts,
            None,
            &mut CountSubNanos::default(),
        );
        assert_eq!(
            second,
            vec![vec!["flaky".len() as u64]],
            "the retried occurrence must use the successful count"
        );
        assert_eq!(
            tokenizer.calls(),
            2,
            "the failed text must reach the backend again"
        );
        assert_eq!(content_counts.get("flaky"), Some(&("flaky".len() as u64)));
    }

    /// Equal-content occurrences within one batch share one backend attempt.
    ///
    /// `slot_of` collapses them to a single unique slot, so a failure is one
    /// attempt and both occurrences map their error to zero. The retry
    /// guarantee is per batch, not per occurrence.
    #[test]
    fn same_batch_duplicate_failure_shares_one_attempt_and_zeroes_every_occurrence() {
        use aiperf_core::model::exchange::PreparationCountSource;

        let left = turn(&[("user", "flaky")], false);
        let right = turn(&[("user", "flaky")], false);
        assert_ne!(
            left.raw_messages[0].content.as_ptr(),
            right.raw_messages[0].content.as_ptr()
        );

        let tokenizer = CountingTokenizer::new("flaky", 1);
        let source = CountingSource(&tokenizer);
        let mut prepared = source.prepare_counts();
        let mut content_counts = rustc_hash::FxHashMap::default();

        let counts = count_batch(
            &[&left, &right],
            &source,
            prepared.as_mut(),
            &mut content_counts,
            None,
            &mut CountSubNanos::default(),
        );
        assert_eq!(counts, vec![vec![0], vec![0]]);
        assert_eq!(
            tokenizer.calls(),
            1,
            "one batch's equal texts share a single backend attempt"
        );
        assert!(
            content_counts.is_empty(),
            "the failed attempt must not enter the content cache"
        );
    }

    /// The count-path preparation states the corpus the count will run over and
    /// the width it will use, not the pre-dedup total and the process-wide pool.
    #[test]
    fn count_path_preparation_states_the_distinct_corpus_and_the_bounded_width() {
        use aiperf_core::model::exchange::PreparationCountSource;
        use aiperf_core::model::exchange::TokenizerResult;
        use std::sync::Mutex;

        struct Recording {
            seen: Mutex<Vec<(usize, usize)>>,
        }
        impl PreparationCountSource for Recording {
            fn count(&self, text: &str) -> TokenizerResult<usize> {
                Ok(text.len())
            }
            fn prepare_count_path(&self, total_bytes: usize, parallelism: usize) {
                self.seen.lock().unwrap().push((total_bytes, parallelism));
            }
        }

        // "aaa" occurs twice in distinct allocations; the distinct corpus is
        // 3 + 2 = 5 bytes, while the pre-dedup total would be 8.
        let conversations = [ReconstructedConversation {
            session_id: "distinct".into(),
            replay_scope_id: "distinct".into(),
            parent_conversation_id: None,
            turns: vec![
                turn(&[("user", "aaa"), ("assistant", "bb")], false),
                turn(&[("user", "aaa")], false),
            ],
        }];
        let recording = Recording {
            seen: Mutex::new(Vec::new()),
        };
        for threads in [3, 128] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    compile_dataset(
                        &conversations,
                        false,
                        false,
                        CacheBustTarget::None,
                        SourceInputCounts::Client(&recording),
                    )
                    .unwrap();
                });
        }
        // A narrow pool is stated as-is; a pool wider than the cap states the
        // cap. Asserting both pins the limit at exactly 64: a regression to 128
        // would report 128 for the wide pool.
        assert_eq!(*recording.seen.lock().unwrap(), vec![(5, 3), (5, 64)]);
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn staging_preserves_ordered_overflow_errors_and_stops_at_one_batch() {
        use std::sync::atomic::Ordering;

        let mut first = turn(&[("user", "one")], false);
        first.max_tokens = i64::MAX;
        let mut source = ReconstructedConversation {
            session_id: "t".into(),
            replay_scope_id: "t".into(),
            parent_conversation_id: None,
            turns: vec![first, turn(&[("user", "overflow"), ("user", "x")], false)],
        };
        source
            .turns
            .extend((2..600).map(|_| turn(&[("user", "one")], false)));
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let count_tokens = |text: &str| {
            calls.fetch_add(1, Ordering::Relaxed);
            fixture_count(text).unwrap_or(0)
        };
        let error = compile_dataset(
            &[source.clone()],
            true,
            true,
            CacheBustTarget::None,
            SourceInputCounts::Client(&count_tokens),
        )
        .err()
        .unwrap()
        .to_string();
        // A later staged overflow cannot outrank the first turn's error.
        assert_eq!(error, "WEKA output limit exceeds the prepared numeric slot");
        assert_eq!(calls.load(Ordering::Relaxed), TOKEN_COUNT_BATCH_TURNS + 1);
        source.turns[0].max_tokens = 19;
        let error = compile_dataset(
            &[source],
            true,
            true,
            CacheBustTarget::None,
            SourceInputCounts::Client(&count_tokens),
        )
        .err()
        .unwrap()
        .to_string();
        assert_eq!(error, "WEKA source token count overflow");
    }

    #[test]
    fn compiler_preserves_original_request_identity_and_finite_source_timing() {
        let mut source = turn(&[("user", "source")], false);
        source.source_outer_idx = 17;
        source.source_inner_idx = Some(9);
        source.source_kind = "weka_subagent".into();
        let input = ReconstructedConversation {
            session_id: "runtime-template".into(),
            replay_scope_id: "t".into(),
            parent_conversation_id: None,
            turns: vec![source],
        };
        let dataset = compile_dataset(
            &[input],
            true,
            false,
            CacheBustTarget::None,
            SourceInputCounts::Client(&str::len),
        )
        .unwrap();
        let turn = &dataset.conversations()[0].turns[0];
        let source = turn.replay_source.as_ref().unwrap();
        assert_eq!(source.trace_id, "t");
        assert_eq!(source.outer_index, 17);
        assert_eq!(source.inner_index, Some(9));
        assert_eq!(source.kind, "weka_subagent");
        assert_eq!(turn.recorded_outcome.unwrap().duration_e2e_ms, Some(2.0));
        let metadata = dataset.conversations()[0].metadata();
        assert_eq!(metadata.turns[0].replay_source.as_ref(), Some(source));
    }

    #[test]
    fn compiler_keeps_zero_source_elapsed_but_drops_nonfinite_timing() {
        let mut absent = turn(&[("user", "first")], false);
        absent.timestamp_ms = Some(f64::NAN);
        absent.delay_ms = Some(f64::INFINITY);
        absent.api_time_ms = Some(f64::NEG_INFINITY);
        let mut zero = turn(&[("user", "second")], false);
        zero.api_time_ms = Some(0.0);
        let input = ReconstructedConversation {
            session_id: "t".into(),
            replay_scope_id: "t".into(),
            parent_conversation_id: None,
            turns: vec![absent, zero],
        };
        let dataset = compile_dataset(
            &[input],
            true,
            false,
            CacheBustTarget::None,
            SourceInputCounts::Client(&str::len),
        )
        .unwrap();
        let turns = &dataset.conversations()[0].turns;
        assert_eq!(turns[0].timestamp_ms, None);
        assert_eq!(turns[0].delay_ms, None);
        assert_eq!(turns[0].recorded_outcome, None);
        assert_eq!(
            turns[1].recorded_outcome.unwrap().duration_e2e_ms,
            Some(0.0)
        );
    }

    #[test]
    fn canonical_windows_share_extensions_and_replace_prefixes_without_runtime_resets() {
        let input = ReconstructedConversation {
            session_id: "t::fa:003".into(),
            replay_scope_id: "t".into(),
            parent_conversation_id: Some("t".into()),
            turns: vec![
                turn(&[("user", "first")], false),
                turn(&[], false),
                turn(&[("user", "replacement")], true),
                turn(&[("user", "next")], false),
            ],
        };
        let dataset = compile_dataset(
            &[input],
            true,
            true,
            CacheBustTarget::FirstTurnPrefix,
            SourceInputCounts::Client(&str::len),
        )
        .unwrap();
        let output = &dataset.conversations()[0];
        assert_eq!(output.session_id.as_str(), "t::fa:003");
        assert_eq!(output.turns.len(), 4);
        let roots: Vec<_> = output
            .turns
            .iter()
            .map(|turn| turn.message_program.unwrap())
            .collect();
        assert_eq!(roots[0], roots[1]);
        assert_ne!(roots[0], roots[2]);
        assert_eq!(dataset.programs().node(roots[2]).unwrap().prefix, None);
        assert_eq!(
            dataset.programs().node(roots[3]).unwrap().prefix,
            Some(roots[2])
        );
        assert_eq!(
            output
                .turns
                .iter()
                .map(|turn| turn.input_tokens.unwrap())
                .collect::<Vec<_>>(),
            [5, 5, 11, 15]
        );
        for turn in &output.turns {
            assert!(turn.raw_messages.is_none());
            assert!(!turn.reset_context);
            assert_eq!(turn.timestamp_ms, Some(123.0));
            assert_eq!(turn.max_tokens, Some(19));
            assert_eq!(turn.message_patch.unwrap().value.unwrap().width, 12);
        }
        assert_eq!(output.turns[3].message_patch.unwrap().target.node, roots[2]);
        // The logical window lineage is explicit: content roots may be shared,
        // the original-turn namespace never is.
        assert_eq!(
            output.turns[0].message_window,
            Some(MessageWindow {
                root: roots[0],
                first_turn: 0
            })
        );
        assert_eq!(
            output.turns[1].message_window,
            output.turns[0].message_window
        );
        assert_eq!(
            output.turns[2].message_window,
            Some(MessageWindow {
                root: roots[2],
                first_turn: 2
            })
        );
        assert_eq!(
            output.turns[3].message_window,
            output.turns[2].message_window
        );
        for root in [roots[0], roots[2], roots[3]] {
            for item in dataset.programs().own_items(root).unwrap() {
                let PromptItem::Transcript(handle) = item else {
                    panic!("own transcript fragment")
                };
                let bytes = dataset
                    .segments()
                    .bytes(dataset.segments().view(*handle).unwrap())
                    .unwrap();
                assert!(!String::from_utf8_lossy(bytes).contains("[rid:"));
            }
        }
    }

    #[test]
    fn carriers_defer_to_first_user_and_reset_isolation_stays_phase_scoped() {
        for target in [
            CacheBustTarget::None,
            CacheBustTarget::SystemPrefix,
            CacheBustTarget::SystemSuffix,
            CacheBustTarget::FirstTurnPrefix,
            CacheBustTarget::FirstTurnSuffix,
            CacheBustTarget::WarmupIsolationSystem,
            CacheBustTarget::WarmupIsolationFirstTurn,
        ] {
            let input = ReconstructedConversation {
                session_id: "t".into(),
                replay_scope_id: "t".into(),
                parent_conversation_id: None,
                turns: vec![
                    turn(&[("assistant", "before")], false),
                    turn(&[("system", "not leading")], false),
                    turn(&[("user", "carrier")], false),
                    turn(&[], true),
                    turn(&[("system", "leading")], false),
                    turn(&[("user", "later")], false),
                ],
            };
            let dataset = compile_dataset(
                &[input],
                false,
                false,
                target,
                SourceInputCounts::Client(&str::len),
            )
            .unwrap();
            let turns = &dataset.conversations()[0].turns;
            assert!(turns[0].message_patch.is_none());
            assert!(turns[1].message_patch.is_none());
            assert!(turns[3].message_patch.is_none());
            if target == CacheBustTarget::None {
                assert!(turns.iter().all(|turn| turn.message_patch.is_none()));
            } else {
                assert_eq!(
                    turns[2].message_patch.unwrap().target.node,
                    turns[2].message_program.unwrap()
                );
                let carrier = if target.marks_first_user_turn() { 5 } else { 4 };
                assert_eq!(
                    turns[5].message_patch.unwrap().target.node,
                    turns[carrier].message_program.unwrap()
                );
                assert_eq!(
                    turns[2].message_patch.unwrap().scope,
                    if matches!(
                        target,
                        CacheBustTarget::WarmupIsolationSystem
                            | CacheBustTarget::WarmupIsolationFirstTurn
                    ) {
                        MessagePatchScope::WarmupOnly
                    } else {
                        MessagePatchScope::All
                    }
                );
            }
        }
    }
}
