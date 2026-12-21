// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared substrate for native recorded-trace compilers.

pub mod content;
pub mod lower_stats;
pub mod scalar;
pub mod source;
pub mod trie;
pub mod weka_timestamps;

use std::error::Error;
use std::fmt::{self, Display};
use std::sync::Arc;

use crate::dataset::LoadConfig;
use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::model::graph::model::{
    ExecutableGraphNode, GraphTracePlan, TOKEN_IDS_HANDLE_METADATA_KEY,
};
use aiperf_core::segment_store::layered::StoreRelocation;
use aiperf_core::segment_store::segment::{ContentMetadata, SegmentStore as _};
use aiperf_core::segment_store::{LayeredSegmentBuilder, LayeredSegmentStore};
use rayon::prelude::*;
use serde_json::Value;

pub use source::{RecordedTracePathKind, enumerate_recorded_trace_files};
pub use trie::{
    BlockTag, IdleWarpMode, LoweringSwitches, NodeEmissionInput, PartialGraph, PromptInput,
    PromptSegment, RecordedGraphLowering, RecordedRequest, StatefulRecordedLowerer, WindowCallback,
    emit_node_inputs, intern_block_message, lower_recorded_graph, lower_recorded_graph_concurrent,
};

/// Opaque recorded cache-block identity.
///
/// Dynamo/WEKA captures record u64 cache-block hashes, and Dynamo mints small
/// negative virtual identities for non-replay turns; `i128` losslessly covers
/// that entire domain as an allocation-free `Copy` machine integer.
/// Decimal display preserves byte-exact content-seed derivation.
pub type BlockHash = i128;

/// Corpus used to reconstruct recorded token blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptCorpus {
    /// Procedural coding and tool-transcript corpus.
    Coding,
    /// Deterministically chunked Shakespeare corpus.
    Sonnet,
    /// Tokenizer-driven synthetic random generation.
    Random,
}

impl PromptCorpus {
    /// Parse the strict Config-v2 spelling.
    pub fn parse(value: &str) -> Result<Self, RecordedTraceError> {
        match value {
            "coding" => Ok(Self::Coding),
            "sonnet" => Ok(Self::Sonnet),
            "random" => Ok(Self::Random),
            other => Err(RecordedTraceError(format!(
                "recorded graph prompt corpus must be \"coding\", \"sonnet\", or \"random\", got {other:?}"
            ))),
        }
    }
}

/// Fully resolved source and replay policy for one recorded format compiler.
pub struct RecordedTraceInputConfig {
    /// Disable diagnostic clock reads for hosted acquisition, regardless of ambient switches.
    /// Runtime-only policy; never an authored loader option or serialized field.
    pub suppress_preparation_timing: bool,
    /// Local, inline, URL, or Hugging Face source.
    pub load: LoadConfig,
    /// First-N eligible trace/tree cap, applied after context filtering.
    pub root_limit: Option<usize>,
    /// Peak per-request input-plus-output ceiling.
    pub max_context_length: Option<usize>,
    /// WEKA top-level output cap; the Dynamo and `aiperf_trace` compilers
    /// deliberately ignore this value.
    pub max_osl: Option<usize>,
    /// True-idle gap cap. `None` replays raw recorded gaps.
    pub idle_gap_cap_seconds: Option<f64>,
    /// Content corpus selected by Config v2.
    pub prompt_corpus: PromptCorpus,
    /// Concrete run/dataset seed used for byte-stable content synthesis.
    pub content_root_seed: u64,
    /// Window size for concurrent ingestion+dispatch. When set to a positive
    /// value, the lowering runs incremental triebase passes per window and
    /// returns per-window `(GraphRecord, Arc<LayeredSegmentStore>)` snapshots
    /// for immediate dispatch. `None` or `0` uses single-pass.
    pub window_size: Option<usize>,
    /// Corpus-wide interpretation of timestamps nested inside Weka subagent
    /// markers. `None` runs the corpus-wide auto heuristic; only the WEKA
    /// compilers consume this value. Runtime-only prepared state: it is never
    /// serialized onto any wire or artifact.
    pub weka_nested_timestamp_basis: Option<weka_timestamps::WekaNestedTimestampBasis>,
}

impl RecordedTraceInputConfig {
    pub fn validate(&self) -> Result<(), RecordedTraceError> {
        if self.root_limit == Some(0) {
            return Err(RecordedTraceError(
                "recorded graph root limit must be positive when configured".into(),
            ));
        }
        if self.max_context_length == Some(0) || self.max_osl == Some(0) {
            return Err(RecordedTraceError(
                "recorded graph token caps must be positive when configured".into(),
            ));
        }
        if self
            .idle_gap_cap_seconds
            .is_some_and(|value| !value.is_finite() || value < 0.0)
        {
            return Err(RecordedTraceError(
                "recorded graph idle-gap cap must be finite and non-negative".into(),
            ));
        }
        if self.window_size == Some(0) {
            return Err(RecordedTraceError(
                "recorded graph window_size must be positive when configured".into(),
            ));
        }
        Ok(())
    }
}

/// Build the common all-rejected context-cap diagnostic after a completed
/// format-specific selection scan.
pub fn rejected_peak_context_error(
    source: &str,
    scanned: usize,
    root_limit: Option<usize>,
    max_context_length: usize,
    smallest_observed: usize,
) -> RecordedTraceError {
    let num_dataset_entries = root_limit
        .map(|value| value.to_string())
        .unwrap_or_else(|| "None".to_string());
    RecordedTraceError(format!(
        "No eligible traces in {source} after filter-then-cap (scanned {scanned}, --max-context-length={max_context_length}, --num-dataset-entries={num_dataset_entries}). Smallest trace requires {smallest_observed} tokens; raise --max-context-length to at least that (e.g. --max-context-length {smallest_observed}) to admit any trace."
    ))
}

/// Import one trace's staged content into a merged writer and return the
/// relocation that maps its handles.
///
/// A compiler that lowers independent traces concurrently gives each trace its
/// own staging [`LayeredSegmentBuilder`] so no writer is shared across threads.
/// The staged nodes are then imported into the single writer the bundle
/// publishes. Import is exact: node metadata and bytes are re-checked on the
/// way in, so a staged plan and a directly-interned one are indistinguishable
/// downstream.
///
/// This is the serial half of [`import_staged_plan`]: it mutates the one merged
/// writer, so it cannot run concurrently. It is split from the relocation so a
/// caller that imports a large frozen store can compute every node's dedup
/// fingerprint on a parallel fan-out and pass the results as `fingerprints`;
/// `None` computes them here. A fingerprint is a candidate-bucket key only, so
/// a wrong one can cost a missed dedup, never admit different content.
pub fn import_staged_content(
    source: &LayeredSegmentStore,
    target: &mut LayeredSegmentBuilder,
    fingerprints: Option<&[u64]>,
) -> Result<StoreRelocation, RecordedTraceError> {
    let mut relocation = StoreRelocation::new();
    match fingerprints {
        Some(fingerprints) => {
            relocation.import_all_with_fingerprints(source, target, fingerprints)?
        }
        None => relocation.import_all(source, target)?,
    }
    Ok(relocation)
}

/// Relocate every trace-local reference in `plan` onto the merged `target`,
/// given the relocation [`import_staged_content`] produced.
///
/// This pass only reads `target`, so a caller may run it on the same fan-out
/// that lowered the traces. Every handle-bearing field of an
/// [`ExecutableGraphNode::Llm`] node is remapped: the program arena's item
/// views, `current_turn_messages`, `recorded_assistant_response`, the
/// `request` `tools`/`additional_body` handles, and the `extra_headers_handle`
/// and `token_ids_handle` metadata keys. A field added here later must be
/// remapped too: a handle left pointing into the private staging store
/// resolves against `bundle.segments` to whatever node occupies that number,
/// silently. `ToolNode` carries no handles.
pub fn relocate_staged_plan(
    plan: &mut GraphTracePlan,
    source: &LayeredSegmentStore,
    target: &LayeredSegmentBuilder,
    relocation: &StoreRelocation,
) -> Result<(), RecordedTraceError> {
    let remap = |handle: Handle| relocation.handle(handle);
    plan.graph.programs = Arc::new(plan.graph.programs.relocate(source, target, relocation)?);
    for node in Arc::make_mut(&mut plan.graph.nodes).values_mut() {
        let ExecutableGraphNode::Llm(node) = node else {
            continue;
        };
        for key in ["extra_headers_handle", TOKEN_IDS_HANDLE_METADATA_KEY] {
            if let Some(handle) = node.metadata.get_mut(key)
                && let Some(raw) = handle.as_u64()
            {
                *handle = Value::from(remap(Handle::from_raw(raw))?.raw());
            }
        }
        if let Some(handles) = &mut node.current_turn_messages {
            for handle in handles {
                *handle = remap(*handle)?;
            }
        }
        if let Some(handle) = &mut node.recorded_assistant_response {
            *handle = remap(*handle)?;
        }
        if let Some(request) = &mut node.request {
            for handle in [&mut request.tools, &mut request.additional_body]
                .into_iter()
                .flatten()
            {
                *handle = remap(*handle)?;
            }
        }
    }
    Ok(())
}

/// Import one trace's staged content into a merged writer and relocate every
/// trace-local reference in its plan.
///
/// This is the one-shot form of [`import_staged_content`] followed by
/// [`relocate_staged_plan`]. A caller that wants the two phases separately —
/// for example to compute dedup fingerprints on a parallel fan-out or to run
/// the relocation concurrently — calls those directly.
pub fn import_staged_plan(
    plan: &mut GraphTracePlan,
    source: &LayeredSegmentStore,
    target: &mut LayeredSegmentBuilder,
) -> Result<(), RecordedTraceError> {
    let relocation = import_staged_content(source, target, None)?;
    relocate_staged_plan(plan, source, target, &relocation)
}

/// Traces lowered per concurrent batch.
///
/// A trace is a pure function of its own records, so a batch is only a
/// scheduling unit: it bounds how many staging writers and lowered plans are
/// held at once, and it is large enough that the pool is filled many times over
/// on a wide host. It never changes a result or the merge order.
pub const LOWER_BATCH_TRACES: usize = 512;

/// Retained-byte budget for one merge/relocation window.
///
/// A window's staging stores stay resident until its relocation finishes, and
/// the import copies their content into the merged writer, so an unbounded
/// window would hold a complete staged copy of the batch alongside the merged
/// copy. Bounding the window by bytes rather than by a trace count keeps peak
/// residency at roughly one staged batch plus one window: the merged copy grows
/// as each window's stores are released.
pub const MERGE_WINDOW_BYTES: usize = 64 * 1024 * 1024;

/// Bytes one staged node's metadata retains.
///
/// Typed arrays are owned by the staged store, so they count toward a window's
/// budget the same way payload bytes do.
fn metadata_bytes(metadata: ContentMetadata<'_>) -> usize {
    match metadata {
        ContentMetadata::Message { token_ids, .. } | ContentMetadata::TokenIds { token_ids } => {
            std::mem::size_of_val(token_ids)
        }
        ContentMetadata::TraceHashIds { hash_ids, .. } => std::mem::size_of_val(hash_ids),
        ContentMetadata::Text { .. } | ContentMetadata::Raw | ContentMetadata::Media { .. } => 0,
    }
}

/// Fingerprint every staged node and measure the store's retained bytes.
///
/// Both are pure functions of one frozen store, and the fingerprint is the only
/// part of the import that reads every compiled token array and message wire.
/// The fingerprint key belongs to `target`, so it must be that writer's
/// [`LayeredSegmentBuilder::content_fingerprint`]; a fingerprint is a
/// candidate-bucket key only, so a mismatched key would silently cost a dedup
/// and change the handle numbering.
pub fn staged_fingerprints(
    store: &LayeredSegmentStore,
    target: &LayeredSegmentBuilder,
) -> Result<(Vec<u64>, usize), RecordedTraceError> {
    let mut fingerprints = Vec::with_capacity(store.len());
    let mut retained_bytes = 0usize;
    for handle in store.handles() {
        let node = store.required_node(handle)?;
        let bytes = node.bytes.map(|view| store.bytes(view)).transpose()?;
        retained_bytes += bytes.map_or(0, <[u8]>::len);
        retained_bytes += metadata_bytes(node.metadata);
        fingerprints.push(target.content_fingerprint(node.metadata, bytes));
    }
    Ok((fingerprints, retained_bytes))
}

/// Partition one batch of staged traces into byte-bounded windows and hand each
/// window to `merge_window` in input order.
///
/// The caller owns the merged writer and the import/relocate work; this function
/// only applies the residency bound. `window_bytes_budget` is a parameter rather
/// than the [`MERGE_WINDOW_BYTES`] constant so a test can force many windows over
/// a small fixture and prove the split is invisible in the result. A trace larger
/// than the budget gets a window to itself, and a window never splits a trace, so
/// the callback sees exactly the input order.
pub fn merge_staged_trees<T>(
    frozen: Vec<(T, LayeredSegmentStore, Vec<u64>, usize)>,
    window_bytes_budget: usize,
    mut merge_window: impl FnMut(
        Vec<(T, LayeredSegmentStore, Vec<u64>)>,
    ) -> Result<(), RecordedTraceError>,
) -> Result<(), RecordedTraceError> {
    let mut window = Vec::new();
    let mut window_bytes = 0usize;
    for (plan, store, fingerprints, retained_bytes) in frozen {
        if !window.is_empty() && window_bytes + retained_bytes > window_bytes_budget {
            merge_window(std::mem::take(&mut window))?;
            window_bytes = 0;
        }
        window_bytes += retained_bytes;
        window.push((plan, store, fingerprints));
    }
    if !window.is_empty() {
        merge_window(window)?;
    }
    Ok(())
}

/// Import one byte-bounded window of staged traces into `merged`.
///
/// The import stays serial and in input order because it mutates the one merged
/// writer. It returns every plan paired with its staging store and relocation so
/// the caller can relocate them on the fan-out and drop the stores only when the
/// window finishes, which is what bounds the retained copy to this window.
pub fn import_staged_window<T>(
    window: Vec<(T, LayeredSegmentStore, Vec<u64>)>,
    merged: &mut LayeredSegmentBuilder,
) -> Result<Vec<(T, LayeredSegmentStore, StoreRelocation)>, RecordedTraceError> {
    let mut staged = Vec::with_capacity(window.len());
    for (plan, store, fingerprints) in window {
        let relocation = import_staged_content(&store, merged, Some(&fingerprints))?;
        staged.push((plan, store, relocation));
    }
    Ok(staged)
}

/// Relocate one window's plans onto `target` on the fan-out.
///
/// Relocation only reads the merged writer, so it runs concurrently and its
/// results are collected in the window's order. `relocate` maps one plan onto
/// the merged writer, which is the only part a compiler owns.
pub fn relocate_staged_window<T, R>(
    staged: Vec<(T, LayeredSegmentStore, StoreRelocation)>,
    target: &LayeredSegmentBuilder,
    relocate: R,
) -> Result<Vec<T>, RecordedTraceError>
where
    T: Send,
    R: Fn(
            T,
            &LayeredSegmentStore,
            &LayeredSegmentBuilder,
            &StoreRelocation,
        ) -> Result<T, RecordedTraceError>
        + Sync
        + Send,
{
    let relocated: Vec<Result<T, RecordedTraceError>> = staged
        .into_par_iter()
        .map(|(plan, store, relocation)| relocate(plan, &store, target, &relocation))
        .collect();
    relocated.into_iter().collect()
}

/// Focused parse, validation, synthesis, or lowering failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedTraceError(pub String);

impl Display for RecordedTraceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for RecordedTraceError {}

impl From<crate::dataset::DatasetError> for RecordedTraceError {
    fn from(error: crate::dataset::DatasetError) -> Self {
        Self(error.to_string())
    }
}

impl From<aiperf_core::segment_store::error::SegmentError> for RecordedTraceError {
    fn from(error: aiperf_core::segment_store::error::SegmentError) -> Self {
        Self::from(crate::dataset::DatasetError::from(error))
    }
}

impl From<serde_json::Error> for RecordedTraceError {
    fn from(error: serde_json::Error) -> Self {
        Self(error.to_string())
    }
}

#[cfg(test)]
mod staged_merge_tests {
    use super::*;

    /// One staged item with an empty store and a caller-chosen retained size.
    ///
    /// The window accounting reads only `retained_bytes`; the store is passed
    /// through untouched, so an empty one is enough to exercise the partition.
    fn staged(plan: usize, retained_bytes: usize) -> (usize, LayeredSegmentStore, Vec<u64>, usize) {
        let store = LayeredSegmentBuilder::new()
            .freeze()
            .expect("an empty staging store freezes");
        (plan, store, Vec::new(), retained_bytes)
    }

    /// Collect the plan order of every window the accounting produces.
    fn window_plans(
        items: Vec<(usize, LayeredSegmentStore, Vec<u64>, usize)>,
        budget: usize,
    ) -> Vec<Vec<usize>> {
        let mut windows = Vec::new();
        merge_staged_trees(items, budget, |window| {
            windows.push(window.into_iter().map(|(plan, _, _)| plan).collect());
            Ok(())
        })
        .expect("the partition cannot fail");
        windows
    }

    #[test]
    fn a_byte_budget_splits_windows_without_reordering() {
        // Six bytes each against a ten-byte budget: every item overflows the
        // window it would join, so each becomes its own window.
        let split = window_plans((0..5).map(|plan| staged(plan, 6)).collect(), 10);
        assert_eq!(split, vec![vec![0], vec![1], vec![2], vec![3], vec![4]]);

        // A budget larger than the whole batch keeps one window in input order.
        let whole = window_plans((0..5).map(|plan| staged(plan, 6)).collect(), 100);
        assert_eq!(whole, vec![vec![0, 1, 2, 3, 4]]);
    }

    #[test]
    fn an_oversized_trace_gets_a_window_to_itself() {
        // The first item alone exceeds the budget; it must not be split and must
        // not absorb the items that follow it.
        let items = vec![staged(0, 50), staged(1, 1), staged(2, 1)];
        assert_eq!(window_plans(items, 10), vec![vec![0], vec![1, 2]]);
    }

    #[test]
    fn an_empty_batch_produces_no_window() {
        assert!(window_plans(Vec::new(), 10).is_empty());
    }
}
