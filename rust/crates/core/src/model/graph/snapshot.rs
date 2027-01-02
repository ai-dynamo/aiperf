// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Portable, runtime-independent snapshots of prepared graph inputs.
//!
//! A graph compiler produces a [`GraphInputBundle`]:
//! fully materialized trace programs plus immutable segment stores. This module
//! owns the cross-process representation of that data. It preserves source
//! recording material, replay controls, and concurrent lowering windows, but
//! deliberately excludes opened endpoints, drivers, and live call outputs.

use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;

use crate::segment_store::program::ProgramArena;
use crate::segment_store::{
    LayeredSegmentStore, SegmentError, SegmentStore, SegmentStoreArchive, SegmentStoreArchiveLimits,
};
use serde::{Deserialize, Serialize};

use crate::model::graph::driver::TraceDriverProvenance;
use crate::model::graph::input::{ConcurrentWindow, GraphInputBundle, GraphInputMetadata};
use crate::model::graph::model::{
    ExecutableGraphNode, GraphRecord, GraphTraceProgram, LlmRequestSpec,
};
const MAGIC: &[u8; 8] = b"AIPGS\0\0\0";
const FORMAT_VERSION: u32 = 5;
const DIGEST_BYTES: usize = 32;
const HEADER_BYTES: usize = MAGIC.len() + 4 + 8 + 8;

/// Limits applied before allocating while decoding a prepared graph snapshot.
///
/// The outer tar+zstd cache validates its manifest before calling this decoder.
/// These limits remain necessary for callers that consume extracted snapshot
/// members directly.
#[derive(Debug, Clone, Copy)]
pub struct PreparedGraphInputSnapshotLimits {
    /// Largest accepted or produced snapshot including its BLAKE3 footer.
    pub max_snapshot_bytes: usize,
    /// Largest accepted or produced JSON graph descriptor.
    pub max_descriptor_bytes: usize,
    /// Largest accepted or produced number of root graph programs.
    pub max_programs: usize,
    /// Largest accepted or produced number of concurrent graph windows.
    pub max_concurrent_windows: usize,
    /// Largest accepted or produced number of source-provenance blobs.
    pub max_source_provenance_blobs: usize,
    /// Limits applied to every nested immutable segment-store snapshot.
    pub segment_store: SegmentStoreArchiveLimits,
}

impl Default for PreparedGraphInputSnapshotLimits {
    fn default() -> Self {
        Self {
            max_snapshot_bytes: usize::MAX,
            max_descriptor_bytes: usize::MAX,
            max_programs: usize::MAX,
            max_concurrent_windows: usize::MAX,
            max_source_provenance_blobs: usize::MAX,
            segment_store: SegmentStoreArchiveLimits::default(),
        }
    }
}

/// Failure while capturing, decoding, or restoring a prepared graph snapshot.
#[derive(Debug, thiserror::Error)]
pub enum PreparedGraphInputSnapshotError {
    /// A nested immutable segment-store snapshot is invalid.
    #[error(transparent)]
    Segment(#[from] SegmentError),
    /// The descriptor cannot be encoded or decoded.
    #[error("invalid prepared graph snapshot descriptor: {0}")]
    Descriptor(#[from] serde_json::Error),
    /// The portable snapshot violates its versioned binary contract.
    #[error("invalid prepared graph snapshot: {0}")]
    Invalid(String),
}

type Result<T> = std::result::Result<T, PreparedGraphInputSnapshotError>;

/// A prepared graph input's opaque, versioned cross-process representation.
///
/// The snapshot retains only static graph materialization data. Restoring it
/// creates a fresh [`GraphInputBundle`] whose caller must pair it with newly
/// selected endpoint and driver factories.
#[derive(Clone, Debug)]
pub struct PreparedGraphInputSnapshot {
    descriptor: SnapshotDescriptor,
    segment_store: Vec<u8>,
    window_segment_stores: Vec<Vec<u8>>,
    source_snapshots: Vec<Vec<u8>>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SnapshotDescriptor {
    programs: Vec<SnapshotProgram>,
    metadata: GraphInputMetadata,
    concurrent_windows: Option<Vec<SnapshotWindow>>,
    source_snapshot_count: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SnapshotProgram {
    program: GraphTraceProgram,
    driver_provenance: Option<SnapshotTraceDriverProvenance>,
    profiling_raw_message_nodes: Vec<String>,
    warmup_raw_message_nodes: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SnapshotTraceDriverProvenance {
    source_digest: String,
    source_snapshot_index: usize,
    static_projection_digest: String,
    control_digest: String,
}

/// The immutable segment stores one snapshot references, decoded once.
///
/// Proving a snapshot and restoring its bundle both need these stores, so one
/// decode serves both instead of leaving two decoded payloads resident at the
/// peak of the second.
struct DecodedStores {
    primary: LayeredSegmentStore,
    windows: Vec<LayeredSegmentStore>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SnapshotWindow {
    window_index: usize,
    partial_graph: GraphRecord,
    raw_message_nodes: Vec<String>,
}

impl PreparedGraphInputSnapshot {
    /// Current strict prepared-graph snapshot format version.
    pub const FORMAT_VERSION: u32 = FORMAT_VERSION;

    /// Capture a graph bundle with default unbounded compatibility limits.
    pub fn from_bundle(bundle: &GraphInputBundle) -> Result<Self> {
        Self::from_bundle_with_limits(bundle, PreparedGraphInputSnapshotLimits::default())
    }

    /// Capture a graph bundle while enforcing caller-selected archive limits.
    ///
    /// Immutable trait-object stores are archived directly, preserving sealed
    /// chunks and refusing mutable unsealed content.
    pub fn from_bundle_with_limits(
        bundle: &GraphInputBundle,
        limits: PreparedGraphInputSnapshotLimits,
    ) -> Result<Self> {
        if bundle.programs.len() > limits.max_programs {
            return Err(invalid("program count exceeds configured limit"));
        }
        let window_count = bundle.concurrent_windows.as_ref().map_or(0, Vec::len);
        if window_count > limits.max_concurrent_windows {
            return Err(invalid("concurrent window count exceeds configured limit"));
        }

        let segment_store = encode_store(bundle.segments.as_ref(), limits.segment_store)?;
        let mut source_snapshots = Vec::new();
        let programs = bundle
            .programs
            .iter()
            .map(|program| SnapshotProgram::capture(program, &mut source_snapshots))
            .collect::<Vec<_>>();
        if source_snapshots.len() > limits.max_source_provenance_blobs {
            return Err(invalid(
                "source-provenance blob count exceeds configured limit",
            ));
        }

        let (concurrent_windows, window_segment_stores) = match &bundle.concurrent_windows {
            None => (None, Vec::new()),
            Some(windows) => {
                let mut descriptors = Vec::with_capacity(windows.len());
                let mut stores = Vec::with_capacity(windows.len());
                for window in windows {
                    descriptors.push(SnapshotWindow {
                        window_index: window.window_index,
                        partial_graph: window.partial_graph.clone(),
                        raw_message_nodes: raw_message_node_ids(&window.partial_graph),
                    });
                    stores.push(encode_store(
                        window.segments.as_ref(),
                        limits.segment_store,
                    )?);
                }
                (Some(descriptors), stores)
            }
        };

        let snapshot = Self {
            descriptor: SnapshotDescriptor {
                programs,
                metadata: bundle.metadata.clone(),
                concurrent_windows,
                source_snapshot_count: source_snapshots.len(),
            },
            segment_store,
            window_segment_stores,
            source_snapshots,
        };
        snapshot.validate_encode_limits(limits)?;
        snapshot.validate_static_data(limits)?;
        Ok(snapshot)
    }

    /// Decode and integrity-check a snapshot using default compatibility limits.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        Self::decode_with_limits(bytes, PreparedGraphInputSnapshotLimits::default())
    }

    /// Decode and integrity-check a snapshot before reconstructing graph input.
    pub fn decode_with_limits(
        bytes: &[u8],
        limits: PreparedGraphInputSnapshotLimits,
    ) -> Result<Self> {
        let snapshot = Self::parse(bytes, limits)?;
        snapshot.validate_encode_limits(limits)?;
        snapshot.validate_static_data(limits)?;
        Ok(snapshot)
    }

    /// Decode this snapshot and restore its bundle from one decode of every
    /// nested segment store.
    ///
    /// [`Self::decode`] followed by [`Self::restore`] decodes each nested
    /// archive twice — once to prove it and once to build the bundle — and both
    /// decoded payloads are resident at the peak of the second. Every worker
    /// that loads a prepared graph input pays that, so this entry point proves
    /// and restores from the same decoded stores.
    pub fn decode_and_restore(bytes: &[u8]) -> Result<GraphInputBundle> {
        Self::decode_and_restore_with_limits(bytes, PreparedGraphInputSnapshotLimits::default())
    }

    /// [`Self::decode_and_restore`] with caller-selected compatibility limits.
    pub fn decode_and_restore_with_limits(
        bytes: &[u8],
        limits: PreparedGraphInputSnapshotLimits,
    ) -> Result<GraphInputBundle> {
        let snapshot = Self::parse(bytes, limits)?;
        snapshot.validate_encode_limits(limits)?;
        let stores = snapshot.decode_stores(limits)?;
        snapshot.validate_static_data_with(&stores)?;
        snapshot.restore_with(stores)
    }

    /// Parse the versioned envelope without decoding the nested segment stores.
    fn parse(bytes: &[u8], limits: PreparedGraphInputSnapshotLimits) -> Result<Self> {
        if bytes.len() > limits.max_snapshot_bytes {
            return Err(invalid("snapshot exceeds configured byte limit"));
        }
        if bytes.len() < HEADER_BYTES + DIGEST_BYTES {
            return Err(invalid("snapshot is truncated before its footer"));
        }
        let payload_end = bytes
            .len()
            .checked_sub(DIGEST_BYTES)
            .ok_or_else(|| invalid("snapshot footer length underflow"))?;
        if blake3::hash(&bytes[..payload_end]).as_bytes() != &bytes[payload_end..] {
            return Err(invalid("snapshot integrity hash mismatch"));
        }
        if &bytes[..MAGIC.len()] != MAGIC {
            return Err(invalid("unrecognized snapshot magic"));
        }
        let version = read_u32(bytes, MAGIC.len(), "format version")?;
        if version != FORMAT_VERSION {
            return Err(invalid(format!(
                "unsupported graph snapshot format version {version}"
            )));
        }
        let descriptor_len = read_usize(bytes, MAGIC.len() + 4, "descriptor length")?;
        let segment_store_len = read_usize(bytes, MAGIC.len() + 4 + 8, "segment-store length")?;
        if descriptor_len > limits.max_descriptor_bytes {
            return Err(invalid("descriptor exceeds configured byte limit"));
        }
        if segment_store_len > limits.segment_store.max_archive_bytes {
            return Err(invalid("segment-store exceeds configured byte limit"));
        }
        let descriptor_start = HEADER_BYTES;
        let descriptor_end = descriptor_start
            .checked_add(descriptor_len)
            .ok_or_else(|| invalid("descriptor range overflows"))?;
        let segment_store_end = descriptor_end
            .checked_add(segment_store_len)
            .ok_or_else(|| invalid("segment-store range overflows"))?;
        if segment_store_end > payload_end {
            return Err(invalid("snapshot is truncated before its segment store"));
        }

        let descriptor = serde_json::from_slice(&bytes[descriptor_start..descriptor_end])?;
        validate_descriptor_limits(&descriptor, limits)?;
        let mut cursor = segment_store_end;
        let window_count = descriptor.concurrent_windows.as_ref().map_or(0, Vec::len);
        let mut window_segment_stores = Vec::with_capacity(window_count);
        for _ in 0..window_count {
            window_segment_stores.push(read_member(
                bytes,
                &mut cursor,
                payload_end,
                "concurrent-window segment store",
                limits.segment_store.max_archive_bytes,
            )?);
        }
        let mut source_snapshots = Vec::with_capacity(descriptor.source_snapshot_count);
        for _ in 0..descriptor.source_snapshot_count {
            source_snapshots.push(read_member(
                bytes,
                &mut cursor,
                payload_end,
                "source provenance",
                limits.max_snapshot_bytes,
            )?);
        }
        if cursor != payload_end {
            return Err(invalid("trailing bytes before snapshot integrity footer"));
        }

        Ok(Self {
            descriptor,
            segment_store: bytes[descriptor_end..segment_store_end].to_vec(),
            window_segment_stores,
            source_snapshots,
        })
    }

    /// Decode every nested segment-store archive this snapshot carries, once.
    fn decode_stores(&self, limits: PreparedGraphInputSnapshotLimits) -> Result<DecodedStores> {
        let primary =
            SegmentStoreArchive::decode_with_limits(&self.segment_store, limits.segment_store)?;
        let mut windows = Vec::with_capacity(self.window_segment_stores.len());
        for store in &self.window_segment_stores {
            windows.push(SegmentStoreArchive::decode_with_limits(
                store,
                limits.segment_store,
            )?);
        }
        Ok(DecodedStores { primary, windows })
    }

    /// Serialize this snapshot with a strict versioned header and BLAKE3 footer.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_with_limits(PreparedGraphInputSnapshotLimits::default())
    }

    /// Serialize this snapshot while enforcing caller-selected output limits.
    pub fn encode_with_limits(&self, limits: PreparedGraphInputSnapshotLimits) -> Result<Vec<u8>> {
        self.validate_encode_limits(limits)?;
        self.validate_static_data(limits)?;

        let descriptor = serde_json::to_vec(&self.descriptor)?;
        let descriptor_len = u64::try_from(descriptor.len())
            .map_err(|_| invalid("descriptor length exceeds u64"))?;
        let segment_store_len = u64::try_from(self.segment_store.len())
            .map_err(|_| invalid("segment-store length exceeds u64"))?;
        let mut total_len = HEADER_BYTES
            .checked_add(descriptor.len())
            .and_then(|length| length.checked_add(self.segment_store.len()))
            .ok_or_else(|| invalid("snapshot byte length overflows"))?;
        for member in self
            .window_segment_stores
            .iter()
            .chain(self.source_snapshots.iter())
        {
            total_len = total_len
                .checked_add(8)
                .and_then(|length| length.checked_add(member.len()))
                .ok_or_else(|| invalid("snapshot byte length overflows"))?;
        }
        total_len = total_len
            .checked_add(DIGEST_BYTES)
            .ok_or_else(|| invalid("snapshot footer length overflows"))?;
        if total_len > limits.max_snapshot_bytes {
            return Err(invalid("snapshot exceeds configured byte limit"));
        }

        let mut bytes = Vec::with_capacity(total_len);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        bytes.extend_from_slice(&descriptor_len.to_le_bytes());
        bytes.extend_from_slice(&segment_store_len.to_le_bytes());
        bytes.extend_from_slice(&descriptor);
        bytes.extend_from_slice(&self.segment_store);
        for member in self
            .window_segment_stores
            .iter()
            .chain(self.source_snapshots.iter())
        {
            let member_len =
                u64::try_from(member.len()).map_err(|_| invalid("member length exceeds u64"))?;
            bytes.extend_from_slice(&member_len.to_le_bytes());
            bytes.extend_from_slice(member);
        }
        let digest = blake3::hash(&bytes);
        bytes.extend_from_slice(digest.as_bytes());
        Ok(bytes)
    }

    /// Restore graph-owned static input for fresh runtime composition.
    ///
    /// This decodes and proves the snapshot's nested stores first, so it is
    /// only worth calling on a snapshot whose bytes are not already proven.
    /// [`Self::decode_and_restore`] proves and restores from one decode.
    pub fn restore(&self) -> Result<GraphInputBundle> {
        let stores = self.decode_stores(PreparedGraphInputSnapshotLimits::default())?;
        self.validate_static_data_with(&stores)?;
        self.restore_with(stores)
    }

    /// Build the bundle from stores this call already decoded and proved.
    fn restore_with(&self, stores: DecodedStores) -> Result<GraphInputBundle> {
        let programs = self
            .descriptor
            .programs
            .iter()
            .map(|program| program.restore(&self.source_snapshots))
            .collect::<Result<Vec<_>>>()?;
        let DecodedStores {
            primary,
            windows: window_stores,
        } = stores;
        let concurrent_windows = self
            .descriptor
            .concurrent_windows
            .as_ref()
            .map(|windows| {
                windows
                    .iter()
                    .zip(window_stores)
                    .map(|(window, segments)| {
                        let mut partial_graph = window.partial_graph.clone();
                        restore_raw_message_nodes(
                            &mut partial_graph,
                            &window.raw_message_nodes,
                            "concurrent window",
                        )?;
                        Ok(ConcurrentWindow {
                            window_index: window.window_index,
                            segments: Arc::new(segments) as Arc<dyn SegmentStore>,
                            partial_graph,
                        })
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;

        Ok(GraphInputBundle {
            programs,
            segments: Arc::new(primary),
            metadata: self.descriptor.metadata.clone(),
            concurrent_windows,
        })
    }

    /// Static input facts recorded at capture time and sealed by the snapshot digest.
    pub fn metadata(&self) -> &GraphInputMetadata {
        &self.descriptor.metadata
    }

    /// Borrow the primary nested versioned segment-store snapshot bytes.
    #[cfg(any(test, feature = "test-util"))]
    pub fn segment_store_bytes(&self) -> &[u8] {
        &self.segment_store
    }

    fn validate_encode_limits(&self, limits: PreparedGraphInputSnapshotLimits) -> Result<()> {
        validate_descriptor_limits(&self.descriptor, limits)?;
        if self.segment_store.len() > limits.segment_store.max_archive_bytes {
            return Err(invalid("segment-store exceeds configured byte limit"));
        }
        if self.window_segment_stores.len()
            != self
                .descriptor
                .concurrent_windows
                .as_ref()
                .map_or(0, Vec::len)
        {
            return Err(invalid(
                "concurrent-window descriptors and segment stores have different counts",
            ));
        }
        if self.source_snapshots.len() != self.descriptor.source_snapshot_count {
            return Err(invalid(
                "source-provenance descriptor count does not match stored members",
            ));
        }
        for store in &self.window_segment_stores {
            if store.len() > limits.segment_store.max_archive_bytes {
                return Err(invalid(
                    "concurrent-window segment store exceeds configured byte limit",
                ));
            }
        }
        let descriptor = serde_json::to_vec(&self.descriptor)?;
        if descriptor.len() > limits.max_descriptor_bytes {
            return Err(invalid("descriptor exceeds configured byte limit"));
        }
        Ok(())
    }

    fn validate_static_data(&self, limits: PreparedGraphInputSnapshotLimits) -> Result<()> {
        let stores = self.decode_stores(limits)?;
        self.validate_static_data_with(&stores)
    }

    /// Prove the descriptor's programs and windows against already-decoded stores.
    ///
    /// The caller supplies the stores so one decode can serve both this proof
    /// and the restore that follows it.
    fn validate_static_data_with(&self, stores: &DecodedStores) -> Result<()> {
        validate_metadata(&self.descriptor)?;
        for program in &self.descriptor.programs {
            program.validate(&self.source_snapshots)?;
        }
        // Every restored program clones its arena `Arc` from the descriptor,
        // which outlives this loop, so a shared arena keeps one address here.
        let mut proven = ProvenArenas::default();
        for program in &self.descriptor.programs {
            let restored = program.restore(&self.source_snapshots)?;
            validate_program_segments(&restored, &stores.primary, &mut proven)?;
        }
        if let Some(windows) = &self.descriptor.concurrent_windows {
            for (window, segments) in windows.iter().zip(&stores.windows) {
                // A window's raw message nodes are resolved into its partial
                // graph before it is validated, so a list naming no existing
                // request node is refused here rather than at restore time.
                let mut partial_graph = window.partial_graph.clone();
                restore_raw_message_nodes(
                    &mut partial_graph,
                    &window.raw_message_nodes,
                    "concurrent window",
                )?;
                validate_graph_segments(&partial_graph, segments, &mut ProvenArenas::default())?;
            }
        }
        Ok(())
    }
}

impl SnapshotProgram {
    fn capture(program: &GraphTraceProgram, source_snapshots: &mut Vec<Vec<u8>>) -> Self {
        let driver_provenance = program.driver.source_provenance().map(|provenance| {
            let source_snapshot_index = source_snapshots.len();
            source_snapshots.push(provenance.source_snapshot().to_vec());
            SnapshotTraceDriverProvenance::from_provenance(provenance, source_snapshot_index)
        });
        Self {
            program: program.clone(),
            driver_provenance,
            profiling_raw_message_nodes: raw_message_node_ids(&program.profiling.graph),
            warmup_raw_message_nodes: program
                .warmup
                .as_ref()
                .map_or_else(Vec::new, |warmup| raw_message_node_ids(&warmup.graph)),
        }
    }

    fn validate(&self, source_snapshots: &[Vec<u8>]) -> Result<()> {
        if let Some(provenance) = &self.driver_provenance {
            provenance.validate(source_snapshots)?;
        }
        validate_raw_message_node_ids(
            &self.program.profiling.graph,
            &self.profiling_raw_message_nodes,
            "profiling graph",
        )?;
        match (
            &self.program.warmup,
            self.warmup_raw_message_nodes.is_empty(),
        ) {
            (Some(warmup), _) => validate_raw_message_node_ids(
                &warmup.graph,
                &self.warmup_raw_message_nodes,
                "warmup graph",
            )?,
            (None, false) => return Err(invalid("raw-message nodes name an absent warmup graph")),
            (None, true) => {}
        }
        Ok(())
    }

    fn restore(&self, source_snapshots: &[Vec<u8>]) -> Result<GraphTraceProgram> {
        self.validate(source_snapshots)?;
        let mut program = self.program.clone();
        if let Some(provenance) = &self.driver_provenance {
            let source_snapshot = provenance.source_snapshot(source_snapshots)?;
            program.driver = program.driver.with_source_provenance(
                provenance.source_digest.clone(),
                source_snapshot,
                provenance.static_projection_digest.clone(),
                provenance.control_digest.clone(),
            );
        }
        restore_raw_message_nodes(
            &mut program.profiling.graph,
            &self.profiling_raw_message_nodes,
            "profiling graph",
        )?;
        if let Some(warmup) = &mut program.warmup {
            restore_raw_message_nodes(
                &mut warmup.graph,
                &self.warmup_raw_message_nodes,
                "warmup graph",
            )?;
        }
        Ok(program)
    }
}

impl SnapshotTraceDriverProvenance {
    fn from_provenance(provenance: &TraceDriverProvenance, source_snapshot_index: usize) -> Self {
        Self {
            source_digest: provenance.source_digest().to_string(),
            source_snapshot_index,
            static_projection_digest: provenance.static_projection_digest().to_string(),
            control_digest: provenance.control_digest().to_string(),
        }
    }

    fn validate(&self, source_snapshots: &[Vec<u8>]) -> Result<()> {
        self.source_snapshot(source_snapshots).map(drop)
    }

    fn source_snapshot<'a>(&self, source_snapshots: &'a [Vec<u8>]) -> Result<&'a [u8]> {
        source_snapshots
            .get(self.source_snapshot_index)
            .map(Vec::as_slice)
            .ok_or_else(|| invalid("driver provenance refers to an absent source snapshot"))
    }
}

fn encode_store(store: &dyn SegmentStore, limits: SegmentStoreArchiveLimits) -> Result<Vec<u8>> {
    SegmentStoreArchive::encode_with_limits(store, limits).map_err(Into::into)
}

fn validate_descriptor_limits(
    descriptor: &SnapshotDescriptor,
    limits: PreparedGraphInputSnapshotLimits,
) -> Result<()> {
    if descriptor.programs.len() > limits.max_programs {
        return Err(invalid("program count exceeds configured limit"));
    }
    let window_count = descriptor.concurrent_windows.as_ref().map_or(0, Vec::len);
    if window_count > limits.max_concurrent_windows {
        return Err(invalid("concurrent window count exceeds configured limit"));
    }
    if descriptor.source_snapshot_count > limits.max_source_provenance_blobs {
        return Err(invalid(
            "source-provenance blob count exceeds configured limit",
        ));
    }
    Ok(())
}

fn validate_metadata(descriptor: &SnapshotDescriptor) -> Result<()> {
    if descriptor.metadata.root_count != descriptor.programs.len() {
        return Err(invalid(
            "metadata root count does not match stored graph programs",
        ));
    }
    let node_count = descriptor
        .programs
        .iter()
        .map(|program| program.program.profiling.graph.llm_node_count())
        .sum::<usize>();
    if descriptor.metadata.node_count != node_count {
        return Err(invalid(
            "metadata node count does not match stored profiling graphs",
        ));
    }
    Ok(())
}

fn raw_message_node_ids(graph: &GraphRecord) -> Vec<String> {
    graph
        .nodes
        .iter()
        .filter_map(|(node_id, node)| {
            node.as_llm()
                .and_then(|node| node.request.as_ref())
                .filter(|request| request.uses_recorded_raw_messages())
                .map(|_| node_id.clone())
        })
        .collect()
}

fn validate_raw_message_node_ids(
    graph: &GraphRecord,
    node_ids: &[String],
    context: &str,
) -> Result<()> {
    let mut seen = BTreeSet::new();
    for node_id in node_ids {
        if !seen.insert(node_id) {
            return Err(invalid(format!(
                "{context} names raw-message node {node_id:?} more than once"
            )));
        }
        let Some(node) = graph
            .nodes
            .get(node_id)
            .and_then(ExecutableGraphNode::as_llm)
        else {
            return Err(invalid(format!(
                "{context} names unknown or non-LLM raw-message node {node_id:?}"
            )));
        };
        if node.request.is_none() {
            return Err(invalid(format!(
                "{context} raw-message node {node_id:?} has no request fields"
            )));
        }
    }
    Ok(())
}

fn restore_raw_message_nodes(
    graph: &mut GraphRecord,
    node_ids: &[String],
    context: &str,
) -> Result<()> {
    validate_raw_message_node_ids(graph, node_ids, context)?;
    for node_id in node_ids {
        let Some(node) = Arc::make_mut(&mut graph.nodes)
            .get_mut(node_id)
            .and_then(ExecutableGraphNode::as_llm_mut)
        else {
            return Err(invalid(format!(
                "{context} lost raw-message node {node_id:?} during restore"
            )));
        };
        let Some(request) = node.request.take() else {
            return Err(invalid(format!(
                "{context} raw-message node {node_id:?} lost its request fields during restore"
            )));
        };
        node.request = Some(LlmRequestSpec::raw_messages(
            request.tools,
            request.model,
            request.additional_body,
        ));
    }
    Ok(())
}

/// Program arenas already proven against the one segment store of a single
/// validation pass.
///
/// A compiler may hand every trace of a bundle the same `Arc<ProgramArena>`:
/// the WEKA merge imports all traces into one arena and clones that `Arc` into
/// every trace's graph (and the warmup phase clones it again). Proving the arena
/// once per graph would then re-validate the whole corpus once per trace, which
/// is quadratic in the trace count. The arena proof and the splice-key check are
/// pure functions of the arena, the channel table and the store, so one proof
/// per shared allocation is exactly as strong as one per graph.
///
/// Keys are allocation addresses, so a value must not outlive the graphs it was
/// filled from (a freed address could be reused by a different arena), and it
/// must only ever be used with the one store it was filled against.
#[derive(Default)]
struct ProvenArenas {
    arenas: HashSet<*const ProgramArena>,
    splice_keys: HashSet<(*const ProgramArena, *const Vec<String>)>,
}

fn validate_program_segments(
    program: &GraphTraceProgram,
    segments: &dyn SegmentStore,
    proven: &mut ProvenArenas,
) -> Result<()> {
    validate_graph_segments(&program.profiling.graph, segments, proven)?;
    if let Some(warmup) = &program.warmup {
        validate_graph_segments(&warmup.graph, segments, proven)?;
    }
    Ok(())
}

fn validate_graph_segments(
    graph: &GraphRecord,
    segments: &dyn SegmentStore,
    proven: &mut ProvenArenas,
) -> Result<()> {
    crate::model::graph::validate::validate_output_retention(graph)
        .map_err(|error| invalid(error.to_string()))?;
    let arena = Arc::as_ptr(&graph.programs);
    if !proven.arenas.contains(&arena) {
        graph.programs.validate(segments)?;
        proven.arenas.insert(arena);
    }
    let mut names = BTreeSet::new();
    for name in graph.program_channels.iter() {
        if !names.insert(name) {
            return Err(invalid("duplicate graph prompt channel name"));
        }
        if !graph.state.contains_key(name) {
            return Err(invalid("graph prompt names an undeclared channel"));
        }
    }
    let splice_scope = (arena, Arc::as_ptr(&graph.program_channels));
    if !proven.splice_keys.contains(&splice_scope) {
        for program in graph.programs.ids() {
            for key in graph.programs.splice_keys(program)? {
                if graph.program_channels.get(key.0 as usize).is_none() {
                    return Err(invalid("graph prompt has an unknown channel key"));
                }
            }
        }
        proven.splice_keys.insert(splice_scope);
    }
    for (node_id, node) in graph.nodes.iter() {
        let Some(node) = node.as_llm() else {
            continue;
        };
        graph.programs.node(node.program)?;
        crate::model::graph::validate::validate_current_turn_messages(
            node,
            &graph.programs,
            segments,
        )
        .map_err(|error| invalid(format!("graph node {node_id:?}: {error}")))?;
        if let Some(request) = &node.request {
            for (handle, field) in [
                (request.tools, "tools"),
                (request.additional_body, "additional body"),
            ] {
                if let Some(handle) = handle {
                    require_segment_handle(segments, handle, node_id, field)?;
                }
            }
        }
        if let Some(handle) = node.recorded_assistant_response {
            require_segment_handle(segments, handle, node_id, "recorded assistant response")?;
        }
    }
    Ok(())
}

fn require_segment_handle(
    segments: &dyn SegmentStore,
    handle: crate::model::exchange::endpoint::Handle,
    node_id: &str,
    field: &str,
) -> Result<()> {
    if segments.node(handle).is_none() {
        return Err(invalid(format!(
            "graph node {node_id:?} has unknown {field} segment handle {handle}"
        )));
    }
    Ok(())
}

fn read_member(
    bytes: &[u8],
    cursor: &mut usize,
    payload_end: usize,
    name: &str,
    max_len: usize,
) -> Result<Vec<u8>> {
    let member_len = read_usize(bytes, *cursor, &format!("{name} length"))?;
    if member_len > max_len {
        return Err(invalid(format!("{name} exceeds configured byte limit")));
    }
    *cursor = cursor
        .checked_add(8)
        .ok_or_else(|| invalid(format!("{name} length offset overflows")))?;
    let end = cursor
        .checked_add(member_len)
        .ok_or_else(|| invalid(format!("{name} range overflows")))?;
    if end > payload_end {
        return Err(invalid(format!("snapshot is truncated before {name}")));
    }
    let member = bytes[*cursor..end].to_vec();
    *cursor = end;
    Ok(member)
}

fn read_u32(bytes: &[u8], offset: usize, name: &str) -> Result<u32> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| invalid(format!("{name} offset overflows")))?;
    let range = bytes
        .get(offset..end)
        .and_then(<[u8]>::first_chunk::<4>)
        .ok_or_else(|| invalid(format!("snapshot is truncated before {name}")))?;
    Ok(u32::from_le_bytes(*range))
}

fn read_usize(bytes: &[u8], offset: usize, name: &str) -> Result<usize> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| invalid(format!("{name} offset overflows")))?;
    let range = bytes
        .get(offset..end)
        .and_then(<[u8]>::first_chunk::<8>)
        .ok_or_else(|| invalid(format!("snapshot is truncated before {name}")))?;
    let value = u64::from_le_bytes(*range);
    usize::try_from(value).map_err(|_| invalid(format!("{name} does not fit this platform")))
}

fn invalid(message: impl Into<String>) -> PreparedGraphInputSnapshotError {
    PreparedGraphInputSnapshotError::Invalid(message.into())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use crate::segment_store::{LayeredSegmentBuilder, SegmentStore};
    use bytes::Bytes;

    use super::{PreparedGraphInputSnapshot, PreparedGraphInputSnapshotLimits};
    use crate::model::graph::driver::{TraceDriverSpec, TraceEnvironmentSpec};
    use crate::model::graph::input::{
        ConcurrentWindow, GraphInputBundle, GraphInputMetadata, GraphInputWarning,
    };
    use crate::model::graph::model::{
        ExecutableGraphNode, GraphRecord, GraphTracePlan, GraphTraceProgram, LlmNode,
        LlmRequestSpec, TraceRecord,
    };

    fn current_scope_bundle() -> (
        GraphInputBundle,
        [crate::model::exchange::endpoint::Handle; 2],
        crate::model::exchange::endpoint::Handle,
        crate::model::exchange::endpoint::Handle,
    ) {
        use crate::segment_store::program::{ProgramBuilder, PromptItem};
        let mut base = LayeredSegmentBuilder::new();
        let history = base
            .intern_message(
                "user",
                Bytes::from_static(br#"{"role":"user","content":"history"}"#),
                Vec::new(),
            )
            .unwrap();
        let base = Arc::new(base.freeze().unwrap());
        let mut store = LayeredSegmentBuilder::over(base).unwrap();
        let first = store
            .intern_message(
                "user",
                Bytes::from_static(br#"{"role":"user","content":"current-first"}"#),
                Vec::new(),
            )
            .unwrap();
        let second = store
            .intern_message(
                "user",
                Bytes::from_static(br#"{"role":"user","content":"current-second"}"#),
                Vec::new(),
            )
            .unwrap();
        let outside = store
            .intern_message(
                "user",
                Bytes::from_static(br#"{"role":"user","content":"other-scope"}"#),
                Vec::new(),
            )
            .unwrap();
        let raw = store
            .intern_raw(Bytes::from_static(
                br#"{"role":"user","content":"raw-not-message"}"#,
            ))
            .unwrap();
        let segments = Arc::new(store.freeze().unwrap());
        let mut programs = ProgramBuilder::new();
        let prefix = programs
            .node(
                None,
                &[PromptItem::Seg(segments.view(history).unwrap())],
                0,
                0,
                segments.as_ref(),
            )
            .unwrap();
        let known = programs
            .node(
                Some(prefix),
                &[
                    PromptItem::Seg(segments.view(first).unwrap()),
                    PromptItem::Seg(segments.view(second).unwrap()),
                ],
                0,
                0,
                segments.as_ref(),
            )
            .unwrap();
        let empty = programs
            .node(Some(prefix), &[], 0, 0, segments.as_ref())
            .unwrap();
        assert_eq!(
            empty, prefix,
            "empty extension actually collapses to history"
        );
        let mut graph = GraphRecord {
            programs: programs.finish(),
            ..GraphRecord::default()
        };
        for (id, program, current) in [
            ("known", known, Some(vec![first, second])),
            ("empty", empty, Some(Vec::new())),
            ("unknown", prefix, None),
        ] {
            let mut node: LlmNode =
                serde_json::from_value(serde_json::json!({"output":"reply"})).unwrap();
            node.program = program;
            node.current_turn_messages = current;
            node.request = Some(LlmRequestSpec::raw_messages(None, None, None));
            Arc::make_mut(&mut graph.nodes).insert(id.into(), node.into());
        }
        let plan = GraphTracePlan {
            graph,
            trace: TraceRecord {
                id: "current-scope".into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: None,
        };
        let mut program = GraphTraceProgram::static_graph(plan);
        program.warmup = Some(program.profiling.clone());
        (
            GraphInputBundle {
                programs: vec![program],
                segments,
                metadata: GraphInputMetadata {
                    format: "scope-fixture".into(),
                    root_count: 1,
                    node_count: 3,
                    warning_facts: Vec::new(),
                },
                concurrent_windows: None,
            },
            [first, second],
            outside,
            raw,
        )
    }

    #[test]
    fn current_turn_scope_round_trip_preserves_all_states_in_both_phases() {
        let (bundle, known, _, _) = current_scope_bundle();
        let bytes = PreparedGraphInputSnapshot::from_bundle(&bundle)
            .unwrap()
            .encode()
            .unwrap();
        assert_eq!(
            bytes,
            PreparedGraphInputSnapshot::from_bundle(&bundle)
                .unwrap()
                .encode()
                .unwrap(),
            "reusing the frozen store is deterministic"
        );
        let restored = PreparedGraphInputSnapshot::decode(&bytes)
            .unwrap()
            .restore()
            .unwrap();
        let program = &restored.programs[0];
        for phase in [&program.profiling, program.warmup.as_ref().unwrap()] {
            assert_eq!(
                phase.graph.nodes["known"]
                    .as_llm()
                    .unwrap()
                    .current_turn_messages
                    .as_deref(),
                Some(known.as_slice())
            );
            assert_eq!(
                phase.graph.nodes["empty"]
                    .as_llm()
                    .unwrap()
                    .current_turn_messages
                    .as_deref(),
                Some(&[] as &[crate::model::exchange::endpoint::Handle])
            );
            assert!(
                phase.graph.nodes["unknown"]
                    .as_llm()
                    .unwrap()
                    .current_turn_messages
                    .is_none()
            );
            for node in phase
                .graph
                .nodes
                .values()
                .filter_map(ExecutableGraphNode::as_llm)
            {
                assert!(node.request.as_ref().unwrap().uses_recorded_raw_messages());
                crate::model::graph::validate::validate_current_turn_messages(
                    node,
                    &phase.graph.programs,
                    restored.segments.as_ref(),
                )
                .unwrap();
            }
        }
        for handle in known {
            assert_eq!(
                restored
                    .segments
                    .bytes(restored.segments.view(handle).unwrap())
                    .unwrap(),
                bundle
                    .segments
                    .bytes(bundle.segments.view(handle).unwrap())
                    .unwrap()
            );
        }
    }

    #[test]
    fn current_turn_scope_rejects_bad_handles_kind_order_and_foreign_scope() {
        use crate::model::exchange::endpoint::Handle;
        let (mut bundle, [first, second], outside, raw) = current_scope_bundle();
        for (handles, reason) in [
            (
                vec![Handle::from_parts(99, 0), second],
                "invalid current message handle",
            ),
            (vec![raw, second], "must contain a compiled message"),
            (vec![outside, second], "ordered own-item"),
            (vec![second, first], "ordered own-item"),
            (vec![first, first], "ordered own-item"),
            (
                vec![first],
                "exactly the program's own static message items",
            ),
        ] {
            Arc::make_mut(&mut bundle.programs[0].profiling.graph.nodes)
                .get_mut("known")
                .unwrap()
                .as_llm_mut()
                .unwrap()
                .current_turn_messages = Some(handles);
            let error = PreparedGraphInputSnapshot::from_bundle(&bundle)
                .unwrap_err()
                .to_string();
            assert!(error.contains(reason), "{error}");
        }
    }

    #[test]
    fn current_turn_scope_reordered_descriptor_is_rejected_during_decode() {
        let (bundle, _, _, _) = current_scope_bundle();
        let mut bytes = PreparedGraphInputSnapshot::from_bundle(&bundle)
            .unwrap()
            .encode()
            .unwrap();
        let descriptor_len =
            super::read_usize(&bytes, super::MAGIC.len() + 4, "descriptor length").unwrap();
        let range = super::HEADER_BYTES..super::HEADER_BYTES + descriptor_len;
        let mut descriptor: serde_json::Value =
            serde_json::from_slice(&bytes[range.clone()]).unwrap();
        descriptor
            .pointer_mut("/programs/0/program/profiling/graph/nodes/known/current_turn_messages")
            .unwrap()
            .as_array_mut()
            .unwrap()
            .reverse();
        let corrupted = serde_json::to_vec(&descriptor).unwrap();
        assert_eq!(corrupted.len(), descriptor_len);
        bytes[range].copy_from_slice(&corrupted);
        let payload_end = bytes.len() - super::DIGEST_BYTES;
        let digest = blake3::hash(&bytes[..payload_end]);
        bytes[payload_end..].copy_from_slice(digest.as_bytes());
        let error = PreparedGraphInputSnapshot::decode(&bytes)
            .unwrap_err()
            .to_string();
        assert!(error.contains("ordered own-item"), "{error}");
    }

    #[test]
    fn compiled_prompt_channels_fail_closed_at_the_snapshot_boundary() {
        use crate::segment_store::program::{ProgramBuilder, PromptItem, SpliceKey};

        let store = crate::segment_store::LayeredSegmentStore::default();
        let mut programs = ProgramBuilder::new();
        programs
            .node(None, &[PromptItem::Splice(SpliceKey(0))], 0, 0, &store)
            .unwrap();
        let mut graph = GraphRecord {
            programs: programs.finish(),
            ..GraphRecord::default()
        };
        assert!(
            super::validate_graph_segments(&graph, &store, &mut super::ProvenArenas::default())
                .is_err()
        );
        graph.program_channels = Arc::new(vec!["reply".into()]);
        assert!(
            super::validate_graph_segments(&graph, &store, &mut super::ProvenArenas::default())
                .is_err()
        );
        Arc::make_mut(&mut graph.state).insert("reply".into(), Default::default());
        super::validate_graph_segments(&graph, &store, &mut super::ProvenArenas::default())
            .unwrap();
        graph.program_channels = Arc::new(vec!["reply".into(), "reply".into()]);
        assert!(
            super::validate_graph_segments(&graph, &store, &mut super::ProvenArenas::default())
                .is_err()
        );
    }

    /// Store wrapper that counts byte reads, so a test can tell how many times
    /// the program arena was walked without timing anything.
    struct ReadCountingStore<'a> {
        inner: &'a crate::segment_store::LayeredSegmentStore,
        reads: std::sync::atomic::AtomicUsize,
    }

    impl<'a> ReadCountingStore<'a> {
        fn new(inner: &'a crate::segment_store::LayeredSegmentStore) -> Self {
            Self {
                inner,
                reads: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn reads(&self) -> usize {
            self.reads.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    impl SegmentStore for ReadCountingStore<'_> {
        fn node(
            &self,
            handle: crate::model::exchange::endpoint::Handle,
        ) -> Option<crate::segment_store::NodeView<'_>> {
            self.inner.node(handle)
        }
        fn bytes(
            &self,
            view: crate::segment_store::program::ByteView,
        ) -> crate::segment_store::error::SegmentResult<&[u8]> {
            self.reads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.bytes(view)
        }
        fn shared(
            &self,
            view: crate::segment_store::program::ByteView,
        ) -> crate::segment_store::error::SegmentResult<Bytes> {
            self.inner.shared(view)
        }
        fn snapshot(
            &self,
        ) -> crate::segment_store::error::SegmentResult<crate::segment_store::LayeredSegmentStore>
        {
            self.inner.snapshot()
        }
        fn snapshot_layout(&self) -> crate::segment_store::SnapshotLayout {
            self.inner.snapshot_layout()
        }
        fn view_layer(
            &self,
            view: crate::segment_store::program::ByteView,
        ) -> crate::segment_store::error::SegmentResult<u32> {
            self.inner.view_layer(view)
        }
        fn handles(
            &self,
        ) -> Box<dyn Iterator<Item = crate::model::exchange::endpoint::Handle> + '_> {
            self.inner.handles()
        }
        fn len(&self) -> usize {
            self.inner.len()
        }
    }

    /// A chain of message programs over a fresh store, plus a one-node graph
    /// per program id that reads nothing from the store itself, so every byte
    /// read during validation comes from proving the arena.
    fn shared_arena_fixture() -> (
        crate::segment_store::LayeredSegmentStore,
        Arc<crate::segment_store::program::ProgramArena>,
        crate::segment_store::program::ProgramId,
    ) {
        use crate::segment_store::program::{ProgramBuilder, PromptItem};
        let mut builder = LayeredSegmentBuilder::new();
        let handles = (0..4)
            .map(|index| {
                builder
                    .intern_message(
                        "user",
                        Bytes::from(format!(r#"{{"role":"user","content":"turn-{index}"}}"#)),
                        Vec::new(),
                    )
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let segments = builder.freeze().unwrap();
        let mut programs = ProgramBuilder::new();
        let mut tip = None;
        for handle in handles {
            tip = Some(
                programs
                    .node(
                        tip,
                        &[PromptItem::Seg(segments.view(handle).unwrap())],
                        0,
                        0,
                        &segments,
                    )
                    .unwrap(),
            );
        }
        (segments, programs.finish(), tip.unwrap())
    }

    fn trace_over(
        arena: &Arc<crate::segment_store::program::ProgramArena>,
        program: crate::segment_store::program::ProgramId,
    ) -> GraphTraceProgram {
        let mut node: LlmNode =
            serde_json::from_value(serde_json::json!({"output": "reply"})).unwrap();
        node.program = program;
        let mut graph = GraphRecord {
            programs: Arc::clone(arena),
            ..GraphRecord::default()
        };
        Arc::make_mut(&mut graph.state).insert("reply".into(), Default::default());
        Arc::make_mut(&mut graph.nodes).insert("call".into(), node.into());
        let mut trace = GraphTraceProgram::static_graph(GraphTracePlan {
            graph,
            trace: TraceRecord {
                id: "shared-arena".into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: None,
        });
        trace.warmup = Some(trace.profiling.clone());
        trace
    }

    /// Store reads spent validating `traces` against one fresh pass.
    fn validation_reads(
        segments: &crate::segment_store::LayeredSegmentStore,
        traces: &[GraphTraceProgram],
    ) -> usize {
        let store = ReadCountingStore::new(segments);
        let mut proven = super::ProvenArenas::default();
        for trace in traces {
            super::validate_program_segments(trace, &store, &mut proven).unwrap();
        }
        store.reads()
    }

    /// Guards the WEKA graph corpus against a validation stall: the WEKA merge hands every
    /// trace (and its warmup phase) the same `Arc<ProgramArena>`, and snapshot
    /// validation must prove that whole arena once rather than once per graph, so preparing
    /// the 393-trace corpus does not re-parse every message hundreds of times. Counting
    /// store reads instead of timing keeps this deterministic: a shared arena
    /// costs the same however many traces share it, while distinct arenas are
    /// each still proven.
    #[test]
    fn an_arena_shared_by_many_traces_is_proven_once_per_validation_pass() {
        let (segments, arena, tip) = shared_arena_fixture();
        let one = validation_reads(&segments, &[trace_over(&arena, tip)]);
        assert!(one > 0, "proving the arena must read its message bytes");

        let shared = (0..64).map(|_| trace_over(&arena, tip)).collect::<Vec<_>>();
        assert_eq!(
            validation_reads(&segments, &shared),
            one,
            "64 traces sharing one arena must prove it once, not 64 (or 128) times"
        );

        let copy = Arc::new((*arena).clone());
        assert!(!Arc::ptr_eq(&arena, &copy));
        assert_eq!(
            validation_reads(
                &segments,
                &[trace_over(&arena, tip), trace_over(&copy, tip)]
            ),
            2 * one,
            "a distinct arena allocation is never covered by another's proof"
        );
    }

    /// The per-pass proof only skips arenas that already passed: an arena that
    /// fails against the store fails for every trace that shares it.
    #[test]
    fn a_shared_arena_that_fails_validation_is_never_recorded_as_proven() {
        let (_, arena, tip) = shared_arena_fixture();
        let empty = crate::segment_store::LayeredSegmentStore::default();
        let trace = trace_over(&arena, tip);
        let mut proven = super::ProvenArenas::default();
        for _ in 0..2 {
            assert!(super::validate_program_segments(&trace, &empty, &mut proven).is_err());
        }
        assert!(proven.arenas.is_empty());
    }

    #[test]
    fn snapshot_round_trip_preserves_unused_output_markers() {
        for unused_output in [true, false] {
            let segments = Arc::new(crate::segment_store::LayeredSegmentStore::default());
            let mut programs = crate::segment_store::program::ProgramBuilder::new();
            let program = programs.node(None, &[], 0, 0, segments.as_ref()).unwrap();
            let mut graph: GraphRecord = serde_json::from_value(serde_json::json!({
                "state": {"reply": {"type":"messages", "reducer":"overwrite", "unused_output":unused_output}},
                "nodes": {"call": {"output":"reply", "program":program}},
                "edges": [
                    {"edge_type":"static", "source":"START", "target":"call"},
                    {"edge_type":"static", "source":"call", "target":"END"}
                ]
            })).unwrap();
            graph.programs = programs.finish();
            let bundle = GraphInputBundle {
                programs: vec![GraphTraceProgram::static_graph(GraphTracePlan {
                    graph,
                    trace: TraceRecord {
                        id: "retention-round-trip".into(),
                        graph_ref: None,
                        initial_state: BTreeMap::new(),
                    },
                    arrival_offset_ns: None,
                })],
                segments,
                metadata: GraphInputMetadata {
                    format: "fixture".into(),
                    root_count: 1,
                    node_count: 1,
                    warning_facts: vec![],
                },
                concurrent_windows: None,
            };
            let encoded = PreparedGraphInputSnapshot::from_bundle(&bundle)
                .unwrap()
                .encode()
                .unwrap();
            let restored = PreparedGraphInputSnapshot::decode(&encoded)
                .unwrap()
                .restore()
                .unwrap();
            assert_eq!(
                restored.programs[0].profiling.graph.state["reply"].unused_output,
                unused_output
            );
        }
    }

    #[test]
    fn serialized_unused_output_splice_is_rejected_on_restore() {
        use crate::segment_store::program::{ProgramBuilder, PromptItem, SpliceKey};
        let segments = Arc::new(crate::segment_store::LayeredSegmentStore::default());
        let mut programs = ProgramBuilder::new();
        let program = programs
            .node(
                None,
                &[PromptItem::Splice(SpliceKey(0))],
                0,
                0,
                segments.as_ref(),
            )
            .unwrap();
        let mut graph: GraphRecord = serde_json::from_value(serde_json::json!({
            "state": {"reply": {"type":"messages", "reducer":"overwrite"}},
            "nodes": {"consumer": {"output":"reply", "program":program}}
        }))
        .unwrap();
        graph.programs = programs.finish();
        graph.program_channels = Arc::new(vec!["reply".into()]);
        let bundle = GraphInputBundle {
            programs: vec![GraphTraceProgram {
                report_session_num: None,
                request_identity: None,
                profiling: GraphTracePlan {
                    graph,
                    trace: TraceRecord {
                        id: "retention-restore".into(),
                        graph_ref: None,
                        initial_state: BTreeMap::new(),
                    },
                    arrival_offset_ns: None,
                },
                warmup: None,
                environment: None,
                replay: None,
                driver: TraceDriverSpec::recorded_replay(),
            }],
            segments,
            metadata: GraphInputMetadata {
                format: "fixture".into(),
                root_count: 1,
                node_count: 1,
                warning_facts: vec![],
            },
            concurrent_windows: None,
        };
        let bytes = PreparedGraphInputSnapshot::from_bundle(&bundle)
            .unwrap()
            .encode()
            .unwrap();
        let mut decoded = PreparedGraphInputSnapshot::decode(&bytes).unwrap();
        decoded.restore().unwrap();
        Arc::make_mut(&mut decoded.descriptor.programs[0].program.profiling.graph.state)
            .get_mut("reply")
            .unwrap()
            .unused_output = true;
        let error = decoded
            .restore()
            .err()
            .expect("marked splice must fail restore")
            .to_string();
        assert!(error.contains("unused_output"), "{error}");
    }

    #[test]
    fn round_trip_preserves_static_replay_material_and_concurrent_windows() {
        let mut store = LayeredSegmentBuilder::new();
        let prompt = store
            .intern_raw(Bytes::from_static(
                br#"[{"role":"user","content":"hello"}]"#,
            ))
            .unwrap();
        let compiled_prompt =
            crate::model::graph::segment::compile_message_array(&mut store, prompt).unwrap()[0];
        let tools = store
            .intern_raw(Bytes::from_static(
                br#"[{"type":"function","function":{"name":"tool"}}]"#,
            ))
            .unwrap();
        let response = store
            .intern_raw(Bytes::from_static(
                br#"{"role":"assistant","content":"source"}"#,
            ))
            .unwrap();
        let window_segments = Arc::new(store.freeze().unwrap());
        let mut final_store = LayeredSegmentBuilder::over(window_segments.clone()).unwrap();
        final_store.new_layer().unwrap();
        let additional_body = final_store
            .intern_raw(Bytes::from_static(br#"{"metadata":{"trace":"fixture"}}"#))
            .unwrap();
        let final_segments = Arc::new(final_store.freeze().unwrap());

        let mut graph = GraphRecord::default();
        let mut programs = crate::segment_store::program::ProgramBuilder::new();
        let program = programs
            .node(
                None,
                &[crate::segment_store::program::PromptItem::Seg(
                    final_segments.view(compiled_prompt).unwrap(),
                )],
                0,
                0,
                final_segments.as_ref(),
            )
            .unwrap();
        graph.programs = programs.finish();
        Arc::make_mut(&mut graph.nodes).insert(
            "call".into(),
            ExecutableGraphNode::Llm(LlmNode {
                output: "reply".into(),
                streaming: true,
                inputs: Vec::new(),
                min_start_delay_us: None,
                max_tokens: Some(4),
                program,
                request: Some(LlmRequestSpec::raw_messages(
                    Some(tools),
                    Some("recorded-model".into()),
                    Some(additional_body),
                )),
                recorded_assistant_response: Some(response),
                current_turn_messages: None,
                metadata: BTreeMap::new(),
            }),
        );
        let program = GraphTraceProgram {
            report_session_num: Some(73),
            request_identity: None,
            profiling: GraphTracePlan {
                graph: graph.clone(),
                trace: TraceRecord {
                    id: "trace-1".into(),
                    graph_ref: None,
                    initial_state: BTreeMap::new(),
                },
                arrival_offset_ns: Some(42),
            },
            warmup: None,
            environment: Some(TraceEnvironmentSpec {
                kind: "fixture".into(),
                data: BTreeMap::new(),
            }),
            replay: None,
            driver: TraceDriverSpec::recorded_replay().with_source_provenance(
                "source-digest".into(),
                b"source snapshot bytes",
                "projection-digest".into(),
                "control-digest".into(),
            ),
        };
        let mut window_graph = graph.clone();
        Arc::make_mut(&mut window_graph.nodes)
            .get_mut("call")
            .expect("fixture contains call node")
            .as_llm_mut()
            .expect("fixture call is an LLM node")
            .request
            .as_mut()
            .expect("fixture call has request fields")
            .additional_body = None;
        let bundle = GraphInputBundle {
            programs: vec![program],
            segments: final_segments,
            metadata: GraphInputMetadata {
                format: "recorded_fixture".into(),
                root_count: 1,
                node_count: 1,
                warning_facts: vec![GraphInputWarning::new("fixture", BTreeMap::new())],
            },
            concurrent_windows: Some(vec![ConcurrentWindow {
                window_index: 0,
                segments: window_segments,
                partial_graph: window_graph,
            }]),
        };

        let snapshot = PreparedGraphInputSnapshot::from_bundle(&bundle).unwrap();
        let encoded = snapshot.encode().unwrap();
        let restored = PreparedGraphInputSnapshot::decode(&encoded)
            .unwrap()
            .restore()
            .unwrap();
        let restored_program = &restored.programs[0];
        assert_eq!(restored_program.report_session_num, Some(73));
        let request = restored_program.profiling.graph.nodes["call"]
            .as_llm()
            .unwrap()
            .request
            .as_ref()
            .unwrap();
        assert!(request.uses_recorded_raw_messages());
        let provenance = restored_program.driver.source_provenance().unwrap();
        assert_eq!(provenance.source_snapshot(), b"source snapshot bytes");
        assert_eq!(provenance.static_projection_digest(), "projection-digest");
        assert_eq!(provenance.control_digest(), "control-digest");
        assert_eq!(
            restored_program.profiling.graph.nodes["call"]
                .as_llm()
                .unwrap()
                .recorded_assistant_response,
            Some(response)
        );
        let restored_window = &restored.concurrent_windows.as_ref().unwrap()[0].segments;
        let original_window = &bundle.concurrent_windows.as_ref().unwrap()[0].segments;
        assert_eq!(
            restored_window.required_node(prompt).unwrap().metadata,
            original_window.required_node(prompt).unwrap().metadata
        );
        assert_eq!(
            restored_window
                .bytes(restored_window.view(prompt).unwrap())
                .unwrap(),
            original_window
                .bytes(original_window.view(prompt).unwrap())
                .unwrap()
        );
        assert_eq!(
            restored
                .segments
                .bytes(restored.segments.view(additional_body).unwrap())
                .unwrap(),
            bundle
                .segments
                .bytes(bundle.segments.view(additional_body).unwrap())
                .unwrap()
        );
    }

    #[test]
    fn decode_rejects_corrupt_or_unsupported_snapshot() {
        let bundle = GraphInputBundle {
            programs: Vec::new(),
            segments: Arc::new(crate::segment_store::LayeredSegmentStore::default()),
            metadata: GraphInputMetadata {
                format: "empty".into(),
                root_count: 0,
                node_count: 0,
                warning_facts: Vec::new(),
            },
            concurrent_windows: Some(Vec::new()),
        };
        let snapshot = PreparedGraphInputSnapshot::from_bundle(&bundle).unwrap();
        let segment_store_len = snapshot.segment_store_bytes().len();
        let encoded = snapshot.encode().unwrap();
        let mut tampered = encoded.clone();
        tampered[16] ^= 0x80;
        assert!(PreparedGraphInputSnapshot::decode(&tampered).is_err());

        assert_eq!(PreparedGraphInputSnapshot::FORMAT_VERSION, 5);
        for old_version in [1_u32, 2, 3, 4] {
            let mut unsupported = encoded.clone();
            unsupported[8..12].copy_from_slice(&old_version.to_le_bytes());
            let payload_end = unsupported.len() - super::DIGEST_BYTES;
            let digest = blake3::hash(&unsupported[..payload_end]);
            unsupported[payload_end..].copy_from_slice(digest.as_bytes());
            assert!(
                PreparedGraphInputSnapshot::decode(&unsupported)
                    .err()
                    .unwrap()
                    .to_string()
                    .contains(&format!(
                        "unsupported graph snapshot format version {old_version}"
                    ))
            );
        }

        let limits = PreparedGraphInputSnapshotLimits {
            max_snapshot_bytes: encoded.len(),
            segment_store: crate::segment_store::SegmentStoreArchiveLimits {
                max_archive_bytes: segment_store_len - 1,
                ..crate::segment_store::SegmentStoreArchiveLimits::default()
            },
            ..PreparedGraphInputSnapshotLimits::default()
        };
        assert!(PreparedGraphInputSnapshot::decode_with_limits(&encoded, limits).is_err());
    }

    #[test]
    fn capture_rejects_unknown_graph_segment_handles() {
        use crate::segment_store::program::{ProgramBuilder, PromptItem};
        let mut source = LayeredSegmentBuilder::new();
        let handle = source.intern_raw(Bytes::from_static(b"{}")).unwrap();
        let mut programs = ProgramBuilder::new();
        let program = programs
            .node(
                None,
                &[PromptItem::Seg((source).view(handle).unwrap())],
                0,
                0,
                &source,
            )
            .unwrap();
        let mut graph = GraphRecord {
            programs: programs.finish(),
            ..GraphRecord::default()
        };
        Arc::make_mut(&mut graph.nodes).insert(
            "call".into(),
            ExecutableGraphNode::Llm(LlmNode {
                output: "reply".into(),
                streaming: true,
                inputs: Vec::new(),
                min_start_delay_us: None,
                max_tokens: None,
                program,
                request: None,
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata: BTreeMap::new(),
            }),
        );
        let bundle = GraphInputBundle {
            programs: vec![GraphTraceProgram::static_graph(GraphTracePlan {
                graph,
                trace: TraceRecord {
                    id: "invalid".into(),
                    graph_ref: None,
                    initial_state: BTreeMap::new(),
                },
                arrival_offset_ns: None,
            })],
            segments: Arc::new(crate::segment_store::LayeredSegmentStore::default()),
            metadata: GraphInputMetadata {
                format: "invalid".into(),
                root_count: 1,
                node_count: 1,
                warning_facts: Vec::new(),
            },
            concurrent_windows: None,
        };
        assert!(PreparedGraphInputSnapshot::from_bundle(&bundle).is_err());
    }
}
