// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Portable, runtime-independent snapshots of prepared datasets.

use std::sync::Arc;

use aiperf_core::endpoints::TokenContextPolicy;
use aiperf_core::segment_store::{
    LayeredSegmentStore, SegmentStoreArchive, SegmentStoreArchiveLimits,
};
use serde::{Deserialize, Serialize};

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::model::{Conversation, ConversationContextMode};
use crate::dataset::runtime_dataset::{Dataset, DatasetOrigin};

const MAGIC: &[u8; 8] = b"AIPDS\0\0\0";
const FORMAT_VERSION: u32 = 4;
const DIGEST_BYTES: usize = 32;
const HEADER_BYTES: usize = MAGIC.len() + 4 + 8 + 8;

// V4 carries parentless packed storage and layered program references. Earlier
// formats are incompatible and must not be installed under the new contract.

/// Limits applied before allocating while decoding a dataset snapshot.
///
/// A prepared-input archive validates the opaque snapshot member before this
/// decoder sees it. These limits remain necessary because the snapshot may be
/// restored from another trusted cache implementation or extracted manually.
#[derive(Debug, Clone, Copy)]
pub struct PreparedDatasetSnapshotLimits {
    /// Largest accepted or produced snapshot including its BLAKE3 footer.
    pub max_snapshot_bytes: usize,
    /// Largest accepted or produced JSON dataset descriptor.
    pub max_descriptor_bytes: usize,
    /// Limits applied to the nested segment-store snapshot.
    pub segment_store: SegmentStoreArchiveLimits,
}

impl Default for PreparedDatasetSnapshotLimits {
    fn default() -> Self {
        Self {
            max_snapshot_bytes: usize::MAX,
            max_descriptor_bytes: usize::MAX,
            segment_store: SegmentStoreArchiveLimits::default(),
        }
    }
}

/// A prepared dataset's opaque, versioned cross-process representation.
///
/// The snapshot deliberately retains only static dataset data: conversations,
/// authored context and sampling policy, endpoint token-context policy, and the
/// complete segment store. Endpoint bindings and runtime-derived body-plan and
/// image-count caches are not portable data. A caller that owns an endpoint may
/// rebuild those caches after [`Self::restore`].
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedDatasetSnapshot {
    descriptor: SnapshotDescriptor,
    segment_store: Vec<u8>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct SnapshotDescriptor {
    conversations: Vec<Conversation>,
    programs: aiperf_core::segment_store::program::ProgramArena,
    sampling_strategy: String,
    default_context_mode: ConversationContextMode,
    token_context_policy: SnapshotTokenContextPolicy,
    #[serde(default, skip_serializing_if = "DatasetOrigin::is_general")]
    origin: DatasetOrigin,
    /// The dataset's provenance label for the fixed-schedule empty-window
    /// diagnostic. Optional so an archive without a label decodes with the
    /// `<inline records>` fallback. The strict envelope
    /// rejecting a labeled archive on an older binary is the intended
    /// fail-closed read for both flows this codec backs — the same-binary
    /// parent→child handoff and portable `aiperf cache create` archives
    /// (`aiperf_engine::phase::precache`), where a cross-version read must
    /// fail loudly rather than silently misinterpret.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_label: Option<String>,
    /// Whether the view seam raises the everything-filtered message when a
    /// fixed-schedule window empties the selection (set only for datasets of
    /// the formats whose oracle loaders raise it). Defaults to false, so an
    /// archive without the flag decodes to the non-raising behavior.
    #[serde(default, skip_serializing_if = "is_false")]
    window_filtered_raise: bool,
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// A closed wire representation independent of endpoint-registry deserialization.
///
/// `TokenContextPolicy` deliberately serializes but does not deserialize, since
/// endpoint descriptors are producer-owned facts. Dataset snapshots need only
/// retain the already-resolved value selected during composition.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum SnapshotTokenContextPolicy {
    None,
    Independent,
    CumulativeCaptured,
}

impl From<TokenContextPolicy> for SnapshotTokenContextPolicy {
    fn from(value: TokenContextPolicy) -> Self {
        match value {
            TokenContextPolicy::None => Self::None,
            TokenContextPolicy::Independent => Self::Independent,
            TokenContextPolicy::CumulativeCaptured => Self::CumulativeCaptured,
        }
    }
}

impl From<SnapshotTokenContextPolicy> for TokenContextPolicy {
    fn from(value: SnapshotTokenContextPolicy) -> Self {
        match value {
            SnapshotTokenContextPolicy::None => Self::None,
            SnapshotTokenContextPolicy::Independent => Self::Independent,
            SnapshotTokenContextPolicy::CumulativeCaptured => Self::CumulativeCaptured,
        }
    }
}

impl PreparedDatasetSnapshot {
    /// Current strict prepared-dataset snapshot format version.
    pub const FORMAT_VERSION: u32 = FORMAT_VERSION;

    /// Capture a dataset with default unbounded compatibility limits.
    pub fn from_dataset(dataset: &Dataset) -> Result<Self> {
        Self::from_dataset_with_limits(dataset, PreparedDatasetSnapshotLimits::default())
    }

    /// Capture a dataset while enforcing caller-selected archive limits.
    ///
    /// Export the immutable store directly, preserving node and chunk ordinals.
    pub fn from_dataset_with_limits(
        dataset: &Dataset,
        limits: PreparedDatasetSnapshotLimits,
    ) -> Result<Self> {
        validate_finite_dataset(dataset.conversations())?;

        let segment_store = SegmentStoreArchive::encode_with_limits(
            dataset.segments().as_ref(),
            limits.segment_store,
        )?;
        let descriptor = SnapshotDescriptor {
            conversations: dataset.conversations().to_vec(),
            programs: dataset.programs().as_ref().clone(),
            sampling_strategy: dataset.metadata().sampling_strategy.clone(),
            default_context_mode: dataset.metadata().default_context_mode,
            token_context_policy: dataset.metadata().token_context_policy.into(),
            origin: dataset.origin,
            source_label: dataset.authored_source_label().map(str::to_owned),
            window_filtered_raise: dataset.window_filtered_raise(),
        };
        let snapshot = Self {
            descriptor,
            segment_store,
        };
        snapshot.validate_encode_limits(limits)?;
        Ok(snapshot)
    }

    /// Decode and integrity-check a snapshot using default compatibility limits.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        Self::decode_with_limits(bytes, PreparedDatasetSnapshotLimits::default())
    }

    /// Decode and integrity-check a snapshot before reconstructing a dataset.
    pub fn decode_with_limits(bytes: &[u8], limits: PreparedDatasetSnapshotLimits) -> Result<Self> {
        let (snapshot, _store) = Self::parse(bytes, limits)?;
        snapshot.validate_encode_limits(limits)?;
        snapshot.validate_static_data()?;
        Ok(snapshot)
    }

    /// Decode this snapshot and restore its dataset from one decode of the
    /// nested segment store.
    ///
    /// [`Self::decode`] followed by [`Self::restore`] decodes the archive twice
    /// — once to prove it and once to build the dataset — and both decoded
    /// payloads are resident at the peak of the second. Every worker that loads
    /// a prepared dataset pays that, so this entry point proves and restores
    /// from the same decoded store.
    pub fn decode_and_restore(bytes: &[u8]) -> Result<Dataset> {
        Self::decode_and_restore_with_limits(bytes, PreparedDatasetSnapshotLimits::default())
    }

    /// [`Self::decode_and_restore`] with caller-selected compatibility limits.
    pub fn decode_and_restore_with_limits(
        bytes: &[u8],
        limits: PreparedDatasetSnapshotLimits,
    ) -> Result<Dataset> {
        let (snapshot, store) = Self::parse(bytes, limits)?;
        snapshot.validate_encode_limits(limits)?;
        snapshot.validate_static_data()?;
        snapshot.restore_with(store)
    }

    /// Parse the versioned envelope and decode the nested segment store once.
    fn parse(
        bytes: &[u8],
        limits: PreparedDatasetSnapshotLimits,
    ) -> Result<(Self, LayeredSegmentStore)> {
        if bytes.len() > limits.max_snapshot_bytes {
            return Err(snapshot_error("snapshot exceeds configured byte limit"));
        }
        if bytes.len() < HEADER_BYTES + DIGEST_BYTES {
            return Err(snapshot_error("snapshot is truncated before its footer"));
        }

        let payload_end = bytes
            .len()
            .checked_sub(DIGEST_BYTES)
            .ok_or_else(|| snapshot_error("snapshot footer length underflow"))?;
        if blake3::hash(&bytes[..payload_end]).as_bytes() != &bytes[payload_end..] {
            return Err(snapshot_error("snapshot integrity hash mismatch"));
        }

        if &bytes[..MAGIC.len()] != MAGIC {
            return Err(snapshot_error("unrecognized snapshot magic"));
        }
        let version = read_u32(bytes, MAGIC.len(), "format version")?;
        if version != FORMAT_VERSION {
            return Err(snapshot_error(format!(
                "unsupported dataset snapshot format version {version}"
            )));
        }
        let descriptor_len = read_usize(bytes, MAGIC.len() + 4, "descriptor length")?;
        let segment_store_len = read_usize(bytes, MAGIC.len() + 4 + 8, "segment-store length")?;
        if descriptor_len > limits.max_descriptor_bytes {
            return Err(snapshot_error("descriptor exceeds configured byte limit"));
        }
        if segment_store_len > limits.segment_store.max_archive_bytes {
            return Err(snapshot_error(
                "segment-store exceeds configured byte limit",
            ));
        }
        let expected_payload_len = HEADER_BYTES
            .checked_add(descriptor_len)
            .and_then(|value| value.checked_add(segment_store_len))
            .ok_or_else(|| snapshot_error("snapshot member lengths overflow"))?;
        if expected_payload_len != payload_end {
            return Err(snapshot_error(
                "snapshot member lengths do not match archive byte length",
            ));
        }
        let descriptor_start = HEADER_BYTES;
        let descriptor_end = descriptor_start
            .checked_add(descriptor_len)
            .ok_or_else(|| snapshot_error("descriptor range overflow"))?;
        let descriptor: SnapshotDescriptor =
            serde_json::from_slice(&bytes[descriptor_start..descriptor_end])
                .map_err(|error| snapshot_error(format!("decoding dataset descriptor: {error}")))?;
        let segment_store = bytes[descriptor_end..payload_end].to_vec();
        let store = SegmentStoreArchive::decode_with_limits(&segment_store, limits.segment_store)?;
        descriptor.programs.validate(&store)?;

        Ok((
            Self {
                descriptor,
                segment_store,
            },
            store,
        ))
    }

    /// Serialize this snapshot with a strict versioned header and BLAKE3 footer.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_with_limits(PreparedDatasetSnapshotLimits::default())
    }

    /// Serialize this snapshot while enforcing caller-selected output limits.
    pub fn encode_with_limits(&self, limits: PreparedDatasetSnapshotLimits) -> Result<Vec<u8>> {
        self.validate_encode_limits(limits)?;
        self.validate_static_data()?;
        let store =
            SegmentStoreArchive::decode_with_limits(&self.segment_store, limits.segment_store)?;
        self.descriptor.programs.validate(&store)?;

        let descriptor = serde_json::to_vec(&self.descriptor)?;
        let descriptor_len = u64::try_from(descriptor.len())
            .map_err(|_| snapshot_error("descriptor length exceeds u64"))?;
        let segment_store_len = u64::try_from(self.segment_store.len())
            .map_err(|_| snapshot_error("segment-store length exceeds u64"))?;
        let payload_len = HEADER_BYTES
            .checked_add(descriptor.len())
            .and_then(|value| value.checked_add(self.segment_store.len()))
            .ok_or_else(|| snapshot_error("snapshot byte length overflows"))?;
        let total_len = payload_len
            .checked_add(DIGEST_BYTES)
            .ok_or_else(|| snapshot_error("snapshot footer length overflows"))?;
        if total_len > limits.max_snapshot_bytes {
            return Err(snapshot_error("snapshot exceeds configured byte limit"));
        }

        let mut bytes = Vec::with_capacity(total_len);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        bytes.extend_from_slice(&descriptor_len.to_le_bytes());
        bytes.extend_from_slice(&segment_store_len.to_le_bytes());
        bytes.extend_from_slice(&descriptor);
        bytes.extend_from_slice(&self.segment_store);
        let digest = blake3::hash(&bytes);
        bytes.extend_from_slice(digest.as_bytes());
        Ok(bytes)
    }

    /// Restore a validated static dataset; callers can rebuild endpoint caches afterward.
    ///
    /// This decodes the nested store first, so it is only worth calling on a
    /// snapshot whose bytes are not already proven. [`Self::decode_and_restore`]
    /// proves and restores from one decode.
    pub fn restore(&self) -> Result<Dataset> {
        self.validate_static_data()?;
        let segments = SegmentStoreArchive::decode(&self.segment_store)?;
        self.restore_with(segments)
    }

    /// Build the dataset from a store this call already decoded.
    fn restore_with(&self, segments: LayeredSegmentStore) -> Result<Dataset> {
        Dataset::new_with_origin(
            self.descriptor.conversations.clone(),
            Arc::new(segments),
            Arc::new(self.descriptor.programs.clone()),
            self.descriptor.sampling_strategy.clone(),
            self.descriptor.default_context_mode,
            self.descriptor.origin,
        )
        .map(|dataset| {
            dataset.with_token_context_policy(self.descriptor.token_context_policy.into())
        })
        .map(|dataset| match self.descriptor.source_label.as_ref() {
            Some(label) => dataset.with_source_label(label.clone()),
            None => dataset,
        })
        .map(|dataset| dataset.with_window_filtered_raise(self.descriptor.window_filtered_raise))
    }

    /// Borrow the nested versioned segment-store snapshot bytes.
    #[cfg(any(test, feature = "test-util"))]
    pub fn segment_store_bytes(&self) -> &[u8] {
        &self.segment_store
    }

    fn validate_encode_limits(&self, limits: PreparedDatasetSnapshotLimits) -> Result<()> {
        if self.segment_store.len() > limits.segment_store.max_archive_bytes {
            return Err(snapshot_error(
                "segment-store exceeds configured byte limit",
            ));
        }
        let descriptor = serde_json::to_vec(&self.descriptor)?;
        if descriptor.len() > limits.max_descriptor_bytes {
            return Err(snapshot_error("descriptor exceeds configured byte limit"));
        }
        let total = HEADER_BYTES
            .checked_add(descriptor.len())
            .and_then(|value| value.checked_add(self.segment_store.len()))
            .and_then(|value| value.checked_add(DIGEST_BYTES))
            .ok_or_else(|| snapshot_error("snapshot byte length overflows"))?;
        if total > limits.max_snapshot_bytes {
            return Err(snapshot_error("snapshot exceeds configured byte limit"));
        }
        Ok(())
    }

    fn validate_static_data(&self) -> Result<()> {
        if self.descriptor.origin == DatasetOrigin::General
            && self.descriptor.conversations.iter().any(|conversation| {
                conversation
                    .turns
                    .iter()
                    .any(|turn| turn.content.iter().any(|group| group.intentional_empty))
            })
        {
            return Err(snapshot_error(
                "non-synthetic dataset declares intentional-empty media",
            ));
        }
        validate_finite_dataset(&self.descriptor.conversations)
    }
}

fn read_u32(bytes: &[u8], offset: usize, name: &str) -> Result<u32> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| snapshot_error(format!("{name} offset overflows")))?;
    let range = bytes
        .get(offset..end)
        .and_then(|range| <[u8; 4]>::try_from(range).ok())
        .ok_or_else(|| snapshot_error(format!("snapshot is truncated before {name}")))?;
    Ok(u32::from_le_bytes(range))
}

fn read_usize(bytes: &[u8], offset: usize, name: &str) -> Result<usize> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| snapshot_error(format!("{name} offset overflows")))?;
    let range = bytes
        .get(offset..end)
        .and_then(|range| <[u8; 8]>::try_from(range).ok())
        .ok_or_else(|| snapshot_error(format!("snapshot is truncated before {name}")))?;
    let value = u64::from_le_bytes(range);
    usize::try_from(value).map_err(|_| snapshot_error(format!("{name} does not fit this platform")))
}

fn validate_finite_dataset(conversations: &[Conversation]) -> Result<()> {
    for conversation in conversations {
        for (turn_index, turn) in conversation.turns.iter().enumerate() {
            let label = format!(
                "conversation {:?} turn {turn_index}",
                conversation.session_id.as_str()
            );
            for (field, value, nonnegative) in [
                ("timestamp_ms", turn.timestamp_ms, false),
                ("delay_ms", turn.delay_ms, true),
                ("audio_duration_seconds", turn.audio_duration_seconds, true),
            ] {
                if value.is_some_and(|value| !value.is_finite() || (nonnegative && value < 0.0)) {
                    return Err(snapshot_error(format!("{label} has invalid {field}")));
                }
            }
            if let Some(outcome) = turn.recorded_outcome {
                for (field, value) in [
                    ("recorded_outcome.duration_e2e_ms", outcome.duration_e2e_ms),
                    (
                        "recorded_outcome.duration_ttft_ms",
                        outcome.duration_ttft_ms,
                    ),
                ] {
                    if value.is_some_and(|value| !value.is_finite() || value < 0.0) {
                        return Err(snapshot_error(format!("{label} has invalid {field}")));
                    }
                }
            }
            for prerequisite in &turn.prerequisites {
                if prerequisite
                    .timer_seconds
                    .is_some_and(|seconds| !seconds.is_finite() || seconds < 0.0)
                {
                    return Err(snapshot_error(format!(
                        "{label} has invalid prerequisite timer_seconds"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn snapshot_error(message: impl Into<String>) -> DatasetError {
    DatasetError::Validation(format!(
        "invalid prepared dataset snapshot: {}",
        message.into()
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use aiperf_core::endpoints::TokenContextPolicy;
    use aiperf_core::model::exchange::endpoint::Handle;
    use aiperf_core::segment_store::MediaKind;
    use bytes::Bytes;

    use super::{PreparedDatasetSnapshot, PreparedDatasetSnapshotLimits};
    use crate::dataset::Dataset;
    use crate::dataset::model::{
        BranchId, ContentGroup, Conversation, ConversationBranch, ConversationBranchMode,
        ConversationContextMode, DagMetadata, DispatchTiming, RecordedOutcome, SessionId, Turn,
    };
    use crate::dataset::runtime_dataset::DatasetOrigin;
    use aiperf_core::segment_store::{LayeredSegmentBuilder, SegmentStore};

    #[test]
    fn round_trip_preserves_layered_graph_dataset_and_store_handles() {
        let mut store = LayeredSegmentBuilder::new();
        let root_body = store
            .intern_raw(Bytes::from_static(br#"{"input":"root"}"#))
            .unwrap();
        store.new_layer().unwrap();
        let child_body = store
            .intern_raw(Bytes::from_static(br#"{"input":"child"}"#))
            .unwrap();
        assert_eq!(root_body.layer(), 0);
        assert_eq!(child_body.layer(), 1);

        let branch_id = BranchId::from("root:child");
        let mut root = Conversation::new("root");
        root.turns.push(Turn {
            body: smallvec::smallvec![root_body],
            timestamp_ms: Some(12.5),
            delay_ms: Some(1.0),
            branch_ids: smallvec::smallvec![branch_id.clone()],
            replay_source: Some(aiperf_core::model::exchange::replay_source::ReplaySource {
                trace_id: "original-trace".into(),
                outer_index: 17,
                inner_index: Some(9),
                kind: "weka_subagent".into(),
            }),
            ..Turn::default()
        });
        root.dag = Some(DagMetadata {
            branches: smallvec::smallvec![ConversationBranch {
                branch_id,
                child_conversation_ids: smallvec::smallvec![SessionId::from("child")],
                mode: ConversationBranchMode::Fork,
                dispatch_timing: DispatchTiming::Post,
                background: false,
            }],
            is_root: true,
            agent_depth: 0,
            parent_conversation_id: None,
            root_conversation_id: SessionId::from("root"),
        });

        let mut child = Conversation::new("child");
        child.turns.push(Turn {
            body: smallvec::smallvec![child_body],
            ..Turn::default()
        });
        child.dag = Some(DagMetadata {
            branches: smallvec::smallvec![],
            is_root: false,
            agent_depth: 1,
            parent_conversation_id: Some(SessionId::from("root")),
            root_conversation_id: SessionId::from("root"),
        });

        let dataset = Dataset::new(
            vec![root, child],
            Arc::new(store.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "shuffle",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap()
        .with_token_context_policy(TokenContextPolicy::CumulativeCaptured);

        let encoded = PreparedDatasetSnapshot::from_dataset(&dataset)
            .unwrap()
            .encode()
            .unwrap();
        let restored = PreparedDatasetSnapshot::decode(&encoded)
            .unwrap()
            .restore()
            .unwrap();

        assert_eq!(restored.conversations(), dataset.conversations());
        assert_eq!(restored.metadata().sampling_strategy, "shuffle");
        assert_eq!(
            restored.metadata().default_context_mode,
            ConversationContextMode::DeltasWithoutResponses
        );
        assert_eq!(
            restored.metadata().token_context_policy,
            TokenContextPolicy::CumulativeCaptured
        );
        let restored_root = restored.conversations()[0].turns[0].body[0];
        let restored_child = restored.conversations()[1].turns[0].body[0];
        assert_eq!(restored_root, root_body);
        assert_eq!(restored_child, child_body);
        assert_eq!(
            restored.segments().view(restored_root).unwrap(),
            dataset.segments().view(root_body).unwrap()
        );
        assert_eq!(
            restored.segments().required_node(restored_child).unwrap(),
            dataset.segments().required_node(child_body).unwrap()
        );
        assert_eq!(
            restored
                .segments()
                .bytes(restored.segments().view(restored_child).unwrap())
                .unwrap(),
            dataset
                .segments()
                .bytes(dataset.segments().view(child_body).unwrap())
                .unwrap()
        );
    }

    #[test]
    fn round_trip_preserves_the_source_label() {
        fn labeled_dataset(label: Option<&str>) -> Dataset {
            let mut store = LayeredSegmentBuilder::new();
            let body = store
                .intern_raw(Bytes::from_static(br#"{"input":"root"}"#))
                .unwrap();
            let mut root = Conversation::new("root");
            root.turns.push(Turn {
                body: smallvec::smallvec![body],
                timestamp_ms: Some(12.5),
                ..Turn::default()
            });
            let dataset = Dataset::new(
                vec![root],
                Arc::new(store.freeze().unwrap()),
                Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                "shuffle",
                ConversationContextMode::DeltasWithoutResponses,
            )
            .unwrap();
            match label {
                Some(label) => dataset.with_source_label(label.to_owned()),
                None => dataset,
            }
        }

        let encoded =
            PreparedDatasetSnapshot::from_dataset(&labeled_dataset(Some("/traces/mooncake.jsonl")))
                .unwrap()
                .encode()
                .unwrap();
        let restored = PreparedDatasetSnapshot::decode(&encoded)
            .unwrap()
            .restore()
            .unwrap();
        assert_eq!(restored.source_label(), "/traces/mooncake.jsonl");
        assert!(!restored.window_filtered_raise());

        // The empty-window raise flag round-trips alongside the label.
        let flagged =
            labeled_dataset(Some("/traces/mooncake.jsonl")).with_window_filtered_raise(true);
        let restored = PreparedDatasetSnapshot::from_dataset(&flagged)
            .unwrap()
            .restore()
            .unwrap();
        assert_eq!(restored.source_label(), "/traces/mooncake.jsonl");
        assert!(restored.window_filtered_raise());

        // An archive captured without a label (including the pre-label
        // archive shape, via the serde-defaulted field) restores with the
        // oracle's fallback label.
        let encoded = PreparedDatasetSnapshot::from_dataset(&labeled_dataset(None))
            .unwrap()
            .encode()
            .unwrap();
        let restored = PreparedDatasetSnapshot::decode(&encoded)
            .unwrap()
            .restore()
            .unwrap();
        assert_eq!(restored.source_label(), "<inline records>");
    }

    #[test]
    fn immutable_trait_store_restores_with_stable_content() {
        let mut store = LayeredSegmentBuilder::new();
        let body = store
            .intern_raw(Bytes::from_static(br#"{"input":"flat"}"#))
            .unwrap();
        let flat: Arc<dyn SegmentStore> = Arc::new(store.freeze().unwrap());
        let mut conversation = Conversation::new("flat");
        conversation.turns.push(Turn {
            body: smallvec::smallvec![body],
            ..Turn::default()
        });
        let dataset = Dataset::new(
            vec![conversation],
            flat,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::MessageArrayWithResponses,
        )
        .unwrap();

        let restored = PreparedDatasetSnapshot::from_dataset(&dataset)
            .unwrap()
            .restore()
            .unwrap();

        assert_eq!(restored.conversations(), dataset.conversations());
        assert_eq!(
            restored.segments().required_node(Handle::new(0)).unwrap(),
            dataset.segments().required_node(body).unwrap()
        );
    }

    #[test]
    fn snapshot_four_preserves_cross_layer_signed_trace_programs_and_open_roles() {
        use aiperf_core::segment_store::program::{
            ByteView, ProgramBuilder, PromptItem, TranscriptVisitor, visit_transcript,
        };
        let mut store = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let first = store.intern_trace_hash_ids([-7, 0, -7], 128).unwrap();
        let prefix = programs
            .node(None, &[PromptItem::TraceHashIds(first)], 0, 0, &store)
            .unwrap();
        store.new_layer().unwrap();
        programs.new_layer(store.write_layer()).unwrap();
        let second = store.intern_trace_hash_ids([i64::MIN, 9], 128).unwrap();
        let root = programs
            .node(
                Some(prefix),
                &[PromptItem::TraceHashIds(second)],
                0,
                0,
                &store,
            )
            .unwrap();
        let mut conversation = Conversation::new("signed-trace");
        conversation.turns = vec![
            Turn {
                role: Some("custom-Δ".into()),
                trace_hash_ids: Some(prefix),
                input_tokens: Some(3),
                ..Turn::default()
            },
            Turn {
                trace_hash_ids: Some(root),
                input_tokens: Some(5),
                ..Turn::default()
            },
        ];
        let dataset = Dataset::new(
            vec![conversation],
            Arc::new(store.freeze().unwrap()),
            programs.finish(),
            "sequential",
            ConversationContextMode::DeltasWithResponses,
        )
        .unwrap();
        let encoded = PreparedDatasetSnapshot::from_dataset(&dataset)
            .unwrap()
            .encode()
            .unwrap();
        assert_eq!(u32::from_le_bytes(encoded[8..12].try_into().unwrap()), 4);
        let restored = PreparedDatasetSnapshot::decode(&encoded)
            .unwrap()
            .restore()
            .unwrap();
        assert_eq!(restored.conversations(), dataset.conversations());
        assert_eq!(restored.programs().min_reachable_layer(root).unwrap(), 0);
        struct Hashes(Vec<i64>);
        impl TranscriptVisitor for Hashes {
            fn wire(
                &mut self,
                _: aiperf_core::segment_store::ContentKind,
                _: ByteView,
            ) -> aiperf_core::segment_store::error::SegmentResult<()> {
                panic!("trace programs cannot contain wire content");
            }
            fn trace_hash_ids(
                &mut self,
                ids: &[i64],
                block_size: usize,
            ) -> aiperf_core::segment_store::error::SegmentResult<()> {
                assert_eq!(block_size, 128);
                self.0.extend_from_slice(ids);
                Ok(())
            }
        }
        let mut hashes = Hashes(Vec::new());
        visit_transcript(
            restored.programs(),
            root,
            restored.segments().as_ref(),
            &mut hashes,
        )
        .unwrap();
        assert_eq!(hashes.0, [-7, 0, -7, i64::MIN, 9]);
    }

    #[test]
    fn dataset_and_snapshot_restore_refuse_invalid_trace_roots() {
        use aiperf_core::segment_store::program::{ProgramBuilder, ProgramId, PromptItem};
        let mut store = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let first = store.intern_trace_hash_ids([-7, 0, -7], 128).unwrap();
        let valid = programs
            .node(None, &[PromptItem::TraceHashIds(first)], 0, 0, &store)
            .unwrap();
        let empty_ids = store.intern_trace_hash_ids([] as [i64; 0], 128).unwrap();
        let empty = programs
            .node(None, &[PromptItem::TraceHashIds(empty_ids)], 0, 0, &store)
            .unwrap();
        let other_size = store.intern_trace_hash_ids([9], 64).unwrap();
        // Strict composition refuses a mixed block-size chain before any
        // archive exists, and the refusal leaves the builder unmutated.
        assert!(
            programs
                .node(
                    Some(valid),
                    &[PromptItem::TraceHashIds(other_size)],
                    0,
                    0,
                    &store,
                )
                .is_err(),
            "composition accepted a mixed block-size chain"
        );
        // Forge the chain composition refused: the archived node records its
        // prefix's block size while its item references 64-sized content.
        // Archive decode and structural validation never read item block
        // sizes, so trace-root admission is the only refusal boundary.
        let mut forged_wire = serde_json::to_value(programs.arena()).unwrap();
        forged_wire["layers"][0]["nodes"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "prefix": valid,
                "items": [{ "trace_hash_ids": other_size }],
                "own": { "tokens": 0, "images": 0, "bytes": 0, "messages": 0 },
                "minimum": 0,
                "trace_block_size": 128,
            }));
        let forged: aiperf_core::segment_store::program::ProgramArena =
            serde_json::from_value(forged_wire).unwrap();
        let store: Arc<dyn SegmentStore> = Arc::new(store.freeze().unwrap());
        forged.validate(store.as_ref()).unwrap();
        let mixed = serde_json::from_value::<ProgramId>(serde_json::json!(
            serde_json::to_value(empty).unwrap().as_u64().unwrap() + 1
        ))
        .unwrap();
        let programs = programs.finish();
        let conversation = |root| {
            let mut conversation = Conversation::new("trace-admission");
            conversation.turns.push(Turn {
                trace_hash_ids: Some(root),
                input_tokens: Some(3),
                ..Turn::default()
            });
            conversation
        };
        let valid_dataset = Dataset::new(
            vec![conversation(valid)],
            store.clone(),
            programs.clone(),
            "sequential",
            ConversationContextMode::DeltasWithResponses,
        )
        .unwrap();
        let snapshot = PreparedDatasetSnapshot::from_dataset(&valid_dataset).unwrap();
        for (label, root, arena) in [
            ("EMPTY", ProgramId::EMPTY, programs.clone()),
            ("empty trace", empty, programs.clone()),
            ("mixed block sizes", mixed, Arc::new(forged)),
        ] {
            assert!(
                Dataset::new(
                    vec![conversation(root)],
                    store.clone(),
                    arena.clone(),
                    "sequential",
                    ConversationContextMode::DeltasWithResponses
                )
                .is_err(),
                "constructor accepted {label}"
            );
            let mut invalid = snapshot.clone();
            invalid.descriptor.programs = (*arena).clone();
            invalid.descriptor.conversations[0].turns[0].trace_hash_ids = Some(root);
            assert!(invalid.restore().is_err(), "restore accepted {label}");
            // Recompute the envelope digest so refusal cannot be attributed to
            // corruption rather than the exact trace-root admission contract.
            let descriptor = serde_json::to_vec(&invalid.descriptor).unwrap();
            let mut encoded = Vec::new();
            encoded.extend_from_slice(super::MAGIC);
            encoded.extend_from_slice(&super::FORMAT_VERSION.to_le_bytes());
            encoded.extend_from_slice(&(descriptor.len() as u64).to_le_bytes());
            encoded.extend_from_slice(&(invalid.segment_store.len() as u64).to_le_bytes());
            encoded.extend_from_slice(&descriptor);
            encoded.extend_from_slice(&invalid.segment_store);
            let digest = blake3::hash(&encoded);
            encoded.extend_from_slice(digest.as_bytes());
            let decoded = PreparedDatasetSnapshot::decode(&encoded).unwrap();
            assert!(
                decoded.restore().is_err(),
                "decoded restore accepted {label}"
            );
        }
    }

    #[test]
    fn decode_rejects_corrupt_or_unsupported_snapshot_bytes() {
        let mut store = LayeredSegmentBuilder::new();
        let body = store
            .intern_raw(Bytes::from_static(br#"{"input":"integrity"}"#))
            .unwrap();
        let mut conversation = Conversation::new("integrity");
        conversation.turns.push(Turn {
            body: smallvec::smallvec![body],
            ..Turn::default()
        });
        let dataset = Dataset::new(
            vec![conversation],
            Arc::new(store.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap();
        let snapshot = PreparedDatasetSnapshot::from_dataset(&dataset).unwrap();
        let segment_store_len = snapshot.segment_store_bytes().len();
        let encoded = snapshot.encode().unwrap();

        let mut tampered = encoded.clone();
        tampered[16] ^= 0x80;
        assert!(PreparedDatasetSnapshot::decode(&tampered).is_err());

        let mut unsupported = encoded.clone();
        unsupported[8..12].copy_from_slice(&5_u32.to_le_bytes());
        assert!(PreparedDatasetSnapshot::decode(&unsupported).is_err());

        for version in [1_u32, 2, 3, 5] {
            let mut incompatible = encoded.clone();
            incompatible[8..12].copy_from_slice(&version.to_le_bytes());
            let footer = incompatible.len() - 32;
            let digest = blake3::hash(&incompatible[..footer]);
            incompatible[footer..].copy_from_slice(digest.as_bytes());
            let error = PreparedDatasetSnapshot::decode(&incompatible).unwrap_err();
            assert!(error.to_string().contains(&format!(
                "unsupported dataset snapshot format version {version}"
            )));
        }

        let limits = PreparedDatasetSnapshotLimits {
            max_snapshot_bytes: encoded.len(),
            segment_store: aiperf_core::segment_store::SegmentStoreArchiveLimits {
                max_archive_bytes: segment_store_len - 1,
                ..aiperf_core::segment_store::SegmentStoreArchiveLimits::default()
            },
            ..PreparedDatasetSnapshotLimits::default()
        };
        assert!(PreparedDatasetSnapshot::decode_with_limits(&encoded, limits).is_err());
    }

    #[test]
    fn version_one_cannot_claim_intentional_empty_media() {
        let mut conversation = Conversation::new("empty-media");
        conversation.turns.push(Turn {
            content: smallvec::smallvec![ContentGroup {
                kind: MediaKind::Video,
                name: "video_url".into(),
                handles: smallvec::smallvec![],
                uuids: smallvec::smallvec![],
                intentional_empty: true,
            }],
            input_tokens: Some(0),
            ..Turn::default()
        });
        let dataset = Dataset::new_with_origin(
            vec![conversation],
            Arc::new(LayeredSegmentBuilder::new().freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
            DatasetOrigin::Synthetic,
        )
        .unwrap();
        let encoded = PreparedDatasetSnapshot::from_dataset(&dataset)
            .unwrap()
            .encode()
            .unwrap();
        assert!(
            PreparedDatasetSnapshot::decode(&encoded)
                .unwrap()
                .restore()
                .is_ok()
        );

        let mut nonsynthetic = PreparedDatasetSnapshot::decode(&encoded).unwrap();
        nonsynthetic.descriptor.origin = DatasetOrigin::General;
        assert!(nonsynthetic.restore().is_err());
        assert!(nonsynthetic.encode().is_err());
        let descriptor = serde_json::to_vec(&nonsynthetic.descriptor).unwrap();
        let mut forged = Vec::new();
        forged.extend_from_slice(super::MAGIC);
        forged.extend_from_slice(&super::FORMAT_VERSION.to_le_bytes());
        forged.extend_from_slice(&(descriptor.len() as u64).to_le_bytes());
        forged.extend_from_slice(&(nonsynthetic.segment_store.len() as u64).to_le_bytes());
        forged.extend_from_slice(&descriptor);
        forged.extend_from_slice(&nonsynthetic.segment_store);
        let digest = blake3::hash(&forged);
        forged.extend_from_slice(digest.as_bytes());
        assert!(PreparedDatasetSnapshot::decode(&forged).is_err());

        let mut unsupported_version = encoded;
        unsupported_version[8..12].copy_from_slice(&1_u32.to_le_bytes());
        let footer = unsupported_version.len() - 32;
        let digest = blake3::hash(&unsupported_version[..footer]);
        unsupported_version[footer..].copy_from_slice(digest.as_bytes());
        assert!(PreparedDatasetSnapshot::decode(&unsupported_version).is_err());
    }

    #[test]
    fn capture_rejects_non_finite_recorded_outcome() {
        let mut store = LayeredSegmentBuilder::new();
        let body = store
            .intern_raw(Bytes::from_static(br#"{"input":"invalid"}"#))
            .unwrap();
        let mut conversation = Conversation::new("invalid");
        conversation.turns.push(Turn {
            body: smallvec::smallvec![body],
            recorded_outcome: Some(RecordedOutcome {
                duration_e2e_ms: Some(f64::NAN),
                ..RecordedOutcome::default()
            }),
            ..Turn::default()
        });
        let dataset = Dataset::new(
            vec![conversation],
            Arc::new(store.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap();

        assert!(PreparedDatasetSnapshot::from_dataset(&dataset).is_err());
    }
}
