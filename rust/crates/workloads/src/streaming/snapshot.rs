// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source-independent canonical fragments from one fully sealed streaming input.
//!
//! The format's validated mutation vocabulary is archived, never original source
//! partitions or process-local budget leases. A fresh pipeline owns new leases
//! and runs its ordinary session/action programs over these exact fragments.

use anyhow::{Context, Result, bail, ensure};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::streaming::budget::StreamingResourceBudget;
use crate::streaming::failure::StreamFormatError;
use crate::streaming::format::{
    DecodeBatchBudget, DecodeStep, FormatEvent, FormatEventSink, SessionWatermark,
    StreamingDatasetFormat,
};
use crate::streaming::identity::{
    ContentDigest, ImmutableObjectIdentity, StableOrderKey, StableRecordId, StableSessionKey,
};
use crate::streaming::source::{
    AcquisitionBudget, PartitionAccessKind, PartitionAccessRequest, SourceEvent, SourceSeal,
    StreamingDatasetSource,
};
use crate::streaming::unit::{
    EventTimeUtc, SessionFragmentLease, SessionMutationV1, SourcePosition, StateBudgetFailureCode,
    StreamingSessionFragment, UnitProvenance,
};

/// Current canonical-fragment archive contract.
pub const SNAPSHOT_VERSION: u32 = 1;
/// Maximum decoded canonical event inventory admitted by the default reader.
pub const MAX_EVENTS: usize = 10_000_000;
/// Maximum JSON payload accepted before decoding (16 GiB).
pub const MAX_BYTES: usize = 16 * 1024 * 1024 * 1024;

/// One portable, strictly decoded finite streaming event sequence.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedStreamingSnapshot {
    /// Closed contract version.
    pub version: u32,
    /// Source's immutable discovery-snapshot identity.
    pub source_digest: ContentDigest,
    /// Selected decoder implementation's semantic identity.
    pub format_digest: ContentDigest,
    /// Decoder events in exact source/format emission order, ending in a seal.
    pub events: Vec<PortableStreamingEvent>,
}

impl PreparedStreamingSnapshot {
    /// Fully decode one caller-proven finite source without running its session
    /// program or dispatching inference. A follow source must be refused by the
    /// caller before opening it; reaching an explicit seal is mandatory here.
    pub async fn capture(
        mut source: Box<dyn StreamingDatasetSource>,
        mut format: Box<dyn StreamingDatasetFormat>,
        acquisition: &AcquisitionBudget,
        batch: DecodeBatchBudget,
    ) -> Result<Self> {
        ensure!(
            batch.max_fragments > 0 && batch.max_bytes > 0,
            "invalid decode batch budget"
        );
        let source_digest = source.snapshot().digest;
        let format_digest = format.descriptor().semantic_digest;
        let mut events = Vec::new();
        let mut partitions = 0_u64;
        loop {
            match source
                .next_event()
                .await
                .context("read finite source event")?
            {
                SourceEvent::Partition(partition) => {
                    let access = match format.descriptor().required_access {
                        PartitionAccessKind::SeekableLocal => PartitionAccessRequest::SeekableLocal,
                        PartitionAccessKind::Sequential => {
                            PartitionAccessRequest::Sequential { resume_offset: 0 }
                        }
                        PartitionAccessKind::RangeReadable => PartitionAccessRequest::RangeReadable,
                    };
                    let acquired = partition
                        .content()
                        .acquire(access, acquisition)
                        .await
                        .context("acquire immutable source partition")?;
                    let identity = *acquired.identity();
                    let mut decoder = format
                        .begin_partition(acquired, None)
                        .await
                        .context("start canonical decoder")?;
                    let mut fragment_count = 0_u64;
                    loop {
                        match decoder
                            .next_batch(batch)
                            .await
                            .context("decode finite partition")?
                        {
                            DecodeStep::Batch(decoded) => {
                                ensure!(
                                    !decoded.fragments.is_empty(),
                                    "decoder emitted empty batch"
                                );
                                fragment_count = fragment_count
                                    .checked_add(decoded.fragments.len() as u64)
                                    .context("fragment count overflow")?;
                                for fragment in decoded.fragments {
                                    push_event(
                                        &mut events,
                                        PortableStreamingEvent::Fragment(Box::new(fragment.into())),
                                    )?;
                                }
                            }
                            DecodeStep::End(receipt) => {
                                ensure!(
                                    receipt.partition == identity
                                        && receipt.fragment_count == fragment_count,
                                    "decoder exhaustion receipt differs from captured partition"
                                );
                                break;
                            }
                        }
                    }
                    partitions = partitions
                        .checked_add(1)
                        .context("partition count overflow")?;
                }
                SourceEvent::Frontier(frontier) => {
                    format
                        .advance_source_frontier(frontier, &mut CaptureSink(&mut events))
                        .await
                        .context("capture format frontier")?;
                }
                SourceEvent::Seal(seal) => {
                    let receipt = format
                        .seal(seal.clone(), &mut CaptureSink(&mut events))
                        .await
                        .context("seal canonical format")?;
                    ensure!(
                        receipt.partition_count == partitions,
                        "format seal omitted captured source partitions"
                    );
                    push_event(
                        &mut events,
                        PortableStreamingEvent::Seal {
                            final_position: seal.final_position,
                            digest: seal.digest,
                        },
                    )?;
                    return Self::new(source_digest, format_digest, events);
                }
            }
        }
    }

    /// Validate a fully collected finite source before publishing it.
    pub fn new(
        source_digest: ContentDigest,
        format_digest: ContentDigest,
        events: Vec<PortableStreamingEvent>,
    ) -> Result<Self> {
        let snapshot = Self {
            version: SNAPSHOT_VERSION,
            source_digest,
            format_digest,
            events,
        };
        snapshot.validate()?;
        Ok(snapshot)
    }

    /// Encode only a complete sealed sequence under explicit size limits.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let bytes = serde_json::to_vec(self).context("encode canonical streaming fragments")?;
        ensure!(
            bytes.len() <= MAX_BYTES,
            "streaming snapshot exceeds byte limit"
        );
        Ok(bytes)
    }

    /// Decode a bounded complete sequence without consulting its original source.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() <= MAX_BYTES,
            "streaming snapshot exceeds byte limit"
        );
        let snapshot: Self =
            serde_json::from_slice(bytes).context("decode canonical streaming fragments")?;
        snapshot.validate()?;
        Ok(snapshot)
    }

    /// Reject unsealed or reordered terminal events before execution can start.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.version == SNAPSHOT_VERSION,
            "unsupported streaming snapshot version"
        );
        ensure!(
            !self.events.is_empty() && self.events.len() <= MAX_EVENTS,
            "streaming snapshot has no events or exceeds event limit"
        );
        let last = self.events.len() - 1;
        for (index, event) in self.events.iter().enumerate() {
            if matches!(event, PortableStreamingEvent::Seal { .. }) != (index == last) {
                bail!("streaming snapshot must end in exactly one source seal");
            }
            if let PortableStreamingEvent::Fragment(fragment) = event {
                ensure!(
                    fragment.provenance.source_partition == fragment.source_partition
                        && fragment.provenance.source_position == fragment.source_position,
                    "streaming fragment provenance differs from its source coordinates"
                );
                ensure!(
                    fragment.provenance.format_semantic_digest == self.format_digest,
                    "streaming fragment format digest differs from snapshot"
                );
            }
        }
        Ok(())
    }
}

fn push_event(
    events: &mut Vec<PortableStreamingEvent>,
    event: PortableStreamingEvent,
) -> Result<()> {
    ensure!(
        events.len() < MAX_EVENTS,
        "streaming snapshot exceeds event limit"
    );
    events.push(event);
    Ok(())
}

struct CaptureSink<'a>(&'a mut Vec<PortableStreamingEvent>);

#[async_trait(?Send)]
impl FormatEventSink for CaptureSink<'_> {
    async fn send(&mut self, event: FormatEvent) -> Result<(), StreamFormatError> {
        push_event(self.0, PortableStreamingEvent::from_format(event))
            .map_err(|_| StreamFormatError::state_budget(StateBudgetFailureCode::ItemCapacity))
    }
}

/// Canonical decoder output or final source-seal evidence.
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PortableStreamingEvent {
    /// One canonical source/format mutation with its lease charge.
    Fragment(Box<PortableStreamingFragment>),
    /// Causally complete session-time watermark from the selected format.
    SessionFrontier {
        /// Greatest event time proven complete.
        through: EventTimeUtc,
        /// Format-specific completeness evidence.
        digest: ContentDigest,
    },
    /// Exactly one terminal finite source seal.
    Seal {
        /// Last source coordinate, if any.
        final_position: Option<SourcePosition>,
        /// Digest of the complete sealed source inventory.
        digest: ContentDigest,
    },
}

impl PortableStreamingEvent {
    /// Preserve one move-only canonical format event while dropping its budget lease.
    pub fn from_format(event: FormatEvent) -> Self {
        match event {
            FormatEvent::Fragment(fragment) => Self::Fragment(Box::new(fragment.into())),
            FormatEvent::SessionFrontier(watermark) => Self::SessionFrontier {
                through: watermark.through,
                digest: watermark.digest,
            },
        }
    }

    /// Recover a format watermark without consulting the source or decoder.
    pub fn watermark(&self) -> Option<SessionWatermark> {
        match self {
            Self::SessionFrontier { through, digest } => Some(SessionWatermark {
                through: *through,
                digest: *digest,
            }),
            _ => None,
        }
    }

    /// Recover the exact finite seal for the session coordinator.
    pub fn source_seal(&self) -> Option<SourceSeal> {
        match self {
            Self::Seal {
                final_position,
                digest,
            } => Some(SourceSeal {
                final_position: *final_position,
                digest: *digest,
            }),
            _ => None,
        }
    }
}

/// Source-independent decoder fragment with no process-local lease or pointer.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortableStreamingFragment {
    /// Stable physical/producer record identity.
    pub record_id: StableRecordId,
    /// Logical session identity.
    pub session_key: StableSessionKey,
    /// Stable source coordinate.
    pub source_position: SourcePosition,
    /// Immutable partition generation.
    pub source_partition: ImmutableObjectIdentity,
    /// Optional authored event time.
    pub event_time: Option<EventTimeUtc>,
    /// Stable equal-time tie-break.
    pub stable_tie_break: StableOrderKey,
    /// Causal predecessors in canonical order.
    pub predecessors: Vec<StableRecordId>,
    /// Canonical format mutation, not the original source record.
    pub mutation: SessionMutationV1,
    /// Source and decoder provenance.
    pub provenance: UnitProvenance,
    /// Exact byte charge to reacquire in a fresh run.
    pub charged_bytes: u64,
}

impl From<StreamingSessionFragment> for PortableStreamingFragment {
    fn from(fragment: StreamingSessionFragment) -> Self {
        Self {
            record_id: fragment.record_id,
            session_key: fragment.session_key,
            source_position: fragment.source_position,
            source_partition: fragment.source_partition,
            event_time: fragment.event_time,
            stable_tie_break: fragment.stable_tie_break,
            predecessors: fragment.predecessors.into_vec(),
            mutation: fragment.mutation,
            provenance: fragment.provenance,
            charged_bytes: fragment.lease.charged_bytes() as u64,
        }
    }
}

impl PortableStreamingFragment {
    /// Reacquire a fresh budget lease and recreate one executable fragment.
    pub async fn restore(
        self,
        budget: &StreamingResourceBudget,
    ) -> Result<StreamingSessionFragment> {
        let bytes = usize::try_from(self.charged_bytes)
            .context("streaming fragment byte charge exceeds this platform")?;
        let lease = budget
            .acquire(1, bytes)
            .await
            .context("reserve restored fragment")?;
        Ok(StreamingSessionFragment {
            record_id: self.record_id,
            session_key: self.session_key,
            source_position: self.source_position,
            source_partition: self.source_partition,
            event_time: self.event_time,
            stable_tie_break: self.stable_tie_break,
            predecessors: smallvec::SmallVec::from_vec(self.predecessors),
            mutation: self.mutation,
            provenance: self.provenance,
            lease: SessionFragmentLease::try_from(lease)
                .context("restore one-item fragment lease")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{PortableStreamingEvent, PreparedStreamingSnapshot};
    use crate::streaming::identity::ContentDigest;
    use crate::streaming::unit::SourcePosition;

    #[test]
    fn sealed_snapshot_round_trips_and_unsealed_or_duplicate_seals_refuse() {
        let digest = ContentDigest::from_bytes([7; 32]);
        let seal = || PortableStreamingEvent::Seal {
            final_position: Some(SourcePosition::new(2)),
            digest,
        };
        let snapshot = PreparedStreamingSnapshot::new(digest, digest, vec![seal()]).unwrap();
        let bytes = snapshot.encode().unwrap();
        assert_eq!(
            PreparedStreamingSnapshot::decode(&bytes)
                .unwrap()
                .events
                .len(),
            1
        );
        assert!(PreparedStreamingSnapshot::new(digest, digest, vec![]).is_err());
        assert!(PreparedStreamingSnapshot::new(digest, digest, vec![seal(), seal()]).is_err());
        let mut value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        value["version"] = serde_json::json!(999);
        assert!(PreparedStreamingSnapshot::decode(&serde_json::to_vec(&value).unwrap()).is_err());
    }
}
