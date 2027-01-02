// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Internal distributed live-state and control DTOs shipped over the
//! existing authenticated controller transport plane.
//!
//! `WorkerGroupLiveSnapshotV2` is what one worker group periodically sends the
//! controller: its per-phase lifecycle state plus the bounded, schema-versioned
//! metrics state ([`MergeableAccumulatorV2`], wrapping the existing
//! [`MetricsHeartbeat`] t-digest sketch) required to reproduce the declared live
//! subset. The controller
//! merges these across worker groups and, separately, broadcasts
//! `WorkerGroupControlV2` (reusing `runner_v2::ControlCommandV2` rather than a
//! second closed enum, since the vocabulary is identical) to request cancellation,
//! collecting one `WorkerGroupControlAckV2` per worker group.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use aiperf_core::model::distributed::heartbeat::MetricsHeartbeat;
use aiperf_core::protocol::runner_v2::{
    ControlCommandV2, ControlOutcomeV2, PhaseCompletionReasonV2, PhaseKindV2, PhaseLifecycleStateV2,
};

/// Exact controller authorization payload for one worker group.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ReportCommittedV1 {
    /// Worker group whose local sidecars may deliver their final data.
    pub(crate) worker_group_id: u32,
}

/// Controller-to-worker-group tokenizer bundles, broadcast after registration
/// so cross-host worker groups fetch the controller-resolved Hub repositories
/// instead of re-running alias resolution. Despite the field name, `bundles`
/// holds repository ids, never controller-local paths (which are meaningless on
/// another host); worker groups store it in `VELO_TOKENIZER_BUNDLES`.
#[derive(Clone, Debug, PartialEq, Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TokenizerReadyV1 {
    /// Worker group being notified.
    pub(crate) worker_group_id: u32,
    /// Map from authored tokenizer name to the Hub repository id the
    /// controller's alias resolution chose. Worker groups on remote hosts still
    /// download independently, but fetch this repository verbatim instead of
    /// re-resolving the alias, so every host tokenizes with the same repository.
    pub(crate) bundles: std::collections::BTreeMap<String, String>,
    /// Map from authored tokenizer name to the oracle `name_or_path` the
    /// controller's resolution chose: a repository id when it resolved the Hub
    /// online, `None` (MessagePack nil) when it resolved offline and the
    /// directory loads under its own path. Worker groups follow this decision
    /// instead of re-deriving it from their own offline environment. A frame
    /// from a controller that predates the field decodes to an empty map, and
    /// a name with no entry carries no decision.
    #[serde(default)]
    pub(crate) name_or_path: std::collections::BTreeMap<String, Option<String>>,
}

/// Maximum bytes, including the terminating newline, for one distributed
/// live/control frame.
pub const MAX_DISTRIBUTED_LIVE_FRAME_BYTES: usize = 4 * 1024 * 1024;

/// Worker-local final phase observation: an ack is withheld until the execute
/// lane has stopped issuance and recorded its terminal phase revisions.
#[derive(Default)]
pub(crate) struct WorkerGroupControlDrain {
    state: parking_lot::Mutex<WorkerGroupControlDrainState>,
    finished: tokio::sync::Notify,
}

#[derive(Default)]
struct WorkerGroupControlDrainState {
    execution_started: bool,
    finished: bool,
    revisions: BTreeMap<String, u64>,
}

impl WorkerGroupControlDrain {
    /// Mark entry into the worker group's live/phase execution path before
    /// it can issue a request. After this, only final observation releases ack.
    pub(crate) fn begin_execution(&self) {
        self.state.lock().execution_started = true;
    }

    /// Cancel before the execution path begins has no phases to drain. This
    /// shares the lock with begin_execution, so an active phase cannot be
    /// mistaken for a pre-execution cancellation.
    pub(crate) fn complete_if_idle(&self) {
        let mut state = self.state.lock();
        if !state.execution_started {
            state.finished = true;
            self.finished.notify_waiters();
        }
    }

    pub(crate) fn observe(&self, phases: &[WorkerGroupPhaseStateV2], final_observation: bool) {
        let mut state = self.state.lock();
        for phase in phases {
            state
                .revisions
                .insert(phase.phase_name.clone(), phase.revision);
        }
        if final_observation {
            state.finished = true;
            self.finished.notify_waiters();
        }
    }

    /// Whether the execution boundary has been observed yet. Test-only: it
    /// lets a test assert that a cadence-dropped offer still reached the drain.
    #[cfg(test)]
    pub(crate) fn execution_started(&self) -> bool {
        self.state.lock().execution_started
    }

    pub(crate) async fn wait_final_revisions(&self) -> BTreeMap<String, u64> {
        loop {
            let notified = self.finished.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(revisions) = {
                let state = self.state.lock();
                state.finished.then(|| state.revisions.clone())
            } {
                return revisions;
            }
            notified.as_mut().await;
        }
    }
}

/// The bounded, schema-versioned metrics state a worker group ships so the
/// controller can merge it into a cross-worker-group live view. Wraps the
/// existing [`MetricsHeartbeat`] sketch rather than inventing a new
/// metrics representation.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MergeableAccumulatorV2 {
    pub schema_version: u32,
    pub heartbeat: MetricsHeartbeat,
}

/// One phase's lifecycle state as reported by a worker group, nested inside
/// [`WorkerGroupLiveSnapshotV2`]. Same fields as `runner_v2::PhaseStateV2`
/// minus `benchmark_id`/`sequence`/`event`/`protocol_version`: this is an
/// internal DTO, not a top-level `RunEventV2` variant, so the envelope fields
/// live on the containing snapshot instead.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WorkerGroupPhaseStateV2 {
    pub phase_index: u32,
    pub phase_name: String,
    pub phase_kind: PhaseKindV2,
    pub revision: u64,
    pub state: PhaseLifecycleStateV2,
    pub observed_at_ns: i64,
    pub completion_reason: Option<PhaseCompletionReasonV2>,
    /// The group's whole-phase progress at one group instant (wall clock).
    #[serde(default)]
    pub progress: Option<aiperf_core::protocol::runner_v2::event::PhaseProgressStatsV2>,
}

/// One worker group's periodic live snapshot: per-phase lifecycle state plus
/// the mergeable metrics accumulator, sent to the controller over the existing
/// authenticated transport plane.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WorkerGroupLiveSnapshotV2 {
    pub protocol_version: u32,
    pub benchmark_id: String,
    pub worker_group_id: u32,
    pub revision: u64,
    pub observed_at_ns: i64,
    pub phases: Vec<WorkerGroupPhaseStateV2>,
    pub accumulator: MergeableAccumulatorV2,
    /// The worker-group process's own `/proc/self` health at send time.
    #[serde(default)]
    pub health: Option<WorkerGroupHealthV2>,
    /// The group's latest live GPU table, when live GPU telemetry is on.
    #[serde(default)]
    pub gpus: Vec<aiperf_core::protocol::runner_v2::event::GpuTelemetryGpuV2>,
    /// The group process's lifetime-monotonic streamed-response chunk count at
    /// send time. The controller compares it per group to tell a long
    /// generation that is still streaming from a request that will never
    /// return. Absent from senders that do not report it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_chunks_received: Option<u64>,
    /// The group's cumulative folded profiling-record count at send time. The
    /// controller sums it across groups for the completion-stall watchdog: a
    /// request that completes without ever emitting a record leaves the
    /// run-wide completion barrier permanently short, and this count is the
    /// only per-record progress signal the controller has. Absent from senders
    /// that do not report it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub records_folded: Option<u64>,
    /// The group's latest completed retained-structure census, when its
    /// engine has published one (`memory_inventory` publishes at admission
    /// and final, never on this snapshot's live cadence). The newest
    /// completed census rides every later snapshot; the controller
    /// re-publishes it per group and never merges or sums censuses across
    /// groups. Absent until the group's admission census lands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<aiperf_core::protocol::runner_v2::event::MemoryInventoryV2>,
}

impl WorkerGroupLiveSnapshotV2 {
    /// The first phase entry whose `(phase_index, phase_name)` identity repeats
    /// an earlier entry in this snapshot, if any.
    ///
    /// That pair is the producer's own phase key: the worker group keeps its
    /// phase table in a `BTreeMap` keyed by it and serializes the map's values,
    /// so a well-formed snapshot lists each identity once. A repeat means a
    /// peer reported one phase twice in a single frame, and no projection can
    /// fold that honestly — the per-phase progress counters are cumulative, so
    /// a fold that visits both reports double-counts them.
    pub fn repeated_phase_identity(&self) -> Option<&WorkerGroupPhaseStateV2> {
        let mut seen = BTreeSet::new();
        self.phases
            .iter()
            .find(|phase| !seen.insert((phase.phase_index, phase.phase_name.as_str())))
    }
}

/// One worker-group process health sample; absent fields were not sampled.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WorkerGroupHealthV2 {
    #[serde(default)]
    pub cpu_percent: Option<f64>,
    #[serde(default)]
    pub rss_bytes: Option<u64>,
    #[serde(default)]
    pub read_chars: Option<u64>,
    #[serde(default)]
    pub write_chars: Option<u64>,
}

/// Signed controller receipt issued only after a worker group's live frame has
/// passed admission and entered the bounded controller collection channel.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct WorkerGroupLiveReceiptV2 {
    pub protocol_version: u32,
    pub benchmark_id: String,
    pub worker_group_id: u32,
    pub revision: u64,
}

impl WorkerGroupLiveReceiptV2 {
    pub(crate) fn decode(
        bytes: &[u8],
        snapshot: &WorkerGroupLiveSnapshotV2,
    ) -> Result<Self, &'static str> {
        if bytes.len() > MAX_DISTRIBUTED_LIVE_FRAME_BYTES {
            return Err("worker group live receipt exceeds limit");
        }
        let receipt: Self =
            serde_json::from_slice(bytes).map_err(|_| "worker group live receipt is malformed")?;
        if receipt.protocol_version != 2
            || receipt.benchmark_id != snapshot.benchmark_id
            || receipt.worker_group_id != snapshot.worker_group_id
            || receipt.revision != snapshot.revision
        {
            return Err("worker group live receipt identity or revision mismatch");
        }
        Ok(receipt)
    }
}

/// A control command the controller broadcasts to every worker group (for
/// example, a run-wide cancellation). Reuses `runner_v2::ControlCommandV2`
/// rather than a second closed enum, since the vocabulary is identical.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WorkerGroupControlV2 {
    pub protocol_version: u32,
    pub benchmark_id: String,
    pub command_id: String,
    pub command: ControlCommandV2,
}

impl WorkerGroupControlV2 {
    /// Strict-decode a bounded, named JSON control body for this run.
    pub fn decode(bytes: &[u8], benchmark_id: &str) -> Result<Self, &'static str> {
        if bytes.len() > MAX_DISTRIBUTED_LIVE_FRAME_BYTES {
            return Err("worker group control frame exceeds limit");
        }
        let control: Self =
            serde_json::from_slice(bytes).map_err(|_| "worker group control frame is malformed")?;
        if control.protocol_version != 2
            || control.benchmark_id != benchmark_id
            || control.command_id.is_empty()
        {
            return Err("worker group control frame has invalid identity or version");
        }
        Ok(control)
    }

    /// Encode a bounded, named JSON body before sealing it for the worker group.
    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        if self.protocol_version != 2 || self.benchmark_id.is_empty() || self.command_id.is_empty()
        {
            return Err("worker group control frame has invalid identity or version");
        }
        let bytes = serde_json::to_vec(self).map_err(|_| "worker group control encoding failed")?;
        if bytes.len() > MAX_DISTRIBUTED_LIVE_FRAME_BYTES {
            return Err("worker group control frame exceeds limit");
        }
        Ok(bytes)
    }
}

/// One authenticated persistent receiver route, advertised after worker registration.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct WorkerGroupControlReadyV2 {
    pub protocol_version: u32,
    pub benchmark_id: String,
    pub worker_group_id: u32,
    pub peer: Vec<u8>,
}

/// One worker group's acknowledgement of a broadcast [`WorkerGroupControlV2`].
/// `outcome` is restricted at construction to `Accepted`/`AlreadyApplied` via
/// [`worker_group_ack_outcome`]; a worker group ack cannot carry `Rejected`
/// (reused from `runner_v2::ControlOutcomeV2` to avoid a third near-identical
/// outcome type).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WorkerGroupControlAckV2 {
    pub protocol_version: u32,
    pub benchmark_id: String,
    pub worker_group_id: u32,
    pub command_id: String,
    pub outcome: ControlOutcomeV2,
    pub final_phase_revisions: BTreeMap<String, u64>,
}

impl WorkerGroupControlAckV2 {
    /// Strict-decode a signed worker acknowledgement for one pending command.
    pub fn decode(
        bytes: &[u8],
        benchmark_id: &str,
        worker_group_id: u32,
        command_id: &str,
    ) -> Result<Self, &'static str> {
        if bytes.len() > MAX_DISTRIBUTED_LIVE_FRAME_BYTES {
            return Err("worker group control ack exceeds limit");
        }
        let ack: Self =
            serde_json::from_slice(bytes).map_err(|_| "worker group control ack is malformed")?;
        if ack.protocol_version != 2
            || ack.benchmark_id != benchmark_id
            || ack.worker_group_id != worker_group_id
            || ack.command_id != command_id
            || worker_group_ack_outcome(ack.outcome).is_err()
        {
            return Err("worker group control ack has invalid identity, version or outcome");
        }
        Ok(ack)
    }

    /// Encode a bounded, named JSON acknowledgement before signing it.
    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        if self.protocol_version != 2
            || self.benchmark_id.is_empty()
            || self.command_id.is_empty()
            || worker_group_ack_outcome(self.outcome).is_err()
        {
            return Err("worker group control ack has invalid identity, version or outcome");
        }
        let bytes =
            serde_json::to_vec(self).map_err(|_| "worker group control ack encoding failed")?;
        if bytes.len() > MAX_DISTRIBUTED_LIVE_FRAME_BYTES {
            return Err("worker group control ack exceeds limit");
        }
        Ok(bytes)
    }
}

/// Restricts a `ControlOutcomeV2` to the outcomes a worker group ack may carry:
/// `Accepted` or `AlreadyApplied`. `Rejected` is a controller-to-frontend
/// disposition (a command never reached a worker group, or was rejected before
/// being applied), not a worker-group-to-controller one, so it is rejected
/// here rather than modeled as a valid `WorkerGroupControlAckV2` state.
pub fn worker_group_ack_outcome(
    outcome: ControlOutcomeV2,
) -> Result<ControlOutcomeV2, &'static str> {
    match outcome {
        ControlOutcomeV2::Accepted | ControlOutcomeV2::AlreadyApplied => Ok(outcome),
        ControlOutcomeV2::Rejected => {
            Err("worker group control ack cannot carry the rejected outcome")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn cancellation_latched_before_phase_start_waits_for_actual_phase_drain() {
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        let drain = WorkerGroupControlDrain::default();
        cancellation.cancel();
        assert!(cancellation.is_cancelled());
        // Model a pause after the token latch: PhaseRunner can still enter
        // on_phase_start before its own cancellation check, which is a real
        // phase boundary, unlike CLI entry/validation.
        drain.begin_execution();
        drain.complete_if_idle();
        assert!(
            crate::distributed::testing::paused_timeout(
                std::time::Duration::from_millis(25),
                drain.wait_final_revisions(),
            )
            .await
            .is_err()
        );
        drain.observe(&[], true);
        assert!(
            crate::distributed::testing::paused_timeout(
                std::time::Duration::from_millis(100),
                drain.wait_final_revisions(),
            )
            .await
            .is_ok()
        );

        // If the coordinator observes the same pre-latched token before
        // constructing a phase, no on_phase_start occurs and ack is empty.
        let skipped = WorkerGroupControlDrain::default();
        skipped.complete_if_idle();
        assert!(
            crate::distributed::testing::paused_timeout(
                std::time::Duration::from_millis(100),
                skipped.wait_final_revisions(),
            )
            .await
            .expect("pre-phase ack")
            .is_empty()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn pre_execution_cancel_has_no_phase_drain_but_active_execution_does() {
        let idle = WorkerGroupControlDrain::default();
        idle.complete_if_idle();
        let revisions = crate::distributed::testing::paused_timeout(
            std::time::Duration::from_millis(100),
            idle.wait_final_revisions(),
        )
        .await
        .expect("no phase was issued to drain");
        assert!(revisions.is_empty());

        let active = WorkerGroupControlDrain::default();
        active.begin_execution();
        active.complete_if_idle();
        assert!(
            crate::distributed::testing::paused_timeout(
                std::time::Duration::from_millis(25),
                active.wait_final_revisions(),
            )
            .await
            .is_err(),
            "active phase requires final observation"
        );
        active.observe(&[], true);
        assert!(
            crate::distributed::testing::paused_timeout(
                std::time::Duration::from_millis(100),
                active.wait_final_revisions(),
            )
            .await
            .is_ok()
        );
    }

    #[test]
    fn live_receipt_rejects_wrong_revision_identity_and_unknown_fields() {
        let snapshot = WorkerGroupLiveSnapshotV2 {
            protocol_version: 2,
            benchmark_id: "bm-live".into(),
            worker_group_id: 1,
            revision: 7,
            observed_at_ns: 0,
            phases: Vec::new(),
            accumulator: MergeableAccumulatorV2 {
                schema_version: 1,
                heartbeat: crate::distributed::HeartbeatAccumulator::new().snapshot(
                    0,
                    Default::default(),
                    Default::default(),
                ),
            },
            health: None,
            gpus: Vec::new(),
            stream_chunks_received: None,
            records_folded: None,
            memory: None,
        };
        let receipt = WorkerGroupLiveReceiptV2 {
            protocol_version: 2,
            benchmark_id: "bm-live".into(),
            worker_group_id: 1,
            revision: 7,
        };
        let bytes = serde_json::to_vec(&receipt).unwrap();
        assert_eq!(
            WorkerGroupLiveReceiptV2::decode(&bytes, &snapshot).unwrap(),
            receipt
        );
        assert!(WorkerGroupLiveReceiptV2::decode(br#"{"protocol_version":2,"benchmark_id":"bm-live","worker_group_id":1,"revision":8}"#, &snapshot).is_err());
        assert!(WorkerGroupLiveReceiptV2::decode(br#"{"protocol_version":2,"benchmark_id":"bm-live","worker_group_id":0,"revision":7}"#, &snapshot).is_err());
        assert!(WorkerGroupLiveReceiptV2::decode(br#"{"protocol_version":3,"benchmark_id":"bm-live","worker_group_id":1,"revision":7}"#, &snapshot).is_err());
        assert!(WorkerGroupLiveReceiptV2::decode(br#"{"protocol_version":2,"benchmark_id":"bm-live","worker_group_id":1,"revision":7,"extra":true}"#, &snapshot).is_err());
        assert!(
            WorkerGroupLiveReceiptV2::decode(
                &vec![b' '; MAX_DISTRIBUTED_LIVE_FRAME_BYTES + 1],
                &snapshot
            )
            .is_err()
        );
    }

    #[test]
    fn live_snapshot_memory_census_is_optional_and_strict() {
        use aiperf_core::protocol::runner_v2::event::{
            MemoryInventoryClassV2, MemoryInventoryCoverageV2, MemoryInventoryPointV2,
            MemoryInventoryV2,
        };

        let census = |revision: u64| MemoryInventoryV2 {
            protocol_version: 2,
            event: aiperf_core::protocol::runner_v2::event::RunEventKindV2::MemoryInventory,
            sequence: 0,
            benchmark_id: "bm-live".into(),
            worker_group_id: None,
            revision,
            observed_at_ns: 1_700_000_020_000_000_000,
            point: MemoryInventoryPointV2::Admission,
            coverage: MemoryInventoryCoverageV2 {
                classes_present: vec![MemoryInventoryClassV2::PlansArenas],
                classes_absent: vec![
                    MemoryInventoryClassV2::Pins,
                    MemoryInventoryClassV2::ActiveSinks,
                ],
                workers_expected: 0,
                workers_observed: 0,
                workers_unavailable: Vec::new(),
                residency_note: None,
            },
            scopes: Vec::new(),
            omitted_scopes: 0,
        };
        let snapshot = |memory: Option<MemoryInventoryV2>| WorkerGroupLiveSnapshotV2 {
            protocol_version: 2,
            benchmark_id: "bm-live".into(),
            worker_group_id: 1,
            revision: 7,
            observed_at_ns: 0,
            phases: Vec::new(),
            accumulator: MergeableAccumulatorV2 {
                schema_version: 1,
                heartbeat: crate::distributed::HeartbeatAccumulator::new().snapshot(
                    0,
                    Default::default(),
                    Default::default(),
                ),
            },
            health: None,
            gpus: Vec::new(),
            stream_chunks_received: None,
            records_folded: None,
            memory,
        };

        // A frame from before the field existed decodes with no census.
        let without: WorkerGroupLiveSnapshotV2 =
            serde_json::from_value(serde_json::to_value(snapshot(None)).unwrap()).unwrap();
        assert_eq!(without.memory, None);
        let encoded = serde_json::to_value(&without).unwrap();
        assert!(
            encoded.get("memory").is_none(),
            "no census stays absent on the wire, never a fabricated empty one"
        );

        // A carried census round-trips whole through the strict frame.
        let carried = snapshot(Some(census(3)));
        let decoded: WorkerGroupLiveSnapshotV2 =
            serde_json::from_value(serde_json::to_value(&carried).unwrap()).unwrap();
        assert_eq!(decoded, carried);

        // The strict envelope still rejects unknown fields.
        let mut corrupted = serde_json::to_value(&carried).unwrap();
        corrupted
            .as_object_mut()
            .unwrap()
            .insert("unexpected".to_owned(), serde_json::Value::Bool(true));
        assert!(serde_json::from_value::<WorkerGroupLiveSnapshotV2>(corrupted).is_err());
    }

    #[test]
    fn worker_group_control_v2_round_trips() {
        let control = WorkerGroupControlV2 {
            protocol_version: 2,
            benchmark_id: "bm-1".to_string(),
            command_id: "cmd-1".to_string(),
            command: ControlCommandV2::Cancel,
        };
        let bytes = serde_json::to_vec(&control).unwrap();
        let decoded: WorkerGroupControlV2 = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(decoded, control);
    }

    #[test]
    fn strict_control_and_ack_reject_invalid_frames() {
        let control = WorkerGroupControlV2 {
            protocol_version: 2,
            benchmark_id: "bm-1".into(),
            command_id: "cmd-1".into(),
            command: ControlCommandV2::Cancel,
        };
        assert_eq!(
            WorkerGroupControlV2::decode(&control.encode().unwrap(), "bm-1").unwrap(),
            control
        );
        assert!(WorkerGroupControlV2::decode(&control.encode().unwrap(), "other").is_err());
        assert!(WorkerGroupControlV2::decode(br#"{"protocol_version":3,"benchmark_id":"bm-1","command_id":"cmd-1","command":{"type":"cancel"}}"#, "bm-1").is_err());
        assert!(WorkerGroupControlV2::decode(br#"{"protocol_version":2,"benchmark_id":"bm-1","command_id":"cmd-1","command":{"type":"cancel"},"extra":1}"#, "bm-1").is_err());
        assert!(
            WorkerGroupControlV2::decode(&vec![b' '; MAX_DISTRIBUTED_LIVE_FRAME_BYTES + 1], "bm-1")
                .is_err()
        );

        let ack = WorkerGroupControlAckV2 {
            protocol_version: 2,
            benchmark_id: "bm-1".into(),
            worker_group_id: 1,
            command_id: "cmd-1".into(),
            outcome: ControlOutcomeV2::Accepted,
            final_phase_revisions: BTreeMap::new(),
        };
        assert_eq!(
            WorkerGroupControlAckV2::decode(&ack.encode().unwrap(), "bm-1", 1, "cmd-1").unwrap(),
            ack
        );
        assert!(
            WorkerGroupControlAckV2::decode(&ack.encode().unwrap(), "bm-1", 0, "cmd-1").is_err()
        );
        assert!(
            WorkerGroupControlAckV2::decode(&ack.encode().unwrap(), "bm-1", 1, "wrong").is_err()
        );
        assert!(WorkerGroupControlAckV2::decode(br#"{"protocol_version":2,"benchmark_id":"bm-1","worker_group_id":1,"command_id":"cmd-1","outcome":"rejected","final_phase_revisions":{}}"#, "bm-1", 1, "cmd-1").is_err());
        assert!(WorkerGroupControlAckV2::decode(br#"{"protocol_version":2,"benchmark_id":"bm-1","worker_group_id":1,"command_id":"cmd-1","outcome":"accepted","final_phase_revisions":{},"extra":1}"#, "bm-1", 1, "cmd-1").is_err());
    }

    /// A tokenizer-ready frame without the `name_or_path` field, in either
    /// MessagePack struct layout, decodes with no decisions, so worker groups
    /// apply the compatibility rule; a current frame round-trips an online
    /// repository and an offline (nil) decision.
    #[test]
    fn tokenizer_ready_decodes_frames_without_decisions_and_round_trips_decisions() {
        use std::collections::BTreeMap;
        #[derive(serde::Serialize)]
        struct TokenizerReadyWithoutDecisionsV1 {
            worker_group_id: u32,
            bundles: BTreeMap<String, String>,
        }
        let bundles = BTreeMap::from([("llama".to_owned(), "org/llama".to_owned())]);
        let without_decisions = TokenizerReadyWithoutDecisionsV1 {
            worker_group_id: 3,
            bundles: bundles.clone(),
        };
        for frame in [
            rmp_serde::to_vec(&without_decisions).unwrap(),
            rmp_serde::to_vec_named(&without_decisions).unwrap(),
        ] {
            assert_eq!(
                rmp_serde::from_slice::<TokenizerReadyV1>(&frame).unwrap(),
                TokenizerReadyV1 {
                    worker_group_id: 3,
                    bundles: bundles.clone(),
                    name_or_path: BTreeMap::new(),
                }
            );
        }
        let current = TokenizerReadyV1 {
            worker_group_id: 3,
            bundles,
            name_or_path: BTreeMap::from([
                ("llama".to_owned(), Some("org/llama".to_owned())),
                ("qwen".to_owned(), None),
            ]),
        };
        let frame = rmp_serde::to_vec(&current).unwrap();
        assert_eq!(
            rmp_serde::from_slice::<TokenizerReadyV1>(&frame).unwrap(),
            current
        );
    }

    #[test]
    fn ack_outcome_rejects_the_rejected_variant() {
        assert!(worker_group_ack_outcome(ControlOutcomeV2::Accepted).is_ok());
        assert!(worker_group_ack_outcome(ControlOutcomeV2::AlreadyApplied).is_ok());
        assert!(worker_group_ack_outcome(ControlOutcomeV2::Rejected).is_err());
    }
}
