// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live native observation/fold playback, independent of tool execution dependencies.

use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::TrajectoryError;
use aiperf_core::model::agent::trajectory::TrajectoryRef;
use aiperf_core::model::agent::trajectory::metadata::TrajectoryMetadata;
use aiperf_core::model::agent::trajectory::metadata::TrajectoryMetadataEvent;
use aiperf_workloads::agent::trajectory::TrajectoryMetadataConsumer;
use std::{collections::HashMap, ops::ControlFlow};
use tokio::sync::oneshot;
use {
    aiperf_results::playback::bundle::AgentDecisionDetail,
    aiperf_results::playback::bundle::EventDetail,
    aiperf_results::playback::bundle::ModelCallDetail,
    aiperf_results::playback::bundle::PlaybackArtifactFailure,
    aiperf_results::playback::bundle::PlaybackOutcomeAxes,
    aiperf_results::playback::bundle::ToolDetail, aiperf_results::playback::bundle::VerifierDetail,
    aiperf_results::playback::capture::CaptureBudget,
    aiperf_results::playback::capture::CaptureEvent,
    aiperf_results::playback::capture::PlaybackEventCapture,
};

/// Source provenance for the native agent observation/fold producer.
pub const NATIVE_AGENT_SOURCE_KIND: &str = "native_agent";

struct ClosedNativeCapture {
    trajectory: Result<TrajectoryRef, TrajectoryError>,
    capture: NativePlaybackCapture,
}

/// A single original writer completion, usable only after the caller's own
/// successful trajectory close acknowledgment. This is not grading authority.
pub struct NativePlaybackReceipt {
    finished: oneshot::Receiver<ClosedNativeCapture>,
}

impl NativePlaybackReceipt {
    /// Match the original writer completion to the session's successful close.
    /// Missing/failed acknowledgment, projection panic, abandoned open or
    /// release never yields a usable capture through this handoff.
    pub async fn close(
        self,
        acknowledged: Option<&TrajectoryRef>,
    ) -> Result<NativePlaybackCapture, PlaybackArtifactFailure> {
        let expected = acknowledged.ok_or(PlaybackArtifactFailure::CaptureFailed)?;
        let closed = self
            .finished
            .await
            .map_err(|_| PlaybackArtifactFailure::CaptureFailed)?;
        match closed.trajectory {
            Ok(actual) if &actual == expected => Ok(closed.capture),
            _ => Err(PlaybackArtifactFailure::CaptureFailed),
        }
    }
}

struct NativeTrajectoryProjection {
    capture: NativePlaybackCapture,
    finished: oneshot::Sender<ClosedNativeCapture>,
}

impl TrajectoryMetadataConsumer for NativeTrajectoryProjection {
    fn observe(&mut self, metadata: TrajectoryMetadata) -> ControlFlow<()> {
        self.capture.observe(metadata)
    }

    fn finish(self: Box<Self>, trajectory: Result<TrajectoryRef, TrajectoryError>) {
        let _ = self.finished.send(ClosedNativeCapture {
            trajectory,
            capture: self.capture,
        });
    }
}

/// Select metadata-only capture before opening the real native session.
/// `origin_ns` is read from that session's existing injected measurement clock;
/// this does not enable trajectory payload retention or select an output path.
pub fn capture_native_playback(
    origin_ns: i64,
) -> (Box<dyn TrajectoryMetadataConsumer>, NativePlaybackReceipt) {
    let (finished, receiver) = oneshot::channel();
    (
        Box::new(NativeTrajectoryProjection {
            capture: NativePlaybackCapture::attach(origin_ns, CaptureBudget::default()),
            finished,
        }),
        NativePlaybackReceipt { finished: receiver },
    )
}

/// Original live native observations, not scoring or task-custody authority.
#[derive(Debug)]
pub struct NativePlaybackCapture {
    origin_ns: i64,
    capture: PlaybackEventCapture,
    heads: HashMap<AgentPath, String>,
    failure: Option<PlaybackArtifactFailure>,
}

impl NativePlaybackCapture {
    fn attach(origin_ns: i64, budget: CaptureBudget) -> Self {
        let mut state = Self {
            origin_ns,
            capture: PlaybackEventCapture::attach(0, budget),
            heads: HashMap::new(),
            failure: None,
        };
        state.push(
            "playback-started".to_owned(),
            origin_ns,
            Vec::new(),
            EventDetail::ExecutionStarted {
                source_kind: NATIVE_AGENT_SOURCE_KIND.to_owned(),
                axes: PlaybackOutcomeAxes {
                    result_state: "running".to_owned(),
                    integrity_state: "pending".to_owned(),
                    comparability: false,
                },
            },
        );
        state
    }

    fn head(&self, path: &AgentPath) -> String {
        self.heads
            .get(path)
            .cloned()
            .unwrap_or_else(|| "playback-started".to_owned())
    }

    fn decision(kind: &'static str) -> EventDetail {
        EventDetail::AgentDecision(AgentDecisionDetail {
            transition_kind: kind.to_owned(),
            input_digest: None,
            output_digest: None,
        })
    }

    fn model_terminal(event_id: &str, status: &'static str) -> EventDetail {
        EventDetail::ModelCallTerminal(ModelCallDetail {
            trace_id: event_id.to_owned(),
            request_digest: None,
            response_digest: None,
            elapsed_ns: None,
            // The native Usage ledger normalizes absent usage and clamps large
            // counts. It does not establish original optional wire measurements.
            input_tokens: None,
            output_tokens: None,
            retry: None,
            status_class: status.to_owned(),
        })
    }

    fn observe(&mut self, metadata: TrajectoryMetadata) -> ControlFlow<()> {
        if self.failure.is_some() {
            return ControlFlow::Break(());
        }
        let event_id = format!("native-{}", metadata.seq);
        let mut admitted_child = None;
        let mut settled_child = None;
        let mut planned_seq = None;
        let detail = match metadata.event {
            TrajectoryMetadataEvent::Started if !metadata.path.is_root() => {
                // Child Started and first-token stamps can precede their
                // submission. Real parent admission/settlement supplies the
                // cross-session relation without inventing a new timestamp.
                return ControlFlow::Continue(());
            }
            TrajectoryMetadataEvent::ModelCallFirstToken(_)
            | TrajectoryMetadataEvent::Waited(_) => {
                return ControlFlow::Continue(());
            }
            TrajectoryMetadataEvent::Started => Self::decision("agent_started"),
            TrajectoryMetadataEvent::ModelCallPlanned(_) => Self::decision("model_call_planned"),
            TrajectoryMetadataEvent::ModelCallCompleted { .. } => {
                Self::model_terminal(&event_id, "completed")
            }
            TrajectoryMetadataEvent::ModelCallFailed(_) => {
                Self::model_terminal(&event_id, "failed")
            }
            TrajectoryMetadataEvent::FormatError { .. } => {
                Self::model_terminal(&event_id, "format_error")
            }
            TrajectoryMetadataEvent::BudgetRefused => Self::decision("budget_refused"),
            TrajectoryMetadataEvent::ContextCompaction { .. } => {
                // The recovery is a session-level decision, not a model-call
                // terminal: the overflowed call never completed.
                Self::decision("context_compaction")
            }
            TrajectoryMetadataEvent::ToolCallPlanned => Self::decision("tool_call_planned"),
            TrajectoryMetadataEvent::ToolCallCompleted {
                planned_seq: intent,
                termination,
                duration_ns,
            } => {
                planned_seq = intent;
                let status = match termination {
                    ToolTermination::Exited { code: 0 } => "exited_success",
                    ToolTermination::Exited { .. } => "exited_failure",
                    ToolTermination::TimedOut { .. } => "timed_out",
                    ToolTermination::Running { .. } => "running",
                    ToolTermination::ConfirmationAnswered => "confirmation_answered",
                    ToolTermination::Denied { .. } => "denied",
                    ToolTermination::Interrupted => "interrupted",
                    ToolTermination::SandboxLost => "sandbox_lost",
                };
                EventDetail::ToolTerminal(ToolDetail {
                    tool_class: "native_tool".to_owned(),
                    elapsed_ns: Some(duration_ns),
                    status_class: status.to_owned(),
                    command_digest: None,
                    output_digest: None,
                })
            }
            TrajectoryMetadataEvent::ChildStarted(child) => {
                admitted_child = Some(child);
                Self::decision("child_started")
            }
            TrajectoryMetadataEvent::ChildStopped(event) => {
                settled_child = Some(event.child);
                Self::decision("child_stopped")
            }
            TrajectoryMetadataEvent::Stopped(_) => Self::decision("agent_stopped"),
        };
        // Same-session edges describe original serialized emission/state-fold
        // happens-before, never tool A -> tool B execution dependencies or
        // adjacency of unrelated sessions on the writer thread.
        let mut parents = vec![self.head(&metadata.path)];
        if let Some(child) = settled_child
            && let Some(head) = self.heads.remove(&child)
        {
            parents.push(head);
        }
        if let Some(seq) = planned_seq {
            parents.push(format!("native-{seq}"));
        }
        self.push(event_id.clone(), metadata.at_ns, parents, detail);
        if self.failure.is_some() {
            return ControlFlow::Break(());
        }
        self.heads.insert(metadata.path, event_id.clone());
        if let Some(child) = admitted_child {
            self.heads.insert(child, event_id);
        }
        ControlFlow::Continue(())
    }

    fn push(
        &mut self,
        event_id: String,
        at_ns: i64,
        mut parents: Vec<String>,
        detail: EventDetail,
    ) {
        if self.failure.is_some() {
            return;
        }
        // Relative subtraction in i128 preserves even a negative injected
        // origin without clamping, overflow or changing the observed instant.
        let Ok(observed_ns) = u64::try_from(i128::from(at_ns) - i128::from(self.origin_ns)) else {
            self.failure = Some(PlaybackArtifactFailure::CaptureFailed);
            return;
        };
        parents.sort();
        parents.dedup();
        if self
            .capture
            .capture(CaptureEvent {
                event_id,
                observed_ns,
                parent_event_ids: parents,
                detail,
            })
            .is_err()
        {
            self.failure = Some(PlaybackArtifactFailure::CaptureFailed);
        }
    }

    /// Observe the original verifier command's confirmed exit, not its grade.
    /// The caller retains actual verification and resource authority.
    pub fn verifier_completed(&mut self, at_ns: i64, verifier: VerifierDetail) {
        let root = AgentPath::root();
        self.push(
            "verifier-terminal".to_owned(),
            at_ns,
            vec![self.head(&root)],
            EventDetail::VerifierTerminal(verifier),
        );
        if self.failure.is_some() {
            return;
        }
        self.heads
            .insert(root.clone(), "verifier-terminal".to_owned());
    }

    /// Observe score selection by the original grading owner after report sealing.
    /// A score does not imply that a verifier command ran (for example, apply failure).
    pub fn score_selected(&mut self, at_ns: i64, score: VerifierDetail) {
        let root = AgentPath::root();
        self.push(
            "score-selected".to_owned(),
            at_ns,
            vec![self.head(&root)],
            EventDetail::ScoreSelected(score),
        );
        self.heads.insert(root, "score-selected".to_owned());
    }

    /// Finalize only with the owning lifecycle's actual terminal axes after
    /// qualified cleanup. Artifact failure stays independent of those facts.
    pub fn finalize(
        mut self,
        at_ns: i64,
        axes: PlaybackOutcomeAxes,
        terminal_reason: &'static str,
    ) -> Result<PlaybackEventCapture, PlaybackArtifactFailure> {
        self.push(
            "playback-terminal".to_owned(),
            at_ns,
            vec![self.head(&AgentPath::root())],
            EventDetail::ExecutionTerminal {
                source_kind: NATIVE_AGENT_SOURCE_KIND.to_owned(),
                axes,
                terminal_reason: terminal_reason.to_owned(),
            },
        );
        match self.failure {
            Some(failure) => Err(failure),
            None => Ok(self.capture),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::agent::stop::AgentStopReason;
    use aiperf_core::model::agent::trajectory::ChildStoppedEvent;
    use aiperf_core::model::agent::trajectory::ModelCallIndex;
    use aiperf_core::model::agent::trajectory::StoppedEvent;
    use aiperf_core::model::agent::trajectory::Usage;

    fn event(
        seq: u64,
        path: AgentPath,
        at_ns: i64,
        event: TrajectoryMetadataEvent,
    ) -> TrajectoryMetadata {
        TrajectoryMetadata {
            seq,
            path,
            at_ns,
            event,
        }
    }

    fn axes() -> PlaybackOutcomeAxes {
        PlaybackOutcomeAxes {
            result_state: "completed".to_owned(),
            integrity_state: "valid".to_owned(),
            comparability: true,
        }
    }

    fn stopped() -> TrajectoryMetadataEvent {
        TrajectoryMetadataEvent::Stopped(Box::new(StoppedEvent {
            stop: AgentStopReason::Submitted,
            ledger: Default::default(),
            counters: Default::default(),
        }))
    }

    #[test]
    fn native_signed_time_and_delegation_use_original_fold_relations() {
        let root = AgentPath::root();
        let child = root.child(0);
        let mut capture = NativePlaybackCapture::attach(-100, CaptureBudget::default());
        let observations = [
            event(0, root.clone(), -100, TrajectoryMetadataEvent::Started),
            event(
                1,
                root.clone(),
                -90,
                TrajectoryMetadataEvent::ChildStarted(child.clone()),
            ),
            event(2, child.clone(), -95, TrajectoryMetadataEvent::Started),
            event(
                3,
                root.clone(),
                -1000,
                TrajectoryMetadataEvent::ModelCallFirstToken(ModelCallIndex::new(0)),
            ),
            event(
                4,
                child.clone(),
                -80,
                TrajectoryMetadataEvent::ModelCallPlanned(ModelCallIndex::new(0)),
            ),
            event(
                5,
                child.clone(),
                -70,
                TrajectoryMetadataEvent::ModelCallCompleted {
                    call: ModelCallIndex::new(0),
                    usage: Usage::default(),
                },
            ),
            event(6, child.clone(), -60, stopped()),
            event(
                7,
                root.clone(),
                -50,
                TrajectoryMetadataEvent::ChildStopped(ChildStoppedEvent {
                    child,
                    stop: AgentStopReason::Submitted,
                    counters: Default::default(),
                }),
            ),
            event(8, root.clone(), -40, stopped()),
        ];
        for observation in observations {
            assert!(capture.observe(observation).is_continue());
        }
        let verifier = VerifierDetail {
            verifier_id: "selected-verifier".to_owned(),
            score_name: None,
            score_value: None,
            score_version: None,
            evidence_digests: Vec::new(),
        };
        let score = VerifierDetail {
            score_name: Some("reward".to_owned()),
            score_value: Some(1.0),
            score_version: Some("0".to_owned()),
            ..verifier.clone()
        };
        capture.verifier_completed(0, verifier);
        capture.score_selected(0, score);
        let capture = capture.finalize(10, axes(), "completed").unwrap();
        let rows = capture.events();
        assert_eq!(rows.len(), 11);
        assert!(
            !rows
                .iter()
                .any(|row| matches!(row.event_id.as_str(), "native-2" | "native-3"))
        );
        let row = |id: &str| rows.iter().find(|row| row.event_id == id).unwrap();
        assert_eq!(row("native-4").parent_event_ids, vec!["native-1"]);
        assert_eq!(
            row("native-7").parent_event_ids,
            vec!["native-1", "native-6"]
        );
        assert_eq!(row("native-5").offset_ns, 30);
        assert_eq!(row("playback-terminal").offset_ns, 110);
        assert_eq!(
            row("score-selected").parent_event_ids,
            vec!["verifier-terminal"]
        );
        let EventDetail::ModelCallTerminal(detail) = &row("native-5").detail else {
            panic!("actual model observation");
        };
        assert_eq!(
            (detail.input_tokens, detail.output_tokens, detail.elapsed_ns),
            (None, None, None)
        );
        assert!(rows.iter().all(|row| row.parent_event_ids.len() <= 2));
    }

    #[test]
    fn more_than_64_tool_observations_need_no_new_cap_or_synthetic_join() {
        let root = AgentPath::root();
        let mut capture = NativePlaybackCapture::attach(0, CaptureBudget::default());
        assert!(
            capture
                .observe(event(0, root.clone(), 0, TrajectoryMetadataEvent::Started))
                .is_continue()
        );
        for index in 0..130_u64 {
            assert!(
                capture
                    .observe(event(
                        1 + index,
                        root.clone(),
                        1 + index as i64,
                        TrajectoryMetadataEvent::ToolCallPlanned
                    ))
                    .is_continue()
            );
        }
        for index in 0..130_u64 {
            assert!(
                capture
                    .observe(event(
                        131 + index,
                        root.clone(),
                        131 + index as i64,
                        TrajectoryMetadataEvent::ToolCallCompleted {
                            planned_seq: Some(1 + index),
                            termination: ToolTermination::Running { after_ns: 7 },
                            duration_ns: 7,
                        }
                    ))
                    .is_continue()
            );
        }
        let capture = capture.finalize(300, axes(), "completed").unwrap();
        assert_eq!(capture.events().len(), 263);
        assert_eq!(
            capture
                .events()
                .iter()
                .filter(|row| matches!(row.detail, EventDetail::ToolTerminal(_)))
                .count(),
            130
        );
        for row in capture.events() {
            assert!(row.parent_event_ids.len() <= 2);
            if let EventDetail::ToolTerminal(detail) = &row.detail {
                assert_eq!(detail.status_class, "running");
                assert_eq!(detail.elapsed_ns, Some(7));
                assert!(detail.command_digest.is_none() && detail.output_digest.is_none());
            }
            assert!(!matches!(row.detail, EventDetail::ToolStarted(_)));
        }
    }

    #[test]
    fn capture_faults_latch_instead_of_clamping_time_or_truncating_a_ledger() {
        for budget_fault in [false, true] {
            let budget = if budget_fault {
                CaptureBudget {
                    max_events: 1,
                    max_bytes: usize::MAX,
                }
            } else {
                CaptureBudget::default()
            };
            let mut capture = NativePlaybackCapture::attach(0, budget);
            let at_ns = if budget_fault { 1 } else { -1 };
            assert!(
                capture
                    .observe(event(
                        0,
                        AgentPath::root(),
                        at_ns,
                        TrajectoryMetadataEvent::Started
                    ))
                    .is_break()
            );
            assert!(matches!(
                capture.finalize(2, axes(), "completed"),
                Err(PlaybackArtifactFailure::CaptureFailed)
            ));
        }
    }

    #[test]
    fn policy_zero_selection_does_not_invent_a_verifier_exit() {
        let mut capture = NativePlaybackCapture::attach(0, CaptureBudget::default());
        capture.score_selected(
            1,
            VerifierDetail {
                verifier_id: "task_verifier".to_owned(),
                score_name: Some("reward".to_owned()),
                score_value: Some(0.0),
                score_version: None,
                evidence_digests: Vec::new(),
            },
        );
        let capture = capture.finalize(2, axes(), "completed").unwrap();
        assert_eq!(capture.events().len(), 3);
        assert!(
            !capture
                .events()
                .iter()
                .any(|event| matches!(event.detail, EventDetail::VerifierTerminal(_)))
        );
        let EventDetail::ScoreSelected(score) = &capture.events()[1].detail else {
            panic!("original selected policy score")
        };
        assert_eq!(score.score_value, Some(0.0));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn receipt_requires_the_successful_matching_original_trajectory_ack() {
        for mode in 0..4 {
            let (consumer, receipt) = capture_native_playback(0);
            let actual = TrajectoryRef {
                sha256: "original-close".to_owned(),
                records: 1,
            };
            match mode {
                0 => consumer.finish(Ok(actual.clone())),
                1 => consumer.finish(Err(TrajectoryError::Closed)),
                2 => drop(consumer),
                _ => consumer.finish(Ok(actual.clone())),
            }
            let expected = if mode == 0 {
                None
            } else {
                Some(TrajectoryRef {
                    records: 2,
                    ..actual
                })
            };
            assert!(matches!(
                receipt.close(expected.as_ref()).await,
                Err(PlaybackArtifactFailure::CaptureFailed)
            ));
        }
    }
}
