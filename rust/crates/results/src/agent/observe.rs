// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The bounded, content-safe record tap on the trajectory pipeline.
//!
//! [`TrajectoryRecordObserver`] is the live-observation tap: an optional
//! synchronous hook on the engine's `AgentRunner` that sees every
//! trajectory record the session — and every delegated child session on the
//! trial's shared sink — submits, immediately after the fold applies it,
//! with its final trial-wide `seq` already assigned. The session's
//! `Started` record bypasses the runner's `emit_at` path (it is submitted
//! directly in `drive`), so the tap is invoked at both points and no record
//! escapes observation.
//!
//! The tap mirrors the trajectory sink's own discipline (the authority path
//! never drops records, so the observation path has nothing to coalesce):
//!
//! - **Infallible**: the observer is a plain `Fn` returning nothing, and a
//!   panicking observer is contained (`notify` catches the unwind, the
//!   writer's metadata-consumer precedent). Observation can never fail the
//!   run.
//! - **Synchronous and I/O-free**: the observer runs inside the record's
//!   submission stretch on the measurement thread; it must return promptly
//!   and never block.
//! - **Projection-only**: the tap sees records PRE-redaction (the writer
//!   sanitizes only its own persistence copy), so a consumer must never
//!   forward payload bytes. [`RecordObservation::from_record`] is the
//!   metadata-only projection for them: kind, identity, timing, usage,
//!   durations and blob LENGTHS — never payload content. Content previews
//!   are a permissioned-evidence concern, not this tap's.
//!
//! Observation order is submission order: the sink stamps a record's `seq`
//! in the same synchronous step that enqueues it, and the observer runs
//! before that stretch ends, so observers see strictly increasing `seq`
//! values across the trial's interleaved sessions.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;

use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::BlobRef;
use aiperf_core::model::agent::trajectory::BudgetRefusedEvent;
use aiperf_core::model::agent::trajectory::ChildStartedEvent;
use aiperf_core::model::agent::trajectory::ChildStoppedEvent;
use aiperf_core::model::agent::trajectory::CompactionTier;
use aiperf_core::model::agent::trajectory::CompactionTrigger;
use aiperf_core::model::agent::trajectory::FormatErrorKind;
use aiperf_core::model::agent::trajectory::ModelCallFailedEvent;
use aiperf_core::model::agent::trajectory::ModelCallFirstTokenEvent;
use aiperf_core::model::agent::trajectory::ModelCallIndex;
use aiperf_core::model::agent::trajectory::StartedEvent;
use aiperf_core::model::agent::trajectory::StoppedEvent;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::agent::trajectory::Usage;
use aiperf_core::model::agent::trajectory::WaitedEvent;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::wire::ToolCallId;
use uuid::Uuid;

/// Sees every trajectory record of a session and its delegated children,
/// synchronously at submission, with the record's final trial-wide `seq`.
///
/// Presentation only: the observer cannot change the run. See the module
/// documentation for the infallible / I/O-free / projection-only discipline.
pub type TrajectoryRecordObserver = Rc<dyn Fn(&TrajectoryRecord)>;

/// Deliver `record` to the attached observer, if any, containing any
/// observer panic: observation can never fail the run. A panicking observer
/// still trips the default panic hook, so the defect stays visible.
#[doc(hidden)]
pub fn notify(observer: &Option<TrajectoryRecordObserver>, record: &TrajectoryRecord) {
    if let Some(observer) = observer {
        let _ = catch_unwind(AssertUnwindSafe(|| observer(record)));
    }
}

/// One tool invocation's identity as declared by a model call, minus its
/// argument payload (whose declared length stays in the record's
/// [`RecordObservation::blob_lens`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservedToolCall {
    /// The invocation identity (provider-minted for native dialects,
    /// codec-synthesized for scripted models; unique per session by the
    /// fold's enforcement).
    pub call_id: ToolCallId,
    /// The tool's name.
    pub name: String,
}

/// A trajectory event projected to content-safe metadata.
///
/// Events that carry no payloads pass through as their original types; the
/// six payload-carrying events are projected by hand and drop every
/// [`aiperf_core::model::agent::trajectory::Blob`] field — the payloads' declared
/// lengths remain, in field order, in the record's
/// [`RecordObservation::blob_lens`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObservedEvent {
    /// Session open.
    Started(Box<StartedEvent>),
    /// Write-ahead model-call intent; `appended`, `tools` and `sampling`
    /// payload references project to lengths only.
    ModelCallPlanned {
        /// The planned call.
        call: ModelCallIndex,
        /// The call's output cap; `None` records the server default.
        max_output_tokens: Option<u32>,
    },
    /// First token of a model call observed (the record's `at_ns` is the
    /// true instant, possibly restamped earlier than submission).
    ModelCallFirstToken(ModelCallFirstTokenEvent),
    /// A model call settled successfully; the assembled `message` payload
    /// projects to a length only.
    ModelCallCompleted {
        /// The settled call.
        call: ModelCallIndex,
        /// Why the provider stopped generating.
        finish: FinishReason,
        /// Server-reported usage.
        usage: Usage,
        /// The join key to the request plane's standard record.
        record_uuid: Uuid,
        /// The declared tool invocations, without their argument payloads.
        tool_calls: Vec<ObservedToolCall>,
    },
    /// A model call failed with a typed provider class.
    ModelCallFailed(ModelCallFailedEvent),
    /// The model's output was rejected as malformed for the program; the
    /// retained rejected assembly projects to lengths only.
    FormatError {
        /// The call whose output was rejected.
        call: ModelCallIndex,
        /// The format-error kind.
        kind: FormatErrorKind,
        /// The usage the provider reported for the rejected call.
        usage: Usage,
        /// Why the provider stopped generating, when a finish frame exists.
        finish: Option<FinishReason>,
        /// The request-plane join key, when the request was issued.
        record_uuid: Option<Uuid>,
        /// The declared tool invocations, without their argument payloads.
        tool_calls: Vec<ObservedToolCall>,
    },
    /// A model call was refused at issuance by budget reservation.
    BudgetRefused(BudgetRefusedEvent),
    /// The conversation history was compacted and the session continued; the
    /// post-compaction `history` payloads project to lengths only.
    ContextCompaction {
        /// The issued call whose rejection triggered recovery, when any.
        call: Option<ModelCallIndex>,
        /// What triggered the compaction.
        trigger: CompactionTrigger,
        /// Which recovery tier produced the handoff.
        tier: CompactionTier,
        /// Leading pre-compaction messages retained verbatim.
        retained: u32,
        /// Messages dropped by the unwind and the replacement together.
        dropped: u32,
        /// Combined usage of the summarization sub-calls.
        usage: Usage,
    },
    /// Write-ahead tool-call intent; the `args` payload projects to a length
    /// only.
    ToolCallPlanned {
        /// The invocation identity.
        call_id: ToolCallId,
        /// The tool's name.
        tool: String,
    },
    /// A tool call terminated; the `output` payload projects to a length
    /// only.
    ToolCallCompleted {
        /// The invocation identity.
        call_id: ToolCallId,
        /// How the call terminated.
        termination: ToolTermination,
        /// The output size before bounding.
        raw_output_bytes: u64,
        /// Wall duration of the call.
        duration_ns: u64,
    },
    /// A harness-side wait.
    Waited(WaitedEvent),
    /// A delegated child session started.
    ChildStarted(Box<ChildStartedEvent>),
    /// A delegated child session stopped.
    ChildStopped(ChildStoppedEvent),
    /// Session terminal.
    Stopped(Box<StoppedEvent>),
}

/// One submitted record's content-safe projection: kind, identity, timing,
/// usage, durations and payload lengths — never payload bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordObservation {
    /// The record's final trial-wide sequence, assigned by the trial's
    /// one sink at submission.
    pub seq: u64,
    /// The session's delegation path (the stable session identity).
    pub path: AgentPath,
    /// The event instant on the session's injected clock.
    pub at_ns: i64,
    /// The declared length of every payload the record carries, in the
    /// record's own blob order ([`TrajectoryRecord::blobs`]); the payload
    /// bytes themselves never enter the projection.
    pub blob_lens: Vec<u64>,
    /// The projected event.
    pub event: ObservedEvent,
}

impl RecordObservation {
    /// Project one submitted record to its content-safe observation. Pure
    /// and infallible: reads metadata and blob references only, never
    /// payload bytes.
    pub fn from_record(record: &TrajectoryRecord) -> Self {
        let blob_lens = record
            .blobs()
            .iter()
            .map(|blob| match blob.reference() {
                BlobRef::Stored { len, .. } | BlobRef::Elided { len } => len,
            })
            .collect();
        let observed_tool_calls =
            |headers: &[aiperf_core::model::agent::trajectory::ToolCallHeader]| {
                headers
                    .iter()
                    .map(|header| ObservedToolCall {
                        call_id: header.call_id.clone(),
                        name: header.name.clone(),
                    })
                    .collect()
            };
        let event = match &record.event {
            TrajectoryEvent::Started(event) => ObservedEvent::Started(event.clone()),
            TrajectoryEvent::ModelCallPlanned(event) => ObservedEvent::ModelCallPlanned {
                call: event.call,
                max_output_tokens: event.max_output_tokens,
            },
            TrajectoryEvent::ModelCallFirstToken(event) => {
                ObservedEvent::ModelCallFirstToken(event.clone())
            }
            TrajectoryEvent::ModelCallCompleted(event) => ObservedEvent::ModelCallCompleted {
                call: event.call,
                finish: event.finish,
                usage: event.usage,
                record_uuid: event.record_uuid,
                tool_calls: observed_tool_calls(&event.tool_calls),
            },
            TrajectoryEvent::ModelCallFailed(event) => {
                ObservedEvent::ModelCallFailed(event.clone())
            }
            TrajectoryEvent::FormatError(event) => ObservedEvent::FormatError {
                call: event.call,
                kind: event.kind,
                usage: event.usage,
                finish: event.finish,
                record_uuid: event.record_uuid,
                tool_calls: observed_tool_calls(&event.tool_calls),
            },
            TrajectoryEvent::BudgetRefused(event) => ObservedEvent::BudgetRefused(event.clone()),
            TrajectoryEvent::ContextCompaction(event) => ObservedEvent::ContextCompaction {
                call: event.call,
                trigger: event.trigger,
                tier: event.tier,
                retained: event.retained,
                dropped: event.dropped,
                usage: event.usage,
            },
            TrajectoryEvent::ToolCallPlanned(event) => ObservedEvent::ToolCallPlanned {
                call_id: event.call_id.clone(),
                tool: event.tool.clone(),
            },
            TrajectoryEvent::ToolCallCompleted(event) => ObservedEvent::ToolCallCompleted {
                call_id: event.call_id.clone(),
                termination: event.termination,
                raw_output_bytes: event.raw_output_bytes,
                duration_ns: event.duration_ns,
            },
            TrajectoryEvent::Waited(event) => ObservedEvent::Waited(event.clone()),
            TrajectoryEvent::ChildStarted(event) => ObservedEvent::ChildStarted(event.clone()),
            TrajectoryEvent::ChildStopped(event) => ObservedEvent::ChildStopped(event.clone()),
            TrajectoryEvent::Stopped(event) => ObservedEvent::Stopped(event.clone()),
        };
        Self {
            seq: record.seq,
            path: record.path.clone(),
            at_ns: record.at_ns,
            blob_lens,
            event,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::agent::trajectory::Blob;
    use aiperf_core::model::agent::trajectory::ContextCompactionEvent;
    use aiperf_core::model::agent::trajectory::FormatErrorEvent;
    use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
    use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
    use aiperf_core::model::agent::trajectory::ToolCallCompletedEvent;
    use aiperf_core::model::agent::trajectory::ToolCallHeader;
    use aiperf_core::model::agent::trajectory::ToolCallPlannedEvent;
    use bytes::Bytes;

    fn blob(payload: &'static [u8]) -> Blob {
        Blob::stored(0, Bytes::from_static(payload))
    }

    fn record(event: TrajectoryEvent) -> TrajectoryRecord {
        TrajectoryRecord {
            persistence: None,
            seq: 41,
            path: AgentPath::root().child(2),
            at_ns: 7_500,
            event,
        }
    }

    /// Every payload-carrying variant: the projection's own `Debug` rendering
    /// must contain no payload bytes, while the declared lengths survive in
    /// `blob_lens`. (The type-level property — no `Bytes`/`Blob` field exists
    /// on the projection — is what makes this hold by construction; the scan
    /// guards the hand-projected variants against a future field re-adding
    /// content.)
    #[test]
    fn projection_never_carries_payload_bytes() {
        let sentinels: [&[u8]; 8] = [
            b"PAYLOAD-MARKER-appended",
            b"PAYLOAD-MARKER-tools",
            b"PAYLOAD-MARKER-sampling",
            b"PAYLOAD-MARKER-message",
            b"PAYLOAD-MARKER-args",
            b"PAYLOAD-MARKER-history",
            b"PAYLOAD-MARKER-output",
            b"PAYLOAD-MARKER-format-error",
        ];
        let records = vec![
            record(TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
                call: ModelCallIndex::new(0),
                appended: vec![blob(sentinels[0])],
                policy_records: Vec::new(),
                tools: Some(blob(sentinels[1])),
                sampling: blob(sentinels[2]),
                max_output_tokens: Some(64),
            })),
            record(TrajectoryEvent::ModelCallCompleted(
                ModelCallCompletedEvent {
                    call: ModelCallIndex::new(0),
                    message: blob(sentinels[3]),
                    tool_calls: vec![ToolCallHeader {
                        call_id: ToolCallId::new("call_1").expect("id"),
                        name: "read".to_string(),
                        args: blob(sentinels[4]),
                    }],
                    finish: FinishReason::ToolCalls,
                    usage: Usage {
                        prompt_tokens: 9,
                        cached_prompt_tokens: 2,
                        completion_tokens: 3,
                    },
                    record_uuid: Uuid::nil(),
                },
            )),
            record(TrajectoryEvent::FormatError(FormatErrorEvent {
                call: ModelCallIndex::new(1),
                kind: FormatErrorKind::NoToolCall,
                usage: Usage::default(),
                message: Some(blob(sentinels[7])),
                tool_calls: vec![ToolCallHeader {
                    call_id: ToolCallId::new("call_bad").expect("id"),
                    name: "mystery".to_string(),
                    args: blob(sentinels[4]),
                }],
                finish: Some(FinishReason::ToolCalls),
                record_uuid: Some(Uuid::nil()),
            })),
            record(TrajectoryEvent::ContextCompaction(ContextCompactionEvent {
                call: None,
                trigger: CompactionTrigger::ProactiveThreshold,
                tier: CompactionTier::Summarized,
                retained: 1,
                dropped: 2,
                history: vec![blob(sentinels[5]), blob(sentinels[5])],
                policy_records: vec![],
                usage: Usage::default(),
            })),
            record(TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
                call_id: ToolCallId::new("call_1").expect("id"),
                tool: "read".to_string(),
                args: blob(sentinels[4]),
            })),
            record(TrajectoryEvent::ToolCallCompleted(ToolCallCompletedEvent {
                call_id: ToolCallId::new("call_1").expect("id"),
                termination: ToolTermination::Exited { code: 0 },
                output: blob(sentinels[6]),
                raw_output_bytes: 23,
                duration_ns: 55_000,
            })),
        ];
        for record in &records {
            let observation = RecordObservation::from_record(record);
            let rendered = format!("{observation:?}");
            for sentinel in sentinels {
                let sentinel = std::str::from_utf8(sentinel).expect("sentinels are UTF-8");
                assert!(
                    !rendered.contains(sentinel),
                    "the projection of {:?} leaked {sentinel}",
                    record.event.kind_name()
                );
            }
            let declared: Vec<u64> = record
                .blobs()
                .iter()
                .map(|blob| match blob.reference() {
                    BlobRef::Stored { len, .. } | BlobRef::Elided { len } => len,
                })
                .collect();
            assert_eq!(
                observation.blob_lens,
                declared,
                "blob lengths survive in field order for {:?}",
                record.event.kind_name()
            );
            assert!(!observation.blob_lens.is_empty());
        }
    }

    /// Identity, timing and metadata survive the projection exactly.
    #[test]
    fn projection_preserves_metadata() {
        let record = record(TrajectoryEvent::ModelCallCompleted(
            ModelCallCompletedEvent {
                call: ModelCallIndex::new(3),
                message: blob(b"PAYLOAD-MARKER-message"),
                tool_calls: vec![ToolCallHeader {
                    call_id: ToolCallId::new("call_9").expect("id"),
                    name: "bash".to_string(),
                    args: blob(b"PAYLOAD-MARKER-args"),
                }],
                finish: FinishReason::Stop,
                usage: Usage {
                    prompt_tokens: 11,
                    cached_prompt_tokens: 4,
                    completion_tokens: 6,
                },
                record_uuid: Uuid::from_u128(0x1234),
            },
        ));
        let observation = RecordObservation::from_record(&record);
        assert_eq!(observation.seq, 41);
        assert_eq!(observation.path, AgentPath::root().child(2));
        assert_eq!(observation.at_ns, 7_500);
        let ObservedEvent::ModelCallCompleted {
            call,
            finish,
            usage,
            record_uuid,
            tool_calls,
        } = observation.event
        else {
            panic!("a completion projects to a completion");
        };
        assert_eq!(call, ModelCallIndex::new(3));
        assert_eq!(finish, FinishReason::Stop);
        assert_eq!(usage.prompt_tokens, 11);
        assert_eq!(record_uuid, Uuid::from_u128(0x1234));
        assert_eq!(
            tool_calls,
            vec![ObservedToolCall {
                call_id: ToolCallId::new("call_9").expect("id"),
                name: "bash".to_string(),
            }]
        );
    }

    /// The session-open event passes through with its identity and program
    /// metadata intact, and carries no payload lengths.
    #[test]
    fn projection_passes_through_content_free_events() {
        let program =
            aiperf_core::model::agent::trajectory::AgentDefinitionDigest::new("0".repeat(64))
                .expect("valid definition digest");
        let limits: aiperf_core::model::agent::limits::AgentLimits =
            serde_json::from_str(
                r#"{"model_calls":1,"command_timeout_ns":1,"tokens":{},"max_response_bytes":1,"children":{"max_live":0,"max_total":0,"max_depth":0}}"#,
            )
            .expect("minimal valid limits");
        let started = record(TrajectoryEvent::Started(Box::new(StartedEvent {
            program: program.clone(),
            limits,
            parent_call: Some(ToolCallId::new("delegate-0").expect("id")),
            session_id: "session-uuid-1".to_string(),
        })));
        let observation = RecordObservation::from_record(&started);
        let ObservedEvent::Started(event) = observation.event else {
            panic!("started projects to started");
        };
        assert_eq!(event.session_id, "session-uuid-1");
        assert_eq!(
            event.parent_call,
            Some(ToolCallId::new("delegate-0").expect("id"))
        );
        assert_eq!(event.program, program);
        assert_eq!(observation.blob_lens, Vec::<u64>::new());
    }

    /// A panicking observer is contained: `notify` returns normally and the
    /// run's path is untouched.
    #[test]
    fn notify_contains_observer_panic() {
        let observer: TrajectoryRecordObserver = Rc::new(|_: &TrajectoryRecord| {
            panic!("observer defect");
        });
        let started = record(TrajectoryEvent::ModelCallFirstToken(
            ModelCallFirstTokenEvent {
                call: ModelCallIndex::new(0),
            },
        ));
        notify(&Some(observer), &started);
        notify(&None, &started);
    }
}
