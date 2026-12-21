// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The state-machine fold property: `fold(records) == state` at every prefix,
//! on both the in-memory records and records reloaded through the blob
//! resolver, plus the fold-discipline error cases.

use std::sync::Arc;

use bytes::Bytes;

use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_core::model::agent::limits::AgentCounters;
use aiperf_core::model::agent::limits::AgentLimitKind;
use aiperf_core::model::agent::spec::AgentSpec;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
use aiperf_core::model::agent::trajectory::AgentHeader;
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::Blob;
use aiperf_core::model::agent::trajectory::BudgetRefusedEvent;
use aiperf_core::model::agent::trajectory::ChildStartedEvent;
use aiperf_core::model::agent::trajectory::ChildStoppedEvent;
use aiperf_core::model::agent::trajectory::FormatErrorEvent;
use aiperf_core::model::agent::trajectory::FormatErrorKind;
use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
use aiperf_core::model::agent::trajectory::ModelCallIndex;
use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
use aiperf_core::model::agent::trajectory::ToolCallHeader;
use aiperf_core::model::agent::trajectory::ToolCallPlannedEvent;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::agent::trajectory::Usage;
use aiperf_core::model::agent::trajectory::WaitKind;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::wire::ToolCallId;
use aiperf_workloads::agent::action::{AgentAction, AgentActionResult};
use aiperf_workloads::agent::blobs::BlobResolver;
use aiperf_workloads::agent::state::{AgentState, AgentStateError, AgentStateMachine};

use crate::kernel_integration::fixtures::{
    DIGEST_HEX, MapResolver, Rng, all_variant_records, build_spec, fixture_uuid,
};

fn header() -> AgentHeader {
    AgentHeader {
        session_id: "session-prop".to_string(),
        path: AgentPath::root(),
        started_at_ns: 1_000_000,
        definition_digest: AgentDefinitionDigest::new(DIGEST_HEX).expect("fixture digest"),
        parent_call: None,
    }
}

struct Drive {
    machine: AgentStateMachine,
    records: Vec<TrajectoryRecord>,
    states: Vec<AgentState>,
    resolver: MapResolver,
    rng: Rng,
    at_ns: i64,
}

impl Drive {
    /// Record one action result at a fresh timestamp, then submit and apply
    /// the batch, snapshotting the state after each record.
    fn step(&mut self, result: AgentActionResult) {
        self.at_ns += 1 + self.rng.below(1_000) as i64;
        for record in self.machine.record(self.at_ns, result) {
            self.machine.apply(&record).expect("apply generated record");
            self.records.push(record);
            self.states.push(self.machine.state().clone());
        }
    }

    fn store(&mut self, bytes: Bytes) -> Blob {
        self.resolver.store(bytes)
    }
}

/// Replay `records` two ways — in-memory (payloads attached) and through a
/// JSON round trip whose payloads the resolver rehydrates — and return both
/// folded states.
fn replay_both_routes(
    spec: &Arc<AgentSpec>,
    records: &[TrajectoryRecord],
    resolver: &dyn BlobResolver,
) -> (AgentState, AgentState) {
    let in_memory = AgentStateMachine::replay(spec.clone(), records.iter().cloned(), resolver)
        .expect("in-memory replay")
        .state()
        .clone();
    let reloaded: Vec<TrajectoryRecord> = records
        .iter()
        .map(|record| {
            let json = serde_json::to_string(record).expect("record serializes");
            serde_json::from_str(&json).expect("record deserializes")
        })
        .collect();
    let rehydrated = AgentStateMachine::replay(spec.clone(), reloaded.into_iter(), resolver)
        .expect("rehydrated replay")
        .state()
        .clone();
    (in_memory, rehydrated)
}

/// Drive one scripted session through `decide`/`record`/`apply` with a seeded
/// generator, snapshotting the state after every applied record.
fn drive(seed: u64) -> Drive {
    let spec = build_spec();
    let (machine, started) = AgentStateMachine::open(spec, header());
    let mut drive = Drive {
        states: vec![machine.state().clone()],
        records: vec![started],
        machine,
        resolver: MapResolver::default(),
        rng: Rng::new(seed),
        at_ns: 1_000_000,
    };
    let mut completed_calls = 0u32;
    loop {
        match drive.machine.decide() {
            AgentAction::Finish(_) => break,
            AgentAction::Delegate(_) => break,
            AgentAction::CallModel(call) => {
                let appended = (0..=drive.rng.below(2))
                    .map(|i| drive.store(Bytes::from(format!("message {i}"))))
                    .collect();
                let tools = drive.store(Bytes::from_static(b"[]"));
                let sampling = drive.store(Bytes::from_static(b"{\"temperature\":0.7}"));
                let policy_records = if call.call.get() == 0 {
                    vec![drive.store(Bytes::from_static(
                        b"{\"schema\":\"drax.conversation-elision/1\"}",
                    ))]
                } else {
                    Vec::new()
                };
                drive.step(AgentActionResult::ModelPlanned {
                    call: call.call,
                    appended,
                    policy_records,
                    tools: Some(tools),
                    sampling,
                    max_output_tokens: call.max_output_tokens,
                });
                if drive.rng.below(10) < 8 {
                    drive.step(AgentActionResult::ModelFirstToken { call: call.call });
                }
                let dice = drive.rng.below(10);
                if dice < 6 {
                    // Every entry must be reachable: "read" batches shared,
                    // "bash" is the exclusive barrier, "mystery" the
                    // unknown-tool barrier. A count cap below the slice
                    // length would starve the later entries.
                    let tool_names = ["read", "read", "bash", "mystery"];
                    let count = drive.rng.below(5);
                    let tool_calls: Vec<ToolCallHeader> = (0..count)
                        .map(|i| ToolCallHeader {
                            call_id: ToolCallId::new(format!("c{}.{}", call.call.get(), i))
                                .expect("minted id"),
                            name: tool_names[(i as usize) % tool_names.len()].to_string(),
                            args: drive.store(Bytes::from_static(b"{}")),
                        })
                        .collect();
                    let finish = if tool_calls.is_empty() {
                        FinishReason::Stop
                    } else {
                        FinishReason::ToolCalls
                    };
                    let message = drive.store(Bytes::from_static(b"{\"role\":\"assistant\"}"));
                    let usage = Usage {
                        prompt_tokens: 100 + drive.rng.below(50) as u32,
                        cached_prompt_tokens: drive.rng.below(20) as u32,
                        completion_tokens: drive.rng.below(30) as u32,
                    };
                    drive.step(AgentActionResult::ModelCompleted {
                        call: call.call,
                        message,
                        tool_calls,
                        finish,
                        usage,
                        record_uuid: fixture_uuid(u64::from(call.call.get()) + 1),
                    });
                } else if dice < 8 {
                    drive.step(AgentActionResult::ModelFailed {
                        call: call.call,
                        class: ProviderFailureClass::Unavailable,
                    });
                } else {
                    // The retained rejected assembly rides the record (the
                    // fold treats payloads as opaque); replay rehydrates it.
                    let message = drive.store(Bytes::from_static(b"{\"role\":\"assistant\"}"));
                    let args = drive.store(Bytes::from_static(b"{\"q\":1}"));
                    drive.step(AgentActionResult::ModelFormatError {
                        call: call.call,
                        kind: FormatErrorKind::NoToolCall,
                        usage: Usage::default(),
                        message: Some(message),
                        tool_calls: vec![ToolCallHeader {
                            call_id: ToolCallId::new("bad").expect("fixture id"),
                            name: "mystery".to_string(),
                            args,
                        }],
                        finish: Some(FinishReason::ToolCalls),
                        record_uuid: fixture_uuid(900 + u64::from(call.call.get())),
                    });
                }
                completed_calls += 1;
                if drive.rng.below(4) == 0 {
                    let kind = match drive.rng.below(4) {
                        0 => WaitKind::Queue,
                        1 => WaitKind::Backoff,
                        2 => WaitKind::Provision,
                        _ => WaitKind::Sink,
                    };
                    let ns = drive.rng.below(5_000);
                    drive.step(AgentActionResult::Waited { kind, ns });
                }
            }
            AgentAction::RunTools(batch) => {
                for tool_call in batch.calls {
                    let args = drive.store(tool_call.args.clone());
                    drive.step(AgentActionResult::ToolPlanned {
                        call_id: tool_call.call_id.clone(),
                        tool: tool_call.name.clone(),
                        args,
                    });
                    let output = drive.store(Bytes::from_static(b"ok"));
                    let duration_ns = drive.rng.below(10_000);
                    drive.step(AgentActionResult::ToolCompleted {
                        call_id: tool_call.call_id,
                        termination: ToolTermination::Exited { code: 0 },
                        output,
                        raw_output_bytes: 2,
                        duration_ns,
                    });
                }
            }
        }
        if completed_calls >= 6 {
            drive.step(AgentActionResult::Stopped {
                stop: AgentStopReason::Submitted,
            });
            break;
        }
    }
    drive
}

#[test]
fn generator_streams_are_distinct_and_reach_both_barriers() {
    let streams: Vec<_> = (1..=8)
        .map(|seed| {
            let mut rng = Rng::new(seed);
            (0..32).map(|_| rng.next_u64()).collect::<Vec<_>>()
        })
        .collect();
    for (i, stream) in streams.iter().enumerate() {
        assert!(!streams[..i].contains(stream));
    }
    let names: std::collections::BTreeSet<_> = (1..=8)
        .flat_map(|seed| drive(seed).records)
        .filter_map(|record| match record.event {
            TrajectoryEvent::ToolCallPlanned(event) => Some(event.tool),
            _ => None,
        })
        .collect();
    assert!(names.contains("bash"));
    assert!(names.contains("mystery"));
    assert_eq!(Rng::new(0).next_u64(), Rng::new(1).next_u64());
}

#[test]
fn fold_equals_state_at_every_prefix_both_routes() {
    for seed in 1..=8u64 {
        let drive_out = drive(seed);
        assert!(
            drive_out.records.len() > 5,
            "seed {seed} produced a trivial trajectory"
        );
        let spec = drive_out.machine.spec().clone();
        for (prefix_end, expected) in drive_out.states.iter().enumerate() {
            let prefix = &drive_out.records[..=prefix_end];
            let (in_memory, rehydrated) = replay_both_routes(&spec, prefix, &drive_out.resolver);
            assert_eq!(
                &in_memory, expected,
                "seed {seed}: in-memory fold diverged at prefix {prefix_end}"
            );
            assert_eq!(
                &rehydrated, expected,
                "seed {seed}: rehydrated fold diverged at prefix {prefix_end}"
            );
        }
    }
}

#[test]
fn stopped_record_derives_ledger_and_counters_from_the_fold() {
    let spec = build_spec();
    let (mut machine, started) = AgentStateMachine::open(spec, header());
    assert_eq!(started.seq, 0);
    let mut at_ns = 2_000_000i64;
    let mut apply_one = |machine: &mut AgentStateMachine, result: AgentActionResult| {
        at_ns += 1_000;
        for record in machine.record(at_ns, result) {
            machine.apply(&record).expect("apply");
        }
    };
    let mut resolver = MapResolver::default();
    apply_one(
        &mut machine,
        AgentActionResult::ModelPlanned {
            call: ModelCallIndex::new(0),
            appended: Vec::new(),
            policy_records: Vec::new(),
            tools: None,
            sampling: resolver.store(Bytes::from_static(b"{}")),
            max_output_tokens: Some(4096),
        },
    );
    apply_one(
        &mut machine,
        AgentActionResult::ModelCompleted {
            call: ModelCallIndex::new(0),
            message: resolver.store(Bytes::from_static(b"{}")),
            tool_calls: Vec::new(),
            finish: FinishReason::Stop,
            usage: Usage {
                prompt_tokens: 100,
                cached_prompt_tokens: 40,
                completion_tokens: 20,
            },
            record_uuid: fixture_uuid(1),
        },
    );
    apply_one(
        &mut machine,
        AgentActionResult::Waited {
            kind: WaitKind::Queue,
            ns: 2_000,
        },
    );
    apply_one(
        &mut machine,
        AgentActionResult::Waited {
            kind: WaitKind::Sink,
            ns: 500,
        },
    );
    apply_one(
        &mut machine,
        AgentActionResult::Stopped {
            stop: AgentStopReason::Submitted,
        },
    );
    let stop = machine.state().stop().expect("stopped");
    assert_eq!(stop.ledger.wall_time_ns, (at_ns - 1_000_000) as u64);
    assert_eq!(stop.ledger.queue_ns, 2_000);
    assert_eq!(stop.ledger.sink_ns, 500);
    assert_eq!(stop.ledger.provision_ns, 0);
    assert_eq!(stop.ledger.backoff_ns, 0);
    assert_eq!(
        stop.ledger.working_time_ns(),
        (at_ns - 1_000_000) as u64 - 2_500
    );
    assert_eq!(stop.counters.model_calls, 1);
    assert_eq!(stop.counters.tool_calls, 0);
    assert_eq!(stop.counters.uncached_input_tokens, 60);
    assert_eq!(stop.counters.cached_input_tokens, 40);
    assert_eq!(stop.counters.output_tokens, 20);
    assert_eq!(stop.counters.format_errors, 0);
}

#[test]
fn open_started_record_carries_the_header_and_spec_limits() {
    let spec = build_spec();
    let (machine, started) = AgentStateMachine::open(spec.clone(), header());
    let TrajectoryEvent::Started(event) = &started.event else {
        panic!("open returns a started record");
    };
    assert_eq!(event.session_id, "session-prop");
    assert_eq!(event.program.as_str(), DIGEST_HEX);
    assert_eq!(event.limits, spec.limits);
    assert_eq!(event.parent_call, None);
    assert_eq!(started.seq, 0);
    assert!(started.path.is_root());
    assert_eq!(machine.state().next_seq(), 1);
    assert_eq!(machine.state().session_id(), "session-prop");
    assert!(machine.state().is_started());
    assert!(!machine.state().is_stopped());
}

#[test]
fn the_full_fixture_log_folds() {
    let mut resolver = MapResolver::default();
    let records = all_variant_records(&mut resolver);
    let machine = AgentStateMachine::replay(build_spec(), records.iter().cloned(), &resolver)
        .expect("fixture log folds");
    assert!(machine.state().is_stopped());
    assert_eq!(machine.state().model_call_count(), 4);
    assert_eq!(machine.state().tool_call_count(), 1);
    assert_eq!(machine.state().child_count(), 1);
}

#[test]
fn replay_rejects_an_empty_log() {
    let resolver = MapResolver::default();
    let error = AgentStateMachine::replay(build_spec(), Vec::new().into_iter(), &resolver)
        .expect_err("empty log");
    assert_eq!(error, AgentStateError::EmptyLog);
}

#[test]
fn replay_rejects_a_log_that_does_not_start_with_started() {
    let mut resolver = MapResolver::default();
    let records = all_variant_records(&mut resolver);
    let mut first = records[1].clone();
    first.seq = 0;
    let error = AgentStateMachine::replay(build_spec(), vec![first].into_iter(), &resolver)
        .expect_err("no started record");
    assert_eq!(
        error,
        AgentStateError::MissingStarted {
            actual: "model_call_planned"
        }
    );
}

#[test]
fn apply_rejects_a_duplicate_started() {
    let (mut machine, started) = AgentStateMachine::open(build_spec(), header());
    // A second started record with the dense next seq is a duplicate.
    let mut second = started;
    second.seq = 1;
    let error = machine.apply(&second).expect_err("duplicate started");
    assert_eq!(error, AgentStateError::DuplicateStarted { seq: 1 });
}

fn planned_record(seq: u64, call: u32) -> TrajectoryRecord {
    let mut resolver = MapResolver::default();
    TrajectoryRecord {
        persistence: None,
        seq,
        path: AgentPath::root(),
        at_ns: 2_000_000,
        event: TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
            call: ModelCallIndex::new(call),
            appended: Vec::new(),
            policy_records: Vec::new(),
            tools: None,
            sampling: resolver.store(Bytes::from_static(b"{}")),
            max_output_tokens: Some(4096),
        }),
    }
}

#[test]
fn apply_rejects_a_sequence_regression_and_accepts_an_interleaving_gap() {
    // A session's records strictly increase; the trial-wide dense sequence
    // is the shared sink's, so a delegated child's interleaved records leave
    // gaps in this session's own sequence.
    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    machine
        .apply(&planned_record(7, 0))
        .expect("a gap left by interleaved child records folds");
    assert_eq!(machine.state().next_seq(), 8);
    let error = machine
        .apply(&planned_record(7, 1))
        .expect_err("a repeated seq regresses");
    assert_eq!(
        error,
        AgentStateError::SequenceRegression {
            minimum: 8,
            actual: 7
        }
    );
}

#[test]
fn root_started_is_the_attempts_first_record_and_a_child_starts_mid_attempt() {
    let (_machine, mut started) = AgentStateMachine::open(build_spec(), header());
    started.seq = 3;
    let error = AgentStateMachine::replay(
        build_spec(),
        [started.clone()].into_iter(),
        &MapResolver::default(),
    )
    .expect_err("a root's started record is seq zero");
    assert_eq!(error, AgentStateError::RootStartedLate { seq: 3 });
    let mut child = header();
    child.path = AgentPath::root().child(0);
    let (mut live, mut started) = AgentStateMachine::open(build_spec(), child);
    started.seq = 3;
    live.sequence_started(3)
        .expect("a fresh child is re-sequenced onto its sink-assigned seq");
    let replayed =
        AgentStateMachine::replay(build_spec(), [started].into_iter(), &MapResolver::default())
            .expect("a child's started record lands mid-attempt");
    assert_eq!(
        live.state(),
        replayed.state(),
        "live == fold after re-sequencing"
    );
    assert_eq!(live.state().next_seq(), 4);
    let mut root = AgentStateMachine::open(build_spec(), header()).0;
    assert_eq!(
        root.sequence_started(1),
        Err(AgentStateError::RootStartedLate { seq: 1 })
    );
    root.apply(&planned_record(1, 0)).expect("planned");
    assert_eq!(
        root.sequence_started(0),
        Err(AgentStateError::StartedAlreadyFollowed { folded: 2 })
    );
}

#[test]
fn apply_rejects_a_path_mismatch() {
    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    let mut record = planned_record(1, 0);
    record.path = AgentPath::root().child(0);
    let error = machine.apply(&record).expect_err("path mismatch");
    assert_eq!(
        error,
        AgentStateError::PathMismatch {
            expected: AgentPath::root(),
            actual: AgentPath::root().child(0),
        }
    );
}

#[test]
fn apply_rejects_a_clock_regression() {
    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    let mut record = planned_record(1, 0);
    record.at_ns = 500_000;
    let error = machine.apply(&record).expect_err("regression");
    assert_eq!(
        error,
        AgentStateError::ClockRegression {
            previous: 1_000_000,
            actual: 500_000,
        }
    );
}

#[test]
fn apply_rejects_an_out_of_order_model_call_plan() {
    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    let error = machine
        .apply(&planned_record(1, 3))
        .expect_err("out of order");
    assert_eq!(
        error,
        AgentStateError::ModelCallOrder {
            expected: 0,
            actual: 3
        }
    );
}

#[test]
fn apply_rejects_a_settlement_for_an_unplanned_call() {
    let (mut machine, started) = AgentStateMachine::open(build_spec(), header());
    let mut resolver = MapResolver::default();
    let record = TrajectoryRecord {
        persistence: None,
        seq: 1,
        path: AgentPath::root(),
        at_ns: 2_000_000,
        event: TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
            call: ModelCallIndex::new(0),
            message: resolver.store(Bytes::from_static(b"{}")),
            tool_calls: Vec::new(),
            finish: FinishReason::Stop,
            usage: Usage {
                prompt_tokens: 1,
                cached_prompt_tokens: 0,
                completion_tokens: 1,
            },
            record_uuid: fixture_uuid(9),
        }),
    };
    let before = machine.state().clone();
    let error = machine.apply(&record).expect_err("unplanned");
    assert_eq!(error, AgentStateError::ModelCallNotPlanned(0));
    // A rejected apply leaves the fold untouched: the state still equals the
    // replay of the accepted prefix on both routes.
    assert_eq!(machine.state(), &before);
    assert_eq!(machine.state().counters().total_tokens(), 0);
    let (in_memory, rehydrated) = replay_both_routes(machine.spec(), &[started], &resolver);
    assert_eq!(machine.state(), &in_memory);
    assert_eq!(machine.state(), &rehydrated);
}

#[test]
fn a_rejected_duplicate_settlement_leaves_the_fold_untouched() {
    let mut resolver = MapResolver::default();
    let (mut machine, started) = AgentStateMachine::open(build_spec(), header());
    machine.apply(&planned_record(1, 0)).expect("plan");
    let completed = TrajectoryRecord {
        persistence: None,
        seq: 2,
        path: AgentPath::root(),
        at_ns: 2_000_100,
        event: TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
            call: ModelCallIndex::new(0),
            message: resolver.store(Bytes::from_static(b"{}")),
            tool_calls: Vec::new(),
            finish: FinishReason::Stop,
            usage: Usage {
                prompt_tokens: 3,
                cached_prompt_tokens: 1,
                completion_tokens: 2,
            },
            record_uuid: fixture_uuid(10),
        }),
    };
    machine.apply(&completed).expect("first settlement");
    let mut duplicate = completed.clone();
    duplicate.seq = 3;
    let accepted = vec![started, planned_record(1, 0), completed];
    let before = machine.state().clone();
    let error = machine.apply(&duplicate).expect_err("duplicate settlement");
    assert_eq!(error, AgentStateError::ModelCallAlreadySettled(0));
    assert_eq!(machine.state(), &before);
    let (in_memory, rehydrated) = replay_both_routes(machine.spec(), &accepted, &resolver);
    assert_eq!(machine.state(), &in_memory);
    assert_eq!(machine.state(), &rehydrated);
}

#[test]
fn apply_rejects_a_plan_while_the_previous_call_is_unsettled() {
    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    machine.apply(&planned_record(1, 0)).expect("plan");
    let before = machine.state().clone();
    let error = machine.apply(&planned_record(2, 1)).expect_err("unsettled");
    assert_eq!(error, AgentStateError::ModelCallNotSettled(0));
    assert_eq!(machine.state(), &before);
}

#[test]
fn decide_re_drives_an_unsettled_call_instead_of_planning_the_next() {
    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    machine.apply(&planned_record(1, 0)).expect("plan");
    // The planned call has not settled: decide re-drives it with the plan's
    // own token cap rather than suggesting a plan apply would reject.
    let action = machine.decide();
    let AgentAction::CallModel(call) = action else {
        panic!("an unsettled call is re-driven, found {action:?}");
    };
    assert_eq!(call.call, ModelCallIndex::new(0));
    assert_eq!(call.max_output_tokens, Some(4096));
}

#[test]
fn apply_rejects_a_completion_reusing_a_tool_call_id() {
    let mut resolver = MapResolver::default();
    let records = all_variant_records(&mut resolver);
    // The fixture's call 0 declared tool id `call_1`, planned and settled.
    // Call 1 failed, so planning call 2 is legal; its completion must not
    // redeclare `call_1`.
    let mut machine =
        AgentStateMachine::replay(build_spec(), records[..8].iter().cloned(), &resolver)
            .expect("prefix folds");
    machine.apply(&planned_record(8, 2)).expect("plan call 2");
    let reused = TrajectoryRecord {
        persistence: None,
        seq: 9,
        path: AgentPath::root(),
        at_ns: 2_000_000,
        event: TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
            call: ModelCallIndex::new(2),
            message: resolver.store(Bytes::from_static(b"{}")),
            tool_calls: vec![ToolCallHeader {
                call_id: ToolCallId::new("call_1").expect("id"),
                name: "read".to_string(),
                args: resolver.store(Bytes::from_static(b"{}")),
            }],
            finish: FinishReason::ToolCalls,
            usage: Usage {
                prompt_tokens: 1,
                cached_prompt_tokens: 0,
                completion_tokens: 1,
            },
            record_uuid: fixture_uuid(11),
        }),
    };
    let before = machine.state().clone();
    let error = machine.apply(&reused).expect_err("reused tool call id");
    assert_eq!(
        error,
        AgentStateError::ToolCallIdReused("call_1".to_string())
    );
    assert_eq!(machine.state(), &before);
}

#[test]
fn apply_rejects_a_completion_declaring_the_same_tool_call_id_twice() {
    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    let mut resolver = MapResolver::default();
    machine.apply(&planned_record(1, 0)).expect("plan");
    let args_a = resolver.store(Bytes::from_static(b"{}"));
    let args_b = resolver.store(Bytes::from_static(b"{}"));
    let message = resolver.store(Bytes::from_static(b"{}"));
    let header = |args| ToolCallHeader {
        call_id: ToolCallId::new("dup").expect("id"),
        name: "read".to_string(),
        args,
    };
    let record = TrajectoryRecord {
        persistence: None,
        seq: 2,
        path: AgentPath::root(),
        at_ns: 2_000_000,
        event: TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
            call: ModelCallIndex::new(0),
            message,
            tool_calls: vec![header(args_a), header(args_b)],
            finish: FinishReason::ToolCalls,
            usage: Usage {
                prompt_tokens: 1,
                cached_prompt_tokens: 0,
                completion_tokens: 1,
            },
            record_uuid: fixture_uuid(12),
        }),
    };
    let before = machine.state().clone();
    let error = machine.apply(&record).expect_err("duplicate declared id");
    assert_eq!(error, AgentStateError::ToolCallIdReused("dup".to_string()));
    assert_eq!(machine.state(), &before);
}

#[test]
fn apply_rejects_a_tool_plan_no_model_call_declared() {
    let mut resolver = MapResolver::default();
    let records = all_variant_records(&mut resolver);
    // Prefix through call 0's completion: `call_1` is declared but unplanned.
    let mut machine =
        AgentStateMachine::replay(build_spec(), records[..4].iter().cloned(), &resolver)
            .expect("prefix folds");
    let orphan = TrajectoryRecord {
        persistence: None,
        seq: 4,
        path: AgentPath::root(),
        at_ns: 2_000_000,
        event: TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
            call_id: ToolCallId::new("orphan").expect("id"),
            tool: "read".to_string(),
            args: resolver.store(Bytes::from_static(b"{}")),
        }),
    };
    let before = machine.state().clone();
    let error = machine.apply(&orphan).expect_err("orphan plan");
    assert_eq!(
        error,
        AgentStateError::ToolCallNotDeclared("orphan".to_string())
    );
    assert_eq!(machine.state(), &before);
}

#[test]
fn apply_rejects_a_tool_plan_that_differs_from_its_declaration() {
    let mut resolver = MapResolver::default();
    let records = all_variant_records(&mut resolver);
    let mut machine =
        AgentStateMachine::replay(build_spec(), records[..4].iter().cloned(), &resolver)
            .expect("prefix folds");
    // The declaration of `call_1` names `read` with the `{"path":"/x"}` args.
    let mut wrong_name = TrajectoryRecord {
        persistence: None,
        seq: 4,
        path: AgentPath::root(),
        at_ns: 2_000_000,
        event: TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
            call_id: ToolCallId::new("call_1").expect("id"),
            tool: "bash".to_string(),
            args: resolver.store(Bytes::from_static(b"{\"path\":\"/x\"}")),
        }),
    };
    let before = machine.state().clone();
    let error = machine.apply(&wrong_name).expect_err("name mismatch");
    assert_eq!(
        error,
        AgentStateError::ToolCallPlanMismatch("call_1".to_string())
    );
    assert_eq!(machine.state(), &before);
    if let TrajectoryEvent::ToolCallPlanned(event) = &mut wrong_name.event {
        event.tool = "read".to_string();
        event.args = resolver.store(Bytes::from_static(b"{}"));
    }
    let error = machine.apply(&wrong_name).expect_err("args mismatch");
    assert_eq!(
        error,
        AgentStateError::ToolCallPlanMismatch("call_1".to_string())
    );
    assert_eq!(machine.state(), &before);
}

#[test]
fn apply_rejects_a_tampered_stopped_snapshot() {
    let spec = build_spec();
    let good = {
        let (machine, _started) = AgentStateMachine::open(spec.clone(), header());
        let batch = machine.record(
            2_000_000,
            AgentActionResult::Stopped {
                stop: AgentStopReason::Submitted,
            },
        );
        assert_eq!(batch.len(), 1);
        batch.into_iter().next().expect("one record")
    };
    // The machine-derived record applies cleanly.
    let (mut machine, _started) = AgentStateMachine::open(spec.clone(), header());
    machine.apply(&good).expect("derived snapshot applies");
    assert!(machine.state().is_stopped());

    // A tampered counter snapshot is rejected and leaves the fold untouched.
    let (mut machine, _started) = AgentStateMachine::open(spec.clone(), header());
    let mut tampered = good.clone();
    if let TrajectoryEvent::Stopped(event) = &mut tampered.event {
        event.counters.model_calls = 7;
    }
    let before = machine.state().clone();
    let error = machine.apply(&tampered).expect_err("counters mismatch");
    assert!(matches!(
        error,
        AgentStateError::TerminalCountersMismatch { .. }
    ));
    assert_eq!(machine.state(), &before);

    // A tampered ledger snapshot is rejected the same way.
    let (mut machine, _started) = AgentStateMachine::open(spec.clone(), header());
    let mut tampered = good.clone();
    if let TrajectoryEvent::Stopped(event) = &mut tampered.event {
        event.ledger.queue_ns = 1;
    }
    let before = machine.state().clone();
    let error = machine.apply(&tampered).expect_err("ledger mismatch");
    assert!(matches!(
        error,
        AgentStateError::TerminalLedgerMismatch { .. }
    ));
    assert_eq!(machine.state(), &before);
}

#[test]
fn apply_rejects_a_second_settlement() {
    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    machine.apply(&planned_record(1, 0)).expect("plan");
    let mut failed = TrajectoryRecord {
        persistence: None,
        seq: 2,
        path: AgentPath::root(),
        at_ns: 2_000_000,
        event: TrajectoryEvent::ModelCallFailed(
            aiperf_core::model::agent::trajectory::ModelCallFailedEvent {
                call: ModelCallIndex::new(0),
                class: ProviderFailureClass::Unavailable,
            },
        ),
    };
    machine.apply(&failed).expect("first settlement");
    failed.seq = 3;
    let error = machine.apply(&failed).expect_err("second settlement");
    assert_eq!(error, AgentStateError::ModelCallAlreadySettled(0));
}

#[test]
fn apply_rejects_a_new_model_call_while_tools_are_pending() {
    let mut resolver = MapResolver::default();
    let records = all_variant_records(&mut resolver);
    // The fixture answers call_1 before planning call 1. Truncate after the
    // completion of call 0 (so call_1 is pending) and plan the next call.
    let mut machine =
        AgentStateMachine::replay(build_spec(), records[..4].iter().cloned(), &resolver)
            .expect("prefix folds");
    let error = machine
        .apply(&planned_record(4, 1))
        .expect_err("tools pending");
    assert_eq!(error, AgentStateError::ToolsPending { pending: 1 });
}

#[test]
fn apply_rejects_a_missing_payload() {
    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    let record = planned_record(1, 0);
    // A record loaded from disk has no payloads until replay rehydrates them.
    let json = serde_json::to_string(&record).expect("serialize");
    let reloaded: TrajectoryRecord = serde_json::from_str(&json).expect("deserialize");
    let error = machine.apply(&reloaded).expect_err("missing payload");
    assert!(matches!(error, AgentStateError::MissingPayload { .. }));
}

#[test]
fn apply_rejects_an_elided_blob() {
    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    let mut record = planned_record(1, 0);
    if let TrajectoryEvent::ModelCallPlanned(event) = &mut record.event {
        event.sampling = Blob::elided(2);
    }
    let error = machine.apply(&record).expect_err("elided blob");
    assert_eq!(error, AgentStateError::BlobElided { len: 2 });
}

#[test]
fn apply_rejects_a_format_error_with_an_unresolved_or_elided_payload() {
    // The retained rejected assembly is payload-checked exactly like a
    // completion's: the in-memory contract requires payloads attached, and an
    // elided (redacted) reference never folds.
    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    machine.apply(&planned_record(1, 0)).expect("plan");
    let mut resolver = MapResolver::default();
    let format_error = |message: Blob, args: Blob| TrajectoryRecord {
        persistence: None,
        seq: 2,
        path: AgentPath::root(),
        at_ns: 2_000_000,
        event: TrajectoryEvent::FormatError(FormatErrorEvent {
            call: ModelCallIndex::new(0),
            kind: FormatErrorKind::NoToolCall,
            usage: Usage::default(),
            message: Some(message),
            tool_calls: vec![ToolCallHeader {
                call_id: ToolCallId::new("bad").expect("fixture id"),
                name: "mystery".to_string(),
                args,
            }],
            finish: Some(FinishReason::ToolCalls),
            record_uuid: None,
        }),
    };
    // The deserialized form carries stored references without payloads.
    let record = format_error(
        resolver.store(Bytes::from_static(b"{}")),
        resolver.store(Bytes::from_static(b"{}")),
    );
    let json = serde_json::to_string(&record).expect("serialize");
    let reloaded: TrajectoryRecord = serde_json::from_str(&json).expect("deserialize");
    let error = machine.apply(&reloaded).expect_err("missing payload");
    assert!(matches!(error, AgentStateError::MissingPayload { .. }));
    // Elided references never fold, on the message or on a declared call.
    let error = machine
        .apply(&format_error(
            Blob::elided(2),
            resolver.store(Bytes::from_static(b"{}")),
        ))
        .expect_err("elided message");
    assert_eq!(error, AgentStateError::BlobElided { len: 2 });
    let error = machine
        .apply(&format_error(
            resolver.store(Bytes::from_static(b"{}")),
            Blob::elided(7),
        ))
        .expect_err("elided args");
    assert_eq!(error, AgentStateError::BlobElided { len: 7 });
    // Nothing folded through the rejections: a valid record still applies.
    machine
        .apply(&format_error(
            resolver.store(Bytes::from_static(b"{}")),
            resolver.store(Bytes::from_static(b"{}")),
        ))
        .expect("a payload-carrying format error folds");
}

#[test]
fn budget_refusal_is_a_no_op_observation_and_is_rejected_after_stop() {
    let budget_refused = |seq: u64| TrajectoryRecord {
        persistence: None,
        seq,
        path: AgentPath::root(),
        at_ns: 2_000_000 + seq as i64 * 1_000,
        event: TrajectoryEvent::BudgetRefused(BudgetRefusedEvent {
            cause: "reservation_exceeds_limit".to_string(),
            unit: "output_tokens".to_string(),
            requested: 4_096,
            committed: 12_000,
            limit: Some(16_384),
            remaining: Some(4_384),
        }),
    };
    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    let before = machine.state().clone();
    let action_before = machine.decide();

    machine
        .apply(&budget_refused(1))
        .expect("budget refusal before stop is legal");
    assert_eq!(machine.state().counters(), before.counters());
    assert_eq!(machine.state().wait_totals(), before.wait_totals());
    assert_eq!(
        machine.state().model_call_count(),
        before.model_call_count()
    );
    assert_eq!(machine.state().tool_call_count(), before.tool_call_count());
    assert_eq!(machine.state().child_count(), before.child_count());
    assert_eq!(machine.decide(), action_before);
    assert!(!machine.state().is_stopped());
    assert_eq!(machine.state().next_seq(), 2);

    for record in machine.record(
        2_001_000,
        AgentActionResult::Stopped {
            stop: AgentStopReason::Cancelled {
                source: CancelSource::PhaseEnd,
            },
        },
    ) {
        machine.apply(&record).expect("apply stop");
    }
    assert_eq!(
        machine.state().stop().map(|stop| &stop.counters),
        Some(before.counters())
    );
    let next_seq = machine.state().next_seq();
    let error = machine
        .apply(&budget_refused(next_seq))
        .expect_err("budget refusal after stop");
    assert_eq!(error, AgentStateError::AfterStop { seq: next_seq });
}

#[test]
fn apply_rejects_an_event_after_stop() {
    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    for record in machine.record(
        2_000_000,
        AgentActionResult::Stopped {
            stop: AgentStopReason::Limit {
                limit: AgentLimitKind::ModelCalls,
            },
        },
    ) {
        machine.apply(&record).expect("apply stop");
    }
    let error = machine
        .apply(&planned_record(2, 0))
        .expect_err("event after stop");
    assert_eq!(error, AgentStateError::AfterStop { seq: 2 });
}

#[test]
fn child_path_discipline_is_enforced() {
    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    let digest = AgentDefinitionDigest::new(DIGEST_HEX).expect("digest");
    let spec = build_spec();
    let child_started = |seq: u64, path: AgentPath| TrajectoryRecord {
        persistence: None,
        seq,
        path: AgentPath::root(),
        at_ns: 2_000_000 + seq as i64,
        event: TrajectoryEvent::ChildStarted(Box::new(ChildStartedEvent {
            child: path,
            program: digest.clone(),
            limits: spec.limits.clone(),
        })),
    };
    // A grandchild path that skips a level is rejected. A rejected record is
    // not folded, so the dense sequence does not advance past it.
    let error = machine
        .apply(&child_started(1, AgentPath::root().child(0).child(0)))
        .expect_err("not a direct child");
    assert_eq!(
        error,
        AgentStateError::InvalidChildPath {
            parent: AgentPath::root(),
            child: AgentPath::root().child(0).child(0),
        }
    );
    machine
        .apply(&child_started(1, AgentPath::root().child(0)))
        .expect("child starts");
    let error = machine
        .apply(&child_started(2, AgentPath::root().child(0)))
        .expect_err("child twice");
    assert_eq!(
        error,
        AgentStateError::ChildAlreadyStarted(AgentPath::root().child(0))
    );
    let child_stopped = |seq: u64, path: AgentPath| TrajectoryRecord {
        persistence: None,
        seq,
        path: AgentPath::root(),
        at_ns: 2_000_000 + seq as i64,
        event: TrajectoryEvent::ChildStopped(ChildStoppedEvent {
            child: path,
            stop: AgentStopReason::Submitted,
            counters: AgentCounters {
                model_calls: 3,
                tool_calls: 2,
                uncached_input_tokens: 11,
                cached_input_tokens: 5,
                output_tokens: 7,
                format_errors: 1,
            },
        }),
    };
    let error = machine
        .apply(&child_stopped(2, AgentPath::root().child(1)))
        .expect_err("unknown child");
    assert_eq!(
        error,
        AgentStateError::ChildNotStarted(AgentPath::root().child(1))
    );
    let before = *machine.state().counters();
    machine
        .apply(&child_stopped(2, AgentPath::root().child(0)))
        .expect("child stops");
    // Charges propagate: the child's counters fold into the parent's.
    let after = machine.state().counters();
    assert_eq!(after.model_calls, before.model_calls + 3);
    assert_eq!(after.tool_calls, before.tool_calls + 2);
    assert_eq!(
        after.uncached_input_tokens,
        before.uncached_input_tokens + 11
    );
    assert_eq!(after.cached_input_tokens, before.cached_input_tokens + 5);
    assert_eq!(after.output_tokens, before.output_tokens + 7);
    assert_eq!(after.format_errors, before.format_errors + 1);
    let stopped_counters = *after;
    let error = machine
        .apply(&child_stopped(3, AgentPath::root().child(0)))
        .expect_err("child stopped twice");
    assert_eq!(
        error,
        AgentStateError::ChildAlreadyStopped(AgentPath::root().child(0))
    );
    assert_eq!(
        *machine.state().counters(),
        stopped_counters,
        "a rejected child_stopped charges nothing"
    );
}

#[test]
fn decide_finishes_forever_after_stop() {
    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    for record in machine.record(
        2_000_000,
        AgentActionResult::Stopped {
            stop: AgentStopReason::Cancelled {
                source: CancelSource::Operator,
            },
        },
    ) {
        machine.apply(&record).expect("apply stop");
    }
    assert_eq!(
        machine.decide(),
        AgentAction::Finish(AgentStopReason::Cancelled {
            source: CancelSource::Operator
        })
    );
}

#[test]
fn decide_batches_shared_calls_and_breaks_at_barriers() {
    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    let mut resolver = MapResolver::default();
    machine.apply(&planned_record(1, 0)).expect("plan call 0");
    // read (shared), read (shared), bash (exclusive): two batches.
    let tool_calls = ["read", "read", "bash"]
        .into_iter()
        .enumerate()
        .map(|(i, name)| ToolCallHeader {
            call_id: ToolCallId::new(format!("call_{i}")).expect("id"),
            name: name.to_string(),
            args: resolver.store(Bytes::from_static(b"{}")),
        })
        .collect();
    machine
        .apply(&TrajectoryRecord {
            persistence: None,
            seq: 2,
            path: AgentPath::root(),
            at_ns: 2_000_000,
            event: TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
                call: ModelCallIndex::new(0),
                message: resolver.store(Bytes::from_static(b"{}")),
                tool_calls,
                finish: FinishReason::ToolCalls,
                usage: Usage {
                    prompt_tokens: 1,
                    cached_prompt_tokens: 0,
                    completion_tokens: 1,
                },
                record_uuid: fixture_uuid(3),
            }),
        })
        .expect("completed");
    let AgentAction::RunTools(batch) = machine.decide() else {
        panic!("pending tools yield a batch");
    };
    assert_eq!(batch.calls.len(), 2, "the two shared calls batch together");
    assert_eq!(batch.calls[0].name, "read");
    assert_eq!(batch.calls[1].name, "read");
    for call in batch.calls {
        let args = resolver.store(call.args.clone());
        machine
            .apply(&TrajectoryRecord {
                persistence: None,
                seq: machine.state().next_seq(),
                path: AgentPath::root(),
                at_ns: 3_000_000,
                event: TrajectoryEvent::ToolCallPlanned(
                    aiperf_core::model::agent::trajectory::ToolCallPlannedEvent {
                        call_id: call.call_id.clone(),
                        tool: call.name.clone(),
                        args,
                    },
                ),
            })
            .expect("planned");
        machine
            .apply(&TrajectoryRecord {
                persistence: None,
                seq: machine.state().next_seq(),
                path: AgentPath::root(),
                at_ns: 3_000_000,
                event: TrajectoryEvent::ToolCallCompleted(
                    aiperf_core::model::agent::trajectory::ToolCallCompletedEvent {
                        call_id: call.call_id,
                        termination: ToolTermination::Exited { code: 0 },
                        output: resolver.store(Bytes::from_static(b"ok")),
                        raw_output_bytes: 2,
                        duration_ns: 1,
                    },
                ),
            })
            .expect("completed");
    }
    // The exclusive bash call is its own batch.
    let AgentAction::RunTools(batch) = machine.decide() else {
        panic!("the barrier call is pending");
    };
    assert_eq!(batch.calls.len(), 1);
    assert_eq!(batch.calls[0].name, "bash");
}

#[test]
fn tool_settlement_requires_a_plan_and_settles_once() {
    fn tool_completed(resolver: &mut MapResolver, seq: u64) -> TrajectoryRecord {
        TrajectoryRecord {
            persistence: None,
            seq,
            path: AgentPath::root(),
            at_ns: 2_000_000 + seq as i64,
            event: TrajectoryEvent::ToolCallCompleted(
                aiperf_core::model::agent::trajectory::ToolCallCompletedEvent {
                    call_id: ToolCallId::new("call_x").expect("id"),
                    termination: ToolTermination::Exited { code: 0 },
                    output: resolver.store(Bytes::from_static(b"ok")),
                    raw_output_bytes: 2,
                    duration_ns: 1,
                },
            ),
        }
    }
    fn tool_planned(resolver: &mut MapResolver, seq: u64) -> TrajectoryRecord {
        TrajectoryRecord {
            persistence: None,
            seq,
            path: AgentPath::root(),
            at_ns: 2_000_000 + seq as i64,
            event: TrajectoryEvent::ToolCallPlanned(
                aiperf_core::model::agent::trajectory::ToolCallPlannedEvent {
                    call_id: ToolCallId::new("call_x").expect("id"),
                    tool: "read".to_string(),
                    args: resolver.store(Bytes::from_static(b"{}")),
                },
            ),
        }
    }

    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    let mut resolver = MapResolver::default();
    let error = machine
        .apply(&tool_completed(&mut resolver, 1))
        .expect_err("unplanned tool");
    assert_eq!(error, AgentStateError::ToolCallNotPlanned("call_x".into()));

    // Declare the tool call through a completed model call first.
    machine.apply(&planned_record(1, 0)).expect("model plan");
    machine
        .apply(&TrajectoryRecord {
            persistence: None,
            seq: 2,
            path: AgentPath::root(),
            at_ns: 2_000_002,
            event: TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
                call: ModelCallIndex::new(0),
                message: resolver.store(Bytes::from_static(b"{}")),
                tool_calls: vec![ToolCallHeader {
                    call_id: ToolCallId::new("call_x").expect("id"),
                    name: "read".to_string(),
                    args: resolver.store(Bytes::from_static(b"{}")),
                }],
                finish: FinishReason::ToolCalls,
                usage: Usage {
                    prompt_tokens: 1,
                    cached_prompt_tokens: 0,
                    completion_tokens: 1,
                },
                record_uuid: fixture_uuid(13),
            }),
        })
        .expect("declaring completion");

    machine
        .apply(&tool_planned(&mut resolver, 3))
        .expect("planned");
    let error = machine
        .apply(&tool_planned(&mut resolver, 4))
        .expect_err("planned twice");
    assert_eq!(
        error,
        AgentStateError::ToolCallAlreadyPlanned("call_x".into())
    );
    machine
        .apply(&tool_completed(&mut resolver, 4))
        .expect("settled");
    let error = machine
        .apply(&tool_completed(&mut resolver, 5))
        .expect_err("settled twice");
    assert_eq!(
        error,
        AgentStateError::ToolCallAlreadySettled("call_x".into())
    );
}

#[test]
fn replay_rejects_a_payload_length_mismatch() {
    let mut resolver = MapResolver::default();
    let records = all_variant_records(&mut resolver);
    // Corrupt the store: one payload no longer matches its reference length.
    resolver
        .payloads
        .insert(0, Bytes::from_static(b"longer payload"));
    let reloaded: Vec<TrajectoryRecord> = records
        .iter()
        .map(|record| {
            let json = serde_json::to_string(record).expect("serialize");
            serde_json::from_str(&json).expect("deserialize")
        })
        .collect();
    let error = AgentStateMachine::replay(build_spec(), reloaded.into_iter(), &resolver)
        .expect_err("length mismatch");
    assert!(matches!(error, AgentStateError::BlobLengthMismatch { .. }));
}

#[test]
fn replay_rejects_an_unknown_blob() {
    let mut resolver = MapResolver::default();
    let records = all_variant_records(&mut resolver);
    resolver.payloads.clear();
    let reloaded: Vec<TrajectoryRecord> = records
        .iter()
        .map(|record| {
            let json = serde_json::to_string(record).expect("serialize");
            serde_json::from_str(&json).expect("deserialize")
        })
        .collect();
    let error = AgentStateMachine::replay(build_spec(), reloaded.into_iter(), &resolver)
        .expect_err("unknown blob");
    assert!(matches!(error, AgentStateError::Resolve(_)));
}

#[test]
fn a_rejected_format_error_with_usage_leaves_the_fold_untouched() {
    // The format_error fold charges reported usage, but validation precedes
    // every mutation: a record naming an unplanned or already-settled call is
    // rejected with the token counters untouched (the atomic fail-closed
    // apply rule of the fold contract).
    let usage = Usage {
        prompt_tokens: 5,
        cached_prompt_tokens: 2,
        completion_tokens: 7,
    };
    // Unplanned call.
    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    let before = machine.state().clone();
    let record = TrajectoryRecord {
        persistence: None,
        seq: 1,
        path: AgentPath::root(),
        at_ns: 2_000_000,
        event: TrajectoryEvent::FormatError(FormatErrorEvent {
            call: ModelCallIndex::new(0),
            kind: FormatErrorKind::NoToolCall,
            usage,
            message: None,
            tool_calls: Vec::new(),
            finish: None,
            record_uuid: None,
        }),
    };
    let error = machine.apply(&record).expect_err("unplanned");
    assert_eq!(error, AgentStateError::ModelCallNotPlanned(0));
    assert_eq!(machine.state(), &before);
    assert_eq!(machine.state().counters().total_tokens(), 0);
    // Already-settled call.
    let mut resolver = MapResolver::default();
    let (mut machine, _started) = AgentStateMachine::open(build_spec(), header());
    machine.apply(&planned_record(1, 0)).expect("plan");
    machine
        .apply(&TrajectoryRecord {
            persistence: None,
            seq: 2,
            path: AgentPath::root(),
            at_ns: 2_000_100,
            event: TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
                call: ModelCallIndex::new(0),
                message: resolver.store(Bytes::from_static(b"{}")),
                tool_calls: Vec::new(),
                finish: FinishReason::Stop,
                usage,
                record_uuid: fixture_uuid(10),
            }),
        })
        .expect("first settlement");
    let before = machine.state().clone();
    let mut late = record;
    late.seq = 3;
    late.at_ns = 2_000_200;
    let error = machine.apply(&late).expect_err("already settled");
    assert_eq!(error, AgentStateError::ModelCallAlreadySettled(0));
    assert_eq!(machine.state(), &before);
}
