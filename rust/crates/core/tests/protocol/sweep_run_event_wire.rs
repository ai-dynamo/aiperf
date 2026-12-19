// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `SweepEventV2` wire contract at its boundary: independently written
//! producer frames for every kind decode strictly, re-encode byte-identically,
//! and are refused once any part of the contract is violated — including the
//! family's honesty rules (a cancellation request never decodes as a
//! terminal).
//!
//! The fixtures under `tests/fixtures/sweep_run_event/` are synthetic (no real
//! sweep's data) and are written the way a producer outside this crate would
//! write them — explicit field order and wire spellings — so a decoding change
//! that silently accepts a different spelling, or an encoding change that
//! reorders or renames a field, fails here rather than at a live consumer.

use std::io::Cursor;

use aiperf_core::protocol::sweep_run_event::{
    MAX_SWEEP_EVENT_FRAME_BYTES, SWEEP_PROTOCOL_VERSION, SweepCellAdmissionV2, SweepCellCompleteV2,
    SweepCellConvergenceV2, SweepCellKeyV2, SweepCellStatisticV2, SweepCellV2, SweepClosureV2,
    SweepConfidencePolicyV2, SweepCooldownEndV2, SweepCooldownScopeV2, SweepCooldownV2,
    SweepEventError, SweepEventKindV2, SweepEventV2, SweepExecutionPolicyV2,
    SweepHostObservedBestV2, SweepLifecyclePhaseV2, SweepMetricValueV2, SweepNotRunReasonV2,
    SweepNotRunSlotV2, SweepObjectiveDirectionV2, SweepObjectiveV2, SweepObservationProvenanceV2,
    SweepObservationSourceV2, SweepOutcomeCountsV2, SweepOutcomeV2, SweepParameterAssignmentV2,
    SweepParameterDescriptorV2, SweepParameterKindV2, SweepParameterValueV2, SweepPhaseV2,
    SweepPlanCountsV2, SweepPlanModeV2, SweepPlanTotalV2, SweepResultReferenceV2, SweepRunChildV2,
    SweepRunDispositionV2, SweepRunKeyV2, SweepRunMetricsSourceV2, SweepRunMetricsV2,
    SweepRunOrderingV2, SweepRunV2, SweepSlaFilterV2, SweepSpecV2, SweepStartedV2,
    SweepStoreProvenanceV2, SweepTerminalV2, SweepVerdictBoundaryV2, SweepVerdictRunV2,
    SweepVerdictRunValueV2, SweepVerdictV2, decode_sweep_event, read_bounded_sweep_frame,
};
use serde_json::{Value, json};

const STARTED: &str = include_str!("fixtures/sweep_run_event/sweep_started.json");
const SPEC: &str = include_str!("fixtures/sweep_run_event/sweep_spec.json");
const PHASE: &str = include_str!("fixtures/sweep_run_event/sweep_phase.json");
const CELL: &str = include_str!("fixtures/sweep_run_event/sweep_cell.json");
const TRIAL: &str = include_str!("fixtures/sweep_run_event/sweep_run.json");
const CELL_COMPLETE: &str = include_str!("fixtures/sweep_run_event/sweep_cell_complete.json");
const COOLDOWN: &str = include_str!("fixtures/sweep_run_event/sweep_cooldown.json");
const COOLDOWN_END: &str = include_str!("fixtures/sweep_run_event/sweep_cooldown_end.json");
const VERDICT: &str = include_str!("fixtures/sweep_run_event/sweep_verdict.json");
const TERMINAL: &str = include_str!("fixtures/sweep_run_event/sweep_terminal.json");
const STARTED_STORE: &str = include_str!("fixtures/sweep_run_event/sweep_started_store.json");
const PHASE_UNKNOWN: &str = include_str!("fixtures/sweep_run_event/sweep_phase_unknown.json");
const PHASE_ARCHIVED: &str = include_str!("fixtures/sweep_run_event/sweep_phase_archived.json");
const VERDICT_FULL: &str = include_str!("fixtures/sweep_run_event/sweep_verdict_full.json");
const TRIAL_INDEX_RECORD: &str =
    include_str!("fixtures/sweep_run_event/sweep_run_index_record.json");
const TRIAL_RECORDED: &str = include_str!("fixtures/sweep_run_event/sweep_run_recorded.json");
const TERMINAL_DECLARED: &str =
    include_str!("fixtures/sweep_run_event/sweep_terminal_declared.json");
const TRIAL_RECORDED_PARTIAL: &str =
    include_str!("fixtures/sweep_run_event/sweep_run_recorded_partial.json");
const VERDICT_HOST_BEST: &str =
    include_str!("fixtures/sweep_run_event/sweep_verdict_host_best.json");

const SWEEP: &str = "sweep-7f3c";
const INCARNATION: &str = "ctrl-01aab2";
const CELL_ID: &str = "cell-9d2f";

fn cell_key() -> SweepCellKeyV2 {
    SweepCellKeyV2 {
        cell_id: CELL_ID.to_owned(),
        ordinal: 0,
    }
}

fn expected_started() -> SweepEventV2 {
    SweepEventV2::SweepStarted(SweepStartedV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepStarted,
        sequence: 0,
        sweep_id: SWEEP.to_owned(),
        incarnation: INCARNATION.to_owned(),
        observed_at_ns: 1_700_000_000_000_000_000,
        revision: None,
        plan_mode: SweepPlanModeV2::Fixed,
        model: None,
        store: None,
        total_variations: None,
        runs_planned: None,
        parameters: vec![
            SweepParameterDescriptorV2 {
                name: "concurrency".to_owned(),
                value_kind: Some(SweepParameterKindV2::Int),
            },
            SweepParameterDescriptorV2 {
                name: "temperature".to_owned(),
                value_kind: Some(SweepParameterKindV2::Float),
            },
        ],
        trial_ceiling: Some(40),
        plan_total: Some(SweepPlanTotalV2::Known { total: 40 }),
        execution: SweepExecutionPolicyV2 {
            ordering: Some(SweepRunOrderingV2::Independent),
            max_concurrent_trials: Some(4),
            trials_per_cell: Some(5),
        },
        confidence: Some(SweepConfidencePolicyV2 {
            min_samples: 3,
            max_samples: Some(5),
            level: Some(0.95),
        }),
    })
}

fn expected_spec() -> SweepEventV2 {
    SweepEventV2::SweepSpec(SweepSpecV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepSpec,
        sequence: 2,
        sweep_id: SWEEP.to_owned(),
        incarnation: INCARNATION.to_owned(),
        observed_at_ns: 1_700_000_000_002_000_000,
        revision: None,
        sweep_type: Some("adaptive_search".to_owned()),
        objectives: vec![
            SweepObjectiveV2 {
                tag: "ttft_ms".to_owned(),
                stat: "p99".to_owned(),
                direction: SweepObjectiveDirectionV2::Lower,
            },
            SweepObjectiveV2 {
                tag: "throughput_rps".to_owned(),
                stat: "avg".to_owned(),
                direction: SweepObjectiveDirectionV2::Higher,
            },
        ],
        sla_filters: vec![SweepSlaFilterV2 {
            tag: "ttft_ms".to_owned(),
            stat: "p99".to_owned(),
            op: "le".to_owned(),
            threshold: 250.0,
        }],
        stop_kind: Some("max_iterations".to_owned()),
    })
}

fn expected_phase() -> SweepEventV2 {
    SweepEventV2::SweepPhase(SweepPhaseV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepPhase,
        sequence: 3,
        sweep_id: SWEEP.to_owned(),
        incarnation: INCARNATION.to_owned(),
        observed_at_ns: 1_700_000_000_005_000_000,
        revision: Some(0),
        phase: SweepLifecyclePhaseV2::Running,
        started_at_ns: Some(1_700_000_000_000_000_000),
        finished_at_ns: None,
    })
}

fn expected_cell() -> SweepEventV2 {
    SweepEventV2::SweepCell(SweepCellV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepCell,
        sequence: 1,
        sweep_id: SWEEP.to_owned(),
        incarnation: INCARNATION.to_owned(),
        observed_at_ns: 1_700_000_000_010_000_000,
        revision: Some(0),
        cell: cell_key(),
        label: None,
        parameters: vec![
            SweepParameterAssignmentV2 {
                name: "concurrency".to_owned(),
                value: SweepParameterValueV2::Int { value: 8 },
            },
            SweepParameterAssignmentV2 {
                name: "temperature".to_owned(),
                value: SweepParameterValueV2::Float { value: 0.7 },
            },
        ],
        admission: SweepCellAdmissionV2::Admitted,
        trials_planned: None,
    })
}

fn expected_trial() -> SweepEventV2 {
    SweepEventV2::SweepRun(SweepRunV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepRun,
        sequence: 7,
        sweep_id: SWEEP.to_owned(),
        incarnation: INCARNATION.to_owned(),
        observed_at_ns: 1_700_000_000_120_000_000,
        revision: Some(4),
        trial: SweepRunKeyV2 {
            cell_id: CELL_ID.to_owned(),
            repetition_index: 1,
            execution_index: 0,
        },
        disposition: SweepRunDispositionV2::Completed {},
        child: Some(SweepRunChildV2::Local {
            benchmark_id: "bench-44de".to_owned(),
        }),
        provenance: SweepObservationProvenanceV2 {
            source: SweepObservationSourceV2::HostLedger,
            resource_revision: None,
            cadence_ns: None,
        },
        started_at_ns: Some(1_700_000_000_050_000_000),
        finished_at_ns: Some(1_700_000_000_110_000_000),
        metrics: Some(SweepRunMetricsV2::Observed {
            source: SweepRunMetricsSourceV2::FinalizedSummary,
            values: vec![
                SweepMetricValueV2 {
                    name: "ttft_ms".to_owned(),
                    value: 42.5,
                },
                SweepMetricValueV2 {
                    name: "throughput_rps".to_owned(),
                    value: 128.75,
                },
            ],
        }),
    })
}

fn expected_cell_complete() -> SweepEventV2 {
    SweepEventV2::SweepCellComplete(SweepCellCompleteV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepCellComplete,
        sequence: 20,
        sweep_id: SWEEP.to_owned(),
        incarnation: INCARNATION.to_owned(),
        observed_at_ns: 1_700_000_000_900_000_000,
        revision: None,
        cell: cell_key(),
        trials_planned: 5,
        samples: 4,
        target_samples: Some(5),
        statistics: Some(vec![SweepCellStatisticV2 {
            name: "ttft_ms".to_owned(),
            value: 41.25,
            std: Some(1.8),
            cv: Some(0.043),
            n: Some(4),
        }]),
        convergence: SweepCellConvergenceV2::Converged,
        not_run: vec![SweepNotRunSlotV2 {
            trial: 4,
            reason: SweepNotRunReasonV2::SkippedByConvergence,
        }],
    })
}

fn expected_cooldown() -> SweepEventV2 {
    SweepEventV2::SweepCooldown(SweepCooldownV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepCooldown,
        sequence: 21,
        sweep_id: SWEEP.to_owned(),
        incarnation: INCARNATION.to_owned(),
        observed_at_ns: 1_700_000_001_000_000_000,
        revision: None,
        scope: SweepCooldownScopeV2::Cell {
            cell_id: CELL_ID.to_owned(),
        },
        started_at_ns: 1_700_000_000_950_000_000,
        duration_ns: 30_000_000_000,
    })
}

fn expected_cooldown_end() -> SweepEventV2 {
    SweepEventV2::SweepCooldownEnd(SweepCooldownEndV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepCooldownEnd,
        sequence: 22,
        sweep_id: SWEEP.to_owned(),
        incarnation: INCARNATION.to_owned(),
        observed_at_ns: 1_700_000_001_030_000_000,
        revision: None,
        scope: SweepCooldownScopeV2::Cell {
            cell_id: CELL_ID.to_owned(),
        },
    })
}

fn expected_verdict() -> SweepEventV2 {
    SweepEventV2::SweepVerdict(SweepVerdictV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepVerdict,
        sequence: 25,
        sweep_id: SWEEP.to_owned(),
        incarnation: INCARNATION.to_owned(),
        observed_at_ns: 1_700_000_001_900_000_000,
        revision: None,
        stop_kind: Some("converged".to_owned()),
        iteration_count: Some(7),
        best_trials: None,
        best_trials_truncated: None,
        sla_filter_count: None,
        convergence_reason: None,
        boundary: None,
        host_observed_best: None,
    })
}

fn expected_terminal() -> SweepEventV2 {
    SweepEventV2::SweepTerminal(SweepTerminalV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepTerminal,
        sequence: 30,
        sweep_id: SWEEP.to_owned(),
        incarnation: INCARNATION.to_owned(),
        observed_at_ns: 1_700_000_002_000_000_000,
        revision: None,
        outcome: SweepOutcomeV2::Completed,
        closure: SweepClosureV2::Complete {},
        plan: SweepPlanCountsV2 {
            cells: 2,
            trials: 9,
        },
        counts: SweepOutcomeCountsV2 {
            completed: 8,
            failed: 0,
            cancelled: 0,
            not_run: 1,
        },
        results: vec![SweepResultReferenceV2 {
            child: SweepRunChildV2::Local {
                benchmark_id: "bench-44de".to_owned(),
            },
            reference: "results/bench-44de".to_owned(),
        }],
    })
}

/// The re-publisher's `sweep_started`: the declared plan beside the store
/// provenance of the fold that read it.
fn expected_started_store() -> SweepEventV2 {
    let SweepEventV2::SweepStarted(started) = expected_started() else {
        panic!("the started kind");
    };
    SweepEventV2::SweepStarted(SweepStartedV2 {
        sequence: 31,
        store: Some(SweepStoreProvenanceV2::Both),
        ..started
    })
}

/// The re-publisher's unobserved lifecycle: `unknown`, never `pending`.
fn expected_phase_unknown() -> SweepEventV2 {
    SweepEventV2::SweepPhase(SweepPhaseV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepPhase,
        sequence: 32,
        sweep_id: SWEEP.to_owned(),
        incarnation: INCARNATION.to_owned(),
        observed_at_ns: 1_700_000_000_005_000_000,
        revision: Some(0),
        phase: SweepLifecyclePhaseV2::Unknown,
        started_at_ns: Some(1_700_000_000_000_000_000),
        finished_at_ns: None,
    })
}

/// The store-recorded terminal a re-publisher closes on.
fn expected_phase_archived() -> SweepEventV2 {
    SweepEventV2::SweepPhase(SweepPhaseV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepPhase,
        sequence: 33,
        sweep_id: SWEEP.to_owned(),
        incarnation: INCARNATION.to_owned(),
        observed_at_ns: 1_700_000_002_000_000_000,
        revision: Some(1),
        phase: SweepLifecyclePhaseV2::Archived,
        started_at_ns: Some(1_700_000_000_000_000_000),
        finished_at_ns: Some(1_700_000_002_000_000_000),
    })
}

/// The full planner verdict: recommended trials with their redacted values
/// and keyed objectives, the truncation flag, the filter count, the
/// convergence reason and the SLA boundary.
fn expected_verdict_full() -> SweepEventV2 {
    SweepEventV2::SweepVerdict(SweepVerdictV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepVerdict,
        sequence: 34,
        sweep_id: SWEEP.to_owned(),
        incarnation: INCARNATION.to_owned(),
        observed_at_ns: 1_700_000_001_900_000_000,
        revision: None,
        stop_kind: Some("converged".to_owned()),
        iteration_count: Some(7),
        best_trials: Some(vec![SweepVerdictRunV2 {
            iteration: 3,
            values: vec![
                SweepVerdictRunValueV2 {
                    name: "concurrency".to_owned(),
                    value: "8".to_owned(),
                },
                SweepVerdictRunValueV2 {
                    name: "endpoint.apiKey".to_owned(),
                    value: "<redacted>".to_owned(),
                },
            ],
            objectives: vec![SweepMetricValueV2 {
                name: "ttft_ms.p99".to_owned(),
                value: 180.5,
            }],
            feasible: Some(true),
            feasible_count: Some(12),
        }]),
        best_trials_truncated: Some(false),
        sla_filter_count: Some(1),
        convergence_reason: Some("objective_plateau".to_owned()),
        boundary: Some(SweepVerdictBoundaryV2 {
            swept_dim_path: Some("concurrency".to_owned()),
            feasible_max: Some(64.0),
            infeasible_min: Some(128.0),
            boundary_type: Some("sla_cliff".to_owned()),
            binding_constraint: Some("ttft_ms.p99".to_owned()),
        }),
        host_observed_best: None,
    })
}

/// An archived trial whose child is the index's own (job id, epoch) record,
/// read at request time.
fn expected_trial_index_record() -> SweepEventV2 {
    let SweepEventV2::SweepRun(trial) = expected_trial() else {
        panic!("the trial kind");
    };
    SweepEventV2::SweepRun(SweepRunV2 {
        sequence: 35,
        child: Some(SweepRunChildV2::IndexRecord {
            job_id: "child-0".to_owned(),
            epoch: "1777472025".to_owned(),
        }),
        provenance: SweepObservationProvenanceV2 {
            source: SweepObservationSourceV2::IndexRead,
            resource_revision: None,
            cadence_ns: None,
        },
        metrics: Some(SweepRunMetricsV2::Observed {
            source: SweepRunMetricsSourceV2::ValidatedChildOutcome,
            values: vec![SweepMetricValueV2 {
                name: "ttft_ms".to_owned(),
                value: 42.5,
            }],
        }),
        ..trial
    })
}

/// A childless recorded trial: the store's own synthetic row identity,
/// never a minted child identity, and no synthesized times.
fn expected_trial_recorded() -> SweepEventV2 {
    SweepEventV2::SweepRun(SweepRunV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepRun,
        sequence: 36,
        sweep_id: SWEEP.to_owned(),
        incarnation: INCARNATION.to_owned(),
        observed_at_ns: 1_700_000_000_120_000_000,
        revision: Some(5),
        trial: SweepRunKeyV2 {
            cell_id: CELL_ID.to_owned(),
            repetition_index: 2,
            execution_index: 0,
        },
        disposition: SweepRunDispositionV2::Completed {},
        child: Some(SweepRunChildV2::Recorded {
            row_id: "sweep-0000-trial-1".to_owned(),
        }),
        provenance: SweepObservationProvenanceV2 {
            source: SweepObservationSourceV2::IndexRead,
            resource_revision: None,
            cadence_ns: None,
        },
        started_at_ns: None,
        finished_at_ns: None,
        metrics: None,
    })
}

/// The re-publisher's terminal: the store recorded the terminal phase, and
/// the fold closes on that declaration without minting counts.
fn expected_terminal_declared() -> SweepEventV2 {
    SweepEventV2::SweepTerminal(SweepTerminalV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepTerminal,
        sequence: 37,
        sweep_id: SWEEP.to_owned(),
        incarnation: INCARNATION.to_owned(),
        observed_at_ns: 1_700_000_002_000_000_000,
        revision: None,
        outcome: SweepOutcomeV2::Completed,
        closure: SweepClosureV2::DeclaredTerminal {},
        plan: SweepPlanCountsV2 {
            cells: 2,
            trials: 9,
        },
        counts: SweepOutcomeCountsV2 {
            completed: 8,
            failed: 0,
            cancelled: 0,
            not_run: 0,
        },
        results: vec![SweepResultReferenceV2 {
            child: SweepRunChildV2::IndexRecord {
                job_id: "child-0".to_owned(),
                epoch: "1777472025".to_owned(),
            },
            reference: "results/child-0".to_owned(),
        }],
    })
}

/// A store read's in-flight trial carrying the statistics the store already
/// recorded for it: recorded facts on the recorded non-terminal disposition,
/// labelled `recorded_partial` — never a finalized summary.
fn expected_trial_recorded_partial() -> SweepEventV2 {
    SweepEventV2::SweepRun(SweepRunV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepRun,
        sequence: 38,
        sweep_id: SWEEP.to_owned(),
        incarnation: INCARNATION.to_owned(),
        observed_at_ns: 1_700_000_000_120_000_000,
        revision: Some(6),
        trial: SweepRunKeyV2 {
            cell_id: CELL_ID.to_owned(),
            repetition_index: 3,
            execution_index: 0,
        },
        disposition: SweepRunDispositionV2::Running {},
        child: Some(SweepRunChildV2::IndexRecord {
            job_id: "child-3".to_owned(),
            epoch: "1777472025".to_owned(),
        }),
        provenance: SweepObservationProvenanceV2 {
            source: SweepObservationSourceV2::IndexRead,
            resource_revision: None,
            cadence_ns: None,
        },
        started_at_ns: Some(1_700_000_000_050_000_000),
        finished_at_ns: None,
        metrics: Some(SweepRunMetricsV2::Observed {
            source: SweepRunMetricsSourceV2::RecordedPartial,
            values: vec![SweepMetricValueV2 {
                name: "ttft_ms".to_owned(),
                value: 51.25,
            }],
        }),
    })
}

/// A verdict carrying the host's own observed best beside the planner-facing
/// members: the redacted variation values and the declared objective's
/// measured value, keyed `<metric>.<stat>` — never the planner's
/// recommendation list.
fn expected_verdict_host_best() -> SweepEventV2 {
    SweepEventV2::SweepVerdict(SweepVerdictV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepVerdict,
        sequence: 39,
        sweep_id: SWEEP.to_owned(),
        incarnation: INCARNATION.to_owned(),
        observed_at_ns: 1_700_000_001_900_000_000,
        revision: None,
        stop_kind: Some("max_trials".to_owned()),
        iteration_count: Some(3),
        best_trials: None,
        best_trials_truncated: None,
        sla_filter_count: None,
        convergence_reason: None,
        boundary: None,
        host_observed_best: Some(SweepHostObservedBestV2 {
            values: vec![SweepVerdictRunValueV2 {
                name: "concurrency".to_owned(),
                value: "16".to_owned(),
            }],
            objectives: vec![SweepMetricValueV2 {
                name: "output_token_throughput.avg".to_owned(),
                value: 82777.0,
            }],
        }),
    })
}

#[test]
fn every_independently_written_frame_decodes_and_re_encodes_byte_identically() {
    let cases: [(&str, SweepEventV2); 19] = [
        (STARTED, expected_started()),
        (SPEC, expected_spec()),
        (PHASE, expected_phase()),
        (CELL, expected_cell()),
        (TRIAL, expected_trial()),
        (CELL_COMPLETE, expected_cell_complete()),
        (COOLDOWN, expected_cooldown()),
        (COOLDOWN_END, expected_cooldown_end()),
        (VERDICT, expected_verdict()),
        (TERMINAL, expected_terminal()),
        (STARTED_STORE, expected_started_store()),
        (PHASE_UNKNOWN, expected_phase_unknown()),
        (PHASE_ARCHIVED, expected_phase_archived()),
        (VERDICT_FULL, expected_verdict_full()),
        (TRIAL_INDEX_RECORD, expected_trial_index_record()),
        (TRIAL_RECORDED, expected_trial_recorded()),
        (TERMINAL_DECLARED, expected_terminal_declared()),
        (TRIAL_RECORDED_PARTIAL, expected_trial_recorded_partial()),
        (VERDICT_HOST_BEST, expected_verdict_host_best()),
    ];
    for (frame, expected) in cases {
        let decoded = decode_sweep_event(frame.as_bytes()).expect("the fixture decodes strictly");
        assert_eq!(decoded, expected, "{frame}");
        assert_eq!(decoded.protocol_version(), SWEEP_PROTOCOL_VERSION);
        assert_eq!(decoded.sweep_id(), SWEEP);
        assert_eq!(decoded.incarnation(), INCARNATION);
        assert_eq!(
            decoded.encode().expect("re-encodes"),
            frame.trim_end_matches('\n'),
            "every field survives the round trip byte-identically"
        );
    }
}

#[test]
fn the_boundary_refuses_a_frame_that_violates_the_contract() {
    let frame: Value = serde_json::from_str(TRIAL).expect("valid json");
    let mutated = |mutate: &dyn Fn(&mut Value)| {
        let mut frame = frame.clone();
        mutate(&mut frame);
        serde_json::to_vec(&frame).expect("re-encodes")
    };

    // An unknown top-level field.
    assert!(matches!(
        decode_sweep_event(&mutated(&|frame| {
            frame["extra"] = json!(1);
        })),
        Err(SweepEventError::Malformed(_))
    ));
    // An unknown field inside a payload-less nested variant.
    assert!(matches!(
        decode_sweep_event(&mutated(&|frame| {
            frame["disposition"] = json!({"state": "completed", "bogus": 1});
        })),
        Err(SweepEventError::Malformed(_))
    ));
    // An unknown field inside a struct variant of a nested tagged enum.
    assert!(matches!(
        decode_sweep_event(&mutated(&|frame| {
            frame["child"] = json!({"kind": "local", "benchmark_id": "bench-44de", "bogus": 1});
        })),
        Err(SweepEventError::Malformed(_))
    ));
    // An unknown kind discriminator.
    assert!(matches!(
        decode_sweep_event(&mutated(&|frame| {
            frame["event"] = json!("sweep_run");
        })),
        Err(SweepEventError::UnknownKind { .. })
    ));
    // An unknown protocol version.
    assert!(matches!(
        decode_sweep_event(&mutated(&|frame| {
            frame["protocol_version"] = json!(3);
        })),
        Err(SweepEventError::UnsupportedVersion { .. })
    ));
    // A missing required field.
    assert!(matches!(
        decode_sweep_event(&mutated(&|frame| {
            frame.as_object_mut().expect("object").remove("trial");
        })),
        Err(SweepEventError::Malformed(_))
    ));
    // A bad nested vocabulary spelling.
    assert!(matches!(
        decode_sweep_event(&mutated(&|frame| {
            frame["provenance"]["source"] = json!("poll");
        })),
        Err(SweepEventError::Malformed(_))
    ));
    // A revision on a singleton kind is refused.
    let terminal: Value = serde_json::from_str(TERMINAL).expect("valid json");
    let mut with_revision = terminal.clone();
    with_revision["revision"] = json!(1);
    assert!(matches!(
        decode_sweep_event(&serde_json::to_vec(&with_revision).expect("re-encodes")),
        Err(SweepEventError::RevisionRule {
            kind: "sweep_terminal",
            required: false,
            ..
        })
    ));
    // A revisable kind without its revision is refused.
    assert!(matches!(
        decode_sweep_event(&mutated(&|frame| {
            frame.as_object_mut().expect("object").remove("revision");
        })),
        Err(SweepEventError::RevisionRule {
            kind: "sweep_trial",
            required: true,
            ..
        })
    ));
}

#[test]
fn the_new_kinds_follow_the_same_boundary_rules() {
    let reencode = |frame: &Value| serde_json::to_vec(frame).expect("re-encodes");
    // The phase stream is revisable: no revision is refused.
    let phase: Value = serde_json::from_str(PHASE).expect("valid json");
    let mut without_revision = phase.clone();
    without_revision
        .as_object_mut()
        .expect("object")
        .remove("revision");
    assert!(matches!(
        decode_sweep_event(&reencode(&without_revision)),
        Err(SweepEventError::RevisionRule {
            kind: "sweep_phase",
            required: true,
            ..
        })
    ));
    // The new singleton kinds refuse a claimed revision.
    for raw in [SPEC, COOLDOWN_END, VERDICT] {
        let mut frame: Value = serde_json::from_str(raw).expect("valid json");
        frame["revision"] = json!(1);
        assert!(
            matches!(
                decode_sweep_event(&reencode(&frame)),
                Err(SweepEventError::RevisionRule {
                    required: false,
                    ..
                })
            ),
            "{raw}"
        );
    }
    // Every new kind refuses an unknown top-level field.
    for raw in [SPEC, PHASE, COOLDOWN_END, VERDICT] {
        let mut frame: Value = serde_json::from_str(raw).expect("valid json");
        frame["bogus"] = json!(1);
        assert!(
            matches!(
                decode_sweep_event(&reencode(&frame)),
                Err(SweepEventError::Malformed(_))
            ),
            "{raw}"
        );
    }
    // A pending sweep carries no observed start; a running sweep no finish.
    let mut pending = phase.clone();
    pending["phase"] = json!("pending");
    assert!(matches!(
        decode_sweep_event(&reencode(&pending)),
        Err(SweepEventError::TemporalRule { .. })
    ));
    let mut running = phase.clone();
    running["finished_at_ns"] = json!(1_700_000_001_000_000_000i64);
    assert!(matches!(
        decode_sweep_event(&reencode(&running)),
        Err(SweepEventError::TemporalRule { .. })
    ));
    // A terminal phase carries its observed finish.
    let mut terminal = phase.clone();
    terminal["phase"] = json!("partially_failed");
    terminal["finished_at_ns"] = json!(1_700_000_001_000_000_000i64);
    let decoded = decode_sweep_event(&reencode(&terminal)).expect("a terminal phase decodes");
    let SweepEventV2::SweepPhase(event) = &decoded else {
        panic!("a sweep_phase frame decodes as a phase");
    };
    assert_eq!(event.phase, SweepLifecyclePhaseV2::PartiallyFailed);
    assert!(event.phase.is_terminal());
    assert_eq!(event.finished_at_ns, Some(1_700_000_001_000_000_000));
    // A misspelled phase and a misspelled direction are refused.
    let mut bad_phase = phase.clone();
    bad_phase["phase"] = json!("partial_failure");
    assert!(matches!(
        decode_sweep_event(&reencode(&bad_phase)),
        Err(SweepEventError::Malformed(_))
    ));
    let spec: Value = serde_json::from_str(SPEC).expect("valid json");
    let mut bad_direction = spec.clone();
    bad_direction["objectives"][0]["direction"] = json!("minimize");
    assert!(matches!(
        decode_sweep_event(&reencode(&bad_direction)),
        Err(SweepEventError::Malformed(_))
    ));
    // A verdict with neither member still states the planner published one.
    let verdict: Value = serde_json::from_str(VERDICT).expect("valid json");
    let mut bare = verdict.clone();
    bare.as_object_mut().expect("object").remove("stop_kind");
    bare.as_object_mut()
        .expect("object")
        .remove("iteration_count");
    let decoded = decode_sweep_event(&reencode(&bare)).expect("a bare verdict decodes");
    let SweepEventV2::SweepVerdict(event) = &decoded else {
        panic!("a sweep_verdict frame decodes as a verdict");
    };
    assert!(event.stop_kind.is_none());
    assert!(event.iteration_count.is_none());
    // Undeclared optional members stay absent on the re-encoded wire.
    let encoded = decoded.encode().expect("re-encodes");
    let frame: Value = serde_json::from_str(&encoded).expect("valid json");
    assert!(frame.get("stop_kind").is_none(), "{frame}");
    assert!(frame.get("iteration_count").is_none(), "{frame}");
}

#[test]
fn the_re_publisher_variants_follow_the_same_boundary_rules() {
    let reencode = |frame: &Value| serde_json::to_vec(frame).expect("re-encodes");
    // A request-time index read labels no cadence; only a poll carries one.
    let index_record: Value = serde_json::from_str(TRIAL_INDEX_RECORD).expect("valid json");
    let mut with_cadence = index_record.clone();
    with_cadence["provenance"]["cadence_ns"] = json!(5_000_000_000i64);
    assert!(matches!(
        decode_sweep_event(&reencode(&with_cadence)),
        Err(SweepEventError::ProvenanceRule { .. })
    ));
    // An unknown field inside the new child variants is refused.
    let mut bogus_child = index_record.clone();
    bogus_child["child"]["bogus"] = json!(1);
    assert!(matches!(
        decode_sweep_event(&reencode(&bogus_child)),
        Err(SweepEventError::Malformed(_))
    ));
    let recorded: Value = serde_json::from_str(TRIAL_RECORDED).expect("valid json");
    let mut bogus_recorded = recorded.clone();
    bogus_recorded["child"]["bogus"] = json!(1);
    assert!(matches!(
        decode_sweep_event(&reencode(&bogus_recorded)),
        Err(SweepEventError::Malformed(_))
    ));
    // The host-side rule keeps working through the re-publisher's frame: a
    // completed outcome can never declare INCOMPLETE closure, and a complete
    // closure still accounts for every planned trial.
    let declared: Value = serde_json::from_str(TERMINAL_DECLARED).expect("valid json");
    let mut incomplete = declared.clone();
    incomplete["closure"] = json!({"state": "incomplete", "reason": "controller lost"});
    assert!(matches!(
        decode_sweep_event(&reencode(&incomplete)),
        Err(SweepEventError::CountsRule { .. })
    ));
    let mut complete = declared.clone();
    complete["closure"] = json!({"state": "complete"});
    assert!(matches!(
        decode_sweep_event(&reencode(&complete)),
        Err(SweepEventError::CountsRule { .. })
    ));
    // The re-publisher phases: `unknown` never carries an observed finish;
    // misspellings of the new vocabulary are refused.
    let unknown: Value = serde_json::from_str(PHASE_UNKNOWN).expect("valid json");
    let mut finished = unknown.clone();
    finished["finished_at_ns"] = json!(1_700_000_001_000_000_000i64);
    assert!(matches!(
        decode_sweep_event(&reencode(&finished)),
        Err(SweepEventError::TemporalRule { .. })
    ));
    let archived: Value = serde_json::from_str(PHASE_ARCHIVED).expect("valid json");
    let mut misspelled = archived.clone();
    misspelled["phase"] = json!("archive");
    assert!(matches!(
        decode_sweep_event(&reencode(&misspelled)),
        Err(SweepEventError::Malformed(_))
    ));
    // The store provenance is a closed vocabulary; an unknown field on the
    // re-publisher's started frame is refused.
    let started: Value = serde_json::from_str(STARTED_STORE).expect("valid json");
    let mut bad_store = started.clone();
    bad_store["store"] = json!("merged");
    assert!(matches!(
        decode_sweep_event(&reencode(&bad_store)),
        Err(SweepEventError::Malformed(_))
    ));
    let mut bogus_started = started.clone();
    bogus_started["bogus"] = json!(1);
    assert!(matches!(
        decode_sweep_event(&reencode(&bogus_started)),
        Err(SweepEventError::Malformed(_))
    ));
    // Unknown fields are refused on the full verdict's nested structs.
    let verdict: Value = serde_json::from_str(VERDICT_FULL).expect("valid json");
    let mut bogus_trial = verdict.clone();
    bogus_trial["best_trials"][0]["bogus"] = json!(1);
    assert!(matches!(
        decode_sweep_event(&reencode(&bogus_trial)),
        Err(SweepEventError::Malformed(_))
    ));
    let mut bogus_boundary = verdict.clone();
    bogus_boundary["boundary"]["bogus"] = json!(1);
    assert!(matches!(
        decode_sweep_event(&reencode(&bogus_boundary)),
        Err(SweepEventError::Malformed(_))
    ));
    // The verdict's absent members stay absent: every new member is optional.
    let mut bare = verdict.clone();
    for key in [
        "stop_kind",
        "iteration_count",
        "best_trials",
        "best_trials_truncated",
        "sla_filter_count",
        "convergence_reason",
        "boundary",
    ] {
        bare.as_object_mut().expect("object").remove(key);
    }
    let decoded = decode_sweep_event(&reencode(&bare)).expect("a bare verdict decodes");
    let encoded = decoded.encode().expect("re-encodes");
    let frame: Value = serde_json::from_str(&encoded).expect("valid json");
    for absent in [
        "stop_kind",
        "iteration_count",
        "best_trials",
        "best_trials_truncated",
        "sla_filter_count",
        "convergence_reason",
        "boundary",
    ] {
        assert!(
            frame.get(absent).is_none(),
            "{absent} stays absent: {frame}"
        );
    }
}

#[test]
fn a_cancellation_request_decodes_as_a_request_never_a_terminal() {
    let frame: Value = serde_json::from_str(TRIAL).expect("valid json");
    let mut requested = frame.clone();
    requested["disposition"] = json!({"state": "cancel_requested"});
    // A cancel request carries no observed finish.
    requested
        .as_object_mut()
        .expect("object")
        .remove("finished_at_ns");
    requested.as_object_mut().expect("object").remove("metrics");
    let decoded = decode_sweep_event(&serde_json::to_vec(&requested).expect("re-encodes"))
        .expect("a cancel request decodes");
    let SweepEventV2::SweepRun(trial) = &decoded else {
        panic!("a sweep_trial frame decodes as a trial");
    };
    assert!(trial.disposition.is_cancel_requested());
    assert!(
        !trial.disposition.is_terminal(),
        "a cancellation request must never decode as a terminal"
    );

    // The confirmed terminal vocabulary stays distinct from the request.
    for state in ["completed", "failed", "cancelled"] {
        let mut terminal = frame.clone();
        terminal["disposition"] = json!({"state": state});
        let decoded = decode_sweep_event(&serde_json::to_vec(&terminal).expect("re-encodes"))
            .expect("a terminal disposition decodes");
        let SweepEventV2::SweepRun(trial) = &decoded else {
            panic!("a sweep_trial frame decodes as a trial");
        };
        assert!(trial.disposition.is_terminal(), "{state} is terminal");
        assert!(!trial.disposition.is_cancel_requested());
    }

    // Skipped-by-convergence and not-scheduled are explicit not-run reasons,
    // neither of them a cancellation.
    let mut not_run = frame.clone();
    not_run["disposition"] = json!({"state": "not_run", "reason": "skipped_by_convergence"});
    not_run
        .as_object_mut()
        .expect("object")
        .remove("started_at_ns");
    not_run.as_object_mut().expect("object").remove("metrics");
    let decoded = decode_sweep_event(&serde_json::to_vec(&not_run).expect("re-encodes"))
        .expect("a not-run disposition decodes");
    let SweepEventV2::SweepRun(trial) = &decoded else {
        panic!("a sweep_trial frame decodes as a trial");
    };
    assert_eq!(
        trial.disposition,
        SweepRunDispositionV2::NotRun {
            reason: SweepNotRunReasonV2::SkippedByConvergence
        }
    );
    assert!(trial.disposition.is_terminal());
    let mut not_scheduled = not_run.clone();
    not_scheduled["disposition"] = json!({"state": "not_run", "reason": "not_scheduled"});
    let decoded = decode_sweep_event(&serde_json::to_vec(&not_scheduled).expect("re-encodes"))
        .expect("a not-scheduled disposition decodes");
    let SweepEventV2::SweepRun(trial) = &decoded else {
        panic!("a sweep_trial frame decodes as a trial");
    };
    assert_eq!(
        trial.disposition,
        SweepRunDispositionV2::NotRun {
            reason: SweepNotRunReasonV2::NotScheduled
        }
    );
}

#[test]
fn a_bounded_stream_of_frames_decodes_one_at_a_time() {
    let stream = format!("{TRIAL}{COOLDOWN}");
    let mut reader = Cursor::new(stream.into_bytes());
    let mut decoded = Vec::new();
    while let Some(frame) =
        read_bounded_sweep_frame(&mut reader, MAX_SWEEP_EVENT_FRAME_BYTES).expect("reads")
    {
        decoded.push(decode_sweep_event(&frame).expect("decodes"));
    }
    assert_eq!(decoded, vec![expected_trial(), expected_cooldown()]);
}

#[test]
fn an_over_bound_frame_is_refused_before_parsing() {
    let over = vec![b'x'; MAX_SWEEP_EVENT_FRAME_BYTES + 1];
    assert!(matches!(
        decode_sweep_event(&over),
        Err(SweepEventError::Oversize { .. })
    ));
    let mut reader = Cursor::new(over);
    assert!(matches!(
        read_bounded_sweep_frame(&mut reader, MAX_SWEEP_EVENT_FRAME_BYTES),
        Err(aiperf_core::protocol::sweep_run_event::SweepFrameError::OverLimit { .. })
    ));
}
