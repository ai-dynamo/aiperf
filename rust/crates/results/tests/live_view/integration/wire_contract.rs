// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Wire contract: frames, cursors, and lossless integers.

use std::collections::BTreeMap;

use aiperf_results::live_view::bounds::MAX_DIFF_FRAME_BYTES;
use aiperf_results::live_view::cursor::{ProjectionCursor, ResyncReason};
use aiperf_results::live_view::diff::{DiffBatch, DiffOp};
use aiperf_results::live_view::envelope::{
    DiffFrame, LiveFrame, RefusalFrame, ResetFrame, SnapshotBegin, SnapshotEnd, SnapshotPart,
    SnapshotPayload, cursor_for, validate_snapshot_begin,
};
use aiperf_results::live_view::error::LiveViewError;
use aiperf_results::live_view::identity::{LiveIdentity, SubjectKind};
use aiperf_results::live_view::schema::LIVE_VIEW_SCHEMA;
use aiperf_results::live_view::sweep::{
    BestTrial, BoundarySummary, CellRow, CellStat, Objective, ObjectiveDirection, PlannerVerdict,
    SlaFilter, SweepMeta, SweepPhase, SweepRunOutcome, SweepRunRow, SweepRunState, SweepSource,
    SweepSpec, SweepView,
};
use aiperf_results::live_view::value::{DecimalI64, DecimalU64};
use aiperf_results::live_view::view::{RunView, TerminalState};

fn identity(incarnation: u64) -> LiveIdentity {
    LiveIdentity {
        subject: SubjectKind::Run,
        id: "run-1".to_owned(),
        incarnation: DecimalU64(incarnation),
    }
}

#[test]
fn a_diff_frame_round_trips_and_binds_its_base_cursor() {
    let frame = LiveFrame::Diff(DiffFrame {
        schema: LIVE_VIEW_SCHEMA.to_owned(),
        identity: identity(1),
        base_cursor: DecimalU64(7),
        cursor: DecimalU64(9),
        batch: DiffBatch {
            ops: vec![DiffOp::RemoveMetric {
                key: "output_token_throughput".to_owned(),
            }],
        },
    });
    let bytes = frame.encode().expect("encodes");
    let decoded = LiveFrame::decode(&bytes).expect("decodes");
    assert_eq!(decoded, frame);

    // The cursor binds the exact projection incarnation.
    let cursor = cursor_for(&identity(1), 9);
    assert!(cursor.resumes(&identity(1)));
    assert!(
        !cursor.resumes(&identity(2)),
        "incarnation change must resync"
    );
    assert_eq!(
        cursor,
        ProjectionCursor {
            identity: identity(1),
            cursor: DecimalU64(9),
        }
    );
}

#[test]
fn unknown_schema_fails_closed() {
    let frame = LiveFrame::Reset(ResetFrame {
        schema: "aiperf.live.view/2".to_owned(),
        identity: identity(1),
        reason: ResyncReason::IncarnationChanged,
    });
    let bytes = serde_json::to_vec(&frame).expect("encodes");
    let error = LiveFrame::decode(&bytes).expect_err("unknown schema refused");
    assert!(matches!(error, LiveViewError::SchemaMismatch { .. }));
}

#[test]
fn oversized_frames_are_refused_before_parsing() {
    let bytes = vec![b' '; MAX_DIFF_FRAME_BYTES + 1];
    let error = LiveFrame::decode(&bytes).expect_err("oversize refused");
    assert!(matches!(error, LiveViewError::Oversize { .. }));
}

#[test]
fn snapshot_parts_and_refusals_carry_typed_reasons() {
    let begin = SnapshotBegin {
        schema: LIVE_VIEW_SCHEMA.to_owned(),
        identity: identity(1),
        cursor: DecimalU64(0),
        coverage: Default::default(),
        parts_total: 1,
    };
    validate_snapshot_begin(&begin).expect("one part is in bounds");

    let too_many = SnapshotBegin {
        parts_total: u32::MAX,
        ..begin.clone()
    };
    assert!(matches!(
        validate_snapshot_begin(&too_many),
        Err(LiveViewError::BoundExceeded { .. })
    ));

    // A snapshot always carries at least one part: an empty view is one part,
    // and a zero count would drive the browser into an endless resync.
    let zero_parts = SnapshotBegin {
        parts_total: 0,
        ..begin
    };
    assert!(matches!(
        validate_snapshot_begin(&zero_parts),
        Err(LiveViewError::BoundExceeded { .. })
    ));

    let refusal = LiveFrame::Refusal(RefusalFrame {
        schema: LIVE_VIEW_SCHEMA.to_owned(),
        reason: ResyncReason::CursorExpired,
        detail: Some("retained window is 512 revisions".to_owned()),
    });
    let bytes = refusal.encode().expect("encodes");
    assert_eq!(LiveFrame::decode(&bytes).unwrap(), refusal);
}

#[test]
fn snapshot_unavailable_refusal_round_trips_its_typed_reason() {
    let refusal = LiveFrame::Refusal(RefusalFrame {
        schema: LIVE_VIEW_SCHEMA.to_owned(),
        reason: ResyncReason::SnapshotUnavailable,
        detail: Some("the snapshot exceeds the bounded part count".to_owned()),
    });
    let bytes = refusal.encode().expect("encodes");
    let json: serde_json::Value = serde_json::from_slice(&bytes).expect("refusal JSON");
    assert_eq!(json["frame"], "refusal");
    assert_eq!(json["reason"], "snapshot_unavailable");
    assert_eq!(LiveFrame::decode(&bytes).expect("decodes"), refusal);
}

#[test]
fn full_width_values_survive_the_json_boundary() {
    let mut view = RunView::new(identity(1));
    view.run.terminal = TerminalState::Received {
        observed_at_ns: Some(DecimalI64(i64::MAX)),
    };
    view.revision = DecimalU64(u64::MAX);
    let frame = LiveFrame::SnapshotEnd(SnapshotEnd {
        cursor: view.revision,
    });
    let bytes = frame.encode().expect("encodes");
    let text = String::from_utf8(bytes).expect("utf-8");
    assert!(
        text.contains(&u64::MAX.to_string()),
        "cursors cross as decimal strings, never as rounded numbers: {text}"
    );

    let view_bytes = serde_json::to_vec(&view).expect("view encodes");
    let view_text = String::from_utf8(view_bytes).expect("utf-8");
    assert!(view_text.contains(&i64::MAX.to_string()));
    let decoded: RunView = serde_json::from_slice(view_text.as_bytes()).expect("decodes");
    assert_eq!(decoded, view);
}

/// One sweep view carrying every fact a sweep page renders, so the wire is
/// pinned against the whole shape rather than a convenient subset.
fn full_sweep_view() -> SweepView {
    let identity = LiveIdentity {
        subject: SubjectKind::Sweep,
        id: "sweep-1".to_owned(),
        incarnation: DecimalU64(1),
    };
    let mut view = SweepView::new(identity);
    view.meta = SweepMeta {
        sweep_id: "sweep-1".to_owned(),
        model: Some("llama8b".to_owned()),
        phase: SweepPhase::PartiallyFailed,
        started_at_ns: Some(DecimalI64(1_700_000_000_000_000_000)),
        finished_at_ns: Some(DecimalI64(1_700_000_060_000_000_000)),
        source: Some(SweepSource::Both),
        total_variations: Some(5),
        runs_planned: Some(15),
    };
    view.spec = SweepSpec {
        sweep_type: Some("adaptive_search".to_owned()),
        objectives: vec![Objective {
            tag: "output_token_throughput".to_owned(),
            stat: "avg".to_owned(),
            direction: ObjectiveDirection::Higher,
        }],
        sla_filters: vec![SlaFilter {
            tag: "time_to_first_token".to_owned(),
            stat: "p99".to_owned(),
            op: "lt".to_owned(),
            threshold: 500.0,
        }],
        stop_kind: Some("converged".to_owned()),
    };
    view.verdict = Some(PlannerVerdict {
        best_trials: vec![BestTrial {
            iteration: 3,
            values: BTreeMap::from([("concurrency".to_owned(), "128".to_owned())]),
            objectives: BTreeMap::from([("output_token_throughput.avg".to_owned(), 82777.0)]),
            feasible: Some(true),
            feasible_count: Some(2),
        }],
        best_trials_truncated: false,
        sla_filter_count: Some(1),
        stop_kind: Some("converged".to_owned()),
        convergence_reason: Some("plateau".to_owned()),
        iteration_count: Some(7),
        boundary: Some(BoundarySummary {
            swept_dim_path: Some("phases.profiling.concurrency".to_owned()),
            feasible_max: Some(128.0),
            infeasible_min: Some(256.0),
            boundary_type: Some("upper".to_owned()),
            binding_constraint: Some("time_to_first_token.p99".to_owned()),
        }),
    });
    view.params = vec!["concurrency".to_owned()];
    view.order = Some("independent".to_owned());
    view.trials_per_cell = Some(3);
    view.finished = true;
    view.cells.insert(
        "0".to_owned(),
        CellRow {
            index: 0,
            label: "concurrency=128".to_owned(),
            values: BTreeMap::from([("concurrency".to_owned(), "128".to_owned())]),
            trials_planned: 3,
            trials_completed: 1,
            trials_failed: 1,
            trials_cancelled: 1,
            authoritative: BTreeMap::from([(
                "output_token_throughput.avg".to_owned(),
                CellStat {
                    value: 82777.0,
                    cv: Some(0.01),
                    std: Some(827.77),
                    n: Some(1),
                },
            )]),
            provisional: BTreeMap::new(),
            converged: true,
        },
    );
    view.trials.insert(
        "child-0".to_owned(),
        SweepRunRow {
            id: "child-0".to_owned(),
            cell_index: 0,
            trial: 0,
            state: SweepRunState::Terminal,
            outcome: Some(SweepRunOutcome::Succeeded),
            started_at_ns: Some(DecimalI64(1_700_000_000_000_000_000)),
            ended_at_ns: Some(DecimalI64(1_700_000_030_000_000_000)),
            headline: BTreeMap::from([("request_latency.p99".to_owned(), 391.04)]),
            summary_pending: false,
            progress_percent: Some(100.0),
            workers_ready: Some(4),
            workers_total: Some(4),
            model: Some("llama8b".to_owned()),
        },
    );
    view.revision = DecimalU64(9);
    view
}

#[test]
fn a_sweep_snapshot_round_trips_every_fact_a_sweep_page_renders() {
    let view = full_sweep_view();
    let frame = LiveFrame::SnapshotPart(SnapshotPart {
        index: 0,
        payload: SnapshotPayload::Sweep {
            view: Box::new(view.clone()),
        },
    });
    let bytes = frame.encode().expect("encodes");
    let decoded = LiveFrame::decode(&bytes).expect("decodes");
    assert_eq!(decoded, frame, "a sweep page's facts survive the wire");

    // The subject is explicit on the payload, so a client can never mistake a
    // sweep page for a run page.
    let text = String::from_utf8(bytes).expect("utf-8");
    assert!(text.contains("\"subject\":\"sweep\""), "{text}");
}

#[test]
fn a_sweep_view_refuses_a_field_the_contract_does_not_declare() {
    let view = full_sweep_view();
    let mut value = serde_json::to_value(&view).expect("serializes");
    value["invented_field"] = serde_json::json!(1);
    let error = serde_json::from_value::<SweepView>(value).expect_err("refused");
    assert!(
        error.to_string().contains("invented_field"),
        "an undeclared field is refused, not ignored: {error}"
    );
}
