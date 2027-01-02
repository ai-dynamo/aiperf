// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Seeded native graph identities survive the actual records and raw publishers.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use aiperf_engine::kernel::event_writer::Sequencer;
use aiperf_engine::runtime::application::{Application, EnvelopeV2, OperationV2};
use serde_json::{Value, json};

use crate::runtime_integration::native_graph_fixtures::seeded_document;

#[derive(Debug, PartialEq, Eq)]
struct PublishedIdentity {
    request_id: String,
    session_num: u64,
    conversation_id: String,
    x_correlation_id: String,
}

fn published_ids(path: &Path, expected_rows: usize) -> Vec<PublishedIdentity> {
    let contents = fs::read_to_string(path).unwrap();
    let mut rows: Vec<Value> = contents
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|row| {
            let phase = row["metadata"]["phase_kind"].as_str().unwrap();
            assert!(matches!(phase, "warmup" | "profiling"), "{row}");
            phase == "profiling"
        })
        .collect();
    assert_eq!(
        rows.len(),
        expected_rows,
        "expected every graph node in {path:?}"
    );
    rows.sort_by_key(|row| {
        (
            row["metadata"]["phase_index"].as_u64().unwrap(),
            row["metadata"]["session_num"].as_u64().unwrap(),
            row["metadata"]["turn_index"].as_u64().unwrap(),
        )
    });
    println!(
        "{}: excluded_rows={}, profiling_correlations={:?}",
        path.display(),
        contents.lines().count() - rows.len(),
        rows.iter()
            .map(|row| &row["metadata"]["x_correlation_id"])
            .collect::<Vec<_>>()
    );
    // A single causal chain makes publication order unambiguous. These are
    // different graph nodes, not three copies of one terminal record.
    assert_eq!(
        rows.iter()
            .map(|row| row["metadata"]["turn_index"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        (0..expected_rows)
            .map(|index| (index % 3) as u64)
            .collect::<Vec<_>>(),
        "{path:?}"
    );
    let ids: Vec<PublishedIdentity> = rows
        .iter()
        .map(|row| {
            assert!(row["error"].is_null(), "{path:?}: {row}");
            let id = row["metadata"]["x_request_id"].as_str().unwrap();
            assert!(!id.is_empty(), "{path:?}: {row}");
            PublishedIdentity {
                request_id: id.to_owned(),
                session_num: row["metadata"]["session_num"].as_u64().unwrap(),
                conversation_id: row["metadata"]["conversation_id"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
                x_correlation_id: row["metadata"]["x_correlation_id"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
            }
        })
        .collect();
    assert_eq!(
        ids.iter()
            .map(|row| &row.request_id)
            .collect::<BTreeSet<_>>()
            .len(),
        rows.len(),
        "different nodes must publish distinct request IDs in {path:?}"
    );
    ids
}

fn execute_and_read_ids(
    app: &Application,
    document: &Value,
    artifacts: &Path,
) -> Vec<PublishedIdentity> {
    // Only the publication destination changes between the repeated runs; the
    // seeded configuration and the source fixture stay identical.
    let mut document = document.clone();
    document["artifact_dir"] = json!(artifacts);
    let expected_rows = document["cfg"]["phases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|phase| phase["exclude_from_results"] == false)
        .map(|phase| phase["sessions"].as_u64().unwrap() as usize * 3)
        .sum();
    let result = app.handle_v2(
        EnvelopeV2 {
            protocol_version: 2,
            operation: OperationV2::Execute,
            run: serde_json::from_value(document).unwrap(),
        },
        &Sequencer::new(),
        None,
    );
    assert_eq!(result.exit_code, 0, "{:?}", result.response);
    let records = published_ids(&artifacts.join("records.jsonl"), expected_rows);
    let raw = published_ids(&artifacts.join("raw.jsonl"), expected_rows);
    println!(
        "published native graph ids at {}: {records:?}",
        artifacts.display()
    );
    assert_eq!(
        raw, records,
        "raw and records must publish the same identities"
    );
    let selected: Value =
        serde_json::from_str(&fs::read_to_string(artifacts.join("outputs.json")).unwrap()).unwrap();
    let selected = selected["data"].as_array().unwrap();
    assert_eq!(selected.len(), records.len());
    let by_id = selected
        .iter()
        .map(|row| (row["x_request_id"].as_str().unwrap(), row))
        .collect::<std::collections::BTreeMap<_, _>>();
    assert_eq!(
        by_id.len(),
        records.len(),
        "outputs cannot collapse cross-phase rows"
    );
    for identity in &records {
        let row = by_id[identity.request_id.as_str()];
        assert_eq!(row["session_num"], identity.session_num);
        assert_eq!(row["conversation_id"], identity.conversation_id);
        assert_eq!(row["x_request_id"], identity.request_id);
    }
    println!(
        "selected outputs data identities at {} match every published record",
        artifacts.display()
    );
    records
}

#[test]
fn seeded_graph_request_ids_are_reproducible_in_published_jsonl() {
    let root = tempfile::tempdir().unwrap();
    let mut document = seeded_document(root.path());
    let app = Application::stock(format!("blake3:{}", "a".repeat(64))).unwrap();
    let first = execute_and_read_ids(&app, &document, &root.path().join("first"));
    let repeated = execute_and_read_ids(&app, &document, &root.path().join("repeated"));
    assert_eq!(
        first, repeated,
        "same-seed graph publication must be reproducible"
    );

    document["random_seed"] = json!(18);
    let changed = execute_and_read_ids(&app, &document, &root.path().join("changed-seed"));
    for (original, changed) in first.iter().zip(&changed) {
        assert_ne!(
            original, changed,
            "each graph node identity must depend on random_seed"
        );
    }
}

fn with_excluded_warmup(mut document: Value, budget: Value) -> Value {
    let profiling = document["cfg"]["phases"][0].clone();
    let mut warmup = json!({
        "type": "concurrency", "name": "warmup", "kind": "warmup",
        "concurrency": 1, "exclude_from_results": true, "seamless": false
    });
    warmup
        .as_object_mut()
        .unwrap()
        .extend(budget.as_object().unwrap().clone());
    document["cfg"]["phases"] = json!([warmup, profiling]);
    // The single-template corpus must recycle during the duration-bounded phase.
    document["cfg"]["datasets"][0]["synthesis"] = json!({
        "speedup_ratio": 1.0, "prefix_len_multiplier": 1.0, "prefix_root_multiplier": 1,
        "prompt_len_multiplier": 1.0, "output_len_multiplier": 1.0,
        "allow_dataset_wrap": true
    });
    document
}

#[test]
fn profiling_ids_repeat_after_time_bounded_warmup() {
    let root = tempfile::tempdir().unwrap();
    let document = with_excluded_warmup(seeded_document(root.path()), json!({"duration": 0.25}));
    let app = Application::stock(format!("blake3:{}", "a".repeat(64))).unwrap();
    let ids = (0..3)
        .map(|run| execute_and_read_ids(&app, &document, &root.path().join(format!("timed-{run}"))))
        .collect::<Vec<_>>();
    assert_eq!(ids[0], ids[1]);
    assert_eq!(ids[1], ids[2]);

    // An injected clock can repeat the same warmup count by luck. Anchor the
    // expected profiling coordinates to a different excluded warmup count too,
    // so this test fails deterministically with a run-global trace sequence.
    let mut one_session = document.clone();
    one_session["cfg"]["phases"][0]
        .as_object_mut()
        .unwrap()
        .remove("duration");
    one_session["cfg"]["phases"][0]["sessions"] = json!(1);
    let expected =
        execute_and_read_ids(&app, &one_session, &root.path().join("one-session-anchor"));
    assert_eq!(
        ids[0], expected,
        "excluded warmup duration cannot shift profiling identities"
    );
}

#[test]
fn profiling_ids_ignore_excluded_warmup_session_count() {
    let root = tempfile::tempdir().unwrap();
    let mut document = with_excluded_warmup(seeded_document(root.path()), json!({"sessions": 1}));
    let app = Application::stock(format!("blake3:{}", "a".repeat(64))).unwrap();
    let one = execute_and_read_ids(&app, &document, &root.path().join("one-warmup-session"));
    document["cfg"]["phases"][0]["sessions"] = json!(2);
    let two = execute_and_read_ids(&app, &document, &root.path().join("two-warmup-sessions"));
    assert_eq!(
        one, two,
        "excluded warmup trace consumption cannot shift profiling identities"
    );
}

#[test]
fn fresh_phases_publish_distinct_conversation_and_correlation_ids() {
    let root = tempfile::tempdir().unwrap();
    let document = with_excluded_warmup(seeded_document(root.path()), json!({"sessions": 1}));
    let app = Application::stock(format!("blake3:{}", "a".repeat(64))).unwrap();
    let artifacts = root.path().join("phase-distinct");
    execute_and_read_ids(&app, &document, &artifacts);
    for name in ["records.jsonl", "raw.jsonl"] {
        let contents = fs::read_to_string(artifacts.join(name)).unwrap();
        let rows = contents
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>();
        for field in ["conversation_id", "x_correlation_id"] {
            let values = |kind: &str| {
                rows.iter()
                    .filter(|row| row["metadata"]["phase_kind"] == kind)
                    .map(|row| row["metadata"][field].as_str().unwrap())
                    .collect::<BTreeSet<_>>()
            };
            let warmup = values("warmup");
            let profiling = values("profiling");
            assert_eq!(warmup.len(), 1);
            assert_eq!(profiling.len(), 1);
            assert!(
                warmup.is_disjoint(&profiling),
                "{name} reused {field} across fresh phases: {rows:?}"
            );
        }
    }
}

#[test]
fn two_included_phases_keep_distinct_output_rows_with_phase_local_session_numbers() {
    let root = tempfile::tempdir().unwrap();
    let mut document = seeded_document(root.path());
    document["cfg"]["phases"] = json!([
        {"type":"concurrency", "name":"first", "kind":"profiling", "concurrency":1, "sessions":1,
         "exclude_from_results":false, "seamless":false},
        {"type":"concurrency", "name":"second", "kind":"profiling", "concurrency":1, "sessions":1,
         "exclude_from_results":false, "seamless":false}
    ]);
    let app = Application::stock(format!("blake3:{}", "a".repeat(64))).unwrap();
    let first = execute_and_read_ids(&app, &document, &root.path().join("two-phases"));
    let repeated = execute_and_read_ids(&app, &document, &root.path().join("two-phases-repeated"));
    assert_eq!(first, repeated);
    assert_eq!(first.len(), 6);
    assert!(first.iter().all(|row| row.session_num == 0));
    assert_eq!(
        first
            .iter()
            .map(|row| &row.conversation_id)
            .collect::<BTreeSet<_>>()
            .len(),
        2
    );
}

#[test]
fn native_published_ids_survive_real_clock_worker_reassignment() {
    let root = tempfile::tempdir().unwrap();
    let mut document = seeded_document(root.path());
    let dataset = root.path().join("graph.jsonl");
    let mut fixture: Value =
        serde_json::from_str(fs::read_to_string(&dataset).unwrap().trim()).unwrap();
    let mut lines = String::new();
    for ordinal in 0..4 {
        fixture["session_id"] = json!(format!("chain-{ordinal}"));
        lines.push_str(&format!("{fixture}\n"));
    }
    fs::write(&dataset, lines).unwrap();
    document["cfg"]["transport"]["clock"] = json!("real");
    document["cfg"]["phases"][0]["concurrency"] = json!(4);
    document["cfg"]["phases"][0]["sessions"] = json!(4);
    // The single-worker run gives a placement-independent reference. The next
    // two runs execute the same seeded document on two actual OS workers.
    let app = Application::stock(format!("blake3:{}", "a".repeat(64))).unwrap();
    let one = execute_and_read_ids(&app, &document, &root.path().join("one-worker"));
    document["cfg"]["runtime"]["workers"] = json!(2);
    let two_dir = root.path().join("two-workers");
    let two = execute_and_read_ids(&app, &document, &two_dir);
    let rows = fs::read_to_string(two_dir.join("records.jsonl")).unwrap();
    let workers = rows
        .lines()
        .map(|line| {
            let row: Value = serde_json::from_str(line).unwrap();
            row["metadata"]["worker_id"].as_str().unwrap().to_owned()
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(
        workers.len(),
        2,
        "proof must dispatch on both actual workers: {workers:?}"
    );
    let repeated = execute_and_read_ids(&app, &document, &root.path().join("two-workers-repeated"));
    assert_eq!(
        one, two,
        "physical worker selection must not enter request identity"
    );
    assert_eq!(
        two, repeated,
        "same seeded multi-worker document must repeat ids"
    );
}

/// Read every published identity field, stably sorted, without assuming a row
/// count or a single-phase shape. `session_num`, `conversation_id` and
/// `x_correlation_id` are included because a trace-instance-only fix leaves them
/// timing-dependent: they are fed by the report ordinal sequence, which is
/// equally run-shared.
fn published_identity_fields(path: &Path) -> Vec<(String, String, String, String)> {
    let contents = fs::read_to_string(path).unwrap_or_default();
    let mut rows: Vec<(String, String, String, String)> = contents
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        // Profiling rows only. A time-bounded warm-up legitimately publishes a
        // variable number of its own records — that is the phase doing its job,
        // not a reproducibility defect. The requirement is that the *measured*
        // phase repeats; including warm-up rows would compare how much warm-up
        // ran, which is timing, and would fail this test for a correct
        // implementation.
        .filter(|row| row["metadata"]["phase_kind"].as_str() == Some("profiling"))
        .map(|row| {
            let metadata = &row["metadata"];
            let text = |key: &str| {
                metadata[key]
                    .as_str()
                    .map(str::to_owned)
                    .or_else(|| metadata[key].as_u64().map(|value| value.to_string()))
                    .unwrap_or_default()
            };
            (
                text("x_request_id"),
                text("session_num"),
                text("conversation_id"),
                text("x_correlation_id"),
            )
        })
        .collect();
    rows.sort();
    rows
}

/// A time-bounded warm-up before profiling, with the warm-up excluded from
/// results.
fn warmup_document(root: &Path) -> Value {
    let dataset = root.join("graph.jsonl");
    if !dataset.exists() {
        let fixture = json!({
            "session_id": "warmup-probe",
            "turns": [
                {"input_length": 8, "output_length": 1},
                {"input_length": 8, "output_length": 1},
                {"input_length": 8, "output_length": 1}
            ]
        });
        fs::write(&dataset, format!("{fixture}\n")).unwrap();
    }
    let mut document = seeded_document(root);
    document["cfg"]["datasets"][0]["path"] = json!(dataset);
    // The warm-up is bounded by REAL time and by NOTHING else. Giving it a
    // `sessions` cap makes it session-bounded: one session completes immediately
    // and `duration` never limits anything, so it consumes a fixed number of roots
    // and the defect is invisible. Leaving `sessions` out is what makes this a
    // genuine time-bounded warm-up whose root count varies between runs.
    document["cfg"]["transport"]["clock"] = json!("real");
    document["cfg"]["phases"] = json!([
        {
            "type": "concurrency", "name": "warmup", "concurrency": 1,
            "duration": 0.25,
            "exclude_from_results": true, "seamless": false
        },
        {
            "type": "concurrency", "name": "profiling", "concurrency": 1,
            "sessions": 1, "exclude_from_results": false, "seamless": true
        }
    ]);
    document
}

fn run_and_read_identity(
    document: &Value,
    artifacts: &Path,
) -> Vec<(String, String, String, String)> {
    let app = Application::stock(format!("blake3:{}", "b".repeat(64))).unwrap();
    let mut document = document.clone();
    document["artifact_dir"] = json!(artifacts);
    let result = app.handle_v2(
        EnvelopeV2 {
            protocol_version: 2,
            operation: OperationV2::Execute,
            run: serde_json::from_value(document).unwrap(),
        },
        &Sequencer::new(),
        None,
    );
    assert_eq!(result.exit_code, 0, "{:?}", result.response);
    let records = published_identity_fields(&artifacts.join("records.jsonl"));
    assert!(
        !records.is_empty(),
        "no records published under {}",
        artifacts.display()
    );
    let raw = published_identity_fields(&artifacts.join("raw.jsonl"));
    assert_eq!(
        records, raw,
        "records.jsonl and raw.jsonl must publish identical identity fields"
    );
    records
}

/// One document, repeated runs, identical id sets: a time-bounded warm-up draws a
/// variable number of roots from the run-shared trace sequence, and the identities
/// that follow must not shift with it.
#[test]
fn warmup_document_is_reproducible_across_runs() {
    let root = tempfile::tempdir().unwrap();
    let document = warmup_document(root.path());
    let first = run_and_read_identity(&document, &root.path().join("run-1"));
    let repeated = run_and_read_identity(&document, &root.path().join("run-2"));
    assert_eq!(
        first, repeated,
        "the same document must publish identical identities across runs, \
         including across a time-bounded warm-up"
    );
}
