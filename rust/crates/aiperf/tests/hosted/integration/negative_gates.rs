// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Negative gates at the downstream embedding boundary, with one corrupt fact per run.

use aiperf_workloads::hosted as seam;
use seam::*;

#[path = "../support/negative_engine.rs"]
mod engine;
use engine::*;

#[derive(Clone, Copy, Debug)]
enum Corruption {
    Status,
    InputEcho,
    ArrivalEcho,
    OutputCount,
    EndInstant,
    MissingId,
    ExtraId,
    DuplicateId,
}

const CORRUPTIONS: [Corruption; 8] = [
    Corruption::Status,
    Corruption::InputEcho,
    Corruption::ArrivalEcho,
    Corruption::OutputCount,
    Corruption::EndInstant,
    Corruption::MissingId,
    Corruption::ExtraId,
    Corruption::DuplicateId,
];

fn corrupt(facts: &mut Vec<Observation>, corruption: Corruption) {
    let before = format!("{facts:?}");
    match corruption {
        Corruption::OutputCount => {
            let index = facts
                .iter()
                .position(|fact| matches!(fact, Observation::Token { .. }))
                .unwrap();
            facts.remove(index);
        }
        Corruption::MissingId => facts.retain(|fact| !matches!(fact, Observation::Terminal { .. })),
        Corruption::ExtraId => {
            let mut extra = facts.last().unwrap().clone();
            let Observation::Terminal { id, .. } = &mut extra else {
                panic!("fixture terminal missing")
            };
            *id = RequestId::from_uuid_bytes([255; 16]);
            facts.push(extra);
        }
        Corruption::DuplicateId => facts.push(facts.last().unwrap().clone()),
        _ => {
            let Observation::Terminal {
                at: end,
                status,
                echo,
                ..
            } = facts.last_mut().unwrap()
            else {
                panic!("fixture terminal missing")
            };
            match corruption {
                Corruption::Status => *status = TerminalStatus::Failed,
                Corruption::InputEcho => echo.input_tokens += 1,
                Corruption::ArrivalEcho => echo.arrival = at(1),
                Corruption::EndInstant => *end = at(101),
                _ => unreachable!(),
            }
        }
    }
    assert_ne!(
        format!("{facts:?}"),
        before,
        "{corruption:?}: corruption never ran"
    );
}

fn corrupted_run(corruption: Corruption, dir: &std::path::Path) -> FailedRun {
    let mut work = participant(&document(dir));
    let (mut facts, records) = start_one(&mut work);
    // The engine's stored records are captured BEFORE corrupting callbacks.
    // Recomputing the engine ledger from corrupt facts would make this gate vacuous.
    let honest = records.clone();
    corrupt(&mut facts, corruption);
    assert_eq!(
        records, honest,
        "callback corruption must not mutate independent records"
    );
    let step = work.step(StepInput {
        now: at(101),
        observations: &facts,
        halt: None,
    });
    match corruption {
        Corruption::InputEcho => assert!(
            matches!(
                step,
                Err(EmbedError::Contract(ContractViolation::EchoMismatch {
                    field: "input_tokens",
                    ..
                }))
            ),
            "{corruption:?}: wrong ingestion result"
        ),
        Corruption::ArrivalEcho => assert!(
            matches!(
                step,
                Err(EmbedError::Contract(ContractViolation::EchoMismatch {
                    field: "arrival",
                    ..
                }))
            ),
            "{corruption:?}: wrong ingestion result"
        ),
        Corruption::ExtraId => assert!(
            matches!(
                step,
                Err(EmbedError::Contract(ContractViolation::UnknownRequest(_)))
            ),
            "extra id must fail at ingestion"
        ),
        Corruption::DuplicateId => assert!(
            matches!(
                step,
                Err(EmbedError::Contract(ContractViolation::DuplicateTerminal(
                    _
                )))
            ),
            "duplicate must fail at ingestion"
        ),
        _ => {
            step.expect("well-formed but incomplete/different callbacks");
        }
    }
    let failed = match work.finish(digest(&records), evidence()) {
        Ok(_) => panic!("{corruption:?}: corrupted engine facts escaped reconciliation"),
        Err(failed) => failed,
    };
    match corruption {
        Corruption::Status | Corruption::OutputCount | Corruption::EndInstant => assert!(
            matches!(failed.cause, FailureCause::LedgerMismatch(_)),
            "{corruption:?}: {:?}",
            failed.cause
        ),
        Corruption::MissingId => assert!(
            matches!(failed.cause, FailureCause::Unfinished { live: 1 }),
            "{:?}",
            failed.cause
        ),
        _ => assert!(
            matches!(failed.cause, FailureCause::Aborted(AbortCause::Contract(_))),
            "{:?}",
            failed.cause
        ),
    }
    assert_eq!(failed.report.to_json()["verdict"], "failed");
    assert!(
        failed
            .report
            .render_text()
            .contains("No valid benchmark result")
    );
    failed
}

macro_rules! corruption_gate {
    ($name:ident, $corruption:ident) => {
        #[test]
        fn $name() {
            let dir = tempfile::tempdir().unwrap();
            corrupted_run(Corruption::$corruption, dir.path());
        }
    };
}
corruption_gate!(corrupt_status, Status);
corruption_gate!(corrupt_input_echo, InputEcho);
corruption_gate!(corrupt_arrival_echo, ArrivalEcho);
corruption_gate!(corrupt_output_count, OutputCount);
corruption_gate!(corrupt_end_instant, EndInstant);
corruption_gate!(corrupt_missing_id, MissingId);
corruption_gate!(corrupt_extra_id, ExtraId);
corruption_gate!(corrupt_duplicate_id, DuplicateId);

#[test]
fn honest_engine_is_a_nonempty_success_control() {
    let dir = tempfile::tempdir().unwrap();
    let mut work = participant(&document(dir.path()));
    let (facts, records) = start_one(&mut work);
    work.step(StepInput {
        now: at(100),
        observations: &facts,
        halt: None,
    })
    .unwrap();
    assert!(work.is_finished());
    let report = work
        .finish(digest(&records), evidence())
        .unwrap_or_else(|failed| panic!("{:?}", failed.cause));
    assert_eq!(report.ledger().by_status, [1, 0, 0, 0]);
}

fn host_shape_with_dir(corruption: Corruption, dir: &std::path::Path) -> FailedRun {
    let mut work = participant(&document(dir));
    let (facts, mut records) = start_one(&mut work);
    work.step(StepInput {
        now: at(100),
        observations: &facts,
        halt: None,
    })
    .unwrap();
    assert!(
        work.is_finished(),
        "host-shape gate must reach finish, not an earlier validation error"
    );
    let honest = digest(&records);
    match corruption {
        Corruption::OutputCount => records[0].output -= 1,
        Corruption::Status => records[0].status = TerminalStatus::Failed,
        Corruption::EndInstant => records[0].end = at(101),
        Corruption::ExtraId => {
            let mut extra = records[0].clone();
            extra.id = RequestId::from_uuid_bytes([255; 16]);
            records.push(extra);
        }
        _ => panic!("not a host-shape mutation"),
    }
    let changed = digest(&records);
    assert_ne!(
        honest, changed,
        "{corruption:?}: engine corruption never applied"
    );
    let failed = match work.finish(changed.clone(), evidence()) {
        Ok(_) => panic!("{corruption:?}: broken host ledger accepted"),
        Err(failed) => failed,
    };
    let FailureCause::LedgerMismatch(mismatch) = &failed.cause else {
        panic!("{corruption:?}: {:?}", failed.cause)
    };
    assert_eq!(mismatch.aiperf, honest);
    assert_eq!(mismatch.engine, changed);
    failed
}

fn host_shape(corruption: Corruption) {
    let dir = tempfile::tempdir().unwrap();
    host_shape_with_dir(corruption, dir.path());
}

#[test]
fn host_shape_dropped_token() {
    host_shape(Corruption::OutputCount);
}
#[test]
fn host_shape_flipped_status() {
    host_shape(Corruption::Status);
}
#[test]
fn host_shape_shifted_end() {
    host_shape(Corruption::EndInstant);
}
#[test]
fn host_shape_added_id() {
    host_shape(Corruption::ExtraId);
}

#[test]
fn nothing_escapes_on_failure_raw_directory() {
    // Inspect actual publication for every failing callback/ledger case, never
    // infer filesystem contents from the writer's returned path list.
    let callback_cases = CORRUPTIONS.map(|corruption| (false, corruption));
    let host_cases = [
        Corruption::OutputCount,
        Corruption::Status,
        Corruption::EndInstant,
        Corruption::ExtraId,
    ]
    .map(|corruption| (true, corruption));
    let mut checked = 0;
    for (is_host_shape, corruption) in callback_cases.into_iter().chain(host_cases) {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("artifacts");
        let failed = if is_host_shape {
            host_shape_with_dir(corruption, &dir)
        } else {
            corrupted_run(corruption, &dir)
        };
        let failed_json = failed.report.to_json();
        let failed_text = failed.report.render_text();
        let failure_suffix = format!(
            "FAILED: {}\nNo valid benchmark result.\n",
            failed_json["reason"]
                .as_str()
                .expect("failed report reason")
        );
        let publication = failed.report.write_artifacts(&dir);
        let mut files = Vec::new();
        fn scan(dir: &std::path::Path, files: &mut Vec<std::path::PathBuf>) {
            if !dir.exists() {
                return;
            }
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    scan(&path, files);
                } else {
                    files.push(path);
                }
            }
        }
        scan(&dir, &mut files);
        files.sort();
        assert!(
            publication.is_ok(),
            "host_shape={is_host_shape} {corruption:?}: failed publication: {publication:?}; raw files: {files:?}"
        );
        let names: Vec<_> = files
            .iter()
            .map(|path| path.file_name().unwrap().to_str().unwrap())
            .collect();
        assert_eq!(
            names,
            [
                "failed-engine-evidence.json",
                "failed-report.json",
                "failed-report.txt"
            ],
            "host_shape={is_host_shape} {corruption:?}: successful, missing or unexpected artifact"
        );
        eprintln!("raw artifacts: host_shape={is_host_shape} {corruption:?}: {files:?}");
        let mut failed_reports = 0;
        for path in files {
            let raw = std::fs::read_to_string(&path).unwrap();
            if path
                .extension()
                .is_some_and(|extension| extension == "json")
            {
                let value: serde_json::Value =
                    serde_json::from_str(&raw).expect("published JSON must decode");
                let is_report = path.file_name().unwrap() == "failed-report.json";
                let expected_keys: &[&str] = if is_report {
                    // Engine evidence is its own artifact: the benchmark report
                    // must not carry it.
                    &["host", "reason", "simulated", "stamp", "verdict"]
                } else {
                    &[
                        "Engine evidence (not benchmark)",
                        "host",
                        "simulated",
                        "stamp",
                        "verdict",
                    ]
                };
                let mut keys: Vec<_> = value
                    .as_object()
                    .expect("failed artifact must be a JSON object")
                    .keys()
                    .map(String::as_str)
                    .collect();
                keys.sort_unstable();
                assert_eq!(
                    keys,
                    expected_keys,
                    "{corruption:?}: unexpected failed artifact key set at {}",
                    path.display()
                );
                assert_eq!(
                    value["verdict"],
                    "failed",
                    "{corruption:?}: successful report escaped at {}",
                    path.display()
                );
                assert_eq!(
                    value["simulated"], true,
                    "failed artifacts must retain their simulation stamp"
                );
                failed_reports += usize::from(path.file_name().unwrap() == "failed-report.json");
                assert!(
                    value.get("records").is_none(),
                    "{corruption:?}: benchmark rows escaped at {}",
                    path.display()
                );
            } else {
                assert_eq!(
                    raw,
                    failed_text,
                    "{corruption:?}: publication changed the failed text at {}",
                    path.display()
                );
                // The terminal suffix is checked independently of render_text:
                // even a broken renderer cannot append a success summary.
                assert!(
                    raw.ends_with(&failure_suffix),
                    "{corruption:?}: data appended after failed text at {}",
                    path.display()
                );
            }
        }
        assert_eq!(
            failed_reports, 1,
            "{corruption:?}: raw directory must have exactly one failed JSON report"
        );
        checked += 1;
    }
    assert_eq!(
        checked, 12,
        "every callback and host-shape failure must publish only failed artifacts"
    );
}
