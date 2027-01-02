// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-participant isolation for a reusable preparation.
//!
//! Every assertion is a value comparison against an installed artifact or an
//! observed submission, never a presence check: a shared body, ledger, clock,
//! catalog or artifact directory changes these values.

use super::zero_delay_host;
use std::{collections::BTreeMap, num::NonZeroUsize, sync::Arc};

use aiperf_workloads::hosted::*;
use serde_json::{Value, json};

const MS: i64 = 1_000_000;

fn at(ns: i64) -> SimInstant {
    SimInstant::from_nanos(ns)
}

fn disclosure() -> HostDisclosure {
    HostDisclosure {
        label: "scripted isolation engine".into(),
        facts: BTreeMap::new(),
    }
}

fn prepare_document(document: &str) -> PreparedWorkload {
    prepare(
        AuthoredRun {
            config: ConfigSource::Text(document),
            overrides: RunOverrides::default(),
        },
        &HostEnvironment::default(),
    )
    .unwrap()
}

fn document(phases: Value) -> String {
    json!({"schemaVersion":"2.0", "randomSeed":71, "benchmark":{
        "model":"mock-model", "endpoint":{"type":"chat", "url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"builtin"},
        "dataset":{"type":"synthetic", "entries":3,"prompts":{"isl":8,"osl":3}},
        "server_metrics":{"enabled":false}, "phases":phases
    }})
    .to_string()
}

fn overlay(concurrency: usize, rate: Option<f64>) -> LoadOverlay {
    let mut overlay = LoadOverlay::default();
    overlay.concurrency = NonZeroUsize::new(concurrency);
    overlay.request_rate = rate;
    overlay
}

/// A duration-bounded generated-agent profile, which lowers to a lazy graph
/// source: it publishes and removes catalog layers while it runs.
const LAZY_PROFILE: &str = r#"schema_version = 5
seed = 71
[load]
concurrent_sessions = 1
duration_minutes = 0.001
[trajectory]
turns = { kind = "fixed", value = 1 }
output_tokens = { kind = "fixed", value = 3 }
[tokens]
block_size = 4
context_window_tokens = 4096
"#;

fn lazy_document(root: &std::path::Path) -> String {
    let source = root.join("profile.toml");
    std::fs::write(&source, LAZY_PROFILE).unwrap();
    let mut value: Value = serde_json::from_str(&document(
        json!({"type":"source_paced","sessions":4,"concurrency":1}),
    ))
    .unwrap();
    value.as_object_mut().unwrap().remove("randomSeed");
    value["benchmark"]["dataset"] = json!({
        "type":"file","format":"generated_agent","path":source,"sampling":"sequential"
    });
    value["benchmark"]["artifacts"] = json!({"dir":root.join("unused")});
    value.to_string()
}

#[derive(Clone)]
struct Offered {
    id: RequestId,
    arrival: i64,
    prompt: Arc<[u32]>,
    model: String,
    output: u32,
    tokens: Vec<i64>,
    end: i64,
    status: TerminalStatus,
}

struct Run {
    json: Value,
    bytes: Vec<u8>,
    offered: Vec<Offered>,
    max_live: usize,
}

fn drive(work: HostedWorkload) -> Run {
    drive_with(work, false)
}

/// Drive one participant. `fault` makes every other request fail, which gives
/// two otherwise identical runs different controller observations.
fn drive_with(work: HostedWorkload, fault: bool) -> Run {
    let mut work = work;
    let output = work
        .start(
            at(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    drive_started_with(work, output, 0, fault, false)
}

/// Drive one participant whose every other request fails before its first
/// token, so that request's frame log stays empty.
fn drive_with_zero_token_faults(work: HostedWorkload) -> Run {
    let mut work = work;
    let output = work
        .start(
            at(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    drive_started_with(work, output, 0, true, true)
}

fn drive_started(work: HostedWorkload, output: StepOutput, now: i64) -> Run {
    drive_started_with(work, output, now, false, false)
}

fn drive_started_with(
    mut work: HostedWorkload,
    mut output: StepOutput,
    mut now: i64,
    fault: bool,
    fault_before_first_token: bool,
) -> Run {
    let root = tempfile::tempdir().unwrap();
    let mut offered: Vec<Offered> = Vec::new();
    let mut live = BTreeMap::new();
    let mut pending: BTreeMap<i64, Vec<Observation>> = BTreeMap::new();
    let mut ledger = LedgerDigestBuilder::new();
    let mut max_live = 0;
    for turn in 0..10_000 {
        output = zero_delay_host(output, &mut work);
        assert!(!output.scrape, "fixture disables server metrics");
        for id in output.cancels {
            let index = live[&id];
            let row: &mut Offered = &mut offered[index];
            row.status = TerminalStatus::Canceled;
            row.end = now;
            row.tokens.retain(|&time| time <= now);
            for events in pending.values_mut() {
                events.retain(|event| match event {
                    Observation::Token { id: other, .. }
                    | Observation::Terminal { id: other, .. } => *other != id,
                    _ => true,
                });
            }
            pending.retain(|_, events| !events.is_empty());
            pending.entry(now).or_default().push(terminal(row));
        }
        for request in output.submits {
            let index = offered.len();
            let failing = fault && index % 2 == 1;
            // A request failing before its first token streams nothing.
            let streamed = if failing && fault_before_first_token {
                0
            } else {
                request.max_output_tokens
            };
            let row = Offered {
                id: request.id,
                arrival: now,
                prompt: request.prompt.ids,
                model: request.model.as_str().to_owned(),
                output: request.max_output_tokens,
                tokens: (0..streamed)
                    .map(|i| now + (i64::from(i) + 1) * MS)
                    .collect(),
                // The terminal settles after the last token.
                end: now + (i64::from(streamed) + 1) * MS,
                status: if failing {
                    TerminalStatus::Failed
                } else {
                    TerminalStatus::Completed
                },
            };
            pending.entry(now).or_default().push(Observation::Admitted {
                id: row.id,
                at: at(now),
                reused_tokens: 0,
            });
            for (token, &time) in row.tokens.iter().enumerate() {
                pending.entry(time).or_default().push(Observation::Token {
                    id: row.id,
                    at: at(time),
                    token_id: token as u32,
                });
            }
            pending.entry(row.end).or_default().push(terminal(&row));
            assert!(live.insert(row.id, index).is_none());
            offered.push(row);
        }
        max_live = max_live.max(live.len());
        if work.is_finished() && pending.is_empty() {
            break;
        }
        assert!(turn < 9_999, "participant failed to drain");
        let next = [
            pending.first_key_value().map(|(&time, _)| at(time)),
            output.next_wakeup,
        ]
        .into_iter()
        .flatten()
        .min()
        .unwrap();
        now = next.as_nanos();
        let facts = if output.next_wakeup == Some(next) {
            Vec::new()
        } else {
            pending.remove(&now).unwrap_or_default()
        };
        for event in &facts {
            if let Observation::Terminal { id, status, .. } = event {
                let index = live.remove(id).unwrap();
                let row = &offered[index];
                ledger
                    .record(*id, *status, at(now), row.tokens.len() as u32)
                    .unwrap();
            }
        }
        output = work
            .step(StepInput {
                now: next,
                observations: &facts,
                halt: None,
            })
            .unwrap();
    }
    assert!(work.is_finished());
    assert!(live.is_empty());
    let report = work
        .finish(
            ledger.finish(),
            EngineEvidence {
                format: "scripted-schedule".into(),
                body: json!({"requests":offered.len()}),
            },
        )
        .unwrap_or_else(|failed| panic!("{:?}", failed.cause));
    let destination = root.path().join("published");
    report.write_artifacts(&destination).unwrap();
    let bytes = std::fs::read(destination.join("report.json")).unwrap();
    let json = serde_json::from_slice(&bytes).unwrap();
    Run {
        json,
        bytes,
        offered,
        max_live,
    }
}

fn terminal(row: &Offered) -> Observation {
    Observation::Terminal {
        id: row.id,
        at: at(row.end),
        status: row.status,
        echo: TerminalEcho {
            arrival: at(row.arrival),
            input_tokens: row.prompt.len() as u32,
        },
        usage: Usage::default(),
        cause: None,
    }
}

fn schedule_bytes(run: &Run) -> Vec<u8> {
    serde_json::to_vec(
        &run.offered
            .iter()
            .map(|row| {
                json!({
                    "id":row.id.as_uuid_bytes(), "arrival":row.arrival,
                    "prompt":row.prompt.as_ref(), "model":row.model, "output":row.output,
                    "tokens":row.tokens, "end":row.end,
                })
            })
            .collect::<Vec<_>>(),
    )
    .unwrap()
}

// ---------- (a) two participants equal each other and re-preparation ----------

#[test]
fn lazy_graph_participants_are_isolated_and_match_repreparation() {
    let root = tempfile::tempdir().unwrap();
    let source = lazy_document(root.path());
    let prepared = prepare_document(&source);
    let reprepared = prepare_document(&source);

    let first = drive(prepared.participant(disclosure()).unwrap());
    let second = drive(prepared.participant(disclosure()).unwrap());
    let fresh = drive(reprepared.participant(disclosure()).unwrap());

    assert!(!first.offered.is_empty(), "the lazy source must offer work");
    // Program identities and submissions are a function of the preparation,
    // not of what ran before: a shared catalog made the second participant
    // continue the first's layer numbering.
    assert_eq!(schedule_bytes(&first), schedule_bytes(&second));
    assert_eq!(schedule_bytes(&first), schedule_bytes(&fresh));
    assert_eq!(first.bytes, second.bytes);
    assert_eq!(first.bytes, fresh.bytes);
}

/// Remove the one field a fork adds to the report stamp.
fn without_load_overlay(run: &Run) -> Value {
    let mut json = run.json.clone();
    json["stamp"]
        .as_object_mut()
        .expect("the report carries a stamp object")
        .remove("load_overlay");
    json
}

/// A fork of a LAZY graph run (a duration-bounded generated-agent profile, which
/// publishes and removes catalog layers) matches a fresh authored re-preparation
/// of the same document: same schedule, same report as JSON values except the
/// named stamp field. Source-paced phases refuse a concurrency overlay, so the
/// fork carries no overlay; a fork without one is still a fork with its own
/// lineage and participant ordinals. The parent participant runs first so a
/// catalog shared with it would continue its layer numbering.
#[test]
fn lazy_graph_fork_matches_authored_repreparation_with_a_fresh_catalog() {
    let root = tempfile::tempdir().unwrap();
    let source = lazy_document(root.path());
    let prepared = prepare_document(&source);
    let fresh = drive(prepare_document(&source).participant(disclosure()).unwrap());
    assert!(!fresh.offered.is_empty(), "the lazy source must offer work");

    // Dirty the parent's catalog first.
    let parent = drive(prepared.participant(disclosure()).unwrap());
    let fork = prepared.fork(&LoadOverlay::default()).unwrap();
    let first = drive(fork.participant(disclosure()).unwrap());
    let second = drive(fork.participant(disclosure()).unwrap());
    // Fork of a fork.
    let nested = fork.fork(&LoadOverlay::default()).unwrap();
    let nested_run = drive(nested.participant(disclosure()).unwrap());
    // Two participants of one fork on two threads.
    let shared = Arc::new(prepared.fork(&LoadOverlay::default()).unwrap());
    let workers: Vec<_> = (0..2)
        .map(|_| {
            let shared = shared.clone();
            std::thread::spawn(move || drive(shared.participant(disclosure()).unwrap()))
        })
        .collect();
    let mut runs = vec![parent, first, second, nested_run];
    for worker in workers {
        runs.push(worker.join().unwrap());
    }
    for run in &runs {
        assert_eq!(schedule_bytes(run), schedule_bytes(&fresh));
        assert_eq!(without_load_overlay(run), without_load_overlay(&fresh));
        assert!(
            run.json["stamp"].get("load_overlay").is_none(),
            "an empty overlay is not recorded: {:?}",
            run.json["stamp"]
        );
    }
    // A graph participant is not adaptive and creates nothing under artifacts.dir.
    assert!(
        !root.path().join("unused").exists(),
        "a non-adaptive graph participant must not create the artifact directory"
    );
}

// ---------- (b) two threads match sequential ----------

#[test]
fn lazy_graph_participants_match_on_two_threads() {
    let root = tempfile::tempdir().unwrap();
    let source = lazy_document(root.path());
    let prepared = Arc::new(prepare_document(&source));
    let sequential = drive(prepared.participant(disclosure()).unwrap());
    let workers: Vec<_> = (0..2)
        .map(|_| {
            let prepared = prepared.clone();
            std::thread::spawn(move || drive(prepared.participant(disclosure()).unwrap()))
        })
        .collect();
    for worker in workers {
        let run = worker.join().unwrap();
        assert_eq!(schedule_bytes(&run), schedule_bytes(&sequential));
        assert_eq!(run.bytes, sequential.bytes);
    }
}

// ---------- (c) a halted participant leaks no layers ----------

#[test]
fn halted_participant_layers_do_not_leak_into_a_later_participant() {
    let root = tempfile::tempdir().unwrap();
    let source = lazy_document(root.path());
    let prepared = prepare_document(&source);
    let baseline = drive(prepared.participant(disclosure()).unwrap());

    let mut halted = prepared.participant(disclosure()).unwrap();
    let first = halted
        .start(
            at(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    // The lazy source plans a tree and publishes its layer before it can emit
    // a submission, so a non-empty first frame proves a layer existed to leak.
    assert!(
        !first.submits.is_empty(),
        "the halted participant must have published a layer before the halt"
    );
    let next = first.next_wakeup.expect("the lazy source parks on a timer");
    halted
        .step(StepInput {
            now: next,
            observations: &[],
            halt: Some(HaltCause::Host("isolation proof".into())),
        })
        .unwrap();
    // The abandoned body leaves obligations unsettled by design; the proof is
    // that its published layers do not reach the next participant.
    drop(halted);

    let later = drive(prepared.participant(disclosure()).unwrap());
    assert_eq!(
        schedule_bytes(&later),
        schedule_bytes(&baseline),
        "a halted participant's pinned layers must not reach a later one"
    );
    assert_eq!(later.bytes, baseline.bytes);
}

// ---------- adaptive artifacts: same thread and two threads ----------

fn adaptive_document(artifact_dir: &std::path::Path) -> String {
    let mut value: Value = serde_json::from_str(&document(json!([{
        "type": "concurrency", "name": "profiling", "duration": 2.0,
        "concurrency": 4, "exclude_from_results": false,
        "adaptive_scale": {
            "enabled": true,
            "control_variable": "concurrency", "min_concurrency": 1, "maximum": 4,
            "assessment_period": 1.0, "sustain_duration": 1.0,
            "min_completed_requests": 1,
            "strategy": {"type": "ramp_until_fail", "step_policy": "sla_margin",
                         "base_step": 1, "max_step_multiplier": 1}
        },
        "sla": {"request_latency": {"p95": {"le": 100.0}}}
    }])))
    .unwrap();
    value["benchmark"]["artifacts"] = json!({"dir": artifact_dir});
    value.to_string()
}

fn phase_dir(root: &std::path::Path, scope: &str) -> std::path::PathBuf {
    // `phase_export_dir` places a phase under `<artifact dir>/phases/<name>`.
    root.join(scope).join("phases").join("profiling")
}

fn assert_own_artifacts(root: &std::path::Path, scope: &str) -> Value {
    let dir = phase_dir(root, scope);
    let events = std::fs::read(dir.join("adaptive_scale_events.jsonl")).unwrap();
    let summary: Value =
        serde_json::from_slice(&std::fs::read(dir.join("adaptive_scale_summary.json")).unwrap())
            .unwrap();
    assert!(!events.is_empty(), "{scope} must keep its own events");
    assert_eq!(summary["control_variable"], "concurrency", "{scope}");
    summary
}

fn report_control_value(run: &Run) -> Option<f64> {
    run.json["simulation"]["adaptive"]["final_control_value"].as_f64()
}

#[test]
fn adaptive_participants_keep_separate_artifacts_same_thread() {
    let root = tempfile::tempdir().unwrap();
    let prepared = prepare_document(&adaptive_document(root.path()));
    let first = drive(prepared.participant(disclosure()).unwrap());
    let second = drive(prepared.participant(disclosure()).unwrap());
    let first_summary = assert_own_artifacts(root.path(), "participant-0");
    let second_summary = assert_own_artifacts(root.path(), "participant-1");
    // Each report recovers its OWN summary, not a sibling's.
    assert_eq!(
        report_control_value(&first),
        first_summary["control_value"].as_f64()
    );
    assert_eq!(
        report_control_value(&second),
        second_summary["control_value"].as_f64()
    );
    assert_eq!(first.bytes, second.bytes);
}

#[test]
fn adaptive_participants_keep_separate_artifacts_on_two_threads() {
    let root = tempfile::tempdir().unwrap();
    let prepared = Arc::new(prepare_document(&adaptive_document(root.path())));
    let sequential = drive(prepared.participant(disclosure()).unwrap());
    let workers: Vec<_> = (0..2)
        .map(|_| {
            let prepared = prepared.clone();
            std::thread::spawn(move || drive(prepared.participant(disclosure()).unwrap()))
        })
        .collect();
    for worker in workers {
        let run = worker.join().unwrap();
        assert_eq!(run.bytes, sequential.bytes);
    }
    let mut values = Vec::new();
    for scope in ["participant-0", "participant-1", "participant-2"] {
        let summary = assert_own_artifacts(root.path(), scope);
        values.push(summary["control_value"].as_f64());
    }
    assert!(values.iter().all(Option::is_some), "{values:?}");
    assert!(
        values.windows(2).all(|pair| pair[0] == pair[1]),
        "equal seeds must agree on the controller outcome: {values:?}"
    );
}

/// Every file below `root`, as sorted relative paths.
fn relative_listing(root: &std::path::Path) -> Vec<String> {
    fn walk(root: &std::path::Path, dir: &std::path::Path, out: &mut Vec<String>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(root, &path, out);
            } else {
                // Join components with `/` so listings are identical on Windows.
                out.push(
                    path.strip_prefix(root)
                        .unwrap()
                        .components()
                        .map(|part| part.as_os_str().to_string_lossy())
                        .collect::<Vec<_>>()
                        .join("/"),
                );
            }
        }
    }
    let mut out = Vec::new();
    walk(root, root, &mut out);
    out.sort();
    out
}

/// Every file below `root`, as sorted relative path -> raw bytes.
fn artifact_bytes(root: &std::path::Path) -> Vec<(String, Vec<u8>)> {
    relative_listing(root)
        .into_iter()
        .map(|relative| {
            let bytes = std::fs::read(root.join(&relative)).unwrap();
            (relative, bytes)
        })
        .collect()
}

/// Set every file below `root` to a fixed, old modification time and return it.
///
/// Raw bytes alone cannot see a truncate-and-rewrite that restores identical
/// content, and a rewrite within the filesystem's timestamp resolution could
/// share a "now" mtime with the original write. Pinning the mtime far in the
/// past first makes any later rewrite or replacement observable: it stamps the
/// current time, which cannot equal the pinned one. The files are opened for
/// writing without truncation, so pinning changes no byte.
fn pin_old_modification_times(root: &std::path::Path) -> std::time::SystemTime {
    let pinned = std::time::UNIX_EPOCH + std::time::Duration::from_secs(86_400);
    for relative in relative_listing(root) {
        std::fs::OpenOptions::new()
            .write(true)
            .open(root.join(relative))
            .unwrap()
            .set_modified(pinned)
            .unwrap();
    }
    pinned
}

/// Every file below `root` with its inode and modification time. A rewrite in
/// place stamps a new mtime and a replace changes the inode; the inode is
/// reported on unix only (elsewhere it is 0, so only the mtime discriminates).
fn artifact_identity(root: &std::path::Path) -> Vec<(String, u64, std::time::SystemTime)> {
    relative_listing(root)
        .into_iter()
        .map(|relative| {
            let meta = std::fs::metadata(root.join(&relative)).unwrap();
            #[cfg(unix)]
            let inode = std::os::unix::fs::MetadataExt::ino(&meta);
            #[cfg(not(unix))]
            let inode = 0;
            (relative, inode, meta.modified().unwrap())
        })
        .collect()
}

#[test]
fn adaptive_artifact_layout_is_deterministic_and_exclusive() {
    // Two identical preparations in distinct roots resolve the same FULL
    // relative listing, so a stray unscoped `<root>/phases/...` would fail.
    let first_root = tempfile::tempdir().unwrap();
    let second_root = tempfile::tempdir().unwrap();
    let _ = drive(
        prepare_document(&adaptive_document(first_root.path()))
            .participant(disclosure())
            .unwrap(),
    );
    let _ = drive(
        prepare_document(&adaptive_document(second_root.path()))
            .participant(disclosure())
            .unwrap(),
    );
    assert_own_artifacts(first_root.path(), "participant-0");
    assert_eq!(
        relative_listing(first_root.path()),
        relative_listing(second_root.path())
    );

    // Two preparations sharing one root: the second refuses by name, naming the
    // path and the remedy, and the first preparation's artifacts are unchanged.
    let shared = tempfile::tempdir().unwrap();
    let document = adaptive_document(shared.path());
    let _ = drive(
        prepare_document(&document)
            .participant(disclosure())
            .unwrap(),
    );
    let before = artifact_bytes(shared.path());
    // Pin every first-participant file to a fixed old mtime before the refused
    // start: a truncate-and-rewrite that restores identical bytes still stamps
    // the current time, so the identity comparison below catches it.
    let pinned = pin_old_modification_times(shared.path());
    let identity_before = artifact_identity(shared.path());
    assert!(
        identity_before
            .iter()
            .all(|(_, _, modified)| *modified == pinned),
        "every first-participant file must carry the pinned mtime: {identity_before:?}"
    );
    // The snapshot covers the first participant's raw events and summary bytes.
    for needle in ["adaptive_scale_events.jsonl", "adaptive_scale_summary.json"] {
        assert!(
            before
                .iter()
                .any(|(path, bytes)| path.starts_with("participant-0/")
                    && path.ends_with(needle)
                    && !bytes.is_empty()),
            "the first participant must have written {needle}: {:?}",
            before.iter().map(|(path, _)| path).collect::<Vec<_>>()
        );
    }
    let first_summary = assert_own_artifacts(shared.path(), "participant-0");
    let mut second = prepare_document(&document)
        .participant(disclosure())
        .unwrap();
    let error = match second.start(
        at(0),
        aiperf_results::metrics::native_report_observer_factory(),
        aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
    ) {
        Ok(_) => panic!("a reused participant position must be refused"),
        Err(error) => error,
    };
    assert!(
        matches!(&error, EmbedError::Unsupported { what, .. } if what == "adaptive artifact scope"),
        "{error:?}"
    );
    let text = error.to_string();
    assert!(text.contains("participant-0"), "{text}");
    assert!(text.contains("already claimed"), "{text}");
    // The refusal poisons the participant: later calls fail and `finish`
    // yields a failed report rather than a success.
    assert!(
        second
            .step(StepInput {
                now: at(0),
                observations: &[],
                halt: None,
            })
            .is_err(),
        "a participant whose start was refused must stay poisoned"
    );
    assert!(!second.is_finished());
    assert!(
        second
            .finish(
                LedgerDigestBuilder::new().finish(),
                EngineEvidence {
                    format: "scripted-schedule".into(),
                    body: json!({}),
                },
            )
            .is_err(),
        "finish after a refused start must yield a failed report"
    );
    assert_eq!(
        artifact_bytes(shared.path()),
        before,
        "a refused second preparation must not truncate or rewrite the first's artifacts"
    );
    assert_eq!(
        artifact_identity(shared.path()),
        identity_before,
        "a refused second preparation must not rewrite or replace the first's files, \
         even with identical bytes"
    );
    assert_eq!(
        assert_own_artifacts(shared.path(), "participant-0"),
        first_summary
    );
}

#[test]
fn one_fork_supports_many_participants_and_nested_forks() {
    let root = tempfile::tempdir().unwrap();
    let prepared = prepare_document(&adaptive_document(root.path()));
    let fork = prepared.fork(&overlay(2, None)).unwrap();
    // Two participants of ONE fork share its lineage prefix and claim distinct
    // leaves.
    let first = fork.participant(disclosure()).unwrap();
    assert_eq!(first.artifact_scope(), Some("fork-0/participant-0"));
    let _ = drive(first);
    let _ = drive(fork.participant(disclosure()).unwrap());
    assert_own_artifacts(root.path(), "fork-0/participant-0");
    assert_own_artifacts(root.path(), "fork-0/participant-1");

    // A nested fork beside its parent's participant.
    let nested = fork.fork(&overlay(4, None)).unwrap();
    let _ = drive(nested.participant(disclosure()).unwrap());
    assert_own_artifacts(root.path(), "fork-0/fork-0/participant-0");

    // Concurrent participants of one fork.
    let concurrent = Arc::new(prepared.fork(&overlay(2, None)).unwrap());
    let workers: Vec<_> = (0..2)
        .map(|_| {
            let concurrent = concurrent.clone();
            std::thread::spawn(move || drive(concurrent.participant(disclosure()).unwrap()))
        })
        .collect();
    for worker in workers {
        worker.join().unwrap();
    }
    assert_own_artifacts(root.path(), "fork-1/participant-0");
    assert_own_artifacts(root.path(), "fork-1/participant-1");
}

#[test]
fn non_adaptive_run_creates_no_artifact_scope() {
    let root = tempfile::tempdir().unwrap();
    let mut value: Value = serde_json::from_str(&document(
        json!({"type":"concurrency","concurrency":1,"requests":2}),
    ))
    .unwrap();
    value["benchmark"]["artifacts"] = json!({"dir": root.path()});
    let work = prepare_document(&value.to_string())
        .participant(disclosure())
        .unwrap();
    assert_eq!(work.artifact_scope(), None);
    // Run the participant to completion: nothing may exist after a full run.
    let run = drive(work);
    assert!(!run.offered.is_empty(), "the participant must have run");
    assert!(
        relative_listing(root.path()).is_empty(),
        "a non-adaptive participant must not create an artifact scope"
    );
}

// A request that fails before its first token leaves an empty frame log, so
// nothing measured its output: the hosted report's native record publishes
// `metrics.tokens.output` as JSON null, never a measured zero, while each
// completed request still streams and reports its tokens.
#[test]
fn hosted_records_keep_an_unmeasured_output_count_absent() {
    let work = prepare_document(&document(
        json!({"type":"concurrency","concurrency":1,"requests":4}),
    ))
    .participant(disclosure())
    .unwrap();
    let run = drive_with_zero_token_faults(work);
    let records = run.json["records"].as_array().unwrap();
    assert_eq!(records.len(), run.offered.len());
    assert!(
        run.offered.len() >= 2,
        "the run must offer a failing and a completed request"
    );
    for row in &run.offered {
        let record = records
            .iter()
            .find(|record| record["id"] == json!(row.id.as_uuid_bytes()))
            .unwrap();
        let tokens = &record["metrics"]["tokens"];
        assert!(tokens.is_object(), "native record lacks tokens: {record}");
        if row.status == TerminalStatus::Failed {
            assert!(row.tokens.is_empty());
            assert_eq!(record["outcome"], "Failed", "{record}");
            assert_eq!(record["output_tokens"], 0, "{record}");
            assert_eq!(record["first_token_ns"], Value::Null, "{record}");
            assert_eq!(
                tokens.get("output"),
                Some(&Value::Null),
                "an unmeasured output count is JSON null, never 0: {record}"
            );
        } else {
            assert_eq!(record["outcome"], "Completed", "{record}");
            assert_eq!(record["output_tokens"], row.tokens.len(), "{record}");
            assert!(!row.tokens.is_empty());
        }
    }
    assert!(
        run.offered
            .iter()
            .any(|row| row.status == TerminalStatus::Failed),
        "the fault script must fail at least one request before its first token"
    );
}

#[cfg(unix)]
#[test]
fn planted_intermediate_scope_symlink_is_refused() {
    let root = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    std::os::unix::fs::symlink(outside.path(), root.path().join("fork-0")).unwrap();
    let prepared = prepare_document(&adaptive_document(root.path()));
    let mut work = prepared
        .fork(&overlay(2, None))
        .unwrap()
        .participant(disclosure())
        .unwrap();
    let error = match work.start(
        at(0),
        aiperf_results::metrics::native_report_observer_factory(),
        aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
    ) {
        Ok(_) => panic!("a planted intermediate link must be refused"),
        Err(error) => error,
    };
    assert!(
        matches!(&error, EmbedError::Unsupported { what, .. } if what == "adaptive artifact scope"),
        "{error:?}"
    );
    // The refusal names the component that actually failed, not a path rebuilt
    // from the leaf.
    let failing = root.path().join("fork-0");
    assert!(
        error.to_string().contains(&failing.display().to_string()),
        "{error}"
    );
    assert!(
        !error.to_string().contains("fork-0/fork-0"),
        "the reported path must be the traversal prefix: {error}"
    );
}

#[cfg(unix)]
#[test]
fn planted_root_symlink_is_refused() {
    let link = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let root = link.path().join("artifacts");
    std::os::unix::fs::symlink(outside.path(), &root).unwrap();
    let prepared = prepare_document(&adaptive_document(&root));
    let mut work = prepared.participant(disclosure()).unwrap();
    let error = match work.start(
        at(0),
        aiperf_results::metrics::native_report_observer_factory(),
        aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
    ) {
        Ok(_) => panic!("a linked artifact root must be refused"),
        Err(error) => error,
    };
    assert!(
        matches!(&error, EmbedError::Unsupported { what, .. } if what == "adaptive artifact scope"),
        "{error:?}"
    );
}

#[test]
fn sibling_forks_get_distinct_artifact_directories() {
    let root = tempfile::tempdir().unwrap();
    let prepared = prepare_document(&adaptive_document(root.path()));
    // Two siblings take different ordinals from the same parent.
    let low = prepared.fork(&overlay(2, None)).unwrap();
    let high = prepared.fork(&overlay(4, None)).unwrap();
    // The two siblings get DIFFERENT deterministic observations: the low fork
    // sees every request succeed, the high fork sees every other one fail. The
    // controller therefore reaches different outcomes, so the two artifact
    // sets are distinguishable rather than a shared result asserted twice.
    let low_run = drive_with(low.participant(disclosure()).unwrap(), false);
    // Capture the earlier sibling's artifacts before the later one runs.
    let low_summary = assert_own_artifacts(root.path(), "fork-0/participant-0");
    let low_events_path =
        phase_dir(root.path(), "fork-0/participant-0").join("adaptive_scale_events.jsonl");
    let low_events_before = std::fs::read(&low_events_path).unwrap();
    let high_run = drive_with(high.participant(disclosure()).unwrap(), true);
    let high_summary = assert_own_artifacts(root.path(), "fork-1/participant-0");
    assert_eq!(
        report_control_value(&low_run),
        low_summary["control_value"].as_f64()
    );
    assert_eq!(
        report_control_value(&high_run),
        high_summary["control_value"].as_f64()
    );
    assert_ne!(
        low_summary, high_summary,
        "different observations must produce different controller outcomes"
    );
    assert_ne!(
        std::fs::read(&low_events_path).unwrap(),
        std::fs::read(
            phase_dir(root.path(), "fork-1/participant-0").join("adaptive_scale_events.jsonl")
        )
        .unwrap(),
        "the two siblings must record different trajectories"
    );
    assert_eq!(
        low_run.json["stamp"]["load_overlay"]["concurrency"], 2,
        "the low sibling records its own overlay"
    );
    assert_eq!(
        high_run.json["stamp"]["load_overlay"]["concurrency"], 4,
        "the high sibling records its own overlay"
    );
    assert_eq!(
        std::fs::read(&low_events_path).unwrap(),
        low_events_before,
        "the later sibling must not rewrite the earlier one's events"
    );
    assert_eq!(
        assert_own_artifacts(root.path(), "fork-0/participant-0"),
        low_summary,
        "the later sibling must not rewrite the earlier one's summary"
    );

    // Each fork equals re-preparing the document with its overlay authored,
    // driven with the same observations. This compares PARSED JSON values (not
    // serialized bytes); only `stamp.load_overlay` is removed from the fork.
    let mut authored = serde_json::from_str::<Value>(&adaptive_document(root.path())).unwrap();
    authored["benchmark"]["phases"][0]["concurrency"] = 2.into();
    let reprepared = drive_with(
        prepare_document(&authored.to_string())
            .participant(disclosure())
            .unwrap(),
        false,
    );
    let mut forked = low_run.json.clone();
    forked["stamp"]
        .as_object_mut()
        .unwrap()
        .remove("load_overlay");
    assert_eq!(forked, reprepared.json);

    // The same two siblings driven on two threads keep the same separation.
    let low = prepared.fork(&overlay(2, None)).unwrap();
    let high = prepared.fork(&overlay(4, None)).unwrap();
    let workers = [
        std::thread::spawn(move || drive(low.participant(disclosure()).unwrap())),
        std::thread::spawn(move || drive(high.participant(disclosure()).unwrap())),
    ];
    for worker in workers {
        worker.join().unwrap();
    }
    assert_own_artifacts(root.path(), "fork-2/participant-0");
    assert_own_artifacts(root.path(), "fork-3/participant-0");
}

#[cfg(unix)]
#[test]
fn planted_scope_symlink_is_refused() {
    let root = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    // A valid-looking summary outside the artifact root.
    let phase = outside.path().join("phases").join("profiling");
    std::fs::create_dir_all(&phase).unwrap();
    std::fs::write(
        phase.join("adaptive_scale_summary.json"),
        json!({"status":"completed","control_variable":"concurrency","control_value":4.0})
            .to_string(),
    )
    .unwrap();
    std::os::unix::fs::symlink(outside.path(), root.path().join("participant-0")).unwrap();
    let prepared = prepare_document(&adaptive_document(root.path()));
    let mut work = prepared.participant(disclosure()).unwrap();
    let error = match work.start(
        at(0),
        aiperf_results::metrics::native_report_observer_factory(),
        aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
    ) {
        Ok(_) => panic!("a planted scope link must be refused"),
        Err(error) => error,
    };
    assert!(
        matches!(&error, EmbedError::Unsupported { what, .. } if what == "adaptive artifact scope"),
        "{error:?}"
    );
    let text = error.to_string();
    assert!(
        text.contains(&root.path().join("participant-0").display().to_string()),
        "{text}"
    );
    assert!(
        text.contains("a link occupies that participant position"),
        "a link at the leaf must be reported as a link: {text}"
    );
    assert!(
        !text.contains("already claimed"),
        "a link at the leaf is not an ordinary claimed position: {text}"
    );
}

// ---------- multi-profiling-phase fork equals authored re-preparation ----------

#[test]
fn multi_profiling_phase_fork_matches_authored_repreparation() {
    let phases = json!([
        {"name":"warm","kind":"warmup","type":"concurrency","concurrency":1,
         "requests":2,"exclude_from_results":true,"seamless":false},
        {"name":"first","kind":"profiling","type":"concurrency","concurrency":1,
         "requests":4,"seamless":false},
        {"name":"second","kind":"profiling","type":"concurrency","concurrency":1,
         "requests":4,"seamless":false}
    ]);
    let prepared = prepare_document(&document(phases.clone()));
    let forked = drive(
        prepared
            .fork(&overlay(2, None))
            .unwrap()
            .participant(disclosure())
            .unwrap(),
    );
    // The equivalence baseline is the document with the value AUTHORED on every
    // profiling phase, not an override selector.
    let mut authored = phases;
    for phase in authored.as_array_mut().unwrap() {
        if phase["kind"] == "profiling" {
            phase["concurrency"] = 2.into();
        }
    }
    let reprepared = drive(
        prepare_document(&document(authored))
            .participant(disclosure())
            .unwrap(),
    );
    assert_eq!(schedule_bytes(&forked), schedule_bytes(&reprepared));
    // The only field that must differ is the fork's own load provenance:
    // `stamp.load_overlay`, which a re-preparation does not carry. Every other
    // field of the report — including the rest of the stamp — must agree.
    let mut forked_json = forked.json.clone();
    forked_json["stamp"]
        .as_object_mut()
        .expect("the report carries a stamp object")
        .remove("load_overlay");
    // Equality as JSON values after removing the one named field. Both sides
    // are re-serialized from parsed values, so this proves value equality, not
    // that the report files are byte-identical.
    assert_eq!(
        serde_json::to_vec(&forked_json).unwrap(),
        serde_json::to_vec(&reprepared.json).unwrap()
    );
}

// ---------- gate tests ----------

#[test]
fn participants_from_one_preparation_are_independent() {
    let prepared = prepare_document(&document(
        json!({"type":"concurrency","concurrency":1,"requests":6}),
    ));
    let baseline = drive(prepared.participant(disclosure()).unwrap());
    let mut first = prepared.participant(disclosure()).unwrap();
    let first_start = first
        .start(
            at(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let mut second = prepared.participant(disclosure()).unwrap();
    let second_start = second
        .start(
            at(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let next = first_start
        .next_wakeup
        .expect("a scheduled workload parks on a timer");
    first
        .step(StepInput {
            now: next,
            observations: &[],
            halt: None,
        })
        .unwrap();
    assert!(!second.is_finished());
    let second_run = drive_started(second, second_start, 0);
    assert_eq!(second_run.bytes, baseline.bytes);
    assert_eq!(second_run.json["ledger"]["submitted"], 6);
    drop(first);
}

#[test]
fn fork_changes_load_and_records_it_in_the_raw_report() {
    let prepared = prepare_document(&document(
        json!({"type":"concurrency","concurrency":1,"requests":6}),
    ));
    let baseline = drive(prepared.participant(disclosure()).unwrap());
    let changed = drive(
        prepared
            .fork(&overlay(2, None))
            .unwrap()
            .participant(disclosure())
            .unwrap(),
    );
    assert_eq!((baseline.max_live, changed.max_live), (1, 2));
    assert_eq!(
        changed.json["stamp"]["load_overlay"],
        json!({"concurrency":2,"request_rate":null})
    );
    assert!(baseline.json["stamp"].get("load_overlay").is_none());
    assert_eq!(baseline.json["ledger"]["submitted"], 6);
    assert_eq!(changed.json["ledger"]["submitted"], 6);
}

#[test]
fn refused_knob_names_itself_on_the_public_path() {
    let prepared = prepare_document(&document(
        json!({"type":"concurrency","concurrency":1,"requests":2}),
    ));
    let Err(EmbedError::Unsupported { what, why }) = prepared.fork(&overlay(1, Some(5.0))) else {
        panic!("a concurrency phase has no scalar request_rate");
    };
    assert_eq!(what, "load overlay request_rate");
    assert!(why.contains("not a request-rate phase"), "{why}");
}

#[test]
fn fork_refuses_an_adaptive_bound_that_repreparation_refuses() {
    let root = tempfile::tempdir().unwrap();
    let mut value: Value = serde_json::from_str(&document(json!([{
        "type": "concurrency", "name": "profiling", "duration": 2.0,
        "concurrency": 32, "prefill_concurrency": 4, "exclude_from_results": false,
        "adaptive_scale": {
            "enabled": true,
            "control_variable": "prefill_concurrency", "min_concurrency": 1, "maximum": 16,
            "assessment_period": 1.0, "sustain_duration": 1.0,
            "min_completed_requests": 1,
            "strategy": {"type": "ramp_until_fail", "step_policy": "sla_margin",
                         "base_step": 1, "max_step_multiplier": 1}
        },
        "sla": {"request_latency": {"p95": {"le": 100.0}}}
    }])))
    .unwrap();
    value["benchmark"]["artifacts"] = json!({"dir": root.path()});
    // Prefill admission is defined for a streaming endpoint.
    value["benchmark"]["endpoint"]["streaming"] = true.into();
    let prepared = prepare_document(&value.to_string());
    // Re-preparing with concurrency 8 authored is refused by preparation.
    let mut authored = value.clone();
    authored["benchmark"]["phases"][0]["concurrency"] = 8.into();
    let Err(control_error) = prepare(
        AuthoredRun {
            config: ConfigSource::Text(&authored.to_string()),
            overrides: RunOverrides::default(),
        },
        &HostEnvironment::default(),
    ) else {
        panic!("negative control: preparation must refuse the bound");
    };
    // The control fails for the ADAPTIVE-BOUND reason, not for some unrelated
    // authoring mistake that would make the comparison vacuous.
    // `EmbedError::Authoring` carries the reason in its source chain.
    let mut control_text = control_error.to_string();
    let mut source = std::error::Error::source(&control_error);
    while let Some(cause) = source {
        control_text.push_str(": ");
        control_text.push_str(&cause.to_string());
        source = cause.source();
    }
    assert!(
        control_text.contains("prefill_concurrency control.max (16)")
            && control_text.contains("concurrency (8)"),
        "negative control must fail on the adaptive bound: {control_text}"
    );
    // The fork refuses the same value, naming the knob, instead of failing at
    // start with a lowering error.
    let Err(EmbedError::Unsupported { what, why }) = prepared.fork(&overlay(8, None)) else {
        panic!("fork must refuse the bound preparation refuses");
    };
    assert_eq!(what, "load overlay concurrency");
    assert!(why.contains("adaptive_scale"), "{why}");
    assert!(
        why.contains("prefill_concurrency control.max (16)") && why.contains("concurrency (8)"),
        "the fork refuses for the same adaptive bound as the control: {why}"
    );
}
