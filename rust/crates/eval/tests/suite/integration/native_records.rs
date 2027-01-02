// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host-owned completion records through the real native trial composition.

use super::native_endpoint_fixture::{SubmitGate, score_endpoint};
use super::*;
// The verification root names the real-clock builder `real_services`; the
// unit-derived suites use the parked `FixtureClock` variant under `services`.
use super::real_services as services;
#[cfg(unix)]
use crate::runs::scheduler::{EvalRunError, RunDirLock, regrade_eval_run, resume_eval_run};
#[cfg(unix)]
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_results::records::record_lane::EvalNodeRecordArtifact;
#[cfg(unix)]
use std::path::PathBuf;

/// Defensive hang watchdog for one suite phase, not a latency bound. Native
/// trials durably sync their journal, records, verification and playback:
/// strace counts about 310 fsync/fdatasync calls in one of these tests (two
/// suite runs of two trials). On a filesystem shared with a concurrent build,
/// each sync can queue behind that build's writeback, and ten seconds failed
/// otherwise healthy runs that way. A real hang still fails, only later.
const PHASE_WATCHDOG: std::time::Duration = std::time::Duration::from_secs(300);

fn complete_rows(path: &Path) -> Vec<Value> {
    std::fs::read(path)
        .unwrap()
        .split_inclusive(|byte| *byte == b'\n')
        .filter(|row| row.last() == Some(&b'\n'))
        .map(|row| serde_json::from_slice(row).unwrap())
        .collect()
}

fn native_services(
    state: &Arc<FakeContainerState>,
    artifact: EvalNodeRecordArtifact,
) -> EvalRunServices {
    let mut svc = services(state, &sessions(&[]), EvalRunHooks::default(), policy());
    svc.driver = DriverSelection::Endpoint;
    svc.capture_playback = true;
    svc.node_records = Some(artifact);
    svc
}

fn record_fixture(url: &str, raw: bool) -> Fixture {
    let mut config = config(
        &["alpha", "beta"],
        &["p"],
        serde_json::json!({"seed": 5, "concurrency": {"trials": 2}}),
    );
    config.endpoint_profiles.get_mut("p").unwrap().urls = vec![url.to_owned()];
    config.capture = Some(crate::capture::run_config::CaptureConfig { raw: Some(raw) });
    config.validate().unwrap();
    Fixture::new(config)
}

fn trial_record_rows(
    run_dir: &Path,
    order: &[crate::model::wire::trial::identity::RepetitionKey],
) -> Vec<Value> {
    let mut rows = Vec::new();
    for trial in order {
        let key = TrialKey {
            repetition: trial.clone(),
            trial_index: 0,
        };
        rows.extend(complete_rows(
            &run_dir.join(key.directory().as_str()).join("records.jsonl"),
        ));
    }
    rows
}

fn by_request(rows: Vec<Value>) -> BTreeMap<String, Value> {
    let count = rows.len();
    let rows: BTreeMap<_, _> = rows
        .into_iter()
        .map(|row| {
            (
                row["metadata"]["x_request_id"].as_str().unwrap().to_owned(),
                row,
            )
        })
        .collect();
    assert_eq!(
        rows.len(),
        count,
        "each physical request emits exactly once"
    );
    rows
}

/// Best-effort fixture state attached to a timed-out phase. Every read is
/// guarded so diagnosis can never mask the original timeout failure.
fn phase_diagnostics(
    phase: &str,
    raw: bool,
    gate: &SubmitGate,
    records: &Path,
    run_dir: &Path,
    state: &FakeContainerState,
) -> String {
    fn file_rows(path: &Path) -> String {
        match std::fs::read(path) {
            Ok(bytes) => {
                let rows = bytes
                    .split_inclusive(|byte| *byte == b'\n')
                    .filter(|row| row.last() == Some(&b'\n'))
                    .count();
                format!("{rows} complete rows ({} bytes)", bytes.len())
            }
            Err(error) => format!("unreadable: {error}"),
        }
    }
    format!(
        "phase={phase} raw={raw} {} records={} journal={} live_containers={}",
        gate.diagnostic_state(),
        file_rows(records),
        file_rows(&run_dir.join("journal.jsonl")),
        state.live_containers()
    )
}

#[tokio::test(flavor = "current_thread")]
async fn native_completion_rows_stream_before_trial_end_and_match_durable_records() {
    for raw in [false, true] {
        let gate = SubmitGate::new();
        let (url, mut server) = score_endpoint(Some(gate.clone())).await;
        let fixture = record_fixture(&url, raw);
        let tasks = fixture.tasks();
        let plan = fixture.plan(&tasks);
        let (order, _) = trial_keys(&plan).unwrap();
        let run_dir = fixture.run_dir("run");
        let path = fixture.root.path().join("native-completions.jsonl");
        let state = FakeContainerState::new(FakeScript::default());
        let svc = native_services(&state, EvalNodeRecordArtifact::open(&path).unwrap());
        let mut run = Box::pin(local(run_eval_run(&run_dir, plan, tasks, svc)));
        tokio::time::timeout(PHASE_WATCHDOG, async {
            tokio::select! {
                result = &mut run => panic!("suite ended before gated submissions: {}", result.is_ok()),
                failure = &mut server => panic!("score endpoint failed before gated submissions: {failure:?}"),
                _ = gate.wait_for(2) => {},
            }
            loop {
                let rows = complete_rows(&path);
                if rows.len() == 2 {
                    assert_eq!(rows.iter().map(|row| row["metadata"]["x_correlation_id"].as_str().unwrap()).collect::<BTreeSet<_>>().len(), 2);
                    break;
                }
                // A dead endpoint cannot serve the remaining submissions:
                // surface its failure instead of exhausting the phase bound.
                tokio::select! {
                    failure = &mut server => panic!("score endpoint failed while streaming first completions: {failure:?}"),
                    () = tokio::task::yield_now() => {},
                }
            }
        }).await.unwrap_or_else(|_| {
            panic!(
                "timed out awaiting gated submissions: {}",
                phase_diagnostics("first completed requests", raw, &gate, &path, &run_dir, &state)
            )
        });
        assert!(
            !journal_events(&run_dir)
                .iter()
                .any(|event| matches!(event, EvalJournalEvent::TrialFinished { .. }))
        );
        // The shell presets' submit double-confirm means each trial submits
        // twice (the confirmation answer is itself a submit-shaped request):
        // release both held submissions and the two each trial still owes.
        gate.release(4);
        let outcome = tokio::time::timeout(PHASE_WATCHDOG, async {
            tokio::select! {
                result = &mut run => result,
                failure = &mut server => panic!("score endpoint failed while awaiting suite completion: {failure:?}"),
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "timed out awaiting suite completion: {}",
                phase_diagnostics("suite completion after release(4)", raw, &gate, &path, &run_dir, &state)
            )
        })
        .unwrap();
        assert!(outcome.complete);
        assert_eq!(outcome.counts.scored, 2);
        assert_eq!(outcome.counts.passed, 1);
        for trial in &order {
            let key = TrialKey {
                repetition: trial.clone(),
                trial_index: 0,
            };
            let verify = run_dir.join(key.directory().as_str()).join("verify-0");
            let report: Value =
                serde_json::from_slice(&std::fs::read(verify.join("verification.json")).unwrap())
                    .unwrap();
            if !cfg!(unix) {
                assert_eq!(report["playback"], "publication_failed");
                continue;
            }
            assert_eq!(report["playback"], "written");
            let bundle = aiperf_results::playback::read_bundle(&verify.join("playback")).unwrap();
            assert_eq!(bundle.manifest.source_kind, "native_agent");
            assert_eq!(bundle.manifest.result_state, "completed");
            assert_eq!(bundle.manifest.integrity_state, "valid");
            assert!(bundle.manifest.comparability);
            use aiperf_results::playback::bundle::EventDetail;
            assert_eq!(
                bundle
                    .events
                    .iter()
                    .filter(|event| matches!(event.detail, EventDetail::VerifierTerminal(_)))
                    .count(),
                1
            );
            let scores: Vec<_> = bundle
                .events
                .iter()
                .filter_map(|event| match &event.detail {
                    EventDetail::ScoreSelected(detail) => detail.score_value,
                    _ => None,
                })
                .collect();
            assert_eq!(scores, vec![report["reward"].as_f64().unwrap()]);
            let tool_statuses: Vec<_> = bundle
                .events
                .iter()
                .filter_map(|event| match &event.detail {
                    EventDetail::ToolTerminal(detail) => Some(detail.status_class.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(
                tool_statuses
                    .iter()
                    .filter(|status| **status == "confirmation_answered")
                    .count(),
                1
            );
            assert!(tool_statuses.contains(&"exited_success"));
            assert!(
                !bundle
                    .events
                    .iter()
                    .any(|event| matches!(event.detail, EventDetail::ToolStarted(_)))
            );
            let html = aiperf_results::playback::render_html(
                &aiperf_results::playback::build_view(&bundle),
            );
            assert!(!String::from_utf8(html).unwrap().contains("answer.txt"));
        }
        let rows = complete_rows(&path);
        // Two trials x three completed requests (bash, submit, submit
        // confirmation).
        assert_eq!(rows.len(), 6);
        assert!(
            rows.iter()
                .all(|row| row.get("trace_data").is_none() && row.get("payload").is_none())
        );
        assert!(
            !std::fs::read_to_string(&path)
                .unwrap()
                .contains("answer.txt")
        );
        assert_eq!(
            by_request(rows),
            by_request(trial_record_rows(&run_dir, &order))
        );
        assert_eq!(state.live_containers(), 0);
        server.abort();
    }
}

#[tokio::test(flavor = "current_thread")]
async fn dropping_a_live_suite_drains_committed_rows_without_stranding_workers() {
    let gate = SubmitGate::new();
    let (url, server) = score_endpoint(Some(gate.clone())).await;
    let fixture = record_fixture(&url, false);
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let (order, _) = trial_keys(&plan).unwrap();
    let run_dir = fixture.run_dir("run");
    let path = fixture.root.path().join("cancelled-completions.jsonl");
    let state = FakeContainerState::new(FakeScript::default());
    let svc = native_services(&state, EvalNodeRecordArtifact::open(&path).unwrap());
    let mut run = Box::pin(local(run_eval_run(&run_dir, plan, tasks, svc)));
    tokio::time::timeout(PHASE_WATCHDOG, async {
        tokio::select! {
            result = &mut run => panic!("suite ended before cancellation: {}", result.is_ok()),
            _ = gate.wait_for(2) => {},
        }
    })
    .await
    .unwrap();
    drop(run);
    assert_eq!(state.live_containers(), 0);
    let rows = complete_rows(&path);
    assert_eq!(
        rows.len(),
        2,
        "only the two returned model responses completed"
    );
    let mut retained = by_request(trial_record_rows(&run_dir, &order));
    for (uuid, row) in by_request(rows) {
        assert_eq!(retained.remove(&uuid), Some(row));
    }
    // Final trial capture also retains the interrupted requests. They never
    // returned a worker completion to the terminal observer, so the sidecar must
    // not invent completed measurements for them.
    assert_eq!(retained.len(), 2);
    for row in retained.values() {
        assert_eq!(row["metadata"]["turn_index"], 1);
        assert_eq!(row["metrics"], serde_json::json!({}));
        assert_eq!(row["error"]["code"], 499);
        assert_eq!(row["error"]["type"], "RequestCancellationError");
        assert_eq!(
            row["error"]["message"],
            "request was cancelled by benchmark policy"
        );
    }
    assert!(!run_dir.join("results.jsonl").exists());
    for trial in &order {
        let key = TrialKey {
            repetition: trial.clone(),
            trial_index: 0,
        };
        let verify = run_dir.join(key.directory().as_str()).join("verify-0");
        assert!(!verify.join("verification.json").exists());
        assert!(!verify.join("playback").exists());
    }
    assert!(!journal_events(&run_dir).iter().any(|event| matches!(
        event,
        EvalJournalEvent::Closed { .. } | EvalJournalEvent::TrialFinished { .. }
    )));
    server.abort();
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "current_thread")]
async fn native_completion_write_failure_suppresses_suite_results_and_retry() {
    let (url, server) = score_endpoint(None).await;
    let fixture = record_fixture(&url, false);
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let run_dir = fixture.run_dir("run");
    let state = FakeContainerState::new(FakeScript::default());
    let svc = native_services(
        &state,
        EvalNodeRecordArtifact::open(Path::new("/dev/full")).unwrap(),
    );
    let result = tokio::time::timeout(
        PHASE_WATCHDOG,
        local(run_eval_run(&run_dir, plan, tasks, svc)),
    )
    .await
    .unwrap();
    let Err(error) = result else {
        panic!("writer failure must fail suite publication");
    };
    let message = format!("{error:#}");
    assert!(message.contains("node-record"), "{message}");
    // The failure names the sanitized destination label, never the raw path.
    assert!(message.contains("full"), "{message}");
    assert!(!message.contains("/dev/full"), "{message}");
    assert!(!run_dir.join("results.jsonl").exists());
    let events = journal_events(&run_dir);
    assert!(!events.iter().any(|event| matches!(
        event,
        EvalJournalEvent::Closed { .. } | EvalJournalEvent::TrialRetry { .. }
    )));
    assert_eq!(state.live_containers(), 0);
    server.abort();
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn native_playback_publication_faults_are_score_invisible() {
    async fn one(
        capture: Option<bool>,
        fault: Option<(&'static str, bool)>,
        url: &str,
    ) -> (Vec<u8>, String, Vec<String>, Vec<String>, String) {
        let mut config = config(
            &["alpha", "beta"],
            &["a"],
            serde_json::json!({ "seed": 5, "concurrency": { "trials": 1 } }),
        );
        config.endpoint_profiles.get_mut("a").unwrap().urls = vec![url.to_owned()];
        config.capture = Some(crate::capture::run_config::CaptureConfig { raw: Some(false) });
        config.validate().expect("validates");
        // Seven full pipelines, each publishing only KiB-scale journal pages,
        // trial records and playback bundles; the fsync latency of the system
        // tempdir, not any work, is what this sweep pays for.
        let fixture = Fixture::new_scratch(config);
        let sessions = sessions(&[]);
        let tasks = fixture.tasks();
        let plan = fixture.plan(&tasks);
        let (order, _) = trial_keys(&plan).unwrap();
        let key_of = |task: &str| TrialKey {
            repetition: order
                .iter()
                .find(|trial| trial.task_id == task)
                .unwrap()
                .clone(),
            trial_index: 0,
        };
        let mut hooks = EvalRunHooks::default();
        if let Some((task, is_sync)) = fault {
            if is_sync {
                hooks.fail_playback_directory_sync = Some(key_of(task));
            } else {
                hooks.fail_playback_write = Some(key_of(task));
            }
        }
        let run_dir = fixture.run_dir("run");
        let mut svc = services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions,
            hooks,
            policy(),
        );
        svc.driver = DriverSelection::Endpoint;
        svc.capture_playback = capture.unwrap_or(false);
        let outcome = local(run_eval_run(&run_dir, plan, tasks, svc))
            .await
            .expect("suite runs");
        assert!(outcome.complete);
        let results = std::fs::read(run_dir.join("results.jsonl")).unwrap();
        let data =
            crate::runs::reporting::reader::read_run_dir(&run_dir).expect("derive path reads");
        let classifications: Vec<String> = journal_events(&run_dir)
            .iter()
            .filter_map(|event| match event {
                EvalJournalEvent::TrialFinished {
                    key,
                    classification,
                    ..
                } => Some(format!("{key:?} {classification:?}")),
                _ => None,
            })
            .collect();
        let labels: Vec<String> = ["alpha", "beta"]
            .iter()
            .map(|task| {
                let verify = run_dir
                    .join(key_of(task).directory().as_str())
                    .join("verify-0");
                let report: Value = serde_json::from_slice(
                    &std::fs::read(verify.join("verification.json")).unwrap(),
                )
                .unwrap();
                let bundle = verify.join("playback");
                if capture == Some(true) {
                    let is_faulted = fault.is_some_and(|(failed_task, _)| failed_task == *task);
                    assert_eq!(
                        report["playback"],
                        if is_faulted {
                            "publication_failed"
                        } else {
                            "written"
                        }
                    );
                    let is_write_failed =
                        fault.is_some_and(|(failed_task, sync)| failed_task == *task && !sync);
                    if is_write_failed {
                        // Atomic visible publication: a failed optional playback
                        // publication leaves either no `playback/` entry or a
                        // complete reader-valid bundle, never a manifest-less
                        // prefix a later reader or operator must interpret.
                        assert!(
                            !bundle.exists()
                                || aiperf_results::playback::read_bundle(&bundle).is_ok(),
                            "failed playback publication left a partial visible bundle: {:?}",
                            std::fs::read_dir(&bundle)
                                .map(|entries| entries
                                    .filter_map(Result::ok)
                                    .map(|entry| entry.file_name())
                                    .collect::<Vec<_>>())
                                .ok()
                        );
                    } else {
                        // Directory-sync failure can leave complete bytes. The
                        // independent report must still say publication_failed.
                        aiperf_results::playback::read_bundle(&bundle).unwrap();
                    }
                    use std::os::unix::fs::PermissionsExt;
                    if bundle.exists() {
                        assert_eq!(
                            std::fs::metadata(bundle.join("ledger.jsonl"))
                                .unwrap()
                                .permissions()
                                .mode()
                                & 0o777,
                            0o600
                        );
                    }
                } else {
                    assert!(report.get("playback").is_none());
                    assert!(!bundle.exists());
                }
                format!("{task}: {}", report["playback"])
            })
            .collect();
        let comparability = format!(
            "{:?} {:?}",
            data.plan.comparability, data.plan.comparability_key
        );
        (
            results,
            format!("{:?} {:?}", data.profiles, data.journal_complete),
            classifications,
            labels,
            comparability,
        )
    }
    let (url, server) = score_endpoint(None).await;
    let baseline = one(None, None, &url).await;
    let rows: Vec<Value> = baseline
        .0
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(
        rows.iter().find(|row| row["task_id"] == "alpha").unwrap()["reward"],
        1.0
    );
    assert_eq!(
        rows.iter().find(|row| row["task_id"] == "beta").unwrap()["reward"],
        0.0
    );
    for (capture, fault) in [
        (Some(false), None),
        (Some(true), None),
        (Some(true), Some(("alpha", false))),
        (Some(true), Some(("alpha", true))),
        (Some(true), Some(("beta", false))),
        (Some(true), Some(("beta", true))),
    ] {
        let variant = one(capture, fault, &url).await;
        assert_eq!(
            variant.0, baseline.0,
            "results.jsonl bytes {capture:?} {fault:?}"
        );
        assert_eq!(
            variant.1, baseline.1,
            "derived report rows {capture:?} {fault:?}"
        );
        assert_eq!(
            variant.2, baseline.2,
            "journaled classifications {capture:?} {fault:?}"
        );
        assert_eq!(variant.4, baseline.4, "comparability {capture:?} {fault:?}");
    }
    server.abort();
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn native_model_call_limit_retains_selected_score_and_truncated_playback() {
    let (url, server) = score_endpoint(None).await;
    let mut config = config(
        &["alpha", "beta"],
        &["a"],
        serde_json::json!({ "seed": 5, "concurrency": { "trials": 1 } }),
    );
    config.endpoint_profiles.get_mut("a").unwrap().urls = vec![url];
    config.agent.limits.model_calls = Some(1);
    config.validate().expect("validates");
    let fixture = Fixture::new(config);
    let sessions = sessions(&[]);
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let (order, _) = trial_keys(&plan).unwrap();
    let key_of = |task: &str| TrialKey {
        repetition: order
            .iter()
            .find(|trial| trial.task_id == task)
            .unwrap()
            .clone(),
        trial_index: 0,
    };
    let run_dir = fixture.run_dir("run");
    let mut svc = services(
        &FakeContainerState::new(FakeScript::default()),
        &sessions,
        EvalRunHooks::default(),
        policy(),
    );
    svc.driver = DriverSelection::Endpoint;
    svc.capture_playback = true;
    let outcome = local(run_eval_run(&run_dir, plan, tasks, svc))
        .await
        .expect("suite runs");
    assert!(outcome.complete);
    assert_eq!(outcome.counts.scored, 2);
    let events = journal_events(&run_dir);
    for task in ["alpha", "beta"] {
        let key = key_of(task);
        let position_of = |predicate: &dyn Fn(&EvalJournalEvent) -> bool| {
            events
                .iter()
                .position(predicate)
                .unwrap_or_else(|| panic!("{task}: event missing"))
        };
        let started = position_of(
            &|event| matches!(event, EvalJournalEvent::TrialStarted { key: started, .. } if started == &key),
        );
        let document = crate::runs::scheduler::trial_worker::read_trial_document(
            &run_dir.join(key.directory().as_str()),
        )
        .unwrap();
        assert_eq!(
            document.agent.as_ref().unwrap().stop,
            AgentStopReason::Limit {
                limit: aiperf_core::model::agent::limits::AgentLimitKind::ModelCalls
            }
        );
        let verify = run_dir.join(key.directory().as_str()).join("verify-0");
        let report: Value =
            serde_json::from_slice(&std::fs::read(verify.join("verification.json")).unwrap())
                .unwrap();
        assert_eq!(report["playback"], "written");
        let bundle = aiperf_results::playback::read_bundle(&verify.join("playback")).unwrap();
        assert_eq!(bundle.manifest.result_state, "truncated");
        assert_eq!(bundle.manifest.integrity_state, "valid");
        assert!(bundle.manifest.comparability);
        let scores: Vec<_> = bundle
            .events
            .iter()
            .filter_map(|event| match &event.detail {
                aiperf_results::playback::bundle::EventDetail::ScoreSelected(detail) => {
                    detail.score_value
                }
                _ => None,
            })
            .collect();
        assert_eq!(scores, vec![report["reward"].as_f64().unwrap()]);
        assert_eq!(
            bundle
                .events
                .iter()
                .filter(|event| matches!(
                    event.detail,
                    aiperf_results::playback::bundle::EventDetail::VerifierTerminal(_)
                ))
                .count(),
            1
        );
        let digest = document
            .agent
            .and_then(|agent| agent.trajectory)
            .expect("sealed trajectory")
            .sha256;
        let sealed = position_of(
            &|event| matches!(event, EvalJournalEvent::AgentStageSealed { key: sealed, trajectory_sha256 } if sealed == &key && *trajectory_sha256 == digest),
        );
        let finished = position_of(
            &|event| matches!(event, EvalJournalEvent::TrialFinished { key: finished, .. } if finished == &key),
        );
        assert!(
            started < sealed && sealed < finished,
            "{task}: seal lands between start and terminal ({started} < {sealed} < {finished})"
        );
    }
    server.abort();
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn native_playback_regrade_preserves_original_bundle_and_score() {
    let (url, server) = score_endpoint(None).await;
    let mut config = config(
        &["alpha", "beta"],
        &["a"],
        serde_json::json!({ "seed": 5, "concurrency": { "trials": 1 } }),
    );
    config.endpoint_profiles.get_mut("a").unwrap().urls = vec![url];
    config.agent.limits.model_calls = Some(1);
    config.validate().expect("validates");
    let fixture = Fixture::new(config);
    let sessions = sessions(&[]);
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let (order, _) = trial_keys(&plan).unwrap();
    let key_of = |task: &str| TrialKey {
        repetition: order
            .iter()
            .find(|trial| trial.task_id == task)
            .unwrap()
            .clone(),
        trial_index: 0,
    };
    let run_dir = fixture.run_dir("run");
    let mut svc = services(
        &FakeContainerState::new(FakeScript::default()),
        &sessions,
        EvalRunHooks::default(),
        policy(),
    );
    svc.driver = DriverSelection::Endpoint;
    svc.capture_playback = true;
    let outcome = local(run_eval_run(&run_dir, plan, tasks, svc))
        .await
        .expect("suite runs");
    assert!(outcome.complete);
    assert_eq!(outcome.counts.scored, 2);
    let events = journal_events(&run_dir);
    for task in ["alpha", "beta"] {
        let key = key_of(task);
        let position_of = |predicate: &dyn Fn(&EvalJournalEvent) -> bool| {
            events
                .iter()
                .position(predicate)
                .unwrap_or_else(|| panic!("{task}: event missing"))
        };
        let started = position_of(
            &|event| matches!(event, EvalJournalEvent::TrialStarted { key: started, .. } if started == &key),
        );
        let document = crate::runs::scheduler::trial_worker::read_trial_document(
            &run_dir.join(key.directory().as_str()),
        )
        .unwrap();
        assert_eq!(
            document.agent.as_ref().unwrap().stop,
            AgentStopReason::Limit {
                limit: aiperf_core::model::agent::limits::AgentLimitKind::ModelCalls
            }
        );
        let verify = run_dir.join(key.directory().as_str()).join("verify-0");
        let report: Value =
            serde_json::from_slice(&std::fs::read(verify.join("verification.json")).unwrap())
                .unwrap();
        assert_eq!(report["playback"], "written");
        let bundle = aiperf_results::playback::read_bundle(&verify.join("playback")).unwrap();
        assert_eq!(bundle.manifest.result_state, "truncated");
        assert_eq!(bundle.manifest.integrity_state, "valid");
        assert!(bundle.manifest.comparability);
        let scores: Vec<_> = bundle
            .events
            .iter()
            .filter_map(|event| match &event.detail {
                aiperf_results::playback::bundle::EventDetail::ScoreSelected(detail) => {
                    detail.score_value
                }
                _ => None,
            })
            .collect();
        assert_eq!(scores, vec![report["reward"].as_f64().unwrap()]);
        assert_eq!(
            bundle
                .events
                .iter()
                .filter(|event| matches!(
                    event.detail,
                    aiperf_results::playback::bundle::EventDetail::VerifierTerminal(_)
                ))
                .count(),
            1
        );
        let digest = document
            .agent
            .and_then(|agent| agent.trajectory)
            .expect("sealed trajectory")
            .sha256;
        let sealed = position_of(
            &|event| matches!(event, EvalJournalEvent::AgentStageSealed { key: sealed, trajectory_sha256 } if sealed == &key && *trajectory_sha256 == digest),
        );
        let finished = position_of(
            &|event| matches!(event, EvalJournalEvent::TrialFinished { key: finished, .. } if finished == &key),
        );
        assert!(
            started < sealed && sealed < finished,
            "{task}: seal lands between start and terminal ({started} < {sealed} < {finished})"
        );
    }
    let original_journal = std::fs::read(run_dir.join("journal.jsonl")).unwrap();
    let original_bundles: Vec<_> = order
        .iter()
        .flat_map(|trial| {
            let key = TrialKey {
                repetition: trial.clone(),
                trial_index: 0,
            };
            let directory = run_dir
                .join(key.directory().as_str())
                .join("verify-0/playback");
            ["ledger.jsonl", "artifacts.json", "manifest.json"].map(|name| {
                let path = directory.join(name);
                let bytes = std::fs::read(&path).unwrap();
                (path, bytes)
            })
        })
        .collect();
    let regrade_state = FakeContainerState::new(FakeScript::default());
    let mut svc = services(&regrade_state, &sessions, EvalRunHooks::default(), policy());
    svc.driver = DriverSelection::Endpoint;
    svc.capture_playback = true;
    let regraded = tokio::time::timeout(
        PHASE_WATCHDOG,
        local(regrade_eval_run(
            &RunDirLock::acquire(&run_dir).unwrap(),
            fixture.tasks(),
            svc,
        )),
    )
    .await
    .unwrap()
    .expect("verify-only regrade");
    assert_eq!(regraded.generation, 1);
    assert_eq!(regraded.results_sha256, outcome.results_sha256);
    assert_eq!(regraded.counts.scored, outcome.counts.scored);
    assert_eq!(regraded.counts.passed, outcome.counts.passed);
    assert_eq!(
        std::fs::read(run_dir.join("journal.jsonl")).unwrap(),
        original_journal
    );
    for (path, bytes) in original_bundles {
        assert_eq!(
            std::fs::read(&path).unwrap(),
            bytes,
            "original bundle {}",
            path.display()
        );
    }
    for trial in &order {
        let key = TrialKey {
            repetition: trial.clone(),
            trial_index: 0,
        };
        let directory = run_dir.join(key.directory().as_str()).join("verify-1");
        let report: Value =
            serde_json::from_slice(&std::fs::read(directory.join("verification.json")).unwrap())
                .unwrap();
        assert_eq!(report["playback"], "capture_unavailable");
        assert!(!directory.join("playback").exists());
    }
    let log = regrade_state.log();
    assert!(
        !log.iter().any(|entry| entry.starts_with("agent:")),
        "{log:?}"
    );
    assert_eq!(regrade_state.live_containers(), 0);
    server.abort();
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn native_playback_resume_preserves_original_bundle_without_rerunning_agent() {
    let (url, server) = score_endpoint(None).await;
    let mut config = config(
        &["alpha"],
        &["a"],
        serde_json::json!({ "seed": 5, "concurrency": { "trials": 1 } }),
    );
    config.endpoint_profiles.get_mut("a").unwrap().urls = vec![url];
    config.agent.limits.model_calls = Some(1);
    config.validate().expect("validates");
    let fixture = Fixture::new(config);
    let sessions = sessions(&[]);
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let (order, _) = trial_keys(&plan).unwrap();
    let key_of = |task: &str| TrialKey {
        repetition: order
            .iter()
            .find(|trial| trial.task_id == task)
            .unwrap()
            .clone(),
        trial_index: 0,
    };
    let run_dir = fixture.run_dir("run");
    let mut svc = services(
        &FakeContainerState::new(FakeScript::default()),
        &sessions,
        EvalRunHooks::default(),
        policy(),
    );
    svc.driver = DriverSelection::Endpoint;
    svc.capture_playback = true;
    svc.hooks.crash_before_finished = Some(key_of("alpha"));
    let crashed = local(run_eval_run(&run_dir, plan, tasks, svc)).await;
    assert!(matches!(crashed, Err(EvalRunError::InjectedCrash)));
    let events = journal_events(&run_dir);
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, EvalJournalEvent::TrialFinished { .. }))
    );
    let original_journal = std::fs::read(run_dir.join("journal.jsonl")).unwrap();
    let original_bundles: Vec<_> = order
        .iter()
        .flat_map(|trial| {
            let key = TrialKey {
                repetition: trial.clone(),
                trial_index: 0,
            };
            let directory = run_dir
                .join(key.directory().as_str())
                .join("verify-0/playback");
            ["ledger.jsonl", "artifacts.json", "manifest.json"].map(|name| {
                let path = directory.join(name);
                let bytes = std::fs::read(&path).unwrap();
                (path, bytes)
            })
        })
        .collect();
    let resume_state = FakeContainerState::new(FakeScript::default());
    let mut svc = services(&resume_state, &sessions, EvalRunHooks::default(), policy());
    svc.driver = DriverSelection::Endpoint;
    svc.capture_playback = true;
    let resumed = tokio::time::timeout(
        PHASE_WATCHDOG,
        local(resume_eval_run(
            &RunDirLock::acquire(&run_dir).unwrap(),
            fixture.tasks(),
            svc,
        )),
    )
    .await
    .unwrap()
    .expect("verify-only resume");
    assert_eq!(resumed.generation, 0);
    assert!(resumed.complete);

    assert_eq!(resumed.counts.scored, 1);
    assert_eq!(resumed.counts.passed, 1);
    assert!(
        std::fs::read(run_dir.join("journal.jsonl"))
            .unwrap()
            .starts_with(&original_journal)
    );
    assert_eq!(
        journal_events(&run_dir)
            .iter()
            .filter(|event| matches!(event, EvalJournalEvent::AgentStageSealed { .. }))
            .count(),
        1
    );
    for (path, bytes) in original_bundles {
        assert_eq!(
            std::fs::read(&path).unwrap(),
            bytes,
            "original bundle {}",
            path.display()
        );
    }
    for trial in &order {
        let key = TrialKey {
            repetition: trial.clone(),
            trial_index: 0,
        };
        let directory = run_dir.join(key.directory().as_str()).join("verify-1");
        let report: Value =
            serde_json::from_slice(&std::fs::read(directory.join("verification.json")).unwrap())
                .unwrap();
        assert_eq!(report["playback"], "capture_unavailable");
        let original: Value = serde_json::from_slice(
            &std::fs::read(
                run_dir
                    .join(key.directory().as_str())
                    .join("verify-0/verification.json"),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(report["reward"], original["reward"]);
        assert!(!directory.join("playback").exists());
    }
    let log = resume_state.log();
    assert!(
        !log.iter().any(|entry| entry.starts_with("agent:")),
        "{log:?}"
    );
    assert_eq!(resume_state.live_containers(), 0);
    server.abort();
}

#[cfg(unix)]
fn assert_native_playback_commands(binary: &Path, root: &Path, bundle_id: &str, event_count: u64) {
    let verify = std::process::Command::new(binary)
        .args(["playback", "verify", "--input"])
        .arg(root)
        .output()
        .expect("run aiperf playback verify");
    assert!(
        verify.status.success(),
        "verify failed: {}",
        String::from_utf8_lossy(&verify.stderr)
    );
    let verify_stdout = String::from_utf8_lossy(&verify.stdout);
    assert!(verify_stdout.contains(bundle_id));

    let inspect = std::process::Command::new(binary)
        .args(["playback", "inspect", "--input"])
        .arg(root)
        .output()
        .expect("run aiperf playback inspect");
    assert!(
        inspect.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    let json: serde_json::Value =
        serde_json::from_slice(&inspect.stdout).expect("inspect must emit valid canonical JSON");
    assert_eq!(json["summary"]["bundle_id"], bundle_id);
    assert_eq!(json["summary"]["event_count"], event_count);

    let inspect_again = std::process::Command::new(binary)
        .args(["playback", "inspect", "--input"])
        .arg(root)
        .output()
        .expect("inspect the same native bundle again");
    assert!(inspect_again.status.success());
    assert_eq!(inspect.stdout, inspect_again.stdout);
    let output_path = root.parent().unwrap().join(format!(
        "{}-review.html",
        root.file_name().unwrap().to_string_lossy()
    ));
    let build = std::process::Command::new(binary)
        .args(["playback", "build", "--input"])
        .arg(root)
        .arg("--output")
        .arg(&output_path)
        .output()
        .expect("run aiperf playback build");
    assert!(
        build.status.success(),
        "build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    let html = std::fs::read_to_string(&output_path).expect("build must write the output file");
    assert!(html.starts_with("<!doctype html>"));
    assert!(html.contains(bundle_id));
    std::fs::remove_file(&output_path).ok();

    // Rendering twice from the same bundle must be byte-identical.
    let build_again = std::process::Command::new(binary)
        .args(["playback", "build", "--input"])
        .arg(root)
        .arg("--output")
        .arg(&output_path)
        .output()
        .expect("run aiperf playback build a second time");
    assert!(build_again.status.success());
    let html_again = std::fs::read_to_string(&output_path).unwrap();
    assert_eq!(
        html, html_again,
        "rendering must be deterministic across runs"
    );
    std::fs::remove_file(&output_path).ok();
    println!(
        "native_playback_cli {}",
        serde_json::json!({
            "bundle_id": bundle_id,
            "verify_exit": verify.status.code(),
            "verify_stdout": verify_stdout,
            "inspect_exit": inspect.status.code(),
            "inspect_stdout": String::from_utf8_lossy(&inspect.stdout),
            "inspect_again_exit": inspect_again.status.code(),
            "build_exit": build.status.code(),
            "build_stdout": String::from_utf8_lossy(&build.stdout),
            "build_again_exit": build_again.status.code(),
            "html_sha256": format!("{:x}", <sha2::Sha256 as sha2::Digest>::digest(html.as_bytes())),
        })
    );
}

#[cfg(unix)]
fn assert_native_playback_corruption_refused(binary: &Path, root: &Path) {
    let ledger_path = root.join("ledger.jsonl");
    let mut bytes = std::fs::read(&ledger_path).unwrap();
    let flip_index = bytes.len() / 2;
    bytes[flip_index] ^= 0xFF;
    std::fs::write(&ledger_path, &bytes).unwrap();

    let verify = std::process::Command::new(binary)
        .args(["playback", "verify", "--input"])
        .arg(root)
        .output()
        .expect("run aiperf playback verify");
    assert!(
        !verify.status.success(),
        "verify must fail on a corrupted ledger"
    );

    let output_path = root.parent().unwrap().join(format!(
        "{}-corrupted.html",
        root.file_name().unwrap().to_string_lossy()
    ));
    let build = std::process::Command::new(binary)
        .args(["playback", "build", "--input"])
        .arg(root)
        .arg("--output")
        .arg(&output_path)
        .output()
        .expect("run aiperf playback build");
    assert!(
        !build.status.success(),
        "build must fail on a corrupted ledger rather than render a partial page"
    );
    assert!(
        !output_path.exists(),
        "a failed build must not leave a partial output file"
    );
    println!(
        "native_playback_cli_corruption {}",
        serde_json::json!({
            "verify_exit": verify.status.code(),
            "verify_stderr": String::from_utf8_lossy(&verify.stderr),
            "build_exit": build.status.code(),
            "build_stderr": String::from_utf8_lossy(&build.stderr),
            "partial_html": output_path.exists(),
        })
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
#[ignore = "requires an explicitly built current native CLI via AIPERF_NATIVE_PLAYBACK_CLI"]
async fn native_attempt_bundles_round_trip_through_current_native_cli() {
    let binary = PathBuf::from(
        std::env::var_os("AIPERF_NATIVE_PLAYBACK_CLI")
            .expect("explicit current native CLI executable"),
    );
    assert!(binary.is_file(), "native CLI executable must exist");
    for raw in [false, true] {
        let gate = SubmitGate::new();
        let (url, mut server) = score_endpoint(Some(gate.clone())).await;
        let fixture = record_fixture(&url, raw);
        let tasks = fixture.tasks();
        let plan = fixture.plan(&tasks);
        let (order, _) = trial_keys(&plan).unwrap();
        let run_dir = fixture.run_dir("run");
        let path = fixture.root.path().join("native-completions.jsonl");
        let state = FakeContainerState::new(FakeScript::default());
        let svc = native_services(&state, EvalNodeRecordArtifact::open(&path).unwrap());
        let mut run = Box::pin(local(run_eval_run(&run_dir, plan, tasks, svc)));
        tokio::time::timeout(PHASE_WATCHDOG, async {
            tokio::select! {
                result = &mut run => panic!("suite ended before gated submissions: {}", result.is_ok()),
                failure = &mut server => panic!("score endpoint failed before gated submissions: {failure:?}"),
                _ = gate.wait_for(2) => {},
            }
            loop {
                let rows = complete_rows(&path);
                if rows.len() == 2 {
                    assert_eq!(rows.iter().map(|row| row["metadata"]["x_correlation_id"].as_str().unwrap()).collect::<BTreeSet<_>>().len(), 2);
                    break;
                }
                tokio::select! {
                    failure = &mut server => panic!("score endpoint failed while streaming first completions: {failure:?}"),
                    () = tokio::task::yield_now() => {},
                }
            }
        }).await.unwrap_or_else(|_| {
            panic!(
                "timed out awaiting gated submissions: {}",
                phase_diagnostics("first completed requests", raw, &gate, &path, &run_dir, &state)
            )
        });
        assert!(
            !journal_events(&run_dir)
                .iter()
                .any(|event| matches!(event, EvalJournalEvent::TrialFinished { .. }))
        );
        // The shell presets' submit double-confirm means each trial submits
        // twice (the confirmation answer is itself a submit-shaped request):
        // release both held submissions and the two each trial still owes.
        gate.release(4);
        let outcome = tokio::time::timeout(PHASE_WATCHDOG, async {
            tokio::select! {
                result = &mut run => result,
                failure = &mut server => panic!("score endpoint failed while awaiting suite completion: {failure:?}"),
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "timed out awaiting suite completion: {}",
                phase_diagnostics("suite completion after release(4)", raw, &gate, &path, &run_dir, &state)
            )
        })
        .unwrap();
        assert!(outcome.complete);
        assert_eq!(outcome.counts.scored, 2);
        assert_eq!(outcome.counts.passed, 1);
        for trial in &order {
            let key = TrialKey {
                repetition: trial.clone(),
                trial_index: 0,
            };
            let verify = run_dir.join(key.directory().as_str()).join("verify-0");
            let report: Value =
                serde_json::from_slice(&std::fs::read(verify.join("verification.json")).unwrap())
                    .unwrap();

            assert_eq!(report["playback"], "written");
            let bundle = aiperf_results::playback::read_bundle(&verify.join("playback")).unwrap();
            assert_eq!(bundle.manifest.source_kind, "native_agent");
            assert_eq!(bundle.manifest.result_state, "completed");
            assert_eq!(bundle.manifest.integrity_state, "valid");
            assert!(bundle.manifest.comparability);
            use aiperf_results::playback::bundle::EventDetail;
            assert_eq!(
                bundle
                    .events
                    .iter()
                    .filter(|event| matches!(event.detail, EventDetail::VerifierTerminal(_)))
                    .count(),
                1
            );
            let scores: Vec<_> = bundle
                .events
                .iter()
                .filter_map(|event| match &event.detail {
                    EventDetail::ScoreSelected(detail) => detail.score_value,
                    _ => None,
                })
                .collect();
            assert_eq!(scores, vec![report["reward"].as_f64().unwrap()]);
            let tool_statuses: Vec<_> = bundle
                .events
                .iter()
                .filter_map(|event| match &event.detail {
                    EventDetail::ToolTerminal(detail) => Some(detail.status_class.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(
                tool_statuses
                    .iter()
                    .filter(|status| **status == "confirmation_answered")
                    .count(),
                1
            );
            assert!(tool_statuses.contains(&"exited_success"));
            assert!(
                !bundle
                    .events
                    .iter()
                    .any(|event| matches!(event.detail, EventDetail::ToolStarted(_)))
            );
            let html = aiperf_results::playback::render_html(
                &aiperf_results::playback::build_view(&bundle),
            );
            assert!(!String::from_utf8(html).unwrap().contains("answer.txt"));
            let root = verify.join("playback");
            assert_native_playback_commands(
                &binary,
                &root,
                &bundle.manifest.bundle_id,
                bundle.events.len() as u64,
            );
            assert_native_playback_corruption_refused(&binary, &root);
        }
        let rows = complete_rows(&path);
        // Two trials x three completed requests (bash, submit, submit
        // confirmation).
        assert_eq!(rows.len(), 6);
        assert!(
            rows.iter()
                .all(|row| row.get("trace_data").is_none() && row.get("payload").is_none())
        );
        assert!(
            !std::fs::read_to_string(&path)
                .unwrap()
                .contains("answer.txt")
        );
        assert_eq!(
            by_request(rows),
            by_request(trial_record_rows(&run_dir, &order))
        );
        assert_eq!(state.live_containers(), 0);
        server.abort();
    }
}
