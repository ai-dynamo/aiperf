// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dataset aggregate publication using the real lock, journal, and verifier DTOs.

use super::*;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_eval::model::wire::dataset::{
    AcquiredDatasetMember, DatasetLockV2, DatasetMetric, DatasetProvenance, DatasetRelease,
    DatasetReleaseMember, DatasetTaskSource,
};
use aiperf_eval::model::wire::journal::{EvalJournalEvent, JOURNAL_SCHEMA};
use aiperf_eval::model::wire::trial::identity::RepetitionKey;
use aiperf_eval::model::wire::trial::identity::RunRelativePath;
use aiperf_eval::model::wire::trial::identity::TrialKey;
use aiperf_eval::model::wire::trial::record::classification::classify_execution;
use aiperf_eval::model::wire::trial::record::{PatchApply, VerifyRecord};
use aiperf_eval::runs::journal::EvalJournalRecord;
use aiperf_eval::runs::scheduler::plan::{EvalRunPlanDocument, PlannedTask};
use aiperf_eval::runs::scheduler::trial_worker::VerificationDocument;

fn fixture(metrics: Vec<DatasetMetric>) -> (tempfile::TempDir, EvalRunPlanDocument) {
    let directory = tempfile::tempdir().unwrap();
    let release = DatasetRelease::new(
        "synthetic".into(),
        "1.0".into(),
        DatasetProvenance::Hub {
            service: "https://registry.example.invalid".into(),
        },
        vec![DatasetReleaseMember {
            ordinal: 0,
            name: "task".into(),
            root_filter_name: None,
            source: DatasetTaskSource::Git {
                url: "https://example.invalid/tasks.git".into(),
                commit: "a".repeat(40),
                path: "task".into(),
            },
        }],
        Vec::new(),
        metrics,
    )
    .unwrap();
    let acquired = AcquiredDatasetMember {
        ordinal: 0,
        name: "task".into(),
        harbor_sha256: "b".repeat(64),
        source_digest: ArtifactDigest::from_bytes(b"source"),
        normalized_package_digest: ArtifactDigest::from_bytes(b"normalized"),
    };
    let planned = PlannedTask {
        name: acquired.name.clone(),
        ordinal: 0,
        harbor_sha256: acquired.harbor_sha256.clone(),
        source_digest: acquired.source_digest.as_str().into(),
        normalized_package_digest: acquired.normalized_package_digest.as_str().into(),
    };
    let selection = release.select_ordinals(&[0], None).unwrap();
    let lock = DatasetLockV2::new(release, selection, vec![acquired]).unwrap();
    std::fs::write(
        directory.path().join("dataset.lock.json"),
        lock.to_json_bytes().unwrap(),
    )
    .unwrap();
    let plan: EvalRunPlanDocument = serde_json::from_value(json!({
        "schema": "aiperf.eval/1", "kind": "scheduled",
        "config": {
            "schema": "aiperf.eval/1", "dataset": {"kind": "harbor", "lock": directory.path().join("dataset.lock.json"), "max_source_bytes": 1048576, "max_source_entries": 100, "tasks": ["task"]},
            "endpoint_profiles": {"p": {"urls": ["http://127.0.0.1:1/v1"], "model": "mock", "streaming": true}},
            "agent": {"kind": "native", "preset": "echo", "limits": {"model_calls": 1}},
            "run": {"repetitions": 3}
        },
        "lock_sha256": lock.digest_sha256(), "selection_sha256": lock.selection().digest_sha256(),
        "tasks": [planned], "agent_definition_digest": "c".repeat(64), "aiperf": "test",
        "comparability_key": "d".repeat(64), "report_hash_key": "00".repeat(32)
    })).unwrap();
    std::fs::write(
        directory.path().join("plan.json"),
        serde_json::to_vec(&plan).unwrap(),
    )
    .unwrap();
    (directory, plan)
}

fn terminal(
    directory: &Path,
    repetition: u32,
    generation: u32,
    reward: Option<f64>,
) -> EvalJournalEvent {
    let key = TrialKey {
        repetition: RepetitionKey {
            endpoint_profile_id: "p".into(),
            task_id: "task".into(),
            repetition_index: repetition,
        },
        trial_index: 0,
    };
    let verification = match reward {
        Some(reward) => VerifyRecord::Verified {
            metrics: BTreeMap::from([("reward".into(), reward)]),
            exit_status: 0,
            apply: PatchApply::Empty,
            reward_digest: ArtifactDigest::from_bytes(b"reward").as_str().into(),
            is_reward_json: true,
        },
        None => VerifyRecord::NoReward {
            cause: aiperf_eval::model::wire::trial::record::NoRewardCause::RewardAbsent,
            exit_status: Some(0),
        },
    };
    let record = RunRelativePath::new(format!(
        "{}/verify-{generation}/verification.json",
        key.directory().as_str()
    ))
    .unwrap();
    let path = directory.join(record.as_str());
    let verify_dir = path.parent().unwrap();
    std::fs::create_dir_all(verify_dir).unwrap();
    let report = reward.map(|_| {
        aiperf_engine::kernel::agent::trajectory::seal_single_blob_store(
            verify_dir,
            &serde_json::to_vec(&verification).unwrap(),
        )
        .unwrap()
    });
    let (classification, reward) = classify_execution(None, &verification, report);
    let document = VerificationDocument {
        program: None,
        agent_failure: None,
        playback: None,
        verification_authority: None,
        schema: aiperf_eval::model::core::TRIAL_SCHEMA,
        key: &key,
        generation,
        verification: &verification,
        report,
        classification,
        reward,
        sandbox: json!({}),
        teardown_errors: &[],
        artifacts: Vec::new(),
        artifact_transfer: None,
        provision_diagnostic: None,
    };
    std::fs::write(path, serde_json::to_vec(&document).unwrap()).unwrap();
    EvalJournalEvent::TrialFinished {
        key,
        classification,
        reward,
        record,
        trajectory_sha256: None,
        stop: None,
        frozen_patch: false,
        session_retire_errors: 0,
    }
}

fn journal(
    directory: &Path,
    plan: &EvalRunPlanDocument,
    generation: u32,
    terminals: Vec<EvalJournalEvent>,
) {
    let events = std::iter::once(EvalJournalEvent::Opened {
        schema: JOURNAL_SCHEMA.into(),
        generation,
        plan_digest: plan.digest().unwrap(),
        comparability_key: plan.comparability_key.clone(),
        aiperf: "test".into(),
    })
    .chain(terminals)
    .chain(std::iter::once(EvalJournalEvent::Closed { complete: true }));
    let bytes = events
        .enumerate()
        .flat_map(|(seq, event)| {
            let mut bytes = serde_json::to_vec(&EvalJournalRecord {
                seq: seq as u64,
                at_ns: 0,
                event,
            })
            .unwrap();
            bytes.push(b'\n');
            bytes
        })
        .collect::<Vec<_>>();
    let name = if generation == 0 {
        "journal.jsonl".into()
    } else {
        format!("journal.{generation}.jsonl")
    };
    std::fs::write(directory.join(name), bytes).unwrap();
}

fn last_record_start(bytes: &[u8]) -> usize {
    bytes[..bytes.len() - 1]
        .iter()
        .rposition(|byte| *byte == b'\n')
        .unwrap()
        + 1
}

fn tear_last_record(bytes: &mut Vec<u8>) {
    let start = last_record_start(bytes);
    bytes.truncate(start + (bytes.len() - start) / 2);
}

fn aggregate(directory: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(directory.join("dataset-metrics.json")).unwrap()).unwrap()
}

#[test]
fn default_mean_publishes_raw_rewards_and_regenerates_selected_generations() {
    let (directory, plan) = fixture(Vec::new());
    let terminals = [Some(0.0), Some(1.0), None]
        .into_iter()
        .enumerate()
        .map(|(repetition, reward)| {
            terminal(
                directory.path(),
                u32::try_from(repetition).unwrap(),
                0,
                reward,
            )
        })
        .collect();
    journal(directory.path(), &plan, 0, terminals);
    write(directory.path()).unwrap();
    let first = aggregate(directory.path());
    assert_eq!(first["metrics_complete"], true);
    assert_eq!(first["lock_sha256"], plan.lock_sha256);
    assert_eq!(first["plan_sha256"], plan.digest().unwrap());
    assert_eq!(first["planned_trials_per_profile"], 3);
    assert_eq!(first["observed_trials_by_profile"]["p"], 3);
    assert_eq!(first["profiles"]["p"][0]["type"], "mean");
    assert_eq!(first["profiles"]["p"][0]["values"]["mean"], 1.0 / 3.0);

    let replacement = terminal(directory.path(), 0, 1, Some(1.0));
    journal(directory.path(), &plan, 1, vec![replacement]);
    write(directory.path()).unwrap();
    let second = aggregate(directory.path());
    assert_eq!(second["profiles"]["p"][0]["values"]["mean"], 2.0 / 3.0);
    assert_eq!(
        second["observed_trials_by_profile"]["p"], 3,
        "regrade replaces rather than duplicates a trial"
    );
    assert_ne!(first["journal_sha256"], second["journal_sha256"]);
    write(directory.path()).unwrap();
    assert_eq!(
        second,
        aggregate(directory.path()),
        "regeneration is deterministic and needs no agent"
    );

    let path = directory
        .path()
        .join("trials/p/task/rep-0/trial-0/verify-1/verification.json");
    let mut corrupted: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    corrupted["verification"]["metrics"]["reward"] = json!(0.0);
    std::fs::write(path, serde_json::to_vec(&corrupted).unwrap()).unwrap();
    assert!(write(directory.path()).is_err());
    assert!(
        !directory.path().join("dataset-metrics.json").exists(),
        "a stale successful mean must not survive invalid evidence"
    );
}

#[test]
fn torn_journal_tail_preserves_mean_but_marks_metrics_incomplete() {
    let (directory, plan) = fixture(Vec::new());
    let finished = terminal(directory.path(), 0, 0, Some(1.0));
    journal(directory.path(), &plan, 0, vec![finished]);
    write(directory.path()).unwrap();
    let clean = aggregate(directory.path());
    assert_eq!(clean["metrics_complete"], true);

    let journal_path = directory.path().join("journal.jsonl");
    let mut torn = std::fs::read(&journal_path).unwrap();
    tear_last_record(&mut torn);
    std::fs::write(&journal_path, &torn).unwrap();

    write(directory.path()).unwrap();
    let document = aggregate(directory.path());
    assert_eq!(document["metrics_complete"], false);
    assert_eq!(document["observed_trials_by_profile"]["p"], 1);
    assert_eq!(document["profiles"]["p"][0]["values"]["mean"], 1.0);
    assert_ne!(
        document["journal_sha256"], clean["journal_sha256"],
        "the digest binds the validated prefix, including loss of the torn Closed record"
    );
    assert_eq!(std::fs::read(&journal_path).unwrap(), torn);

    let verification_path = directory
        .path()
        .join("trials/p/task/rep-0/trial-0/verify-0/verification.json");
    let mut corrupted: Value =
        serde_json::from_slice(&std::fs::read(&verification_path).unwrap()).unwrap();
    corrupted["verification"]["metrics"]["reward"] = json!(0.0);
    std::fs::write(verification_path, serde_json::to_vec(&corrupted).unwrap()).unwrap();
    assert!(write(directory.path()).is_err());
    assert!(
        !directory.path().join("dataset-metrics.json").exists(),
        "torn-tail tolerance must not retain an aggregate over unsealed rewards"
    );
}

#[test]
fn torn_tail_record_bound_is_enforced() {
    let (directory, plan) = fixture(Vec::new());
    let finished = terminal(directory.path(), 0, 0, Some(1.0));
    journal(directory.path(), &plan, 0, vec![finished]);
    write(directory.path()).unwrap();
    let clean = aggregate(directory.path());

    let journal_path = directory.path().join("journal.jsonl");
    let mut torn = std::fs::read(&journal_path).unwrap();
    torn.resize(
        torn.len() + aiperf_eval::runs::journal::MAX_RECORD_BYTES,
        b'x',
    );
    std::fs::write(&journal_path, &torn).unwrap();
    write(directory.path()).unwrap();
    let at_bound = aggregate(directory.path());
    assert_eq!(at_bound["metrics_complete"], false);
    assert_eq!(at_bound["profiles"]["p"][0]["values"]["mean"], 1.0);
    assert_eq!(
        at_bound["journal_sha256"], clean["journal_sha256"],
        "an untorn Closed record remains in the validated prefix"
    );

    torn.push(b'x');
    std::fs::write(&journal_path, &torn).unwrap();
    assert!(write(directory.path()).is_err());
    assert!(!directory.path().join("dataset-metrics.json").exists());
    assert_eq!(std::fs::read(&journal_path).unwrap(), torn);
}

#[test]
fn only_the_latest_generation_may_have_a_torn_tail() {
    let (directory, plan) = fixture(Vec::new());
    for (generation, reward) in [(0, 0.0), (1, 1.0)] {
        let finished = terminal(directory.path(), 0, generation, Some(reward));
        journal(directory.path(), &plan, generation, vec![finished]);
    }
    write(directory.path()).unwrap();
    let clean = aggregate(directory.path());
    assert_eq!(clean["metrics_complete"], true);

    let older_path = directory.path().join("journal.jsonl");
    let intact_older = std::fs::read(&older_path).unwrap();
    let mut torn_older = intact_older.clone();
    tear_last_record(&mut torn_older);
    std::fs::write(&older_path, &torn_older).unwrap();
    assert!(write(directory.path()).is_err());
    assert!(!directory.path().join("dataset-metrics.json").exists());
    assert_eq!(std::fs::read(&older_path).unwrap(), torn_older);

    let mut unclosed_older = intact_older.clone();
    let closed_start = last_record_start(&unclosed_older);
    unclosed_older.truncate(closed_start);
    std::fs::write(&older_path, &unclosed_older).unwrap();
    assert!(write(directory.path()).is_err());
    assert!(!directory.path().join("dataset-metrics.json").exists());
    assert_eq!(std::fs::read(&older_path).unwrap(), unclosed_older);

    std::fs::write(&older_path, &intact_older).unwrap();
    let latest_path = directory.path().join("journal.1.jsonl");
    let mut torn_latest = std::fs::read(&latest_path).unwrap();
    tear_last_record(&mut torn_latest);
    std::fs::write(&latest_path, &torn_latest).unwrap();
    write(directory.path()).unwrap();
    let document = aggregate(directory.path());
    assert_eq!(document["metrics_complete"], false);
    assert_eq!(document["observed_trials_by_profile"]["p"], 1);
    assert_eq!(document["profiles"]["p"][0]["values"]["mean"], 1.0);
    assert_ne!(document["journal_sha256"], clean["journal_sha256"]);
    assert_eq!(std::fs::read(&older_path).unwrap(), intact_older);
    assert_eq!(std::fs::read(&latest_path).unwrap(), torn_latest);
}

#[test]
fn torn_finished_record_does_not_select_orphaned_verification() {
    let (directory, plan) = fixture(Vec::new());
    for (generation, reward) in [(0, 0.0), (1, 1.0)] {
        let finished = terminal(directory.path(), 0, generation, Some(reward));
        journal(directory.path(), &plan, generation, vec![finished]);
    }
    write(directory.path()).unwrap();
    let clean = aggregate(directory.path());
    assert_eq!(clean["profiles"]["p"][0]["values"]["mean"], 1.0);

    let latest_path = directory.path().join("journal.1.jsonl");
    let mut torn = std::fs::read(&latest_path).unwrap();
    let closed_start = last_record_start(&torn);
    torn.truncate(closed_start);
    tear_last_record(&mut torn);
    std::fs::write(&latest_path, &torn).unwrap();
    assert!(
        directory
            .path()
            .join("trials/p/task/rep-0/trial-0/verify-1/verification.json")
            .exists(),
        "the newer verification remains on disk without a complete journal record"
    );

    write(directory.path()).unwrap();
    let document = aggregate(directory.path());
    assert_eq!(document["metrics_complete"], false);
    assert_eq!(document["observed_trials_by_profile"]["p"], 1);
    assert_eq!(document["profiles"]["p"][0]["values"]["mean"], 0.0);
    assert_ne!(document["journal_sha256"], clean["journal_sha256"]);
    assert_eq!(std::fs::read(&latest_path).unwrap(), torn);
}

#[test]
fn missing_middle_journal_invalidates_mean_without_hiding_newer_evidence() {
    let (directory, plan) = fixture(Vec::new());
    for (generation, reward) in [(0, 0.0), (1, 0.0), (2, 1.0)] {
        let finished = terminal(directory.path(), 0, generation, Some(reward));
        journal(directory.path(), &plan, generation, vec![finished]);
    }
    write(directory.path()).unwrap();
    assert_eq!(
        aggregate(directory.path())["profiles"]["p"][0]["values"]["mean"],
        1.0
    );
    let newest = std::fs::read(directory.path().join("journal.2.jsonl")).unwrap();
    std::fs::remove_file(directory.path().join("journal.1.jsonl")).unwrap();
    assert!(write(directory.path()).is_err());
    assert!(!directory.path().join("dataset-metrics.json").exists());
    assert_eq!(
        std::fs::read(directory.path().join("journal.2.jsonl")).unwrap(),
        newest
    );
}

#[test]
fn finished_null_is_zero_but_nonempty_reducer_failure_is_fatal() {
    let (directory, plan) = fixture(Vec::new());
    let finished = terminal(directory.path(), 0, 0, None);
    journal(directory.path(), &plan, 0, vec![finished]);
    write(directory.path()).unwrap();
    let document = aggregate(directory.path());
    assert_eq!(document["metrics_complete"], true);
    assert_eq!(document["observed_trials_by_profile"]["p"], 1);
    assert_eq!(document["profiles"]["p"][0]["values"]["mean"], 0.0);

    let (directory, plan) = fixture(vec![DatasetMetric {
        name: "sum".into(),
        kwargs: BTreeMap::new(),
    }]);
    let terminals = (0..2)
        .map(|repetition| terminal(directory.path(), repetition, 0, Some(f64::MAX)))
        .collect();
    journal(directory.path(), &plan, 0, terminals);
    assert!(write(directory.path()).is_err());
    let document = aggregate(directory.path());
    assert_eq!(document["metrics_complete"], false);
    assert_eq!(document["observed_trials_by_profile"]["p"], 2);
    assert_eq!(document["profiles"]["p"][0]["status"], "failed");
    assert_eq!(
        document["profiles"]["p"][0]["reason"],
        "nonfinite dataset aggregate"
    );
    assert!(document["profiles"]["p"][0].get("values").is_none());
}

fn archival_fixture(with_journal: bool) -> tempfile::TempDir {
    let directory = tempfile::tempdir().unwrap();
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/eval_report_compare/report_rich");
    for name in [
        "plan.json",
        "results.jsonl",
        "eligibility.json",
        "journal.jsonl",
    ] {
        if name != "journal.jsonl" || with_journal {
            std::fs::copy(source.join(name), directory.path().join(name)).unwrap();
        }
    }
    directory
}

#[test]
fn archival_reporting_does_not_require_or_publish_dataset_aggregates() {
    for with_journal in [false, true] {
        let directory = archival_fixture(with_journal);
        let run = aiperf_eval::runs::reporting::reader::read_run_dir(directory.path()).unwrap();
        assert!(run.plan.has_archival_dataset_projection);
        assert_eq!(run.journal_complete, with_journal.then_some(false));
        std::fs::write(directory.path().join("dataset-metrics.json"), b"stale").unwrap();
        write(directory.path()).unwrap();
        assert!(!directory.path().join("dataset-metrics.json").exists());
    }
}

#[test]
fn dataset_metric_routing_rejects_duplicate_original_discriminators() {
    for with_lock in [false, true] {
        for (field, value) in [("kind", "scheduled"), ("schema", "aiperf.eval/1")] {
            let (directory, _) = fixture(Vec::new());
            if !with_lock {
                std::fs::remove_file(directory.path().join("dataset.lock.json")).unwrap();
            }
            let path = directory.path().join("plan.json");
            let original = std::fs::read_to_string(&path).unwrap();
            let needle = format!("\"{field}\":\"{value}\"");
            assert!(original.contains(&needle));
            let duplicate = original.replacen(&needle, &format!("{needle},{needle}"), 1);
            std::fs::write(path, duplicate).unwrap();
            let error = write(directory.path()).unwrap_err();
            assert!(error.to_string().contains("duplicate field"), "{error}");
            assert!(!directory.path().join("dataset-metrics.json").exists());
        }
    }
}

#[test]
fn partial_or_current_acquisition_cannot_downgrade_to_archival_reporting() {
    for field in ["max_source_bytes", "max_source_entries", "tasks"] {
        let directory = archival_fixture(true);
        let path = directory.path().join("plan.json");
        let mut plan: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        plan["config"]["dataset"][field] = Value::Null;
        std::fs::write(path, serde_json::to_vec(&plan).unwrap()).unwrap();
        assert!(write(directory.path()).is_err(), "{field}");
    }
    let directory = archival_fixture(false);
    let path = directory.path().join("plan.json");
    let mut plan: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    plan["verifier_version"] = json!("aiperf.eval.verify/0");
    std::fs::write(path, serde_json::to_vec(&plan).unwrap()).unwrap();
    assert!(write(directory.path()).is_err());
}

#[test]
fn archival_projection_does_not_hide_corrupt_evidence_or_retained_locks() {
    for name in [
        "plan.json",
        "results.jsonl",
        "journal.jsonl",
        "dataset.lock.json",
    ] {
        let directory = archival_fixture(true);
        std::fs::write(directory.path().join(name), b"not-json\n").unwrap();
        assert!(write(directory.path()).is_err(), "{name}");
    }
    let directory = archival_fixture(true);
    let (current, _) = fixture(Vec::new());
    std::fs::copy(
        current.path().join("dataset.lock.json"),
        directory.path().join("dataset.lock.json"),
    )
    .unwrap();
    assert!(
        write(directory.path()).is_err(),
        "a retained V2 lock cannot use the archive bypass"
    );
}

#[test]
fn missing_harbor_lock_is_not_an_optional_aggregate() {
    let (directory, plan) = fixture(Vec::new());
    journal(directory.path(), &plan, 0, Vec::new());
    std::fs::remove_file(directory.path().join("dataset.lock.json")).unwrap();
    let error = write(directory.path()).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("required Harbor dataset lock is missing")
    );
    assert!(!directory.path().join("dataset-metrics.json").exists());
}

#[test]
fn empty_profiles_are_not_computed_without_fabricating_trials() {
    let (directory, plan) = fixture(Vec::new());
    journal(directory.path(), &plan, 0, Vec::new());
    write(directory.path()).unwrap();
    let document = aggregate(directory.path());
    assert_eq!(document["metrics_complete"], false);
    assert_eq!(document["observed_trials_by_profile"]["p"], 0);
    assert_eq!(document["planned_trials_per_profile"], 3);
    assert_eq!(document["profiles"]["p"][0]["status"], "not_computed");
    assert_eq!(document["profiles"]["p"][0]["reason"], "no_finished_trials");
    assert!(document["profiles"]["p"][0].get("values").is_none());
    let mut plan = plan;
    plan.config
        .endpoint_profiles
        .insert("q".into(), plan.config.endpoint_profiles["p"].clone());
    std::fs::write(
        directory.path().join("plan.json"),
        serde_json::to_vec(&plan).unwrap(),
    )
    .unwrap();
    let finished = terminal(directory.path(), 0, 0, Some(1.0));
    journal(directory.path(), &plan, 0, vec![finished]);
    write(directory.path()).unwrap();
    let document = aggregate(directory.path());
    assert_eq!(document["metrics_complete"], false);
    assert_eq!(document["profiles"]["p"][0]["values"]["mean"], 1.0);
    assert_eq!(document["profiles"]["q"][0]["status"], "not_computed");
    assert_eq!(document["observed_trials_by_profile"]["p"], 1);
    assert_eq!(document["observed_trials_by_profile"]["q"], 0);
}
