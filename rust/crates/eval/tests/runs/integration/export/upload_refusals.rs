// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The changed-content refusal matrix: every verdict is reached
//! before any mutating call, the missing/malformed lock classes keep the
//! oracle's finalize-suppression semantics, and `--verify-archives` catches
//! member divergence the Hub record cannot evidence.

use std::fs;

use aiperf_eval::runs::export::upload::{
    self, ChangedContent, EvalUploadError, HarborTrialUploadStatus,
};
use serde_json::json;

use super::export::fixtures::*;
use super::export::mock_hub::{MockHub, RecordedCall};

/// Asserts a refused run made zero mutating calls: no table writes, no
/// storage writes, no TUS creations — only the auth exchange and read
/// probes may appear.
fn assert_zero_mutations(calls: &[RecordedCall]) {
    for call in calls {
        let is_write = match call.method.as_str() {
            "PATCH" => true,
            "POST" => call.path != "/functions/v1/api-key-exchange",
            _ => false,
        };
        assert!(
            !is_write,
            "changed-content refusal must leave zero server-side effects; saw {} {}",
            call.method, call.path
        );
    }
}

/// The kind of a ChangedContent error.
fn kind(error: &EvalUploadError) -> &ChangedContent {
    match error {
        EvalUploadError::ChangedContent(kind) => kind,
        other => panic!("expected ChangedContent, got {other:?}"),
    }
}

#[test]
fn changed_trial_record_refuses_before_any_write() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    let client = client(&hub.url).expect("client");
    upload::upload_job(&client, &job_dir, &options()).expect("first upload");

    // A regrade lands: the reward changes, the identity does not.
    let result_path = job_dir.join("task__rep-0/result.json");
    let mut result: serde_json::Value =
        serde_json::from_slice(&fs::read(&result_path).expect("read")).expect("json");
    result["verifier_result"] = json!({"rewards": {"reward": 0.5}});
    fs::write(
        &result_path,
        serde_json::to_vec_pretty(&result).expect("json"),
    )
    .expect("write");
    hub.clear_calls();

    let error = upload::upload_job(&client, &job_dir, &options())
        .expect_err("a changed finalized trial refuses");
    match kind(&error) {
        ChangedContent::TrialRecords(names) => assert_eq!(names, &["task__rep-0".to_owned()]),
        other => panic!("expected TrialRecords, got {other:?}"),
    }
    assert_zero_mutations(&hub.calls());
}

#[test]
fn changed_reservation_metadata_refuses() {
    // An interrupted trial leaves a reservation (NULL archive_path); the
    // regraded tree must not publish under its stale metadata.
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    hub.fail_next_patches(16);
    let client = client(&hub.url).expect("client");
    let outcome = upload::upload_job(&client, &job_dir, &options()).expect("sweep returns");
    assert_eq!(outcome.failed(), 1);
    let trial_id = "11111111-1111-4111-8111-000000000000";
    assert!(hub.trial_row(trial_id).expect("reservation")["archive_path"].is_null());

    let result_path = job_dir.join("task__rep-0/result.json");
    let mut result: serde_json::Value =
        serde_json::from_slice(&fs::read(&result_path).expect("read")).expect("json");
    result["verifier_result"] = json!({"rewards": {"reward": 0.25}});
    fs::write(
        &result_path,
        serde_json::to_vec_pretty(&result).expect("json"),
    )
    .expect("write");
    hub.clear_calls();

    let error =
        upload::upload_job(&client, &job_dir, &options()).expect_err("a stale reservation refuses");
    match kind(&error) {
        ChangedContent::TrialRecords(names) => assert_eq!(names, &["task__rep-0".to_owned()]),
        other => panic!("expected TrialRecords, got {other:?}"),
    }
    assert_zero_mutations(&hub.calls());
}

#[test]
fn changed_job_record_refuses() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    let client = client(&hub.url).expect("client");
    upload::upload_job(&client, &job_dir, &options()).expect("first upload");

    let config_path = job_dir.join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&fs::read(&config_path).expect("read")).expect("json");
    config["job_name"] = json!("renamed-profile");
    fs::write(
        &config_path,
        serde_json::to_vec_pretty(&config).expect("json"),
    )
    .expect("write");
    hub.clear_calls();

    let error = upload::upload_job(&client, &job_dir, &options())
        .expect_err("a changed job record refuses");
    assert!(matches!(kind(&error), ChangedContent::JobRecord));
    assert_zero_mutations(&hub.calls());
}

#[test]
fn remote_only_trial_refuses() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0), TrialDefinition::new(1)],
    );
    let client = client(&hub.url).expect("client");
    upload::upload_job(&client, &job_dir, &options()).expect("first upload");

    // A prior generation's row exists remotely that the local tree no
    // longer holds: refuse rather than guess membership.
    fs::remove_dir_all(job_dir.join("task__rep-1")).expect("remove trial");
    hub.clear_calls();

    let error =
        upload::upload_job(&client, &job_dir, &options()).expect_err("a remote-only row refuses");
    match kind(&error) {
        ChangedContent::RemoteOnlyTrials(names) => {
            assert_eq!(names, &["task__rep-1".to_owned()]);
        }
        other => panic!("expected RemoteOnlyTrials, got {other:?}"),
    }
    assert_zero_mutations(&hub.calls());
}

#[test]
fn missing_remote_on_finalized_job_refuses() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    let client = client(&hub.url).expect("client");
    upload::upload_job(&client, &job_dir, &options()).expect("first upload");

    // A new trial appears locally against the already-finalized job: its
    // membership in the finalized archive is unverifiable. The job result is
    // untouched so only the membership rule fires.
    let mut added = TrialDefinition::new(1);
    added.id = "11111111-1111-4111-8111-000000000009".to_owned();
    write_trial(&job_dir, &job_id(), &added);
    hub.clear_calls();

    let error = upload::upload_job(&client, &job_dir, &options())
        .expect_err("missing-remote on a finalized job refuses");
    match kind(&error) {
        ChangedContent::MissingRemoteOnFinalizedJob(names) => {
            assert_eq!(names, &["task__rep-1".to_owned()]);
        }
        other => panic!("expected MissingRemoteOnFinalizedJob, got {other:?}"),
    }
    assert_zero_mutations(&hub.calls());
}

#[test]
fn missing_lock_suppresses_finalize_then_resumes() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    let mut locked = TrialDefinition::new(0);
    locked.with_lock = true;
    let mut unlocked = TrialDefinition::new(1);
    unlocked.with_lock = false;
    write_tree(&job_dir, &job_id(), "my-profile", &[locked, unlocked]);

    let outcome = upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options())
        .expect("sweep completes with a per-trial failure");
    assert_eq!(outcome.uploaded(), 1);
    assert_eq!(outcome.failed(), 1);
    let failure = outcome
        .trials
        .iter()
        .find(|trial| trial.trial_name == "task__rep-1")
        .expect("trial outcome");
    match &failure.status {
        HarborTrialUploadStatus::Failed {
            message,
            suppresses_finalize,
        } => {
            assert!(message.contains("Trial lock file is required for upload"));
            assert!(suppresses_finalize);
        }
        other => panic!("expected Failed, got {other:?}"),
    }
    assert!(
        !outcome.finalized,
        "a missing required lock suppresses finalize"
    );
    assert!(hub.job_row(&job_id()).expect("job")["archive_path"].is_null());

    // Fixed: the lock appears; the unfinalized job resumes normally.
    let unlocked_dir = job_dir.join("task__rep-1");
    fs::write(
        unlocked_dir.join("lock.json"),
        serde_json::to_vec_pretty(&json!({
            "schema_version": 2,
            "task": {"name": "org/task", "type": "package", "digest": digest(2)},
            "install_only": false,
            "timeout_multiplier": 1.0,
            "agent": json!({"name": "aiperf"}),
            "environment": json!({"delete": false}),
            "verifier": json!({"disable": false})
        }))
        .expect("json"),
    )
    .expect("write lock");
    let outcome = upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options())
        .expect("resume after the lock appears");
    assert_eq!(outcome.skipped(), 1);
    assert_eq!(outcome.uploaded(), 1);
    assert!(outcome.finalized);
}

#[test]
fn malformed_lock_does_not_suppress_finalize() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    let good = TrialDefinition::new(0);
    let mut malformed = TrialDefinition::new(1);
    malformed.malformed_lock = true;
    write_tree(&job_dir, &job_id(), "my-profile", &[good, malformed]);

    let outcome = upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options())
        .expect("sweep completes with a per-trial failure");
    assert_eq!(outcome.uploaded(), 1);
    let failure = outcome
        .trials
        .iter()
        .find(|trial| trial.trial_name == "task__rep-1")
        .expect("trial outcome");
    match &failure.status {
        HarborTrialUploadStatus::Failed {
            suppresses_finalize,
            ..
        } => assert!(!suppresses_finalize),
        other => panic!("expected Failed, got {other:?}"),
    }
    // The oracle finalizes despite a malformed lock: the suppression
    // predicate matches only the missing-file class.
    assert!(outcome.finalized);
    let trial_id = "11111111-1111-4111-8111-000000000001";
    assert!(
        hub.trial_row(trial_id).is_none(),
        "the failed trial never reserved"
    );
}

#[test]
fn locally_lockless_finalized_remote_refuses() {
    // The labeled divergence from the oracle's blind skip: a remotely
    // finalized trial whose local lock vanished cannot be evidenced equal.
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    let client = client(&hub.url).expect("client");
    upload::upload_job(&client, &job_dir, &options()).expect("first upload");

    fs::remove_file(job_dir.join("task__rep-0/lock.json")).expect("remove lock");
    hub.clear_calls();
    let error = upload::upload_job(&client, &job_dir, &options())
        .expect_err("the locally lockless finalized row refuses");
    match kind(&error) {
        ChangedContent::LockUnavailable(names) => {
            assert_eq!(names, &["task__rep-0".to_owned()]);
        }
        other => panic!("expected LockUnavailable, got {other:?}"),
    }
    assert_zero_mutations(&hub.calls());
}

#[test]
fn verify_archives_passes_on_identical_content() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    let client = client(&hub.url).expect("client");
    upload::upload_job(&client, &job_dir, &options()).expect("first upload");

    let mut options = options();
    options.verify_archives = true;
    let outcome = upload::upload_job(&client, &job_dir, &options)
        .expect("identical content verifies despite fresh tar bytes");
    assert_eq!(outcome.skipped(), 1);
    let downloads = hub
        .calls()
        .into_iter()
        .filter(|call| {
            call.path
                .starts_with("/storage/v1/object/authenticated/results/")
        })
        .count();
    assert!(downloads >= 2, "trial and job archives are re-downloaded");
}

#[test]
fn verify_archives_refuses_on_member_divergence() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    let client = client(&hub.url).expect("client");
    upload::upload_job(&client, &job_dir, &options()).expect("first upload");

    // Edit an archive-only member: the Hub record still compares equal (the
    // config column derives from result.json), so only the byte-level check
    // can see this.
    fs::write(
        job_dir.join("task__rep-0/config.json"),
        b"{\"edited\": true}\n",
    )
    .expect("edit archive member");
    let mut options = options();
    options.verify_archives = true;
    hub.clear_calls();
    let error =
        upload::upload_job(&client, &job_dir, &options).expect_err("member divergence refuses");
    match kind(&error) {
        ChangedContent::ArchiveDivergence(names) => {
            assert!(names.contains(&"task__rep-0".to_owned()));
        }
        other => panic!("expected ArchiveDivergence, got {other:?}"),
    }
    assert_zero_mutations(&hub.calls());
}
