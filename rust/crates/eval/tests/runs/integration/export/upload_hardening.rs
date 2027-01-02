// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The hardening suite: no-follow staging and symlink-preserving
//! archives, dimension-identity comparison, the resume-safe missing-link
//! classification, and the required-key decision-field rule.

use std::fs;
#[cfg(unix)]
use std::os::unix::fs::symlink;

use crate::source::hub::upload::UploadError;
use aiperf_eval::runs::export::upload::{self, ChangedContent, EvalUploadError};
use serde_json::json;

use super::export::fixtures::*;
use super::export::mock_hub::{MockHub, RecordedCall};

/// Asserts a refused run made zero mutating calls.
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

/// Tar member kinds for the symlink-preservation assertion.
#[cfg(unix)]
fn member_kinds(bytes: &[u8]) -> std::collections::BTreeMap<String, tar::EntryType> {
    let decoder = flate2::read::GzDecoder::new(bytes);
    let mut archive = tar::Archive::new(decoder);
    let mut out = std::collections::BTreeMap::new();
    for entry in archive.entries().expect("entries") {
        let entry = entry.expect("entry");
        let path = entry.path().expect("path").to_string_lossy().into_owned();
        out.insert(path, entry.header().entry_type());
    }
    out
}

#[test]
fn changed_agent_version_refuses_before_writes() {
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

    // An identity-only change: same ids, new agent version.
    let result_path = job_dir.join("task__rep-0/result.json");
    let mut result: serde_json::Value =
        serde_json::from_slice(&fs::read(&result_path).expect("read")).expect("json");
    result["agent_info"]["version"] = json!("0.2.0");
    fs::write(
        &result_path,
        serde_json::to_vec_pretty(&result).expect("json"),
    )
    .expect("write");
    hub.clear_calls();

    let error = upload::upload_job(&client, &job_dir, &options())
        .expect_err("an agent identity change refuses");
    match kind(&error) {
        ChangedContent::TrialRecords(names) => assert_eq!(names, &["task__rep-0".to_owned()]),
        other => panic!("expected TrialRecords, got {other:?}"),
    }
    assert_zero_mutations(&hub.calls());
}

#[test]
fn changed_model_identity_refuses_before_writes() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    let mut spec = TrialDefinition::new(0);
    spec.model = Some(("model-x".to_owned(), Some("provider-y".to_owned())));
    spec.tokens = Some((10, 4, 3));
    write_tree(&job_dir, &job_id(), "my-profile", &[spec]);
    let client = client(&hub.url).expect("client");
    upload::upload_job(&client, &job_dir, &options()).expect("first upload");

    let result_path = job_dir.join("task__rep-0/result.json");
    let mut result: serde_json::Value =
        serde_json::from_slice(&fs::read(&result_path).expect("read")).expect("json");
    result["agent_info"]["model_info"]["name"] = json!("model-z");
    fs::write(
        &result_path,
        serde_json::to_vec_pretty(&result).expect("json"),
    )
    .expect("write");
    hub.clear_calls();

    let error = upload::upload_job(&client, &job_dir, &options())
        .expect_err("a model identity change refuses");
    match kind(&error) {
        ChangedContent::TrialRecords(names) => assert_eq!(names, &["task__rep-0".to_owned()]),
        other => panic!("expected TrialRecords, got {other:?}"),
    }
    assert_zero_mutations(&hub.calls());
}

#[test]
fn omitted_provider_matches_the_db_default() {
    // A model uploaded with provider omitted ('unknown' DB default) compares
    // equal to a local model_info with provider None on re-upload.
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    let mut spec = TrialDefinition::new(0);
    spec.model = Some(("model-x".to_owned(), None));
    write_tree(&job_dir, &job_id(), "my-profile", &[spec]);
    let client = client(&hub.url).expect("client");
    upload::upload_job(&client, &job_dir, &options()).expect("first upload");
    let outcome = upload::upload_job(&client, &job_dir, &options())
        .expect("the provider default round-trips");
    assert_eq!(outcome.skipped(), 1);

    // But a provider appearing where none was stored is a change.
    let result_path = job_dir.join("task__rep-0/result.json");
    let mut result: serde_json::Value =
        serde_json::from_slice(&fs::read(&result_path).expect("read")).expect("json");
    result["agent_info"]["model_info"]["provider"] = json!("provider-y");
    fs::write(
        &result_path,
        serde_json::to_vec_pretty(&result).expect("json"),
    )
    .expect("write");
    hub.clear_calls();
    let error = upload::upload_job(&client, &job_dir, &options())
        .expect_err("a provider appearance refuses");
    assert!(matches!(kind(&error), ChangedContent::TrialRecords(_)));
    assert_zero_mutations(&hub.calls());
}

#[test]
fn missing_link_on_unfinished_reservation_is_resume_safe() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    let mut spec = TrialDefinition::new(0);
    spec.model = Some(("model-x".to_owned(), None));
    spec.tokens = Some((10, 4, 3));
    write_tree(&job_dir, &job_id(), "my-profile", &[spec]);
    let client = client(&hub.url).expect("client");

    // Crash between the reserve and the trial_model link write.
    hub.fail_next_table_posts("/rest/v1/trial_model", 1);
    let outcome = upload::upload_job(&client, &job_dir, &options()).expect("sweep returns");
    assert_eq!(outcome.failed(), 1);
    let trial_id = "11111111-1111-4111-8111-000000000000";
    let reservation = hub.trial_row(trial_id).expect("reservation");
    assert!(reservation["archive_path"].is_null());
    assert!(hub.trial_model_rows(trial_id).is_empty());

    // The resume repairs the interruption instead of refusing it.
    let outcome = upload::upload_job(&client, &job_dir, &options())
        .expect("the interrupted reservation resumes");
    assert_eq!(outcome.uploaded(), 1);
    assert_eq!(hub.trial_model_rows(trial_id).len(), 1);
    assert!(!hub.trial_row(trial_id).expect("trial")["archive_path"].is_null());
}

#[test]
fn claimed_link_the_tree_dropped_refuses() {
    // The reverse of the missing-link resume: a finalized remote row whose
    // link the local tree no longer claims is a genuine change, never
    // silently kept.
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    let mut spec = TrialDefinition::new(0);
    spec.model = Some(("model-x".to_owned(), None));
    write_tree(&job_dir, &job_id(), "my-profile", &[spec]);
    let client = client(&hub.url).expect("client");
    upload::upload_job(&client, &job_dir, &options()).expect("first upload");

    let result_path = job_dir.join("task__rep-0/result.json");
    let mut result: serde_json::Value =
        serde_json::from_slice(&fs::read(&result_path).expect("read")).expect("json");
    result["agent_info"]["model_info"] = serde_json::Value::Null;
    fs::write(
        &result_path,
        serde_json::to_vec_pretty(&result).expect("json"),
    )
    .expect("write");
    hub.clear_calls();
    let error = upload::upload_job(&client, &job_dir, &options())
        .expect_err("a link the tree no longer claims refuses");
    assert!(matches!(kind(&error), ChangedContent::TrialRecords(_)));
    assert_zero_mutations(&hub.calls());
}

#[test]
fn omitted_decision_key_is_a_protocol_error() {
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

    // A drifting Hub that omits the finalized sentinel must fail the sweep,
    // never be read as "not finalized".
    hub.set_strip_trial_archive_path(true);
    let error = upload::upload_job(&client, &job_dir, &options())
        .expect_err("an omitted decision key fails closed");
    match error {
        EvalUploadError::Hub(UploadError::Hub(crate::source::hub::HubError::Protocol(_))) => {}
        other => panic!("expected Hub(Protocol), got {other:?}"),
    }
}

#[cfg(unix)]
#[test]
#[cfg(unix)]
fn planted_archive_symlink_never_overwrites_or_leaks() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );

    // A planted staging symlink must be refused, and the victim
    // outside the tree must survive with its bytes intact.
    let victim = dir.path().join("victim.txt");
    fs::write(&victim, b"victim-bytes").expect("victim");
    let staging_dir = job_dir.join("task__rep-0/.harbor-upload");
    fs::create_dir_all(&staging_dir).expect("staging");
    symlink(&victim, staging_dir.join("trial.tar.gz")).expect("plant");

    let outcome = upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options())
        .expect("sweep returns with a per-trial failure");
    assert_eq!(outcome.failed(), 1);
    assert_eq!(outcome.uploaded(), 0);
    assert_eq!(
        fs::read(&victim).expect("victim"),
        b"victim-bytes",
        "the planted symlink's target is never written through"
    );
}

#[cfg(unix)]
#[test]
#[cfg(unix)]
fn reused_staging_archive_symlink_with_real_sidecar_is_refused() {
    // The paired-reuse rule validates the staged pair with the same
    // no-follow rule as creation: a symlinked archive next to a real sidecar
    // looks "complete" to a bare existence check, and must be refused —
    // never stat-ed or uploaded through.
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    let victim = dir.path().join("victim.txt");
    fs::write(&victim, b"victim-bytes").expect("victim");
    let staging_dir = job_dir.join("task__rep-0/.harbor-upload");
    fs::create_dir_all(&staging_dir).expect("staging");
    symlink(&victim, staging_dir.join("trial.tar.gz")).expect("plant archive link");
    fs::write(
        staging_dir.join("trial.tar.gz.tus-url"),
        "https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable/prior",
    )
    .expect("real sidecar");

    let outcome = upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options())
        .expect("sweep returns with a per-trial failure");
    assert_eq!(outcome.failed(), 1);
    assert_eq!(outcome.uploaded(), 0);
    assert_eq!(
        fs::read(&victim).expect("victim"),
        b"victim-bytes",
        "the planted symlink's target is never read or written through"
    );
    let trial_id = "11111111-1111-4111-8111-000000000000";
    assert!(
        hub.object(&format!("trials/{trial_id}/trial.tar.gz"))
            .is_none(),
        "no upload happens through the planted link"
    );
}

#[cfg(unix)]
#[test]
#[cfg(unix)]
fn allowlisted_symlink_is_preserved_never_followed() {
    // An allowlisted symlink is preserved as a symlink; its target's
    // bytes never enter the archive as a regular member.
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    let secret = dir.path().join("outside-secret.txt");
    fs::write(&secret, b"top-secret").expect("secret");
    symlink(&secret, job_dir.join("task__rep-0/agent")).expect("plant agent link");
    let outcome = upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options())
        .expect("upload with a symlinked allowlist entry");
    assert_eq!(outcome.uploaded(), 1);
    let trial_id = "11111111-1111-4111-8111-000000000000";
    let archive = hub
        .object(&format!("trials/{trial_id}/trial.tar.gz"))
        .expect("archive");
    let kinds = member_kinds(&archive);
    assert!(
        kinds.get("agent").is_some_and(|kind| kind.is_symlink()),
        "the allowlisted link is preserved as a symlink entry: {kinds:?}"
    );
    assert!(
        !archive
            .windows(b"top-secret".len())
            .any(|w| w == b"top-secret"),
        "the outside file's bytes never enter the archive"
    );
}

#[cfg(unix)]
#[test]
#[cfg(unix)]
fn planted_sidecar_symlink_is_discarded_not_followed() {
    // The sidecar lifecycle unlinks an unusable sidecar before creation
    // (the stale-sidecar rule): a planted link is discarded — never followed,
    // never written through — and the upload proceeds with a fresh one.
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    let victim = dir.path().join("victim.txt");
    fs::write(&victim, b"victim-bytes").expect("victim");
    let staging_dir = job_dir.join("task__rep-0/.harbor-upload");
    fs::create_dir_all(&staging_dir).expect("staging");
    symlink(&victim, staging_dir.join("trial.tar.gz.tus-url")).expect("plant sidecar");

    let outcome = upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options())
        .expect("the planted sidecar link is discarded and the upload completes");
    assert_eq!(outcome.uploaded(), 1);
    assert_eq!(
        fs::read(&victim).expect("victim"),
        b"victim-bytes",
        "the link's target is never written through"
    );
    let trial_id = "11111111-1111-4111-8111-000000000000";
    assert!(
        hub.object(&format!("trials/{trial_id}/trial.tar.gz"))
            .is_some()
    );
}

#[cfg(unix)]
#[test]
#[cfg(unix)]
fn staged_symlinked_staging_directory_is_refused() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    let outside = dir.path().join("outside");
    fs::create_dir_all(&outside).expect("outside");
    symlink(&outside, job_dir.join("task__rep-0/.harbor-upload")).expect("plant dir link");

    let outcome = upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options())
        .expect("sweep returns with a per-trial failure");
    assert_eq!(outcome.failed(), 1);
    assert!(
        !outside.join("trial.tar.gz").exists(),
        "no archive is staged through the symlinked directory"
    );
}

/// Silence unused-import warnings in fixture consumers that use neither.
#[allow(dead_code)]
fn _anchor(_: serde_json::Value) {}
