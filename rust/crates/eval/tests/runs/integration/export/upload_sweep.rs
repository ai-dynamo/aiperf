// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The upload sweep's happy-path and wire-mechanics suite against the
//! stateful loopback mock hub: fresh-upload ordering, idempotent re-upload,
//! TUS resume/401/stale-sidecar/already-exists behavior, the visibility
//! tri-state, org selection and the PGRST202 legacy fallback, job.log
//! routing, and the concurrency semaphore.

use std::collections::BTreeMap;
use std::fs;

use crate::model::core::harbor_format::MAX_RESULT_BYTES;
use crate::source::hub::transport::{HttpTransport, HubRequest, HubTransport};
use crate::source::hub::upload::UploadError;
use aiperf_eval::runs::export::upload::{self, EvalUploadError, Visibility};
use serde_json::json;

use super::export::fixtures::*;
use super::export::mock_hub::{MockHub, RecordedCall};

/// The (method, path) sequence of recorded calls.
fn sequence(calls: &[RecordedCall]) -> Vec<(String, String)> {
    calls
        .iter()
        .map(|call| (call.method.clone(), call.path.clone()))
        .collect()
}

/// Calls to one path prefix.
fn calls_to(calls: &[RecordedCall], prefix: &str) -> Vec<RecordedCall> {
    calls
        .iter()
        .filter(|call| call.path.starts_with(prefix))
        .cloned()
        .collect()
}

/// Decodes a tar.gz object's members for content assertions.
fn tar_members(bytes: &[u8]) -> BTreeMap<String, Vec<u8>> {
    let decoder = flate2::read::GzDecoder::new(bytes);
    let mut archive = tar::Archive::new(decoder);
    let mut out = BTreeMap::new();
    for entry in archive.entries().expect("tar entries") {
        let mut entry = entry.expect("tar entry");
        let path = entry.path().expect("path").to_string_lossy().into_owned();
        if entry.header().entry_type().is_file() {
            let mut content = Vec::new();
            std::io::Read::read_to_end(&mut entry, &mut content).expect("entry read");
            out.insert(path, content);
        }
    }
    out
}

#[test]
fn fresh_upload_full_oracle_order() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );

    let outcome = upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options())
        .expect("fresh upload succeeds");

    assert!(!outcome.already_existed);
    assert_eq!(outcome.visibility, "private");
    assert_eq!(outcome.owner_org.as_deref(), Some("alice"));
    assert_eq!(outcome.uploaded(), 1);
    assert_eq!(outcome.skipped(), 0);
    assert!(outcome.finalized);
    assert_eq!(
        sequence(&hub.calls()),
        vec![
            ("POST".into(), "/functions/v1/api-key-exchange".into()),
            ("GET".into(), "/rest/v1/job".into()),
            ("POST".into(), "/rest/v1/rpc/list_my_orgs".into()),
            ("POST".into(), "/rest/v1/job".into()),
            ("POST".into(), "/rest/v1/agent".into()),
            ("POST".into(), "/rest/v1/trial".into()),
            ("POST".into(), "/storage/v1/upload/resumable".into()),
            (
                "PATCH".into(),
                "/storage/v1/upload/resumable/upload-1".into()
            ),
            ("PATCH".into(), "/rest/v1/trial".into()),
            ("GET".into(), "/rest/v1/job".into()),
            ("POST".into(), "/storage/v1/upload/resumable".into()),
            (
                "PATCH".into(),
                "/storage/v1/upload/resumable/upload-2".into()
            ),
            ("PATCH".into(), "/rest/v1/job".into()),
        ]
    );
    // Wire mechanics: every write carries Prefer: return=representation, the
    // trial reserve carries on_conflict + ignore-duplicates, and the TUS
    // creation carries the bucket/object metadata.
    let calls = hub.calls();
    let trial_reserve = calls_to(&calls, "/rest/v1/trial");
    assert_eq!(
        trial_reserve[0].header("prefer"),
        Some("return=representation,resolution=ignore-duplicates")
    );
    assert_eq!(
        trial_reserve[0].query_param("on_conflict").as_deref(),
        Some("id")
    );
    let job_insert = &calls_to(&calls, "/rest/v1/job")[1];
    assert_eq!(job_insert.header("prefer"), Some("return=representation"));
    let creation = &calls_to(&calls, "/storage/v1/upload/resumable")[0];
    let metadata = creation.header("upload-metadata").expect("metadata header");
    assert!(metadata.contains("bucketName"));
    assert!(creation.header("upload-length").is_some());

    // Row and object state.
    let job = hub.job_row(&job_id()).expect("job row");
    assert_eq!(job["job_name"], "my-profile");
    assert_eq!(job["visibility"], "private");
    assert_eq!(job["org_id"], "org-personal");
    assert_eq!(job["n_planned_trials"], 1);
    assert_eq!(job["config"]["agents"][0]["name"], "aiperf");
    let trial = hub
        .trial_row("11111111-1111-4111-8111-000000000000")
        .expect("trial row");
    assert_eq!(
        trial["task_content_hash"],
        digest(1).strip_prefix("sha256:").expect("prefix")
    );
    assert_eq!(trial["lock"]["task"]["digest"], digest(1));
    assert_eq!(trial["config"]["environment"]["delete"], false);
    assert_eq!(trial["rewards"]["reward"], 1.0);
    assert_eq!(
        trial["archive_path"],
        format!("trials/{}/trial.tar.gz", trial["id"].as_str().expect("id"))
    );
    assert!(trial["trajectory_path"].is_null());
    let archive = hub
        .object(&format!(
            "trials/{}/trial.tar.gz",
            trial["id"].as_str().expect("id")
        ))
        .expect("trial archive object");
    let members = tar_members(&archive);
    assert!(members.contains_key("lock.json"));
    assert!(members.contains_key("result.json"));
    assert!(members.contains_key("config.json"));
    assert!(!members.contains_key(".harbor-upload/trial.tar.gz"));
    let job_archive = hub
        .object(&format!("jobs/{}/job.tar.gz", job_id()))
        .expect("job archive object");
    let members = tar_members(&job_archive);
    assert!(members.contains_key("my-profile/result.json"));
    assert!(members.contains_key("my-profile/task__rep-0/result.json"));
    assert!(members.contains_key("my-profile/task__rep-0/lock.json"));
    // Staging is cleaned after the commit.
    assert!(!job_dir.join("task__rep-0/.harbor-upload").exists());
    assert!(!job_dir.join(".harbor-upload").exists());
}

#[test]
fn rerun_unchanged_skips_and_does_not_rewrite() {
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
    hub.clear_calls();

    let outcome = upload::upload_job(&client, &job_dir, &options()).expect("re-upload");
    assert!(outcome.already_existed);
    assert_eq!(outcome.skipped(), 1);
    assert_eq!(outcome.uploaded(), 0);
    assert!(!outcome.finalized);

    // The only mutating call on an unchanged re-upload is the eager agent
    // upsert (the oracle's own `_upsert_dimensions`).
    let calls = hub.calls();
    for call in &calls {
        let is_write = match call.method.as_str() {
            "PATCH" => true,
            "POST" => call.path != "/functions/v1/api-key-exchange",
            _ => false,
        };
        if is_write {
            assert_eq!(
                (call.method.as_str(), call.path.as_str()),
                ("POST", "/rest/v1/agent"),
                "unexpected write on unchanged re-upload"
            );
        }
    }
    assert!(calls_to(&calls, "/storage/v1/upload/resumable").is_empty());
}

/// Models externally stored oracle rows using the mock's real PATCH endpoint.
fn patch_remote_row(hub: &MockHub, table: &str, id: &str, fields: serde_json::Value) {
    let authenticated = hub
        .calls()
        .into_iter()
        .find(|call| call.path == format!("/rest/v1/{table}") && call.method == "PATCH")
        .expect("authenticated finalize call");
    let response = HttpTransport::new()
        .expect("transport")
        .send(HubRequest {
            method: "PATCH".parse().expect("method"),
            url: format!("{}/rest/v1/{table}?id=eq.{id}", hub.url)
                .parse()
                .expect("url"),
            headers: authenticated
                .headers
                .into_iter()
                .filter(|(name, _)| name == "authorization" || name == "apikey")
                .chain([("content-type".to_owned(), "application/json".to_owned())])
                .collect(),
            body: serde_json::to_vec(&fields).expect("json"),
            max_bytes: 1024 * 1024,
            timeout: std::time::Duration::from_secs(10),
        })
        .expect("patch remote row");
    assert_eq!(response.status, 200);
}

#[test]
fn rerun_unchanged_oracle_integer_rewards_converges() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    let spec = TrialDefinition::new(0);
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    let result_path = job_dir.join(&spec.name).join("result.json");
    let mut result: serde_json::Value =
        serde_json::from_slice(&fs::read(&result_path).expect("read")).expect("json");
    // Harbor preserves int rewards, including multi-key and negative rewards.
    let rewards = json!({"reward": 1, "other": -1, "zero": 0});
    result["verifier_result"]["rewards"] = rewards.clone();
    fs::write(&result_path, serde_json::to_vec(&result).expect("json")).expect("write");
    let client = client(&hub.url).expect("client");
    upload::upload_job(&client, &job_dir, &options()).expect("first upload");
    patch_remote_row(&hub, "trial", &spec.id, json!({"rewards": rewards}));
    assert!(hub.trial_row(&spec.id).expect("row")["rewards"]["reward"].is_u64());
    hub.clear_calls();

    let outcome = upload::upload_job(&client, &job_dir, &options())
        .expect("unchanged oracle-uploaded integer rewards must converge");
    assert!(outcome.already_existed);
    assert_eq!(outcome.skipped(), 1);
    assert_eq!(outcome.uploaded(), 0);
    assert!(!outcome.finalized);
    assert!(calls_to(&hub.calls(), "/storage/").is_empty());

    // Numeric canonicalization must not hide a real integer reward change.
    result["verifier_result"]["rewards"]["reward"] = json!(2);
    fs::write(&result_path, serde_json::to_vec(&result).expect("json")).expect("write");
    hub.clear_calls();
    assert!(matches!(
        upload::upload_job(&client, &job_dir, &options()),
        Err(EvalUploadError::ChangedContent(
            upload::ChangedContent::TrialRecords(_)
        ))
    ));
    assert!(hub.calls().iter().all(|call| call.method == "GET"));
}

#[test]
fn malformed_remote_rewards_refuse_before_writes() {
    for rewards in [
        json!({"reward": "1"}),
        json!({"reward": null}),
        json!({"reward": true}),
        json!([1]),
    ] {
        let hub = MockHub::start(API_KEY, orgs());
        let dir = tempfile::tempdir().expect("tempdir");
        let job_dir = dir.path().join("my-profile");
        let spec = TrialDefinition::new(0);
        write_tree(
            &job_dir,
            &job_id(),
            "my-profile",
            &[TrialDefinition::new(0)],
        );
        let client = client(&hub.url).expect("client");
        upload::upload_job(&client, &job_dir, &options()).expect("first upload");
        patch_remote_row(&hub, "trial", &spec.id, json!({"rewards": rewards}));
        hub.clear_calls();

        assert!(matches!(
            upload::upload_job(&client, &job_dir, &options()),
            Err(EvalUploadError::ChangedContent(
                upload::ChangedContent::TrialRecords(_)
            ))
        ));
        assert!(hub.calls().iter().all(|call| call.method == "GET"));
    }
}

#[test]
fn rerun_unchanged_oracle_naive_job_timestamp_converges() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    let result_path = job_dir.join("result.json");
    let mut result: serde_json::Value =
        serde_json::from_slice(&fs::read(&result_path).expect("read")).expect("json");
    result["started_at"] = json!("2026-10-26T08:04:05.123456");
    fs::write(&result_path, serde_json::to_vec(&result).expect("json")).expect("write");
    let client = client(&hub.url).expect("client");
    upload::upload_job(&client, &job_dir, &options()).expect("first upload");
    // Postgres timestamptz adds the server timezone to Harbor's naive time.
    patch_remote_row(
        &hub,
        "job",
        &job_id(),
        json!({"started_at": "2026-10-26T08:04:05.123456+00:00"}),
    );
    hub.clear_calls();

    let outcome = upload::upload_job(&client, &job_dir, &options())
        .expect("unchanged oracle job timestamp must converge");
    assert!(outcome.already_existed);
    assert_eq!(outcome.skipped(), 1);
    assert_eq!(outcome.uploaded(), 0);
    assert!(!outcome.finalized);
    assert!(calls_to(&hub.calls(), "/storage/").is_empty());

    // Trial clocks are aware UTC and remain part of content comparison.
    let trial_path = job_dir.join("task__rep-0/result.json");
    let mut trial: serde_json::Value =
        serde_json::from_slice(&fs::read(&trial_path).expect("read")).expect("json");
    trial["started_at"] = json!("2026-10-20T00:00:01Z");
    fs::write(&trial_path, serde_json::to_vec(&trial).expect("json")).expect("write");
    hub.clear_calls();
    assert!(matches!(
        upload::upload_job(&client, &job_dir, &options()),
        Err(EvalUploadError::ChangedContent(
            upload::ChangedContent::TrialRecords(_)
        ))
    ));
    assert!(hub.calls().iter().all(|call| call.method == "GET"));
}

#[test]
fn oracle_cost_only_model_usage_uploads_and_reuploads() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    let result_path = job_dir.join("task__rep-0/result.json");
    let mut result: serde_json::Value =
        serde_json::from_slice(&fs::read(&result_path).expect("read")).expect("json");
    result["agent_result"] = json!({"model_usage": {"gpt-5.4": {"cost_usd": 0.03}}});
    fs::write(&result_path, serde_json::to_vec(&result).expect("json")).expect("write");
    let client = client(&hub.url).expect("client");
    let outcome = upload::upload_job(&client, &job_dir, &options())
        .expect("oracle cost-only model usage must parse and upload");
    assert_eq!(outcome.uploaded(), 1);
    assert!(outcome.finalized);
    let outcome = upload::upload_job(&client, &job_dir, &options()).expect("re-upload");
    assert_eq!(outcome.skipped(), 1);
}

#[test]
fn model_trajectory_and_tokens_upload() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    let mut spec = TrialDefinition::new(0);
    spec.model = Some(("model-x".to_owned(), Some("provider-y".to_owned())));
    spec.tokens = Some((100, 40, 25));
    spec.with_trajectory = true;
    write_tree(&job_dir, &job_id(), "my-profile", &[spec]);
    let outcome = upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options())
        .expect("upload");
    assert_eq!(outcome.uploaded(), 1);

    let calls = hub.calls();
    let model_upsert = &calls_to(&calls, "/rest/v1/model")[0];
    assert_eq!(
        model_upsert.header("prefer"),
        Some("return=representation,resolution=merge-duplicates")
    );
    assert_eq!(
        model_upsert.query_param("on_conflict").as_deref(),
        Some("added_by,name,provider")
    );
    let trial_id = "11111111-1111-4111-8111-000000000000";
    let links = hub.trial_model_rows(trial_id);
    assert_eq!(links.len(), 1);
    assert_eq!(links[0]["n_input_tokens"], 100);
    assert_eq!(links[0]["n_cache_tokens"], 40);
    assert_eq!(links[0]["n_output_tokens"], 25);
    let trial = hub.trial_row(trial_id).expect("trial row");
    assert_eq!(
        trial["trajectory_path"],
        format!("trials/{trial_id}/trajectory.json")
    );
    let trajectory = hub
        .object(&format!("trials/{trial_id}/trajectory.json"))
        .expect("trajectory object");
    assert!(String::from_utf8_lossy(&trajectory).contains("task__rep-0"));
}

#[test]
fn tus_resume_after_mid_chunk_disconnect() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    hub.fail_next_patches(1);

    let outcome = upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options())
        .expect("upload recovers");
    assert_eq!(outcome.uploaded(), 1);

    let calls = hub.calls();
    let heads = calls
        .iter()
        .filter(|call| {
            call.method == "HEAD" && call.path.starts_with("/storage/v1/upload/resumable/")
        })
        .count();
    assert!(heads >= 1, "a mid-chunk disconnect forces a re-HEAD");
    let trial_id = "11111111-1111-4111-8111-000000000000";
    let archive = hub
        .object(&format!("trials/{trial_id}/trial.tar.gz"))
        .expect("archive completed");
    assert!(tar_members(&archive).contains_key("result.json"));
}

#[test]
fn tus_401_triggers_one_shot_refresh() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    // Aim the expiry at the first TUS creation: the job probe, the org RPC,
    // the job insert, and the agent upsert pass first (bearer requests 1-5);
    // request 6 is the TUS creation POST.
    hub.reject_bearers_after(5, 1);

    let outcome = upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options())
        .expect("upload survives a mid-run 401");
    assert_eq!(outcome.uploaded(), 1);
    let exchanges = calls_to(&hub.calls(), "/functions/v1/api-key-exchange");
    assert_eq!(exchanges.len(), 2, "the 401 forces exactly one re-exchange");
}

#[test]
fn stale_sidecar_is_discarded_and_recreated() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    // Kill every PATCH the first trial makes (4 outer trials x 4 chunk
    // trials): the reservation survives, the sidecar persists, the run
    // fails.
    hub.fail_next_patches(16);
    let client = client(&hub.url).expect("client");
    let outcome = upload::upload_job(&client, &job_dir, &options()).expect("sweep returns");
    assert_eq!(outcome.failed(), 1);
    let trial_dir = job_dir.join("task__rep-0");
    let sidecar = trial_dir.join(".harbor-upload/trial.tar.gz.tus-url");
    assert!(
        sidecar.exists(),
        "the failed upload leaves its resume sidecar"
    );

    // The upload died server-side: HEAD 404s, so the sidecar is discarded
    // and a fresh upload is created.
    hub.expire_uploads();
    let outcome = upload::upload_job(&client, &job_dir, &options()).expect("resume upload");
    assert_eq!(outcome.uploaded(), 1);
    assert!(!sidecar.exists(), "a completed upload cleans the sidecar");
    let creations = calls_to(&hub.calls(), "/storage/v1/upload/resumable")
        .into_iter()
        .filter(|call| call.method == "POST")
        .count();
    assert!(creations >= 2, "the stale sidecar forces a fresh creation");
}

#[test]
fn already_existing_object_is_a_skip() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    let trial_id = "11111111-1111-4111-8111-000000000000";
    hub.seed_object(&format!("trials/{trial_id}/trial.tar.gz"), b"already here");

    let outcome = upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options())
        .expect("upload treats already-exists as a skip");
    assert_eq!(outcome.uploaded(), 1);
    let trial = hub.trial_row(trial_id).expect("trial row");
    assert_eq!(
        trial["archive_path"],
        format!("trials/{trial_id}/trial.tar.gz")
    );
    assert_eq!(
        hub.object(&format!("trials/{trial_id}/trial.tar.gz")),
        Some(b"already here".to_vec()),
        "the pre-existing object is never overwritten"
    );
}

#[test]
fn visibility_tri_state() {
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

    let outcome = upload::upload_job(&client, &job_dir, &options()).expect("private default");
    assert_eq!(outcome.visibility, "private");

    let mut public = options();
    public.visibility = Some(Visibility::Public);
    let outcome = upload::upload_job(&client, &job_dir, &public).expect("flip to public");
    assert_eq!(outcome.visibility, "public");
    let visibility_patches = calls_to(&hub.calls(), "/rest/v1/job")
        .into_iter()
        .filter(|call| call.method == "PATCH")
        .filter(|call| String::from_utf8_lossy(&call.body).contains("visibility"))
        .count();
    assert_eq!(
        visibility_patches, 1,
        "the differing request updates visibility"
    );

    hub.clear_calls();
    let outcome = upload::upload_job(&client, &job_dir, &options()).expect("explicit same");
    assert_eq!(outcome.visibility, "public");
    let visibility_patches = calls_to(&hub.calls(), "/rest/v1/job")
        .into_iter()
        .filter(|call| call.method == "PATCH")
        .count();
    assert_eq!(
        visibility_patches, 0,
        "no update when the value already matches"
    );

    let outcome = upload::upload_job(&client, &job_dir, &options()).expect("re-upload");
    assert_eq!(outcome.visibility, "public");
    let outcome = upload::upload_job(&client, &job_dir, &options()).expect("absent keeps server");
    assert_eq!(
        outcome.visibility, "public",
        "absent keeps the server value"
    );
}

#[test]
fn org_selection_and_conflict() {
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

    let mut team = options();
    team.org = Some("team-a".to_owned());
    let outcome = upload::upload_job(&client, &job_dir, &team).expect("team upload");
    assert_eq!(outcome.owner_org.as_deref(), Some("team-a"));
    assert_eq!(hub.job_row(&job_id()).expect("job")["org_id"], "org-team");

    let mut alice = options();
    alice.org = Some("alice".to_owned());
    let error = upload::upload_job(&client, &job_dir, &alice)
        .expect_err("a conflicting explicit org refuses");
    assert!(
        matches!(error, EvalUploadError::Hub(UploadError::OwnerOrg(_))),
        "expected OwnerOrg, got {error:?}"
    );

    let outcome = upload::upload_job(&client, &job_dir, &options()).expect("no org keeps owner");
    assert_eq!(outcome.owner_org.as_deref(), Some("team-a"));

    // The bare-org_id fallback (the org embed hidden) still guards the same
    // conflict.
    hub.set_hide_org_embed(true);
    let mut options = options();
    options.org = Some("alice".to_owned());
    let error = upload::upload_job(&client, &job_dir, &options)
        .expect_err("the bare-org_id fallback still refuses");
    assert!(matches!(
        error,
        EvalUploadError::Hub(UploadError::OwnerOrg(_))
    ));
}

#[test]
fn legacy_hub_without_orgs() {
    let hub = MockHub::start(API_KEY, orgs());
    hub.set_orgs_undeployed(true);
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    let client = client(&hub.url).expect("client");

    let outcome = upload::upload_job(&client, &job_dir, &options()).expect("legacy upload");
    assert_eq!(outcome.owner_org, None);
    assert!(hub.job_row(&job_id()).expect("job")["org_id"].is_null());

    let mut options = options();
    options.org = Some("team-a".to_owned());
    let error = upload::upload_job(&client, &job_dir, &options)
        .expect_err("an explicit org against a legacy Hub refuses");
    assert!(matches!(
        error,
        EvalUploadError::Hub(UploadError::OwnerOrg(_))
    ));
}

#[test]
fn job_log_routes_by_size() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    fs::write(job_dir.join("job.log"), b"small log line\n").expect("job.log");

    let outcome = upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options())
        .expect("small log upload");
    assert!(outcome.finalized);
    let calls = hub.calls();
    let small = calls_to(&calls, "/storage/v1/object/results/jobs/")
        .into_iter()
        .find(|call| call.method == "POST")
        .expect("small endpoint call");
    assert_eq!(small.header("x-upsert"), Some("false"));
    assert!(
        small
            .header("content-type")
            .is_some_and(|value| value.starts_with("multipart/form-data;"))
    );
    let job = hub.job_row(&job_id()).expect("job");
    assert_eq!(job["log_path"], format!("jobs/{}/job.log", job_id()));

    // Above the threshold the log routes to TUS with the text content type.
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("second-profile");
    write_tree(
        &job_dir,
        "33333333-3333-4333-8333-333333333333",
        "second-profile",
        &[TrialDefinition::new(0)],
    );
    let big = vec![b'x'; 7 * 1024 * 1024];
    fs::write(job_dir.join("job.log"), &big).expect("big job.log");
    let hub = MockHub::start(API_KEY, orgs());
    upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options())
        .expect("large log upload");
    let creations = calls_to(&hub.calls(), "/storage/v1/upload/resumable")
        .into_iter()
        .filter(|call| call.method == "POST");
    let log_creation = creations
        .filter(|call| {
            call.header("upload-metadata")
                .is_some_and(|value| value.contains("dGV4dC9wbGFpbg=="))
        })
        .count();
    assert_eq!(log_creation, 1, "the log's TUS creation carries text/plain");
    assert_eq!(
        hub.object(&format!(
            "jobs/{}/job.log",
            "33333333-3333-4333-8333-333333333333"
        )),
        Some(big)
    );
}

#[test]
fn concurrent_trials_all_complete() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    let specs: Vec<TrialDefinition> = (0..5).map(TrialDefinition::new).collect();
    write_tree(&job_dir, &job_id(), "my-profile", &specs);
    let mut options = options();
    options.concurrency = 3;

    let outcome = upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options)
        .expect("concurrent upload");
    assert_eq!(outcome.uploaded(), 5);
    assert_eq!(outcome.failed(), 0);
    assert!(outcome.finalized);
    for spec in &specs {
        let trial = hub.trial_row(&spec.id).expect("trial row");
        assert!(!trial["archive_path"].is_null());
    }
}

#[test]
fn malformed_trial_result_fails_before_any_network() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    fs::write(job_dir.join("task__rep-0/result.json"), b"{malformed").expect("corrupt");

    let error = upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options())
        .expect_err("a malformed trial result fails the sweep");
    assert!(matches!(
        error,
        EvalUploadError::Tree(upload::TreeError::MalformedTrialResult(_))
    ));
    assert!(
        hub.calls().is_empty(),
        "the eager parse fails before any network I/O"
    );
}

/// A document over the pinned read bound was never parsed, so it is not an
/// invalid document: the refusal names the document, the bound it hit and the
/// size the file system reported. Every arm that reads an authored document
/// shares the wording, so the job result, the job config and a trial result
/// are all covered.
#[test]
fn oversized_job_documents_name_the_bound_and_their_size() {
    const SIZE: usize = MAX_RESULT_BYTES + 1;
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let client = client(&hub.url).expect("client");
    for (document, job_name) in [
        ("result.json", "oversized-result"),
        ("config.json", "oversized-config"),
        ("task__rep-0/result.json", "oversized-trial"),
    ] {
        let job_dir = dir.path().join(job_name);
        write_tree(&job_dir, &job_id(), job_name, &[TrialDefinition::new(0)]);
        fs::write(job_dir.join(document), vec![b' '; SIZE]).expect("oversize the document");
        let error = upload::upload_job(&client, &job_dir, &options())
            .expect_err("an over-bound document fails the sweep");
        let path = job_dir.join(document);
        assert!(
            matches!(
                &error,
                EvalUploadError::Tree(upload::TreeError::Oversized(_, _))
            ),
            "{document}: expected Oversized, got {error:?}"
        );
        let message = error.to_string();
        assert!(
            message.contains(&format!("'{}'", path.display())),
            "{document}: the refusal must name the document: {message}"
        );
        assert!(
            message.contains(&format!("is {SIZE} bytes")),
            "{document}: the refusal must name the size the file system reported: {message}"
        );
        assert!(
            message.contains(&format!("{MAX_RESULT_BYTES}-byte read bound")),
            "{document}: the refusal must name the bound it hit: {message}"
        );
        assert!(
            message.contains("refused unread"),
            "{document}: the refusal must say the document was refused unread: {message}"
        );
        // The refusal may mention validity only to deny it ("… so it is not
        // invalid"), so the "invalid pinned Harbor" wording is what must be absent.
        assert!(
            !message.contains("invalid pinned Harbor"),
            "{document}: an unread document must not be called an invalid pinned \
             Harbor document: {message}"
        );
    }
    assert!(
        hub.calls().is_empty(),
        "the eager parse fails before any network I/O"
    );
}

#[test]
fn malformed_job_documents_name_the_file_they_rejected() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let client = client(&hub.url).expect("client");

    // `result.json` and `config.json` each fail their own pinned gate; the
    // refusal must name the document so a partial export is attributable.
    for (document, job_name, is_config) in [
        ("result.json", "bad-result", false),
        ("config.json", "bad-config", true),
    ] {
        let job_dir = dir.path().join(job_name);
        write_tree(&job_dir, &job_id(), job_name, &[TrialDefinition::new(0)]);
        fs::write(job_dir.join(document), b"{malformed").expect("corrupt");
        let error = upload::upload_job(&client, &job_dir, &options())
            .expect_err("a malformed job document fails the sweep");
        let message = error.to_string();
        assert!(
            message.contains(&format!("'{}'", job_dir.join(document).display())),
            "the refusal must name the document it rejected ({document}): {message}"
        );
        if is_config {
            assert!(
                matches!(
                    &error,
                    EvalUploadError::Tree(upload::TreeError::MalformedJobConfig(_))
                ),
                "expected MalformedJobConfig, got {error:?}"
            );
        } else {
            assert!(
                matches!(
                    &error,
                    EvalUploadError::Tree(upload::TreeError::MalformedJobResult(_))
                ),
                "expected MalformedJobResult, got {error:?}"
            );
        }
    }
    assert!(
        hub.calls().is_empty(),
        "the eager parse fails before any network I/O"
    );
}

#[test]
fn preflight_requires_result_and_config() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    // `config.json` alone: the `result.json` probe passes, so the refusal must
    // name the config document rather than the result one.
    fs::remove_file(job_dir.join("config.json")).expect("remove");
    let error = upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options())
        .expect_err("missing config.json refuses");
    let message = error.to_string();
    assert!(
        matches!(
            &error,
            EvalUploadError::Tree(upload::TreeError::MissingJobConfig(_))
        ),
        "expected MissingJobConfig, got {error:?}"
    );
    // The operator asked about this directory, so the refusal names it (an
    // `eval upload` loop over many job directories must be attributable) and
    // says what a complete job directory holds.
    assert!(
        message.contains(&format!("'{}'", job_dir.display())),
        "the refusal must name the directory it inspected: {message}"
    );
    assert!(
        message.contains("does not contain config.json"),
        "the refusal must name the missing document: {message}"
    );
    assert!(
        message.contains("<run>/exports/harbor/<profile>/"),
        "the refusal must name where job directories are written: {message}"
    );
    fs::remove_file(job_dir.join("result.json")).expect("remove");
    let error = upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options())
        .expect_err("missing both refuses with result first");
    assert!(matches!(
        error,
        EvalUploadError::Tree(upload::TreeError::MissingJobResult(_))
    ));
    assert!(hub.calls().is_empty());
}

#[test]
fn preflight_names_a_path_that_is_not_a_job_directory() {
    // An absent path or a regular file is not a job directory. An existing
    // directory without artifacts keeps the missing-result classification.
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let client = client(&hub.url).expect("client");

    let absent = dir.path().join("no-such-job");
    let error = upload::upload_job(&client, &absent, &options())
        .expect_err("an absent path is not a job directory");
    let message = error.to_string();
    assert!(
        message.contains(&absent.display().to_string()),
        "the refusal must name the path it rejected: {message}"
    );
    assert!(
        !message.contains("does not contain result.json"),
        "an absent path must not be reported as a missing result.json: {message}"
    );
    assert!(
        matches!(
            error,
            EvalUploadError::Tree(upload::TreeError::NotAJobDir(_))
        ),
        "expected NotAJobDir, got {error:?}"
    );

    let regular = dir.path().join("a-file");
    fs::write(&regular, b"not a directory\n").expect("write");
    let error = upload::upload_job(&client, &regular, &options())
        .expect_err("a regular file is not a job directory");
    let message = error.to_string();
    assert!(
        message.contains(&regular.display().to_string()),
        "the refusal must name the path it rejected: {message}"
    );
    assert!(
        !message.contains("does not contain result.json"),
        "a regular file must not be reported as a missing result.json: {message}"
    );

    assert!(message.contains("<run>/exports/harbor/<profile>/"));
    assert!(message.contains("use a per-profile directory, not the export root"));
    assert!(message.contains(&format!("'{}'", regular.display())));

    let non_job = dir.path().join("eval-run-root");
    fs::create_dir(&non_job).expect("non-job directory");
    let error = upload::upload_job(&client, &non_job, &options())
        .expect_err("an existing non-job directory is missing its result");
    assert!(matches!(
        error,
        EvalUploadError::Tree(upload::TreeError::MissingJobResult(_))
    ));
    // The export root is an existing directory, so it lands in this arm rather
    // than `NotAJobDir`; the refusal must still name the path it rejected and
    // carry the per-profile remedy, or the operator gets no way forward.
    let message = error.to_string();
    assert!(
        message.contains(&non_job.display().to_string()),
        "the refusal must name the path it rejected: {message}"
    );
    assert!(
        message.contains("<run>/exports/harbor/<profile>/"),
        "the refusal must name where job directories are written: {message}"
    );
    assert!(
        message.contains("use a per-profile directory, not the export root"),
        "the refusal must carry the per-profile remedy: {message}"
    );

    // Nothing was sent: the classification happens before any network I/O.
    assert!(hub.calls().is_empty());
}

#[cfg(unix)]
#[test]
fn preflight_accepts_a_symlinked_job_root() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let real = dir.path().join("storage/my-profile");
    write_tree(&real, &job_id(), "my-profile", &[TrialDefinition::new(0)]);
    let linked = dir.path().join("my-profile");
    std::os::unix::fs::symlink(&real, &linked).expect("root symlink");
    let outcome = upload::upload_job(&client(&hub.url).expect("client"), &linked, &options())
        .expect("a root symlink is followed");
    assert_eq!(outcome.uploaded(), 1);
    assert!(outcome.finalized);
    assert!(hub.job_row(&job_id()).is_some());
}

#[cfg(unix)]
#[test]
fn preflight_preserves_metadata_errors_for_roots_and_artifacts() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let client = client(&hub.url).expect("client");
    let root = dir.path().join("loop-root");
    std::os::unix::fs::symlink(&root, &root).expect("self-loop root");
    let job = dir.path().join("my-profile");
    write_tree(&job, &job_id(), "my-profile", &[TrialDefinition::new(0)]);
    let result = job.join("result.json");
    fs::remove_file(&result).expect("remove result");
    std::os::unix::fs::symlink(&result, &result).expect("self-loop result");
    // The `config.json` probe is a separate arm: keep `result.json` intact so
    // the result leg passes and the config leg is the one that fails.
    let config_job = dir.path().join("config-profile");
    write_tree(
        &config_job,
        &job_id(),
        "config-profile",
        &[TrialDefinition::new(0)],
    );
    let config = config_job.join("config.json");
    fs::remove_file(&config).expect("remove config");
    std::os::unix::fs::symlink(&config, &config).expect("self-loop config");
    for (input, expected_path) in [(&root, &root), (&job, &result), (&config_job, &config)] {
        let error = upload::upload_job(&client, input, &options())
            .expect_err("metadata errors refuse before network I/O");
        let message = error.to_string();
        assert!(message.contains("cannot inspect Harbor job path"));
        assert!(!message.contains("does not exist"));
        assert!(!message.contains("does not contain result.json"));
        assert!(matches!(
            error,
            EvalUploadError::Tree(upload::TreeError::Metadata(ref path, _))
                if path == expected_path
        ));
    }
    // Do not rely on chmod behavior: the suite may run as root. The typed
    // cause must also name a permission failure without claiming absence.
    let message =
        upload::TreeError::Metadata(job, std::io::ErrorKind::PermissionDenied).to_string();
    assert!(message.contains("permission denied"));
    assert!(!message.contains("does not exist"));
    assert!(hub.calls().is_empty());
}

#[test]
fn rejected_api_key_fails_closed() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    let mut config = crate::source::hub::config::HubConfig::anonymous().expect("config");
    let publishable = config.packages.publishable_key.clone();
    config.packages =
        crate::source::hub::config::Service::new(&hub.url, publishable).expect("service");
    config.api_key = Some("sk-harbor-wrong_secret".to_owned());
    let client = crate::source::hub::HubClient::with_transport(
        config,
        NoSleep(crate::source::hub::transport::HttpTransport::new().expect("transport")),
    );
    let error = upload::upload_job(&client, &job_dir, &options())
        .expect_err("a rejected key fails the preflight");
    assert!(matches!(error, EvalUploadError::Hub(_)));
    assert!(
        calls_to(&hub.calls(), "/rest/v1/").is_empty(),
        "a rejected key never reaches the tables"
    );
}

#[test]
fn unexpected_trial_missing_dir_member_is_not_archived() {
    // A scratch file dropped in the trial dir never enters the archive (the
    // oracle's allowlist).
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    fs::write(job_dir.join("task__rep-0/scratch.txt"), b"scratch").expect("scratch");
    fs::write(job_dir.join("secret.env"), b"SECRET=1").expect("secret");

    upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options()).expect("upload");
    let trial_id = "11111111-1111-4111-8111-000000000000";
    let archive = hub
        .object(&format!("trials/{trial_id}/trial.tar.gz"))
        .expect("archive");
    let members = tar_members(&archive);
    assert!(!members.contains_key("scratch.txt"));
    let job_archive = hub
        .object(&format!("jobs/{}/job.tar.gz", job_id()))
        .expect("job archive");
    let members = tar_members(&job_archive);
    assert!(!members.contains_key("my-profile/secret.env"));
}

/// Builds a steps-tree trial and asserts the archive's sorted step layout.
#[test]
fn step_entries_archive_sorted() {
    let hub = MockHub::start(API_KEY, orgs());
    let dir = tempfile::tempdir().expect("tempdir");
    let job_dir = dir.path().join("my-profile");
    write_tree(
        &job_dir,
        &job_id(),
        "my-profile",
        &[TrialDefinition::new(0)],
    );
    for step in ["step-b", "step-a"] {
        let agent = job_dir.join("task__rep-0/steps").join(step).join("agent");
        fs::create_dir_all(&agent).expect("step dir");
        fs::write(agent.join("output.txt"), step.as_bytes()).expect("step file");
    }
    upload::upload_job(&client(&hub.url).expect("client"), &job_dir, &options()).expect("upload");
    let trial_id = "11111111-1111-4111-8111-000000000000";
    let archive = hub
        .object(&format!("trials/{trial_id}/trial.tar.gz"))
        .expect("archive");
    let members = tar_members(&archive);
    assert_eq!(
        members.get("steps/step-a/agent/output.txt"),
        Some(&b"step-a".to_vec())
    );
    assert_eq!(
        members.get("steps/step-b/agent/output.txt"),
        Some(&b"step-b".to_vec())
    );
}
