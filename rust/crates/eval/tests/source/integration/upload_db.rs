// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Wire-fake tests for the upload write plane: exact Prefer/on_conflict
//! headers and query parameters (postgrest-py 2.28.2 defaults), the empty
//! ignore-duplicates representation, the finalize confirmation check, the
//! oracle's write retry policy (bearer-expiry refresh + transport retries;
//! never 429/5xx), the PGRST202 legacy org fallback, and the owner-org
//! probe's enumerated-undeployed-signal strictness: any other APIError fails the re-upload (stricter than Python AIPerf).

use std::cell::RefCell;
use std::collections::VecDeque;
use std::time::Duration;

use aiperf_eval::source::hub::transport::{HubRequest, HubResponse, HubTransport};
use aiperf_eval::source::hub::upload::UploadError;
use aiperf_eval::source::hub::upload::rows::{
    HarborJobInsert, HarborTrialArtifactsUpdate, HarborTrialInsert, HarborTrialModelInsert,
};
use aiperf_eval::source::hub::{HubClient, HubError};
use serde_json::{Value, json};

#[derive(Default)]
struct Fake {
    responses: RefCell<VecDeque<Result<HubResponse, HubError>>>,
    requests: RefCell<Vec<HubRequest>>,
    delays: RefCell<Vec<Duration>>,
}

impl Fake {
    fn respond(&self, status: u16, body: Value) {
        self.responses.borrow_mut().push_back(Ok(HubResponse {
            status,
            body: serde_json::to_vec(&body).unwrap(),
            retry_after: None,
            location: None,
            upload_offset: None,
        }));
    }
}

impl HubTransport for &Fake {
    fn send(&self, request: HubRequest) -> Result<HubResponse, HubError> {
        self.requests.borrow_mut().push(request);
        self.responses
            .borrow_mut()
            .pop_front()
            .expect("unexpected wire request")
    }
    fn retry_delay(&self, delay: Duration) {
        self.delays.borrow_mut().push(delay);
    }
}

fn exchange(fake: &Fake, token: &str) {
    fake.respond(200, json!({"access_token": token, "expires_in": 3600}));
}

fn hub_client(fake: &Fake) -> HubClient<&Fake> {
    let mut config = aiperf_eval::source::hub::config::HubConfig::anonymous().unwrap();
    config.api_key = Some("synthetic-personal-key".into());
    HubClient::with_transport(config, fake)
}

fn header<'a>(request: &'a HubRequest, name: &str) -> Option<&'a str> {
    request
        .headers
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.as_str())
}

fn job_insert() -> HarborJobInsert {
    HarborJobInsert {
        id: "12345678-1234-8234-9234-1234567890ab".into(),
        job_name: "profile".into(),
        started_at: "1970-01-01T00:00:00Z".into(),
        config: json!({"job_name": "profile"}),
        visibility: "private".into(),
        org_id: None,
        archive_path: None,
        finished_at: None,
        log_path: None,
        n_planned_trials: None,
    }
}

fn trial_insert() -> HarborTrialInsert {
    HarborTrialInsert {
        id: "abcdef01-2345-8678-9abc-def012345678".into(),
        trial_name: "task__rep-0".into(),
        task_name: "org/task".into(),
        task_content_hash: "a".repeat(64),
        lock: json!({"schema_version": 2}),
        job_id: "12345678-1234-8234-9234-1234567890ab".into(),
        agent_id: "00112233-4455-8677-8899-aabbccddeeff".into(),
        config: json!({"trial_name": "task__rep-0"}),
        started_at: None,
        finished_at: None,
        rewards: None,
        exception_type: None,
        environment_setup_started_at: None,
        environment_setup_finished_at: None,
        agent_setup_started_at: None,
        agent_setup_finished_at: None,
        agent_execution_started_at: None,
        agent_execution_finished_at: None,
        verifier_started_at: None,
        verifier_finished_at: None,
    }
}

#[test]
fn agent_and_model_upserts_carry_merge_duplicates_and_read_back_the_id() {
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(201, json!([{"id": "agent-uuid"}]));
    fake.respond(201, json!([{"id": "model-uuid"}]));
    let client = hub_client(&fake);
    assert_eq!(
        client.upsert_agent("aiperf", "0.14.0").unwrap(),
        "agent-uuid"
    );
    assert_eq!(client.upsert_model("gpt-5.4", None).unwrap(), "model-uuid");
    let requests = fake.requests.borrow();
    assert_eq!(requests[1].url.path(), "/rest/v1/agent");
    assert_eq!(
        header(&requests[1], "Prefer"),
        Some("return=representation,resolution=merge-duplicates")
    );
    assert!(
        requests[1]
            .url
            .query_pairs()
            .any(|(key, value)| key == "on_conflict" && value == "added_by,name,version")
    );
    assert_eq!(requests[2].url.path(), "/rest/v1/model");
    assert!(
        requests[2]
            .url
            .query_pairs()
            .any(|(key, value)| key == "on_conflict" && value == "added_by,name,provider")
    );
    // The provider omission must hold on the wire: the DB default fires.
    assert_eq!(
        serde_json::from_slice::<Value>(&requests[2].body).unwrap(),
        json!({"name": "gpt-5.4"})
    );
}

#[test]
fn an_empty_merge_duplicates_representation_is_a_protocol_error() {
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(201, json!([]));
    let client = hub_client(&fake);
    assert!(matches!(
        client.upsert_agent("aiperf", "0.14.0"),
        Err(UploadError::Hub(HubError::Protocol(_)))
    ));
}

#[test]
fn trial_and_trial_model_inserts_tolerate_the_empty_ignore_duplicates_representation() {
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    // A conflicting ignore-duplicates upsert returns an empty representation
    // (postgrest-py 2.28.2; the oracle never reads it).
    fake.respond(201, json!([]));
    fake.respond(201, json!([]));
    let client = hub_client(&fake);
    client.insert_trial(&trial_insert()).unwrap();
    client
        .insert_trial_model(&HarborTrialModelInsert {
            trial_id: "abcdef01-2345-8678-9abc-def012345678".into(),
            model_id: "ffeeddcc-bbaa-8654-8732-10fedcba9876".into(),
            n_input_tokens: None,
            n_cache_tokens: None,
            n_output_tokens: None,
            cost_usd: None,
        })
        .unwrap();
    let requests = fake.requests.borrow();
    assert_eq!(
        header(&requests[1], "Prefer"),
        Some("return=representation,resolution=ignore-duplicates")
    );
    assert!(
        requests[1]
            .url
            .query_pairs()
            .any(|(key, value)| key == "on_conflict" && value == "id")
    );
    assert!(
        requests[2]
            .url
            .query_pairs()
            .any(|(key, value)| key == "on_conflict" && value == "trial_id,model_id")
    );
}

#[test]
fn trial_finalize_requires_the_confirmed_target_row() {
    let update = HarborTrialArtifactsUpdate {
        archive_path: "trials/abcdef01-2345-8678-9abc-def012345678/trial.tar.gz".into(),
        trajectory_path: None,
    };
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(200, json!([]));
    let client = hub_client(&fake);
    assert!(matches!(
        client.finalize_trial_artifacts("abcdef01-2345-8678-9abc-def012345678", &update),
        Err(UploadError::NotConfirmed(_))
    ));
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(200, json!([{"id": "abcdef01-2345-8678-9abc-def012345678"}]));
    let client = hub_client(&fake);
    client
        .finalize_trial_artifacts("abcdef01-2345-8678-9abc-def012345678", &update)
        .unwrap();
    let requests = fake.requests.borrow();
    assert_eq!(requests[1].method, reqwest::Method::PATCH);
    assert_eq!(
        serde_json::from_slice::<Value>(&requests[1].body).unwrap()["trajectory_path"],
        Value::Null
    );
}

#[test]
fn a_write_refreshes_an_expired_bearer_with_compare_and_clear() {
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(401, json!({"code": "PGRST303", "message": "JWT expired"}));
    exchange(&fake, "jwt-2");
    fake.respond(201, json!([{"id": "job-uuid"}]));
    let client = hub_client(&fake);
    client.insert_job(&job_insert()).unwrap();
    let requests = fake.requests.borrow();
    assert_eq!(requests.len(), 4);
    assert_eq!(header(&requests[3], "Authorization"), Some("Bearer jwt-2"));
    assert_eq!(*fake.delays.borrow(), vec![Duration::from_millis(500)]);
}

#[test]
fn a_write_never_retries_429_or_5xx() {
    for status in [429_u16, 500, 503] {
        let fake = Fake::default();
        exchange(&fake, "jwt-1");
        fake.respond(status, json!({"message": "untrusted body"}));
        let client = hub_client(&fake);
        assert!(matches!(
            client.insert_job(&job_insert()),
            Err(UploadError::Hub(HubError::Http(s))) if s == status
        ));
        assert_eq!(
            fake.requests.borrow().len(),
            2,
            "status {status}: the write must not retry"
        );
        assert!(fake.delays.borrow().is_empty());
    }
}

#[test]
fn write_transport_failures_retry_under_the_oracle_backoff() {
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.responses
        .borrow_mut()
        .push_back(Err(HubError::Transport("connect")));
    fake.respond(201, json!([{"id": "job-uuid"}]));
    let client = hub_client(&fake);
    client.insert_job(&job_insert()).unwrap();
    assert_eq!(fake.requests.borrow().len(), 3);
    assert_eq!(*fake.delays.borrow(), vec![Duration::from_millis(500)]);
}

#[test]
fn list_my_orgs_undeployed_is_the_legacy_fallback_only_without_an_explicit_org() {
    // PGRST202 + no requested org → the legacy no-org_id upload path.
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(
        404,
        json!({"code": "PGRST202", "message": "function not found"}),
    );
    let client = hub_client(&fake);
    assert!(client.resolve_owner_org(None).unwrap().is_none());
    // PGRST202 + explicit --org → a hard refusal, never a silent downgrade.
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(
        404,
        json!({"code": "PGRST202", "message": "function not found"}),
    );
    let client = hub_client(&fake);
    let error = client.resolve_owner_org(Some("research")).unwrap_err();
    assert!(
        matches!(&error, UploadError::OwnerOrg(message) if message.contains("--org") && message.contains("isn't available")),
        "unexpected error: {error}"
    );
    // Any other RPC failure fails closed.
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(400, json!({"code": "PGRST100", "message": "untrusted"}));
    let client = hub_client(&fake);
    assert!(matches!(
        client.resolve_owner_org(None),
        Err(UploadError::Hub(HubError::Http(400)))
    ));
}

#[test]
fn resolve_owner_org_matches_case_insensitively_and_requires_personal_membership() {
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(
        200,
        json!([
            {"id": "personal-id", "name": "alice", "display_name": "Alice", "kind": "personal", "role": "owner"},
            {"id": "team-id", "name": "research", "display_name": "Research Team", "kind": "team", "role": "member"},
        ]),
    );
    let client = hub_client(&fake);
    // Default: the caller's personal org.
    let org = client.resolve_owner_org(None).unwrap().unwrap();
    assert_eq!(org.id, "personal-id");
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(
        200,
        json!([
            {"id": "personal-id", "name": "alice", "display_name": "Alice", "kind": "personal", "role": "owner"},
            {"id": "team-id", "name": "research", "display_name": "Research Team", "kind": "team", "role": "member"},
        ]),
    );
    let client = hub_client(&fake);
    // Explicit org matched by display name, case-insensitively.
    let org = client
        .resolve_owner_org(Some("RESEARCH team"))
        .unwrap()
        .unwrap();
    assert_eq!(org.id, "team-id");
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(
        200,
        json!([{"id": "team-id", "name": "research", "display_name": null, "kind": "team", "role": "member"}]),
    );
    let client = hub_client(&fake);
    // No personal org → the username-claim remedy.
    let error = client.resolve_owner_org(None).unwrap_err();
    assert!(
        matches!(&error, UploadError::OwnerOrg(message) if message
            == "Claim your Harbor username first: https://hub.harborframework.com/onboarding/username"),
        "unexpected error: {error}"
    );
    // A non-member org refusal lists the caller's orgs.
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(
        200,
        json!([{"id": "team-id", "name": "research", "display_name": null, "kind": "team", "role": "member"}]),
    );
    let client = hub_client(&fake);
    let error = client.resolve_owner_org(Some("other")).unwrap_err();
    assert!(
        matches!(&error, UploadError::OwnerOrg(message) if message
            == "You are not a member of organization 'other'. Your organizations: research."),
        "unexpected error: {error}"
    );
}

#[test]
fn owner_org_probe_uses_the_fk_embed_with_the_bare_org_id_fallback() {
    // The embed is visible.
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(
        200,
        json!([{"org_id": "org-1", "organization": {"id": "org-1", "name": "research", "display_name": "Research", "kind": "team"}}]),
    );
    let client = hub_client(&fake);
    let org = client.get_job_owner_org("job-1").unwrap().unwrap();
    assert_eq!(org.id, "org-1");
    assert_eq!(org.name.as_deref(), Some("research"));
    // RLS hides the org row: the bare org_id minimal record.
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(200, json!([{"org_id": "org-2", "organization": null}]));
    let client = hub_client(&fake);
    let org = client.get_job_owner_org("job-1").unwrap().unwrap();
    assert_eq!(org.id, "org-2");
    assert_eq!(org.name, None);
    // A job with no org.
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(200, json!([{"org_id": null, "organization": null}]));
    let client = hub_client(&fake);
    assert!(client.get_job_owner_org("job-1").unwrap().is_none());
}

#[test]
fn owner_org_probe_degrades_only_on_the_enumerated_undeployed_signals() {
    for code in ["PGRST200", "42703"] {
        let fake = Fake::default();
        exchange(&fake, "jwt-1");
        fake.respond(400, json!({"code": code, "message": "not deployed"}));
        let client = hub_client(&fake);
        assert!(
            client.get_job_owner_org("job-1").unwrap().is_none(),
            "{code}: the probe degrades to can't-tell"
        );
    }
    // Labeled strictness divergence (i): any other APIError fails the
    // re-upload; the oracle swallows it and fails the guard open. The probe
    // is a read, so the shared read policy retries the transient 500 first.
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    for _ in 0..3 {
        fake.respond(500, json!({"code": "XX000", "message": "internal"}));
    }
    let client = hub_client(&fake);
    assert!(matches!(
        client.get_job_owner_org("job-1"),
        Err(UploadError::Hub(HubError::Http(500)))
    ));
}

#[test]
fn trial_records_paginate_at_the_pinned_page_size_in_trial_name_order() {
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    let page = (0..1000)
        .map(|index| {
            json!({"id": format!("t-{index:04}"), "trial_name": format!("trial-{index:04}"),
                "task_name": "org/task", "task_content_hash": "a".repeat(64),
                "lock": null, "job_id": "job-1", "agent_id": null, "config": {},
                "started_at": null, "finished_at": null, "rewards": null,
                "exception_type": null, "environment_setup_started_at": null,
                "environment_setup_finished_at": null, "agent_setup_started_at": null,
                "agent_setup_finished_at": null, "agent_execution_started_at": null,
                "agent_execution_finished_at": null, "verifier_started_at": null,
                "verifier_finished_at": null, "archive_path": null, "trajectory_path": null})
        })
        .collect::<Vec<_>>();
    fake.respond(200, json!(page));
    fake.respond(
        200,
        json!([{"id": "t-1000", "trial_name": "trial-1000", "task_name": "org/task",
            "task_content_hash": "a".repeat(64), "lock": null, "job_id": "job-1",
            "agent_id": null, "config": {}, "started_at": null, "finished_at": null,
            "rewards": null, "exception_type": null,
            "environment_setup_started_at": null, "environment_setup_finished_at": null,
            "agent_setup_started_at": null, "agent_setup_finished_at": null,
            "agent_execution_started_at": null, "agent_execution_finished_at": null,
            "verifier_started_at": null, "verifier_finished_at": null,
            "archive_path": "trials/t-1000/trial.tar.gz", "trajectory_path": null}]),
    );
    let client = hub_client(&fake);
    let records = client.list_trial_records("job-1").unwrap();
    assert_eq!(records.len(), 1001);
    assert_eq!(
        records[1000].archive_path.as_deref(),
        Some("trials/t-1000/trial.tar.gz")
    );
    let requests = fake.requests.borrow();
    let query: Vec<(String, String)> = requests[1]
        .url
        .query_pairs()
        .map(|(key, value)| (key.into_owned(), value.into_owned()))
        .collect();
    assert!(query.contains(&("order".into(), "trial_name".into())));
    assert!(query.contains(&("limit".into(), "1000".into())));
    assert!(
        requests[2]
            .url
            .query_pairs()
            .any(|(key, value)| key == "offset" && value == "1000")
    );
    // The full-record select, not the oracle's minimal probe.
    assert!(
        requests[1]
            .url
            .query_pairs()
            .any(|(key, value)| key == "select"
                && value.contains("task_content_hash")
                && value.contains("archive_path"))
    );
}

#[test]
fn job_record_probe_treats_absent_and_rls_hidden_identically() {
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(200, json!([]));
    let client = hub_client(&fake);
    assert!(client.get_job_record("job-1").unwrap().is_none());
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(
        200,
        json!([{"id": "job-1", "job_name": "profile", "started_at": "1970-01-01T00:00:00+00:00",
            "config": {"job_name": "profile"}, "visibility": "private", "archive_path": null,
            "finished_at": null, "log_path": null, "n_planned_trials": 2, "future_column": true}]),
    );
    let client = hub_client(&fake);
    let record = client.get_job_record("job-1").unwrap().unwrap();
    assert_eq!(record.n_planned_trials, Some(2));
    assert_eq!(record.visibility, "private");
    // A missing decision field is a protocol error, never a default.
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(200, json!([{"id": "job-1"}]));
    let client = hub_client(&fake);
    assert!(matches!(
        client.get_job_record("job-1"),
        Err(UploadError::Hub(HubError::Protocol(_)))
    ));
}
