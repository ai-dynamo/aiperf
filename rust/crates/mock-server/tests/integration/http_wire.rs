// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP wire tests for responses, streaming, and Prometheus exposition.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use aiperf_mock_server::MockServerConfig;
use aiperf_mock_server::config::CacheReporting;
use aiperf_mock_server::observability::{MlflowEvent, WandbEvent, WandbUploadKind};
use base64::Engine;
use futures::StreamExt;
use md5::{Digest as _, Md5};
use serde_json::{Value, json};

async fn spawn_server(cfg: MockServerConfig) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let cfg = cfg.apply_flags();
    crate::in_process::serve(
        aiperf_mock_server::app::build_state(cfg).expect("mock-server state builds"),
    )
    .await
}

async fn spawn_server_with_state(
    cfg: MockServerConfig,
) -> (
    SocketAddr,
    Arc<aiperf_mock_server::app::AppState>,
    tokio::task::JoinHandle<()>,
) {
    let cfg = cfg.apply_flags();
    let state = aiperf_mock_server::app::build_state(cfg).expect("mock-server state builds");
    let (bound, handle) = crate::in_process::serve(state.clone()).await;
    (bound, state, handle)
}

#[tokio::test]
async fn inference_auth_decodes_header_values_as_latin1() {
    let cfg = MockServerConfig {
        api_key: Some("é".into()),
        fast: true,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let (addr, handle) = spawn_server(cfg).await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    for bytes in [vec![0xe9], b"Bearer \xe9".to_vec(), "é".as_bytes().to_vec()] {
        let response = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .header(
                "Authorization",
                reqwest::header::HeaderValue::from_bytes(&bytes).unwrap(),
            )
            .json(&json!({"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":2}))
            .send()
            .await
            .unwrap();
        if bytes == "é".as_bytes() {
            assert_eq!(response.status(), 401);
            assert_eq!(
                response.bytes().await.unwrap().as_ref(),
                br#"{"error":"Unauthorized"}"#
            );
        } else {
            assert_eq!(response.status(), 200);
        }
    }
    handle.abort();
}

#[tokio::test]
async fn inference_auth_precedes_capture_and_readiness() {
    let cfg = MockServerConfig {
        api_key: Some("test-secret".into()),
        inference_ready_delay_seconds: 3600.0,
        request_capture_capacity: 4,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let (addr, state, handle) = spawn_server_with_state(cfg).await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let url = format!("http://{addr}/v1/chat/completions");
    let response = client.post(&url).body("{}").send().await.unwrap();
    assert_eq!(response.status(), 401);
    assert_eq!(
        response.bytes().await.unwrap().as_ref(),
        br#"{"error":"Unauthorized"}"#
    );
    assert!(state.request_captures().is_empty());
    let response = client
        .post(&url)
        .bearer_auth("test-secret")
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 503);
    assert_eq!(
        response.bytes().await.unwrap().as_ref(),
        br#"{"error":"Model not ready: workers still loading weights"}"#
    );
    assert_eq!(state.request_captures().len(), 1);
    handle.abort();
}

#[tokio::test]
async fn deterministic_faults_count_per_route_and_match_only_input() {
    let cfg = MockServerConfig {
        fail_request: Some(2),
        fail_when_input_contains: Some("FAIL".into()),
        ..fast_cfg()
    };
    let (addr, server) = spawn_server(cfg).await;
    let client = client();
    let responses = format!("http://{addr}/v1/responses");
    let chat = format!("http://{addr}/v1/chat/completions");
    assert!(
        client
            .get(format!("http://{addr}/health"))
            .send()
            .await
            .unwrap()
            .status()
            .is_success()
    );
    for (url, body, expected) in [
        (
            &responses,
            json!({"model":"FAIL", "input":"first", "max_output_tokens":1}),
            200,
        ),
        (
            &chat,
            json!({"model":"m", "messages":[{"role":"user", "content":"first"}], "max_tokens":1}),
            200,
        ),
        (&responses, json!({"model":"m", "input":"second"}), 400),
        (
            &chat,
            json!({"model":"m", "messages":[{"role":"user", "content":"second"}]}),
            400,
        ),
        (
            &responses,
            json!({"model":"m", "input":[{"role":"user", "content":[{"type":"input_text", "text":"FAIL"}]}]}),
            400,
        ),
        (
            &responses,
            json!({"model":"m", "input":"fourth", "max_output_tokens":1}),
            200,
        ),
    ] {
        let response = client.post(url).json(&body).send().await.unwrap();
        assert_eq!(response.status().as_u16(), expected);
        if expected == 400 {
            assert_eq!(
                response.json::<Value>().await.unwrap()["error"]["type"],
                "invalid_request_error"
            );
        }
    }
    server.abort();
}

#[tokio::test]
async fn deterministic_faults_restrict_route_and_preserve_custom_json_body() {
    let cfg = MockServerConfig {
        fail_request: Some(1),
        fail_endpoint: Some("/v1/responses".into()),
        fail_status: Some(503),
        fail_body: Some(json!({"error":{"message":"custom"}})),
        ..fast_cfg()
    };
    let (addr, server) = spawn_server(cfg).await;
    let client = client();
    let chat = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({"model":"m", "messages":[], "max_tokens":1}))
        .send()
        .await
        .unwrap();
    assert_eq!(chat.status(), 200);
    let failed = client
        .post(format!("http://{addr}/v1/responses"))
        .json(&json!({"model":"m", "input":"first"}))
        .send()
        .await
        .unwrap();
    assert_eq!(failed.status(), 503);
    assert_eq!(
        failed.json::<Value>().await.unwrap(),
        json!({"error":{"message":"custom"}})
    );
    let success = client
        .post(format!("http://{addr}/v1/responses"))
        .json(&json!({"model":"m", "input":"second", "max_output_tokens":1}))
        .send()
        .await
        .unwrap();
    assert_eq!(success.status(), 200);
    server.abort();
}

fn fast_cfg() -> MockServerConfig {
    MockServerConfig {
        fast: true,
        no_tokenizer: true,
        ..MockServerConfig::default()
    }
    .apply_flags()
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap()
}

fn sse_json_values(body: &str) -> Vec<Value> {
    body.split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .filter(|data| data.trim() != "[DONE]")
        .filter_map(|data| serde_json::from_str(data.trim()).ok())
        .collect()
}

// Selection sets and input variable mappings mirror the generated W&B SDK
// operations in core/internal/gql/gql_gen.go, independently of the Rust sender.
fn sdk_wandb_mutation(operation: &str) -> &'static str {
    match operation {
        "UpsertBucket" => {
            r#"
            mutation UpsertBucket ($id:String,$name:String,$project:String,$entity:String,
              $displayName:String,$config:JSONString,$tags:[String!]) {
              upsertBucket(input:{id:$id,name:$name,modelName:$project,entityName:$entity,
                displayName:$displayName,config:$config,tags:$tags}) {
                bucket { id name displayName project { id name entity { id name } } historyLineCount }
                inserted
              }
            }"#
        }
        "CreateRunFiles" => {
            r#"
            mutation CreateRunFiles ($entity:String!,$project:String!,$run:String!,$files:[String!]!) {
              createRunFiles(input:{entityName:$entity,projectName:$project,runName:$run,files:$files}) {
                runID uploadHeaders files { name uploadUrl }
              }
            }"#
        }
        "CreateArtifact" => {
            r#"
            mutation CreateArtifact ($input:CreateArtifactInput!) {
              createArtifact(input:$input) { ... CreatedArtifact }
            }
            fragment CreatedArtifact on CreateArtifactPayload {
              artifact { id state artifactSequence { latestArtifact { id } } }
            }"#
        }
        "CreateArtifactManifest" => {
            r#"
            mutation CreateArtifactManifest ($artifactID:ID!,$baseArtifactID:ID,$name:String!,
              $digest:String!,$entityName:String!,$projectName:String!,$runName:String!,
              $manifestType:ArtifactManifestType!,$includeUpload:Boolean!) {
              createArtifactManifest(input:{artifactID:$artifactID,baseArtifactID:$baseArtifactID,
                name:$name,digest:$digest,entityName:$entityName,projectName:$projectName,
                runName:$runName,type:$manifestType}) {
                artifactManifest { id file { id uploadUrl @include(if:$includeUpload)
                  uploadHeaders @include(if:$includeUpload) } }
              }
            }"#
        }
        "CreateArtifactFiles" => {
            r#"
            mutation CreateArtifactFiles ($input:CreateArtifactFilesInput!) {
              createArtifactFiles(input:$input) {
                files { edges { node { displayName storagePath uploadUrl uploadHeaders
                  uploadMultipartUrls { uploadID uploadUrlParts { partNumber uploadUrl } }
                  artifact { id } } } }
              }
            }"#
        }
        "CommitArtifact" => {
            r#"
            mutation CommitArtifact ($artifactID:ID!) {
              commitArtifact(input:{artifactID:$artifactID}) { artifact { id digest } }
            }"#
        }
        "CompleteMultipartUploadArtifact" => {
            r#"
            mutation CompleteMultipartUploadArtifact ($completeMultipartAction:CompleteMultipartAction!,
              $completedParts:[UploadPartsInput!]!, $artifactID:ID!, $storagePath:String!,
              $uploadID:String!) {
              completeMultipartUploadArtifact(input:{completeMultipartAction:$completeMultipartAction,
                completedParts:$completedParts,artifactID:$artifactID,storagePath:$storagePath,
                uploadID:$uploadID}) {
                digest
              }
            }"#
        }
        _ => panic!("unsupported SDK mock operation: {operation}"),
    }
}

async fn wandb_mutation(
    client: &reqwest::Client,
    addr: SocketAddr,
    operation: &str,
    variables: Value,
) -> reqwest::Response {
    client.post(format!("http://{addr}/graphql"))
        .basic_auth("api", Some("dummy-token"))
        .json(&json!({"operationName": operation, "query": sdk_wandb_mutation(operation), "variables": variables}))
        .send().await.unwrap()
}

fn md5_b64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(Md5::digest(bytes))
}

fn canonical_artifact_digest(entries: &[(&str, &str)]) -> String {
    let mut entries = entries.to_vec();
    entries.sort_by_key(|(name, _)| *name);
    let mut digest = Md5::new();
    digest.update(b"wandb-artifact-manifest-v1\n");
    for (name, file_digest) in entries {
        digest.update(format!("{name}:{file_digest}\n"));
    }
    format!("{:x}", digest.finalize())
}

#[tokio::test]
async fn wandb_online_sdk_shaped_lifecycle_and_version_dedup() {
    let (addr, state, _h) = spawn_server_with_state(fast_cfg()).await;
    let client = client();
    let run = json!({"entity": "team", "project": "bench", "name": "run-1", "config": "{\"model\":{\"value\":\"test\"}}"});
    let response = wandb_mutation(&client, addr, "UpsertBucket", run).await;
    assert_eq!(response.status(), 200);
    let run_body: Value = response.json().await.unwrap();
    assert_eq!(run_body["data"]["upsertBucket"]["bucket"]["name"], "run-1");
    assert_eq!(run_body["data"]["upsertBucket"]["inserted"], true);

    let file_md5 = md5_b64(b"hello");
    assert_eq!(file_md5, "XUFAKrxLKna5cZ2REBfFkg==");
    let first_digest = canonical_artifact_digest(&[("exports/summary.json", &file_md5)]);
    assert_eq!(first_digest, "eff2cc7bea94f520b76f3c6a5ca60b8d");
    let create = |digest: &str| {
        json!({"input": {"entityName": "team", "projectName": "bench", "runName": "run-1",
        "artifactTypeName": "aiperf-run", "artifactCollectionName": "aiperf-run-1", "digest": digest,
        "digestAlgorithm": "MANIFEST_MD5", "enableDigestDeduplication": true}})
    };
    assert_eq!(
        wandb_mutation(&client, addr, "CreateArtifact", create("invalid-digest"))
            .await
            .status(),
        400
    );
    let first: Value = wandb_mutation(&client, addr, "CreateArtifact", create(&first_digest))
        .await
        .json()
        .await
        .unwrap();
    let first_id = first["data"]["createArtifact"]["artifact"]["id"]
        .as_str()
        .unwrap();
    assert_eq!(
        first["data"]["createArtifact"]["artifact"]["state"],
        "PENDING"
    );
    let pending = json!({"artifactID": first_id, "baseArtifactID": null, "name": "wandb_manifest.json", "digest": "",
        "entityName": "team", "projectName": "bench", "runName": "run-1", "manifestType": "FULL", "includeUpload": false});
    let response: Value = wandb_mutation(&client, addr, "CreateArtifactManifest", pending)
        .await
        .json()
        .await
        .unwrap();
    let manifest_id = response["data"]["createArtifactManifest"]["artifactManifest"]["id"]
        .as_str()
        .unwrap();
    let wrong_manifest = wandb_mutation(
        &client,
        addr,
        "CreateArtifactFiles",
        json!({"input": {
        "artifactFiles": [{"artifactID": first_id, "artifactManifestID": "foreign-manifest",
            "name": "exports/summary.json", "md5": file_md5}], "storageLayout": "V2"}}),
    )
    .await;
    assert_eq!(
        wrong_manifest.status(),
        400,
        "foreign manifest cannot register an artifact file"
    );
    let malformed_batch = wandb_mutation(
        &client,
        addr,
        "CreateArtifactFiles",
        json!({"input": {
        "artifactFiles": [
            {"artifactID": first_id, "artifactManifestID": manifest_id,
                "name": "exports/summary.json", "md5": file_md5},
            {"artifactID": first_id, "artifactManifestID": manifest_id,
                "name": "../escape", "md5": file_md5}
        ], "storageLayout": "V2"}}),
    )
    .await;
    assert_eq!(
        malformed_batch.status(),
        400,
        "invalid second entry must reject the whole batch"
    );
    let response: Value = wandb_mutation(&client, addr, "CreateArtifactFiles", json!({"input": {"artifactFiles": [
        {"artifactID": first_id, "artifactManifestID": manifest_id, "name": "exports/summary.json", "md5": file_md5}],
        "storageLayout": "V2"}})).await.json().await.unwrap();
    let file_url =
        response["data"]["createArtifactFiles"]["files"]["edges"][0]["node"]["uploadUrl"]
            .as_str()
            .unwrap();
    assert_eq!(
        response["data"]["createArtifactFiles"]["files"]["edges"][0]["node"]["artifact"]["id"],
        first_id
    );
    assert_eq!(
        client
            .put(file_url)
            .header("x-mock-wandb-upload", "signed")
            .body("hello")
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    let early_commit = wandb_mutation(
        &client,
        addr,
        "CommitArtifact",
        json!({"artifactID": first_id}),
    )
    .await;
    assert_eq!(
        early_commit.status(),
        400,
        "commit must wait for the manifest bytes"
    );
    let manifest = json!({"version": 1, "storagePolicy": "wandb-storage-policy-v1",
        "storagePolicyConfig": {"storageLayout":"V2"}, "contents": {
        "exports/summary.json": {"digest": file_md5, "size": 5, "birthArtifactID": first_id}}});
    let manifest_digest = md5_b64(&serde_json::to_vec(&manifest).unwrap());
    let response: Value = wandb_mutation(&client, addr, "CreateArtifactManifest", json!({
        "artifactID": first_id, "baseArtifactID": null, "name": "wandb_manifest.json", "digest": manifest_digest,
        "entityName": "team", "projectName": "bench", "runName": "run-1", "manifestType": "FULL", "includeUpload": true
    })).await.json().await.unwrap();
    let manifest_url =
        response["data"]["createArtifactManifest"]["artifactManifest"]["file"]["uploadUrl"]
            .as_str()
            .unwrap();
    assert_eq!(
        client
            .put(manifest_url)
            .header("x-mock-wandb-upload", "signed")
            .json(&manifest)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    let response: Value = wandb_mutation(
        &client,
        addr,
        "CommitArtifact",
        json!({"artifactID": first_id}),
    )
    .await
    .json()
    .await
    .unwrap();
    assert_eq!(
        response["data"]["commitArtifact"]["artifact"]["id"],
        first_id
    );
    let dedup: Value = wandb_mutation(&client, addr, "CreateArtifact", create(&first_digest))
        .await
        .json()
        .await
        .unwrap();
    assert_eq!(
        dedup["data"]["createArtifact"]["artifact"]["state"],
        "COMMITTED"
    );
    assert_eq!(dedup["data"]["createArtifact"]["artifact"]["id"], first_id);
    let z_md5 = md5_b64(b"world");
    let a_md5 = md5_b64(b"another");
    let second_digest =
        canonical_artifact_digest(&[("exports/z.json", &z_md5), ("exports/a.json", &a_md5)]);
    let second: Value = wandb_mutation(&client, addr, "CreateArtifact", create(&second_digest))
        .await
        .json()
        .await
        .unwrap();
    assert_ne!(second["data"]["createArtifact"]["artifact"]["id"], first_id);
    assert_eq!(
        second["data"]["createArtifact"]["artifact"]["artifactSequence"]["latestArtifact"]["id"],
        first_id
    );
    let second_id = second["data"]["createArtifact"]["artifact"]["id"]
        .as_str()
        .unwrap();
    let without_base = wandb_mutation(&client, addr, "CreateArtifactManifest", json!({
        "artifactID": second_id, "baseArtifactID": null, "name": "wandb_manifest.json", "digest": "",
        "entityName": "team", "projectName": "bench", "runName": "run-1", "manifestType": "FULL", "includeUpload": false
    })).await;
    assert_eq!(
        without_base.status(),
        400,
        "version two must reference version one's ID"
    );
    let pending: Value = wandb_mutation(&client, addr, "CreateArtifactManifest", json!({
        "artifactID": second_id, "baseArtifactID": first_id, "name": "wandb_manifest.json", "digest": "",
        "entityName": "team", "projectName": "bench", "runName": "run-1", "manifestType": "FULL", "includeUpload": false
    })).await.json().await.unwrap();
    let second_manifest_id = pending["data"]["createArtifactManifest"]["artifactManifest"]["id"]
        .as_str()
        .unwrap();
    let files: Value = wandb_mutation(
        &client,
        addr,
        "CreateArtifactFiles",
        json!({"input": {
            "artifactFiles": [
                {"artifactID": second_id, "artifactManifestID": second_manifest_id,
                    "name": "exports/z.json", "md5": z_md5, "uploadPartsInput": []},
                {"artifactID": second_id, "artifactManifestID": second_manifest_id,
                    "name": "exports/a.json", "md5": a_md5, "uploadPartsInput": []}
            ], "storageLayout": "V2"
        }}),
    )
    .await
    .json()
    .await
    .unwrap();
    let edges = files["data"]["createArtifactFiles"]["files"]["edges"]
        .as_array()
        .unwrap();
    for (edge, bytes) in edges
        .iter()
        .zip([b"world".as_slice(), b"another".as_slice()])
    {
        assert_eq!(edge["node"]["artifact"]["id"], second_id);
        assert_eq!(
            client
                .put(edge["node"]["uploadUrl"].as_str().unwrap())
                .header("x-mock-wandb-upload", "signed")
                .body(bytes.to_vec())
                .send()
                .await
                .unwrap()
                .status(),
            200
        );
    }
    let second_manifest = json!({"version": 1, "storagePolicy":"wandb-storage-policy-v1",
    "storagePolicyConfig":{"storageLayout":"V2"}, "contents": {
        "exports/z.json":{"digest":z_md5,"size":5,"birthArtifactID":second_id},
        "exports/a.json":{"digest":a_md5,"size":7,"birthArtifactID":second_id}
    }});
    let second_manifest_digest = md5_b64(&serde_json::to_vec(&second_manifest).unwrap());
    let completed: Value = wandb_mutation(
        &client,
        addr,
        "CreateArtifactManifest",
        json!({
            "artifactID": second_id, "baseArtifactID": first_id, "name": "wandb_manifest.json",
            "digest": second_manifest_digest, "entityName":"team", "projectName":"bench",
            "runName":"run-1", "manifestType":"FULL", "includeUpload":true
        }),
    )
    .await
    .json()
    .await
    .unwrap();
    assert_eq!(
        completed["data"]["createArtifactManifest"]["artifactManifest"]["id"],
        second_manifest_id
    );
    let second_manifest_url =
        completed["data"]["createArtifactManifest"]["artifactManifest"]["file"]["uploadUrl"]
            .as_str()
            .unwrap();
    assert_eq!(
        client
            .put(second_manifest_url)
            .header("x-mock-wandb-upload", "signed")
            .json(&second_manifest)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    let committed: Value = wandb_mutation(
        &client,
        addr,
        "CommitArtifact",
        json!({"artifactID": second_id}),
    )
    .await
    .json()
    .await
    .unwrap();
    assert_eq!(
        committed["data"]["commitArtifact"]["artifact"]["id"],
        second_id
    );
    let artifacts = state.observability.wandb_artifacts();
    assert_eq!(
        artifacts.len(),
        2,
        "digest dedup must not assign another version"
    );
    assert_eq!(
        artifacts
            .iter()
            .find(|artifact| artifact.id == first_id)
            .unwrap()
            .version,
        0
    );
    assert_eq!(
        artifacts
            .iter()
            .find(|artifact| artifact.id != first_id)
            .unwrap()
            .version,
        1
    );
    assert!(artifacts.iter().all(|artifact| artifact.committed));
    let finished = client
        .post(format!("http://{addr}/files/team/bench/run-1/file_stream"))
        .basic_auth("api", Some("dummy-token"))
        .json(&json!({"complete": true, "exitcode": 0}))
        .send()
        .await
        .unwrap();
    assert_eq!(
        finished.status(),
        200,
        "both artifact versions committed before final exit"
    );

    let events = state.observability.wandb_events();
    assert!(events.iter().any(|event| matches!(event, WandbEvent::Upload { kind: WandbUploadKind::ArtifactFile { name, .. }, body } if name == "exports/summary.json" && body == b"hello")));
    assert!(events.iter().any(|event| matches!(event, WandbEvent::Upload { kind: WandbUploadKind::Manifest { .. }, body } if serde_json::from_slice::<Value>(body).ok().as_ref() == Some(&manifest))));
    assert!(state.observability.wandb_runs().is_empty());
}

#[tokio::test]
async fn wandb_multipart_artifact_upload_round_trips_parts() {
    let (addr, state, _h) = spawn_server_with_state(fast_cfg()).await;
    let client = client();
    let response = wandb_mutation(
        &client,
        addr,
        "UpsertBucket",
        json!({"entity": "team", "project": "bench", "name": "run-mp"}),
    )
    .await;
    assert_eq!(response.status(), 200);

    let part1 = b"hello-";
    let part2 = b"world!";
    let full = b"hello-world!";
    let file_md5 = md5_b64(full);
    let digest = canonical_artifact_digest(&[("exports/records.bin", &file_md5)]);
    let created: Value = wandb_mutation(
        &client,
        addr,
        "CreateArtifact",
        json!({"input": {"entityName": "team", "projectName": "bench", "runName": "run-mp",
        "artifactTypeName": "aiperf-run", "artifactCollectionName": "aiperf-run-mp", "digest": digest,
        "digestAlgorithm": "MANIFEST_MD5", "enableDigestDeduplication": true}}),
    )
    .await
    .json()
    .await
    .unwrap();
    let artifact_id = created["data"]["createArtifact"]["artifact"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    let pending: Value = wandb_mutation(
        &client,
        addr,
        "CreateArtifactManifest",
        json!({"artifactID": artifact_id, "baseArtifactID": null, "name": "wandb_manifest.json",
            "digest": "", "entityName": "team", "projectName": "bench", "runName": "run-mp",
            "manifestType": "FULL", "includeUpload": false}),
    )
    .await
    .json()
    .await
    .unwrap();
    let manifest_id = pending["data"]["createArtifactManifest"]["artifactManifest"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    let part_md5 = |bytes: &[u8]| format!("{:x}", Md5::digest(bytes));
    let entry = |parts: Value| {
        json!({"input": {"artifactFiles": [
            {"artifactID": artifact_id, "artifactManifestID": manifest_id,
                "name": "exports/records.bin", "md5": file_md5, "uploadPartsInput": parts}],
            "storageLayout": "V2"}})
    };
    // Uppercase hex digests are not valid uploadPartsInput.
    assert_eq!(
        wandb_mutation(
            &client,
            addr,
            "CreateArtifactFiles",
            entry(
                json!([{"partNumber": 1, "hexMD5": part_md5(part1).to_uppercase()},
                {"partNumber": 2, "hexMD5": part_md5(part2)}])
            ),
        )
        .await
        .status(),
        400
    );
    // Part numbers must be 1-indexed and contiguous.
    assert_eq!(
        wandb_mutation(
            &client,
            addr,
            "CreateArtifactFiles",
            entry(json!([{"partNumber": 1, "hexMD5": part_md5(part1)},
                {"partNumber": 3, "hexMD5": part_md5(part2)}])),
        )
        .await
        .status(),
        400
    );
    let files: Value = wandb_mutation(
        &client,
        addr,
        "CreateArtifactFiles",
        entry(json!([{"partNumber": 1, "hexMD5": part_md5(part1)},
            {"partNumber": 2, "hexMD5": part_md5(part2)}])),
    )
    .await
    .json()
    .await
    .unwrap();
    let node = &files["data"]["createArtifactFiles"]["files"]["edges"][0]["node"];
    let multipart = &node["uploadMultipartUrls"];
    let upload_id = multipart["uploadID"].as_str().unwrap().to_string();
    let storage_path = node["storagePath"].as_str().unwrap().to_string();
    let part_urls: Vec<(u64, String)> = multipart["uploadUrlParts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|part| {
            (
                part["partNumber"].as_u64().unwrap(),
                part["uploadUrl"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    assert_eq!(part_urls.len(), 2);
    assert_eq!(part_urls[0].0, 1);
    assert_eq!(part_urls[1].0, 2);

    let put_part = |url: &str, bytes: &[u8], declared_md5: Option<String>| {
        let request = client
            .put(url.to_string())
            .header("x-mock-wandb-upload", "signed")
            .body(bytes.to_vec());
        let request = match declared_md5 {
            Some(md5) => request.header("Content-MD5", md5),
            None => request,
        };
        async move { request.send().await.unwrap() }
    };
    // A declared Content-MD5 that does not match the bytes is rejected the way
    // an object store rejects it.
    assert_eq!(
        put_part(&part_urls[0].1, part1, Some(md5_b64(b"wrong")))
            .await
            .status(),
        400
    );
    let response = put_part(&part_urls[0].1, part1, Some(md5_b64(part1))).await;
    assert_eq!(response.status(), 200);
    let etag1 = response.headers()["etag"].to_str().unwrap().to_string();
    assert!(etag1.starts_with('"') && etag1.ends_with('"'));
    // A duplicate part PUT conflicts.
    assert_eq!(
        put_part(&part_urls[0].1, part1, Some(md5_b64(part1)))
            .await
            .status(),
        409
    );

    let complete = |parts: Value| {
        wandb_mutation(
            &client,
            addr,
            "CompleteMultipartUploadArtifact",
            json!({
                "completeMultipartAction": "Complete",
                "completedParts": parts,
                "artifactID": artifact_id,
                "storagePath": storage_path,
                "uploadID": upload_id,
            }),
        )
    };
    // Completing before every offered part has landed is rejected and keeps
    // the session open.
    assert_eq!(
        complete(json!([{"partNumber": 1, "hexMD5": etag1}]))
            .await
            .status(),
        400
    );
    let response = put_part(&part_urls[1].1, part2, Some(md5_b64(part2))).await;
    assert_eq!(response.status(), 200);
    let etag2 = response.headers()["etag"].to_str().unwrap().to_string();
    // Completion must round-trip the issued ETags verbatim.
    assert_eq!(
        complete(json!([{"partNumber": 1, "hexMD5": etag1},
            {"partNumber": 2, "hexMD5": "\"deadbeef\""}]))
        .await
        .status(),
        400
    );
    let done: Value = complete(json!([{"partNumber": 1, "hexMD5": etag1},
        {"partNumber": 2, "hexMD5": etag2}]))
    .await
    .json()
    .await
    .unwrap();
    assert_eq!(
        done["data"]["completeMultipartUploadArtifact"]["digest"],
        file_md5
    );

    let manifest = json!({"version": 1, "storagePolicy": "wandb-storage-policy-v1",
        "storagePolicyConfig": {"storageLayout": "V2"}, "contents": {
        "exports/records.bin": {"digest": file_md5, "size": 12, "birthArtifactID": artifact_id}}});
    let manifest_digest = md5_b64(&serde_json::to_vec(&manifest).unwrap());
    let response: Value = wandb_mutation(
        &client,
        addr,
        "CreateArtifactManifest",
        json!({"artifactID": artifact_id, "baseArtifactID": null, "name": "wandb_manifest.json",
            "digest": manifest_digest, "entityName": "team", "projectName": "bench",
            "runName": "run-mp", "manifestType": "FULL", "includeUpload": true}),
    )
    .await
    .json()
    .await
    .unwrap();
    let manifest_url =
        response["data"]["createArtifactManifest"]["artifactManifest"]["file"]["uploadUrl"]
            .as_str()
            .unwrap();
    assert_eq!(
        client
            .put(manifest_url)
            .header("x-mock-wandb-upload", "signed")
            .json(&manifest)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    let committed: Value = wandb_mutation(
        &client,
        addr,
        "CommitArtifact",
        json!({"artifactID": artifact_id}),
    )
    .await
    .json()
    .await
    .unwrap();
    assert_eq!(
        committed["data"]["commitArtifact"]["artifact"]["id"],
        artifact_id
    );

    let events = state.observability.wandb_events();
    assert!(
        events.iter().any(|event| matches!(event, WandbEvent::Upload { kind: WandbUploadKind::ArtifactFile { name, .. }, body } if name == "exports/records.bin" && body == full)),
        "completion must assemble the part bytes into the artifact file event"
    );
}

#[tokio::test]
async fn wandb_rejects_file_manifest_artifact_and_birth_digest_mismatches() {
    for corruption in ["file", "manifest", "artifact", "birth"] {
        let (addr, state, _h) = spawn_server_with_state(fast_cfg()).await;
        let client = client();
        assert_eq!(
            wandb_mutation(
                &client,
                addr,
                "UpsertBucket",
                json!({"entity":"team","project":"bench","name":"run-bad"})
            )
            .await
            .status(),
            200
        );
        let actual_md5 = md5_b64(b"hello");
        let declared_md5 = if corruption == "file" {
            md5_b64(b"wrong")
        } else {
            actual_md5
        };
        let actual_artifact_digest =
            canonical_artifact_digest(&[("exports/summary.json", &declared_md5)]);
        let declared_artifact_digest = if corruption == "artifact" {
            "11111111111111111111111111111111".to_string()
        } else {
            actual_artifact_digest
        };
        let created: Value = wandb_mutation(
            &client,
            addr,
            "CreateArtifact",
            json!({"input": {
                "entityName":"team","projectName":"bench","runName":"run-bad",
                "artifactTypeName":"aiperf-run","artifactCollectionName":"aiperf-run-bad",
                "digest":declared_artifact_digest,"digestAlgorithm":"MANIFEST_MD5",
                "enableDigestDeduplication":true
            }}),
        )
        .await
        .json()
        .await
        .unwrap();
        let id = created["data"]["createArtifact"]["artifact"]["id"]
            .as_str()
            .unwrap();
        let pending: Value = wandb_mutation(
            &client,
            addr,
            "CreateArtifactManifest",
            json!({
                "artifactID":id,"baseArtifactID":null,"name":"wandb_manifest.json","digest":"",
                "entityName":"team","projectName":"bench","runName":"run-bad",
                "manifestType":"FULL","includeUpload":false
            }),
        )
        .await
        .json()
        .await
        .unwrap();
        let manifest_id = pending["data"]["createArtifactManifest"]["artifactManifest"]["id"]
            .as_str()
            .unwrap();
        let files: Value = wandb_mutation(
            &client,
            addr,
            "CreateArtifactFiles",
            json!({"input": {
                "artifactFiles":[{"artifactID":id,"artifactManifestID":manifest_id,
                    "name":"exports/summary.json","md5":declared_md5,"uploadPartsInput":[]}],
                "storageLayout":"V2"
            }}),
        )
        .await
        .json()
        .await
        .unwrap();
        let file_url =
            files["data"]["createArtifactFiles"]["files"]["edges"][0]["node"]["uploadUrl"]
                .as_str()
                .unwrap();
        assert_eq!(
            client
                .put(file_url)
                .header("x-mock-wandb-upload", "signed")
                .body("hello")
                .send()
                .await
                .unwrap()
                .status(),
            200
        );
        let mut entry = json!({"digest":declared_md5,"size":5,"birthArtifactID":id});
        if corruption == "birth" {
            entry.as_object_mut().unwrap().remove("birthArtifactID");
        }
        let manifest = json!({"version":1,"storagePolicy":"wandb-storage-policy-v1",
            "storagePolicyConfig":{"storageLayout":"V2"},
            "contents":{"exports/summary.json":entry}});
        let actual_manifest_digest = md5_b64(&serde_json::to_vec(&manifest).unwrap());
        let declared_manifest_digest = if corruption == "manifest" {
            md5_b64(b"wrong manifest")
        } else {
            actual_manifest_digest
        };
        let complete: Value = wandb_mutation(
            &client,
            addr,
            "CreateArtifactManifest",
            json!({
                "artifactID":id,"baseArtifactID":null,"name":"wandb_manifest.json",
                "digest":declared_manifest_digest,"entityName":"team","projectName":"bench",
                "runName":"run-bad","manifestType":"FULL","includeUpload":true
            }),
        )
        .await
        .json()
        .await
        .unwrap();
        let manifest_url =
            complete["data"]["createArtifactManifest"]["artifactManifest"]["file"]["uploadUrl"]
                .as_str()
                .unwrap();
        assert_eq!(
            client
                .put(manifest_url)
                .header("x-mock-wandb-upload", "signed")
                .json(&manifest)
                .send()
                .await
                .unwrap()
                .status(),
            200
        );
        let rejected =
            wandb_mutation(&client, addr, "CommitArtifact", json!({"artifactID":id})).await;
        assert_eq!(
            rejected.status(),
            400,
            "{corruption} mismatch committed incorrectly"
        );
        assert!(!state.observability.wandb_artifacts()[0].committed);
        assert!(!state.observability.wandb_events().iter().any(|event|
            matches!(event, WandbEvent::Graphql { operation, .. } if operation == "CommitArtifact")));
    }
}

#[tokio::test]
async fn wandb_online_rejects_bad_identity_unauthorized_upload_and_injected_failure() {
    let (addr, state, _h) = spawn_server_with_state(fast_cfg()).await;
    let client = client();
    assert_eq!(
        client
            .post(format!("http://{addr}/graphql"))
            .json(&json!({"operationName":"UpsertBucket"}))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    for query in [
        "mutation UpsertBucket { UpsertBucket }",
        "mutation UpsertBucket { bogus } # upsertBucket(input:{name:$name,modelName:$project,entityName:$entity}) bucket{project{entity{historyLineCount inserted",
        "mutation UpsertBucket { upsertBucket(input:{name:$name,modelName:$project,entityName:$entity}) { bucket { id } }",
    ] {
        let response = client
            .post(format!("http://{addr}/graphql"))
            .basic_auth("api", Some("dummy-token"))
            .json(&json!({"operationName":"UpsertBucket","query":query,
                "variables":{"entity":"team","project":"bench","name":"run-1"}}))
            .send()
            .await
            .unwrap();
        assert_eq!(
            response.status(),
            400,
            "invalid selection accepted: {query}"
        );
    }
    let invalid_type = sdk_wandb_mutation("UpsertBucket").replace("$name:String", "$name:Int");
    let response = client
        .post(format!("http://{addr}/graphql"))
        .basic_auth("api", Some("dummy-token"))
        .json(&json!({"operationName":"UpsertBucket","query":invalid_type,
            "variables":{"entity":"team","project":"bench","name":"run-1"}}))
        .send()
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        400,
        "wrong declared variable type accepted"
    );
    assert!(state.observability.wandb_events().is_empty());
    let response = wandb_mutation(
        &client,
        addr,
        "UpsertBucket",
        json!({"entity":"team", "project":"bench", "name":"run-1"}),
    )
    .await;
    assert_eq!(response.status(), 200);
    let response = wandb_mutation(&client, addr, "CreateRunFiles", json!({"entity":"other", "project":"bench", "run":"run-1", "files":["media/table/data.table.json"]})).await;
    assert_eq!(response.status(), 400);
    let response: Value = wandb_mutation(&client, addr, "CreateRunFiles", json!({"entity":"team", "project":"bench", "run":"run-1", "files":["media/table/data.table.json"]})).await.json().await.unwrap();
    let url = response["data"]["createRunFiles"]["files"][0]["uploadUrl"]
        .as_str()
        .unwrap();
    assert_eq!(
        client
            .put(url)
            .basic_auth("api", Some("dummy-token"))
            .header("x-mock-wandb-upload", "signed")
            .body("raw table")
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    let response = client
        .post(format!("http://{addr}/files/team/bench/run-1/file_stream"))
        .basic_auth("api", Some("dummy-token"))
        .json(&json!({"uploaded":["media/table/data.table.json"]}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let premature = client
        .post(format!("http://{addr}/files/team/bench/run-1/file_stream"))
        .basic_auth("api", Some("dummy-token"))
        .json(&json!({"complete": true, "exitcode": 0}))
        .send()
        .await
        .unwrap();
    assert_eq!(
        premature.status(),
        400,
        "success cannot precede required raw uploads"
    );
    assert_eq!(
        client
            .put(url)
            .header("x-mock-wandb-upload", "signed")
            .body("raw table")
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    let unacknowledged = client
        .post(format!("http://{addr}/files/team/bench/run-1/file_stream"))
        .basic_auth("api", Some("dummy-token"))
        .json(&json!({"complete": true, "exitcode": 0}))
        .send()
        .await
        .unwrap();
    assert_eq!(
        unacknowledged.status(),
        400,
        "raw PUT alone cannot finalize a run file"
    );
    let response = client.post(format!("http://{addr}/files/team/bench/run-1/file_stream"))
        .basic_auth("api", Some("dummy-token"))
        .json(&json!({"files":{"wandb-history.jsonl":{"offset":0,"content":["{\"summary_metrics\":{\"_type\":\"table-file\"}}"]}},
            "uploaded":["media/table/data.table.json"], "complete":true, "exitcode":0})).send().await.unwrap();
    assert_eq!(response.status(), 200);
    assert!(
        matches!(state.observability.wandb_events().last(), Some(WandbEvent::FileStream { body, .. }) if body["complete"] == true)
    );
    state
        .observability
        .fail_next_wandb("UpsertBucket", reqwest::StatusCode::SERVICE_UNAVAILABLE);
    let response = wandb_mutation(
        &client,
        addr,
        "UpsertBucket",
        json!({"entity":"team", "project":"bench", "name":"run-2"}),
    )
    .await;
    assert_eq!(response.status(), 503);
    assert_eq!(state.observability.wandb_events().len(), 4); // init, create files, upload, stream
}

#[tokio::test]
async fn wandb_artifact_file_batches_bound_each_mutation_not_the_collection() {
    let (addr, state, _h) = spawn_server_with_state(fast_cfg()).await;
    let client = client();
    assert_eq!(
        wandb_mutation(
            &client,
            addr,
            "UpsertBucket",
            json!({"entity":"team", "project":"bench", "name":"run-batch"})
        )
        .await
        .status(),
        200
    );
    let artifact: Value = wandb_mutation(
        &client,
        addr,
        "CreateArtifact",
        json!({"input": {
            "entityName":"team", "projectName":"bench", "runName":"run-batch",
            "artifactTypeName":"aiperf-run", "artifactCollectionName":"aiperf-run-batch",
            "digest":"0123456789abcdef0123456789abcdef", "digestAlgorithm":"MANIFEST_MD5",
            "enableDigestDeduplication":true
        }}),
    )
    .await
    .json()
    .await
    .unwrap();
    let artifact_id = artifact["data"]["createArtifact"]["artifact"]["id"]
        .as_str()
        .unwrap();
    let pending: Value = wandb_mutation(&client, addr, "CreateArtifactManifest", json!({
        "artifactID":artifact_id, "baseArtifactID":null, "name":"wandb_manifest.json", "digest":"",
        "entityName":"team", "projectName":"bench", "runName":"run-batch",
        "manifestType":"FULL", "includeUpload":false
    })).await.json().await.unwrap();
    let manifest_id = pending["data"]["createArtifactManifest"]["artifactManifest"]["id"]
        .as_str()
        .unwrap();
    let specs = |start: usize, count: usize| -> Value {
        json!({"input":{"artifactFiles":(start..start + count).map(|index| json!({
            "artifactID":artifact_id, "artifactManifestID":manifest_id,
            "name":format!("raw/{index:04}.json"), "md5":"1B2M2Y8AsgTpgAmY7PhCfg==",
            "uploadPartsInput":[]
        })).collect::<Vec<_>>(), "storageLayout":"V2"}})
    };
    let oversized = wandb_mutation(&client, addr, "CreateArtifactFiles", specs(0, 513)).await;
    assert_eq!(
        oversized.status(),
        400,
        "one 513-file mutation exceeds the mock's 512 bound"
    );
    let first: Value = wandb_mutation(&client, addr, "CreateArtifactFiles", specs(0, 512))
        .await
        .json()
        .await
        .unwrap();
    assert_eq!(
        first["data"]["createArtifactFiles"]["files"]["edges"]
            .as_array()
            .unwrap()
            .len(),
        512
    );
    for batch in 0..4 {
        let result: Value = wandb_mutation(
            &client,
            addr,
            "CreateArtifactFiles",
            specs(512 + batch * 128, 128),
        )
        .await
        .json()
        .await
        .unwrap();
        assert_eq!(
            result["data"]["createArtifactFiles"]["files"]["edges"]
                .as_array()
                .unwrap()
                .len(),
            128
        );
    }
    assert_eq!(state.observability.wandb_artifacts().len(), 1);
    assert_eq!(state.observability.wandb_events().iter().filter(|event|
        matches!(event, WandbEvent::Graphql { operation, .. } if operation == "CreateArtifactFiles")).count(), 5,
        "only accepted batches are captured");
}

#[tokio::test]
async fn wandb_run_file_dedup_requires_upload_and_filestream_ack() {
    let (addr, state, _h) = spawn_server_with_state(fast_cfg()).await;
    let client = client();
    assert_eq!(
        wandb_mutation(
            &client,
            addr,
            "UpsertBucket",
            json!({"entity":"team", "project":"bench", "name":"run-dedup"})
        )
        .await
        .status(),
        200
    );
    let files = json!({"entity":"team", "project":"bench", "run":"run-dedup",
        "files":["media/table/summary_metrics.table.json"]});
    let first: Value = wandb_mutation(&client, addr, "CreateRunFiles", files.clone())
        .await
        .json()
        .await
        .unwrap();
    let url = first["data"]["createRunFiles"]["files"][0]["uploadUrl"]
        .as_str()
        .unwrap();
    assert_eq!(
        client
            .put(url)
            .header("x-mock-wandb-upload", "signed")
            .body("table bytes")
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    let before_ack: Value = wandb_mutation(&client, addr, "CreateRunFiles", files.clone())
        .await
        .json()
        .await
        .unwrap();
    assert!(
        before_ack["data"]["createRunFiles"]["files"][0]["uploadUrl"].is_string(),
        "unacknowledged bytes cannot be treated as deduplicated"
    );
    let before_ack_url = before_ack["data"]["createRunFiles"]["files"][0]["uploadUrl"]
        .as_str()
        .unwrap();
    assert_eq!(
        client
            .put(before_ack_url)
            .header("x-mock-wandb-upload", "signed")
            .body("table bytes")
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        client
            .post(format!(
                "http://{addr}/files/team/bench/run-dedup/file_stream"
            ))
            .basic_auth("api", Some("dummy-token"))
            .json(&json!({"uploaded":["media/table/summary_metrics.table.json"]}))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    let dedup: Value = wandb_mutation(&client, addr, "CreateRunFiles", files)
        .await
        .json()
        .await
        .unwrap();
    assert!(dedup["data"]["createRunFiles"]["files"][0]["uploadUrl"].is_null());
    assert!(dedup["data"]["createRunFiles"]["uploadHeaders"].is_null());
    assert_eq!(
        client
            .post(format!(
                "http://{addr}/files/team/bench/run-dedup/file_stream"
            ))
            .basic_auth("api", Some("dummy-token"))
            .json(&json!({"complete":true,"exitcode":0}))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        state
            .observability
            .wandb_events()
            .iter()
            .filter(|event| matches!(
                event,
                WandbEvent::Upload {
                    kind: WandbUploadKind::RunFile { .. },
                    ..
                }
            ))
            .count(),
        2
    );
}

#[tokio::test]
async fn health_returns_healthy() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .get(format!("http://{addr}/health"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["status"], "healthy");
    assert!(body["config"].is_object());
}

#[tokio::test]
async fn root_returns_info() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .get(format!("http://{addr}/"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["version"], "2.0.0");
    assert_eq!(body["message"], "AIPerf Mock Server");
}

#[tokio::test]
async fn mock_server_control_routes_mutate_state() {
    let (addr, state, _h) = spawn_server_with_state(fast_cfg()).await;
    assert_eq!(state.profiler_state().starts(), 0);
    assert_eq!(state.profiler_state().stops(), 0);
    assert_eq!(state.prefix_cache_generation(), 0);

    // `/flush_cache` is the oracle's SGLang-compatible alias of
    // `/reset_prefix_cache`.
    for path in [
        "/start_profile",
        "/stop_profile",
        "/reset_prefix_cache",
        "/flush_cache",
    ] {
        let response = client()
            .post(format!("http://{addr}{path}"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200, "path={path}");
    }

    assert_eq!(state.profiler_state().starts(), 1);
    assert_eq!(state.profiler_state().stops(), 1);
    assert_eq!(state.prefix_cache_generation(), 2);
}

#[tokio::test]
async fn mlflow_run_get_returns_the_created_run() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let client = client();
    let tags = json!([
        {"key": "mlflow.runName", "value": "native-mlflow-run"},
        {"key": "benchmark_id", "value": "benchmark-42"},
        {"key": "custom", "value": "retained"}
    ]);

    let create_response = client
        .post(format!("http://{addr}/api/2.0/mlflow/runs/create"))
        .json(&json!({
            "experiment_id": "17",
            "start_time": 1_757_000_000_000_u64,
            "run_name": "native-mlflow-run",
            "tags": tags,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(create_response.status(), 200);
    let create_body: Value = create_response.json().await.unwrap();
    let created_run = &create_body["run"];
    let run_id = created_run["info"]["run_id"].as_str().unwrap();

    assert_eq!(run_id, "mock-run-0");
    assert_eq!(created_run["info"]["experiment_id"], "17");
    assert_eq!(created_run["info"]["run_name"], "native-mlflow-run");
    assert_eq!(
        created_run["info"]["artifact_uri"],
        "mlflow-artifacts:/17/mock-run-0/artifacts"
    );
    assert_eq!(created_run["data"]["tags"], tags);

    let get_response = client
        .get(format!("http://{addr}/api/2.0/mlflow/runs/get"))
        .query(&[("run_id", run_id)])
        .send()
        .await
        .unwrap();
    assert_eq!(get_response.status(), 200);
    let get_body: Value = get_response.json().await.unwrap();
    assert_eq!(get_body["run"], *created_run);
}

#[tokio::test]
async fn mlflow_run_get_rejects_an_unknown_run() {
    let (addr, _h) = spawn_server(fast_cfg()).await;

    let response = client()
        .get(format!("http://{addr}/api/2.0/mlflow/runs/get"))
        .query(&[("run_id", "missing-run")])
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 404);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["error_code"], "RESOURCE_DOES_NOT_EXIST");
}

#[tokio::test]
async fn mlflow_run_get_requires_run_id() {
    let (addr, _h) = spawn_server(fast_cfg()).await;

    let response = client()
        .get(format!("http://{addr}/api/2.0/mlflow/runs/get"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["error_code"], "INVALID_PARAMETER_VALUE");
}

#[tokio::test]
async fn mlflow_event_stream_preserves_run_identity_and_artifact_order() {
    let (addr, state, _h) = spawn_server_with_state(fast_cfg()).await;
    let client = client();

    let create_response = client
        .post(format!("http://{addr}/api/2.0/mlflow/runs/create"))
        .json(&json!({
            "experiment_id": "17",
            "start_time": 1_757_000_000_000_u64,
            "run_name": "ordered-run",
            "tags": [],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(create_response.status(), 200);
    let create_body: Value = create_response.json().await.unwrap();
    let run_id = create_body["run"]["info"]["run_id"].as_str().unwrap();

    let log_response = client
        .post(format!("http://{addr}/api/2.0/mlflow/runs/log-batch"))
        .json(&json!({
            "run_id": run_id,
            "metrics": [{"key": "final.latency", "value": 1.0, "timestamp": 1, "step": 0}],
            "params": [],
            "tags": [],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(log_response.status(), 200);

    let artifact_path = format!("17/{run_id}/artifacts/exports/summary.json");
    let artifact_response = client
        .put(format!(
            "http://{addr}/api/2.0/mlflow-artifacts/artifacts/{artifact_path}"
        ))
        .body(b"summary".to_vec())
        .send()
        .await
        .unwrap();
    assert_eq!(artifact_response.status(), 200);

    let update_response = client
        .post(format!("http://{addr}/api/2.0/mlflow/runs/update"))
        .json(&json!({"run_id": run_id, "status": "FINISHED"}))
        .send()
        .await
        .unwrap();
    assert_eq!(update_response.status(), 200);

    let events = state.observability.mlflow_events();
    assert_eq!(
        events.len(),
        4,
        "unexpected MLflow event stream: {events:?}"
    );
    let MlflowEvent::Request(create_event) = &events[0] else {
        panic!("first event must be runs/create: {events:?}");
    };
    assert_eq!(create_event.route, "runs/create");
    assert_eq!(create_event.response_body["run"]["info"]["run_id"], run_id);
    let MlflowEvent::Request(log_event) = &events[1] else {
        panic!("second event must be runs/log-batch: {events:?}");
    };
    assert_eq!(log_event.route, "runs/log-batch");
    assert_eq!(log_event.body["run_id"], run_id);
    let MlflowEvent::Artifact(artifact_event) = &events[2] else {
        panic!("third event must be an artifact upload: {events:?}");
    };
    assert_eq!(artifact_event.path, artifact_path);
    assert_eq!(artifact_event.body, b"summary");
    let MlflowEvent::Request(update_event) = &events[3] else {
        panic!("fourth event must be runs/update: {events:?}");
    };
    assert_eq!(update_event.route, "runs/update");
    assert_eq!(update_event.body["run_id"], run_id);
    assert_eq!(update_event.body["status"], "FINISHED");
}

#[tokio::test]
async fn mlflow_run_create_and_get_are_thread_safe() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let client = client();
    let mut tasks = Vec::new();

    for index in 0..16 {
        let client = client.clone();
        tasks.push(tokio::spawn(async move {
            let experiment_id = format!("{}", index % 4);
            let run_name = format!("concurrent-run-{index}");
            let tags = json!([
                {"key": "mlflow.runName", "value": run_name},
                {"key": "benchmark_id", "value": format!("benchmark-{index}")}
            ]);
            let create_response = client
                .post(format!("http://{addr}/api/2.0/mlflow/runs/create"))
                .json(&json!({
                    "experiment_id": experiment_id,
                    "start_time": 1_757_000_000_000_u64 + index,
                    "run_name": run_name,
                    "tags": tags,
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(create_response.status(), 200);
            let create_body: Value = create_response.json().await.unwrap();
            let created_run = create_body["run"].clone();
            let run_id = created_run["info"]["run_id"].as_str().unwrap().to_owned();

            let get_response = client
                .get(format!("http://{addr}/api/2.0/mlflow/runs/get"))
                .query(&[("run_id", &run_id)])
                .send()
                .await
                .unwrap();
            assert_eq!(get_response.status(), 200);
            let get_body: Value = get_response.json().await.unwrap();
            assert_eq!(get_body["run"], created_run);

            run_id
        }));
    }

    let mut run_ids = std::collections::BTreeSet::new();
    for task in tasks {
        assert!(run_ids.insert(task.await.unwrap()));
    }
    assert_eq!(run_ids.len(), 16);
}

#[tokio::test]
async fn chat_completions_non_streaming() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], "gpt-4");
    assert!(body["id"].as_str().unwrap().starts_with("chatcmpl-"));
    let usage = &body["usage"];
    assert!(usage["prompt_tokens"].as_u64().unwrap() > 0);
    assert!(usage["completion_tokens"].as_u64().unwrap() > 0);
    assert_eq!(
        body["choices"][0]["message"]["role"].as_str().unwrap(),
        "assistant"
    );
}

#[tokio::test]
async fn chat_completions_streaming() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Stream please"}],
            "stream": true,
            "stream_options": {"include_usage": true},
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let ct = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .unwrap()
        .to_str()
        .unwrap();
    assert!(ct.starts_with("text/event-stream"));

    let mut stream = resp.bytes_stream();
    let mut buf = Vec::new();
    while let Some(chunk) = stream.next().await {
        buf.extend_from_slice(&chunk.unwrap());
    }
    let text = String::from_utf8(buf).unwrap();
    assert!(text.contains("data: "));
    assert!(text.contains("[DONE]"));
    assert!(text.contains("chat.completion.chunk"));
    assert!(text.contains("\"usage\""));
}

/// The `--emit-empty-chat-content` fixture emits one leading
/// explicit empty content chunk (`role=assistant, content=""`) before any
/// generated text, with zero token accounting and no usage by default.
#[tokio::test]
async fn chat_streaming_emits_a_leading_empty_content_chunk_when_opted_in() {
    let (addr, _h) = spawn_server(MockServerConfig {
        no_tokenizer: true,
        emit_empty_chat_content: true,
        ..MockServerConfig::default()
    })
    .await;
    let resp = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Stream please"}],
            "stream": true,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let mut stream = resp.bytes_stream();
    let mut buf = Vec::new();
    while let Some(chunk) = stream.next().await {
        buf.extend_from_slice(&chunk.unwrap());
    }
    let text = String::from_utf8(buf).unwrap();
    let values = sse_json_values(&text);
    let first = values.first().expect("at least one streamed chunk");
    assert_eq!(first["object"], "chat.completion.chunk");
    assert_eq!(first["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(first["choices"][0]["delta"]["content"], "");
    assert!(
        first.get("usage").is_none(),
        "the empty chunk carries no usage: {first}"
    );
    assert!(
        values
            .iter()
            .any(|value| value["choices"][0]["delta"]["content"]
                .as_str()
                .is_some_and(|content| !content.is_empty())),
        "a later chunk still carries the generated content"
    );

    let resp = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Stream please"}],
            "stream": true,
            "stream_options": {"continuous_usage_stats": true},
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let mut stream = resp.bytes_stream();
    let mut buf = Vec::new();
    while let Some(chunk) = stream.next().await {
        buf.extend_from_slice(&chunk.unwrap());
    }
    let text = String::from_utf8(buf).unwrap();
    let values = sse_json_values(&text);
    let first = values.first().expect("continuous-usage empty opener");
    assert_eq!(first["choices"][0]["delta"]["content"], "");
    assert_eq!(first["usage"]["completion_tokens"], 0);
}

#[tokio::test]
async fn messages_non_streaming_returns_anthropic_message() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/messages"))
        .header("x-api-key", "test")
        .header("anthropic-version", "2023-06-01")
        .json(&json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 8,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["type"], "message");
    assert_eq!(body["model"], "mock-model");
    assert!(body["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(body["role"], "assistant");
    assert_eq!(body["content"][0]["type"], "text");
    assert!(body["usage"]["input_tokens"].as_u64().unwrap() > 0);
    assert!(body["usage"]["output_tokens"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn messages_streaming_returns_anthropic_events() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/messages"))
        // The route mirrors the real API's required version header.
        .header("anthropic-version", "2023-06-01")
        .json(&json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Stream please"}],
            "max_tokens": 8,
            "stream": true,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert!(
        resp.headers()
            .get(reqwest::header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("text/event-stream")
    );

    let text = String::from_utf8(resp.bytes().await.unwrap().to_vec()).unwrap();
    assert!(text.contains(r#"event: message_start"#));
    assert!(text.contains(r#""type":"content_block_delta""#));
    assert!(text.contains(r#""type":"message_delta""#));
    assert!(text.contains(r#"event: message_stop"#));
}

#[tokio::test]
async fn audio_transcriptions_accept_multipart_file_and_fields() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let boundary = "aiperf-audio-test-boundary";
    let body = format!(
        concat!(
            "--{boundary}\r\n",
            "Content-Disposition: form-data; name=\"model\"\r\n\r\n",
            "whisper-1\r\n",
            "--{boundary}\r\n",
            "Content-Disposition: form-data; name=\"language\"\r\n\r\n",
            "en\r\n",
            "--{boundary}\r\n",
            "Content-Disposition: form-data; name=\"temperature\"\r\n\r\n",
            "0.0\r\n",
            "--{boundary}\r\n",
            "Content-Disposition: form-data; name=\"file\"; filename=\"sample.wav\"\r\n",
            "Content-Type: audio/wav\r\n\r\n",
            "RIFFmock-audio\r\n",
            "--{boundary}--\r\n"
        ),
        boundary = boundary
    );
    let resp = client()
        .post(format!("http://{addr}/v1/audio/transcriptions"))
        .header(
            reqwest::header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    // Oracle-shape response: cycled "transcribe" content, upload
    // byte echo, and prompt_tokens forced to 0.
    assert_eq!(body["text"], "transcri");
    assert_eq!(body["input_audio_bytes"], 14);
    assert_eq!(body["language"], "en");
    assert_eq!(body["temperature"], 0.0);
    assert_eq!(
        body["usage"],
        json!({"prompt_tokens": 0, "completion_tokens": 2, "total_tokens": 2})
    );
}

#[tokio::test]
async fn audio_transcriptions_reject_malformed_multipart_after_file() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let boundary = "aiperf-audio-malformed-boundary";
    let body = format!(
        concat!(
            "--{boundary}\r\n",
            "Content-Disposition: form-data; name=\"file\"; filename=\"sample.wav\"\r\n",
            "Content-Type: audio/wav\r\n\r\n",
            "RIFFmock-audio\r\n",
            "--{boundary}\r\n",
            "not-a-valid-header\r\n\r\n",
            "broken\r\n",
            "--{boundary}--\r\n"
        ),
        boundary = boundary
    );
    let response = client()
        .post(format!("http://{addr}/v1/audio/transcriptions"))
        .header(
            reqwest::header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
    let body: Value = response.json().await.unwrap();
    assert!(
        body["detail"]
            .as_str()
            .is_some_and(|detail| detail.starts_with("invalid audio multipart: ")),
        "{body}"
    );
}

#[tokio::test]
async fn text_completions_non_streaming() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/completions"))
        .json(&json!({ "model": "gpt-4", "prompt": "Hello world" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["object"], "text_completion");
    assert!(body["id"].as_str().unwrap().starts_with("cmpl-"));
    assert!(body["choices"][0]["text"].is_string());
}

#[tokio::test]
async fn text_completions_streaming_with_usage() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/completions"))
        .json(&json!({
            "model": "gpt-4",
            "prompt": "Streaming text please",
            "stream": true,
            "stream_options": {"include_usage": true},
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let text = resp.text().await.unwrap();
    assert!(text.contains("data: "));
    assert!(text.contains("[DONE]"));
    assert!(text.contains("\"usage\""));
}

#[tokio::test]
async fn text_completions_continuous_usage_is_independent_of_terminal_usage() {
    let cfg = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        fixed_output_tokens: Some(6),
        ..MockServerConfig::default()
    };
    let (addr, _h) = spawn_server(cfg).await;
    let body = client()
        .post(format!("http://{addr}/v1/completions"))
        .json(&json!({
            "model": "gpt-4",
            "prompt": "continuous usage",
            "stream": true,
            "stream_options": {
                "include_usage": false,
                "continuous_usage_stats": true,
            },
            "mock_first_chunk_tokens": 3,
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let frames = sse_json_values(&body);
    let content = frames
        .iter()
        .filter(|frame| {
            frame["choices"][0]["text"]
                .as_str()
                .is_some_and(|text| !text.is_empty())
        })
        .collect::<Vec<_>>();

    assert_eq!(content.len(), 4);
    assert_eq!(
        content
            .iter()
            .map(|frame| frame["usage"]["completion_tokens"].as_u64())
            .collect::<Vec<_>>(),
        [Some(3), Some(4), Some(5), Some(6)]
    );
    assert!(frames.iter().all(|frame| frame["choices"] != json!([])));
    assert!(body.ends_with("data: [DONE]\n\n"));
}

#[tokio::test]
async fn embeddings_returns_768_dim() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/embeddings"))
        .json(&json!({ "model": "emb", "input": ["hello", "world"] }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["object"], "list");
    let data = body["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    assert_eq!(data[0]["embedding"].as_array().unwrap().len(), 768);
    let resp2 = client()
        .post(format!("http://{addr}/v1/embeddings"))
        .json(&json!({ "model": "emb", "input": ["hello"] }))
        .send()
        .await
        .unwrap();
    let body2: Value = resp2.json().await.unwrap();
    assert_eq!(body2["data"][0]["embedding"], data[0]["embedding"]);
}

#[tokio::test]
async fn ollama_embed_returns_one_deterministic_vector_per_input() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let batch = client()
        .post(format!("http://{addr}/api/embed"))
        .json(&json!({ "model": "nomic-embed-text", "input": ["alpha", "beta"] }))
        .send()
        .await
        .unwrap();
    assert_eq!(batch.status(), 200);
    let batch: Value = batch.json().await.unwrap();
    assert_eq!(batch["model"], "nomic-embed-text");
    let vectors = batch["embeddings"].as_array().unwrap();
    assert_eq!(vectors.len(), 2);
    assert_eq!(vectors[0].as_array().unwrap().len(), 768);

    let single = client()
        .post(format!("http://{addr}/api/embed"))
        .json(&json!({ "model": "nomic-embed-text", "input": "alpha" }))
        .send()
        .await
        .unwrap();
    assert_eq!(single.status(), 200);
    let single: Value = single.json().await.unwrap();
    assert_eq!(single["embeddings"].as_array().unwrap().len(), 1);
    assert_eq!(single["embeddings"][0], vectors[0]);
}

#[tokio::test]
async fn ollama_embed_honors_requested_dimensions() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let response = client()
        .post(format!("http://{addr}/api/embed"))
        .json(&json!({
            "model": "nomic-embed-text",
            "input": "alpha",
            "dimensions": 16,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["embeddings"][0].as_array().map(Vec::len), Some(16));
}

#[tokio::test]
async fn ollama_embed_caps_dimensions_at_its_base_vector_width() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let response = client()
        .post(format!("http://{addr}/api/embed"))
        .json(&json!({
            "model": "nomic-embed-text",
            "input": "alpha",
            "dimensions": 769,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["embeddings"][0].as_array().map(Vec::len), Some(768));
}

#[tokio::test]
async fn ollama_embed_ignores_nonpositive_dimensions() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let response = client()
        .post(format!("http://{addr}/api/embed"))
        .json(&json!({
            "model": "nomic-embed-text",
            "input": "alpha",
            "dimensions": -1,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["embeddings"][0].as_array().map(Vec::len), Some(768));
}

#[tokio::test]
async fn ollama_embed_rejects_excessive_input_batches() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let response = client()
        .post(format!("http://{addr}/api/embed"))
        .json(&json!({
            "model": "nomic-embed-text",
            "input": vec!["alpha"; 1025],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn ollama_embeddings_returns_legacy_single_vector() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let response = client()
        .post(format!("http://{addr}/api/embeddings"))
        .json(&json!({ "model": "nomic-embed-text", "prompt": "alpha" }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["embedding"].as_array().unwrap().len(), 768);

    let metrics = client()
        .get(format!("http://{addr}/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics.contains("/api/embeddings"));
    assert!(metrics.contains("aiperf_mock_embeddings_generated"));
}

#[tokio::test]
async fn ollama_embedding_routes_reject_invalid_input_shapes() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    for (path, body) in [
        (
            "/api/embed",
            json!({ "model": "nomic-embed-text", "input": 42 }),
        ),
        (
            "/api/embeddings",
            json!({ "model": "nomic-embed-text", "prompt": ["alpha"] }),
        ),
        (
            "/api/embed",
            json!({ "model": "nomic-embed-text", "input": "alpha", "options": [] }),
        ),
        (
            "/api/embeddings",
            json!({ "model": "nomic-embed-text", "prompt": "alpha", "keep_alive": {} }),
        ),
        (
            "/api/embed",
            json!({
                "model": "nomic-embed-text",
                "input": "alpha",
                "keep_alive": "999999999999999999999999999h",
            }),
        ),
        (
            "/api/embed",
            json!({
                "model": "nomic-embed-text",
                "input": "alpha",
                "keep_alive": "-9223372036854775809ns",
            }),
        ),
        (
            "/api/embed",
            json!({ "model": "nomic-embed-text", "input": "alpha", "keep_alive": "+" }),
        ),
        (
            "/api/embed",
            json!({ "model": "nomic-embed-text", "input": "alpha", "keep_alive": "-" }),
        ),
    ] {
        let response = client()
            .post(format!("http://{addr}{path}"))
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 422, "path={path}");
    }
}

#[tokio::test]
async fn ollama_embedding_routes_accept_go_duration_boundaries_and_symbols() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let response = client()
        .post(format!("http://{addr}/api/embed"))
        .json(&json!({
            "model": "nomic-embed-text",
            "input": "alpha",
            "keep_alive": "-9223372036854775808ns",
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);

    let response = client()
        .post(format!("http://{addr}/api/embed"))
        .json(&json!({
            "model": "nomic-embed-text",
            "input": "alpha",
            "keep_alive": "1μs",
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
}

#[tokio::test]
async fn ollama_embedding_routes_allow_empty_loading_requests() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    for (path, body, key) in [
        (
            "/api/embed",
            json!({ "model": "nomic-embed-text" }),
            "embeddings",
        ),
        (
            "/api/embed",
            json!({ "model": "nomic-embed-text", "input": "" }),
            "embeddings",
        ),
        (
            "/api/embeddings",
            json!({ "model": "nomic-embed-text" }),
            "embedding",
        ),
        (
            "/api/embeddings",
            json!({ "model": "nomic-embed-text", "prompt": "" }),
            "embedding",
        ),
    ] {
        let response = client()
            .post(format!("http://{addr}{path}"))
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200, "path={path}");
        let response: Value = response.json().await.unwrap();
        assert_eq!(response[key], json!([]), "path={path}");
    }
}

#[tokio::test]
async fn nim_ranking_sorts_by_score() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/ranking"))
        .json(&json!({
            "model": "reranker",
            "query": {"text": "q"},
            "passages": [{"text": "p1"}, {"text": "p2"}, {"text": "p3"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    let rankings = body["rankings"].as_array().unwrap();
    assert_eq!(rankings.len(), 3);
    let scores: Vec<f64> = rankings
        .iter()
        .map(|r| r["relevance_score"].as_f64().unwrap())
        .collect();
    assert!(scores.windows(2).all(|w| w[0] >= w[1]));
}

#[tokio::test]
async fn hf_tei_rerank() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/rerank"))
        .json(&json!({
            "query": "q",
            "texts": ["a", "b"],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["results"].as_array().unwrap().len(), 2);
}

#[tokio::test]
async fn cohere_rerank() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v2/rerank"))
        .json(&json!({
            "query": "q",
            "documents": ["a", "b", "c"],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["results"].as_array().unwrap().len(), 3);
}

#[tokio::test]
async fn tgi_generate_non_streaming() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/generate"))
        .json(&json!({
            "inputs": "Hello",
            "parameters": {"max_new_tokens": 10}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert!(body["generated_text"].is_string());
}

#[tokio::test]
async fn tgi_generate_streaming() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/generate_stream"))
        .json(&json!({
            "inputs": "Hello world",
            "parameters": {"max_new_tokens": 10}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let text = resp.text().await.unwrap();
    assert!(text.contains("token"));
    assert!(text.contains("generated_text"));
}

#[tokio::test]
async fn image_generation_b64() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/images/generations"))
        .json(&json!({
            "prompt": "a cat",
            "model": "flux",
            "n": 2,
            "response_format": "b64_json",
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    let data = body["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    assert!(data[0]["b64_json"].is_string());
}

#[tokio::test]
async fn image_retrieval() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/image/infer"))
        .json(&json!({
            "input": [{"type": "image_url", "url": "https://x/y.jpg"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    let data = body["data"].as_array().unwrap();
    assert_eq!(data.len(), 1);
    assert!(data[0]["bounding_boxes"].is_object());
}

#[tokio::test]
async fn custom_multimodal() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/custom-multimodal"))
        .json(&json!({
            "modality_bundle": {
                "text_fragments": ["hello"],
                "visual_assets": {"images": [], "videos": []},
                "audio_streams": []
            },
            "inference_params": {"model_id": "mm"}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert!(body["text"].is_string());
    assert!(body["completion"]["metadata"]["tokens_used"].is_object());
}

#[tokio::test]
async fn solido_rag() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/rag/api/prompt"))
        .json(&json!({
            "query": ["what is ai"],
            "inference_model": "solido-model",
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert!(body["content"].is_string());
    assert!(body["sources"].is_array());
}

#[tokio::test]
async fn prometheus_metrics_endpoints_all_return_text() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let _ = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({"model": "m1", "messages": [{"role":"user","content":"hi"}]}))
        .send()
        .await
        .unwrap();

    for (path, marker) in [
        ("/metrics", "aiperf_mock_requests_total"),
        ("/vllm/metrics", "vllm:e2e_request_latency_seconds"),
        ("/sglang/metrics", "sglang:e2e_request_latency_seconds"),
        ("/trtllm/metrics", "trtllm:e2e_request_latency_seconds"),
        (
            "/dynamo_frontend/metrics",
            "dynamo_frontend_request_duration_seconds",
        ),
        (
            "/dynamo_component/prefill/metrics",
            "dynamo_component_request_duration_seconds",
        ),
        (
            "/dynamo_component/decode/metrics",
            "dynamo_component_request_duration_seconds",
        ),
    ] {
        let r = client()
            .get(format!("http://{addr}{path}"))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 200, "path={path}");
        let body = r.text().await.unwrap();
        assert!(
            body.contains(marker),
            "expected marker {marker} in {path}, got:\n{body}"
        );
    }
}

#[tokio::test]
async fn dcgm_metrics_endpoints() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    for i in 1..=2 {
        let r = client()
            .get(format!("http://{addr}/dcgm{i}/metrics"))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 200, "i={i}");
        let body = r.text().await.unwrap();
        assert!(body.contains("DCGM_FI_DEV_GPU_UTIL"));
        assert!(body.contains("DCGM_FI_DEV_POWER_USAGE"));
    }
    let r = client()
        .get(format!("http://{addr}/dcgm3/metrics"))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 404);
}

#[tokio::test]
async fn error_injection() {
    let cfg = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        error_rate: 100.0,
        random_seed: Some(42),
        ..MockServerConfig::default()
    };
    let (addr, _h) = spawn_server(cfg).await;
    let r = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({ "model": "m", "messages": [{"role":"user","content":"x"}] }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 500);
    let body: Value = r.json().await.unwrap();
    assert_eq!(body["detail"], "Simulated error (status 500)");
}

#[tokio::test]
async fn error_injection_status_code_menu_and_retry_after() {
    let cfg = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        error_rate: 100.0,
        error_status_codes: vec![429],
        error_retry_after: 7,
        random_seed: Some(42),
        ..MockServerConfig::default()
    };
    let (addr, _h) = spawn_server(cfg).await;
    let r = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({ "model": "m", "messages": [{"role":"user","content":"x"}] }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 429);
    assert_eq!(
        r.headers().get("retry-after").and_then(|v| v.to_str().ok()),
        Some("7"),
        "429 must carry the configured Retry-After header"
    );
    let body: Value = r.json().await.unwrap();
    assert_eq!(body["detail"], "Simulated error (status 429)");
}

#[tokio::test]
async fn error_injection_midstream_sse() {
    let cfg = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        error_midstream_rate: 1.0,
        random_seed: Some(42),
        ..MockServerConfig::default()
    };
    let (addr, _h) = spawn_server(cfg).await;
    let body = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "m",
            "stream": true,
            "messages": [{"role":"user","content":"a longer prompt to force several output tokens"}],
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        body.contains("event: error"),
        "mid-stream body must carry an SSE error frame, got: {body:?}"
    );
    assert!(
        !body.contains("[DONE]"),
        "mid-stream error must not send the [DONE] sentinel, got: {body:?}"
    );
    assert!(
        body.contains("chat.completion.chunk"),
        "mid-stream body should include partial token frames, got: {body:?}"
    );
}

#[tokio::test]
async fn error_injection_keeps_continuous_usage_without_terminal_usage() {
    let cfg = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        fixed_output_tokens: Some(6),
        error_midstream_rate: 1.0,
        random_seed: Some(42),
        ..MockServerConfig::default()
    };
    let (addr, _h) = spawn_server(cfg).await;
    let body = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "m",
            "stream": true,
            "stream_options": {
                "include_usage": true,
                "continuous_usage_stats": true,
            },
            "mock_first_chunk_tokens": 3,
            "messages": [{"role":"user","content":"error after generated content"}],
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let frames = sse_json_values(&body);
    let content = frames
        .iter()
        .filter(|frame| {
            frame["choices"][0]["delta"]["content"]
                .as_str()
                .is_some_and(|text| !text.is_empty())
        })
        .collect::<Vec<_>>();

    assert_eq!(content.len(), 1);
    assert_eq!(content[0]["usage"]["completion_tokens"], 3);
    assert!(body.contains("event: error\n"));
    assert!(!body.contains("data: [DONE]"));
    assert!(frames.iter().all(|frame| frame["choices"] != json!([])));
}

#[tokio::test]
async fn anthropic_honors_min_tokens_and_ignore_eos_on_the_wire() {
    let (addr, server) = spawn_server(fast_cfg()).await;
    for extra in [json!({"min_tokens": 12}), json!({"ignore_eos": true})] {
        let mut request = json!({
            "model": "m",
            "max_tokens": 12,
            "messages": [{"role":"user","content":"hello"}]
        });
        request
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let response = client()
            .post(format!("http://{addr}/v1/messages"))
            .header("anthropic-version", "2023-06-01")
            .json(&request)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["usage"]["output_tokens"], 12, "{body}");
        assert_eq!(body["stop_reason"], "max_tokens", "{body}");
    }
    server.abort();
}

#[tokio::test]
async fn reasoning_only_chat_streams_emit_terminal_finish_reason() {
    for (mode, mut config, continuous) in [
        ("fast", fast_cfg(), false),
        ("continuous", fast_cfg(), true),
        (
            "timed",
            MockServerConfig {
                no_tokenizer: true,
                ttft: 0.0,
                itl: 0.0,
                ..MockServerConfig::default()
            },
            false,
        ),
    ] {
        config.fast = mode != "timed";
        let (addr, server) = spawn_server(config).await;
        let mut request = json!({
            "model": "openai/gpt-oss-120b",
            "messages": [{"role":"user","content":"solve carefully"}],
            "max_tokens": 5,
            "stream": true
        });
        if continuous {
            request["stream_options"] = json!({"continuous_usage_stats": true});
        }
        let response = client()
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&request)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200, "{mode}");
        let text = response.text().await.unwrap();
        let frames = sse_json_values(&text);
        let choice_frames: Vec<_> = frames
            .iter()
            .filter(|frame| !frame["choices"].as_array().unwrap().is_empty())
            .collect();
        assert!(!choice_frames.is_empty(), "{mode}: {text}");
        let finish_frames: Vec<_> = choice_frames
            .iter()
            .filter(|frame| !frame["choices"][0]["finish_reason"].is_null())
            .collect();
        assert_eq!(finish_frames.len(), 1, "{mode}: {frames:?}");
        assert!(
            std::ptr::eq(*finish_frames[0], *choice_frames.last().unwrap()),
            "{mode}: terminal reason must be on the last reasoning chunk"
        );
        assert_eq!(finish_frames[0]["choices"][0]["finish_reason"], "length");
        for frame in &choice_frames {
            assert!(frame["choices"][0]["delta"]["reasoning_content"].is_string());
        }
        if continuous {
            let usage = frames.last().unwrap();
            assert_eq!(usage["usage"]["completion_tokens"], 5, "{frames:?}");
        }
        server.abort();
    }
}

#[tokio::test]
async fn reasoning_model_includes_reasoning_content() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let r = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "openai/gpt-oss-120b",
            "messages": [{"role":"user","content":"solve this problem carefully"}],
            "max_completion_tokens": 600,
            "reasoning_effort": "low",
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let body: Value = r.json().await.unwrap();
    let msg = &body["choices"][0]["message"];
    assert!(msg["reasoning_content"].is_string());
    let details = &body["usage"]["completion_tokens_details"];
    assert!(details.is_object());
    assert!(details["reasoning_tokens"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn deterministic_embeddings_across_requests() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let a = client()
        .post(format!("http://{addr}/v1/embeddings"))
        .json(&json!({ "model": "e", "input": "deterministic-text" }))
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    let b = client()
        .post(format!("http://{addr}/v1/embeddings"))
        .json(&json!({ "model": "e", "input": "deterministic-text" }))
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(a["data"][0]["embedding"], b["data"][0]["embedding"]);
}

#[tokio::test]
async fn ignore_eos_produces_exact_max_tokens() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let r = client()
        .post(format!("http://{addr}/v1/completions"))
        .json(&json!({
            "model": "m",
            "prompt": "hello world",
            "max_tokens": 42,
            "ignore_eos": true,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let body: Value = r.json().await.unwrap();
    let completion_tokens = body["usage"]["completion_tokens"].as_u64().unwrap();
    assert_eq!(completion_tokens, 42);
    assert_eq!(body["choices"][0]["finish_reason"], "length");
}

#[tokio::test]
async fn fast_mode_has_near_zero_ttft() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let start = std::time::Instant::now();
    let r = client()
        .post(format!("http://{addr}/v1/completions"))
        .json(&json!({
            "model": "m",
            "prompt": "short",
            "max_tokens": 10,
            "ignore_eos": true,
        }))
        .send()
        .await
        .unwrap();
    let elapsed = start.elapsed();
    assert_eq!(r.status(), 200);
    assert!(elapsed < Duration::from_millis(500), "elapsed={elapsed:?}");
}

#[tokio::test]
async fn dcgm_load_updates_on_completions() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    for _ in 0..3 {
        let _ = client()
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({"model": "m", "messages": [{"role":"user","content":"abc"}]}))
            .send()
            .await
            .unwrap();
    }
    let r = client()
        .get(format!("http://{addr}/dcgm1/metrics"))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let body = r.text().await.unwrap();
    assert!(body.contains("DCGM_FI_DEV_GPU_UTIL"));
}

#[tokio::test]
async fn empty_prompt_still_yields_output() {
    // An empty prompt still generates output tokens so a NativeGraph start
    // node with no extractable text is classified as Completed, not Failed.
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let r = client()
        .post(format!("http://{addr}/v1/completions"))
        .json(&json!({ "model": "m", "prompt": "" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let body: Value = r.json().await.unwrap();
    let u = &body["usage"];
    assert_eq!(u["prompt_tokens"].as_u64().unwrap(), 0);
    assert!(u["completion_tokens"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn chat_streaming_records_streaming_metric() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "m",
            "messages": [{"role":"user","content":"stream"}],
            "stream": true,
        }))
        .send()
        .await
        .unwrap();
    let _ = resp.text().await.unwrap();
    let m = client()
        .get(format!("http://{addr}/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(m.contains("aiperf_mock_streaming_requests_total"));
}

#[tokio::test]
async fn fast_cfg_zeroes_latency() {
    let cfg = fast_cfg();
    assert_eq!(cfg.ttft, 0.0);
    assert_eq!(cfg.itl, 0.0);
    let _state = Arc::new(cfg);
}

#[tokio::test]
async fn list_models_returns_oracle_default_model() {
    // The oracle's `GET /v1/models` returns exactly one
    // entry — the configured `--default-model` ("mock-model" unless
    // overridden) — in the two-key `{id, object}` shape.
    // `--wait-for-model-mode models --model mock-model` against a
    // default-configured server depends on this.
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .get(format!("http://{addr}/v1/models"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(
        body,
        json!({"object": "list", "data": [{"id": "mock-model", "object": "model"}]})
    );
}

#[tokio::test]
async fn list_models_honors_default_model_flag() {
    let cfg = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        default_model: "custom-default-7b".to_string(),
        ..MockServerConfig::default()
    };
    let (addr, _h) = spawn_server(cfg).await;
    let body: Value = client()
        .get(format!("http://{addr}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        body["data"],
        json!([{"id": "custom-default-7b", "object": "model"}])
    );
}

#[tokio::test]
async fn list_models_honors_explicit_config() {
    let cfg = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        models: vec![
            "my-custom-model".to_string(),
            "another/model-v2".to_string(),
        ],
        ..MockServerConfig::default()
    };
    let (addr, _h) = spawn_server(cfg).await;
    let body: Value = client()
        .get(format!("http://{addr}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ids: Vec<String> = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_string())
        .collect();
    assert!(ids.contains(&"my-custom-model".to_string()));
    assert!(ids.contains(&"another/model-v2".to_string()));
    assert!(!ids.contains(&"gpt-4".to_string()));
}

#[tokio::test]
async fn list_models_does_not_append_models_seen_via_traffic() {
    // The oracle's listing is static: requests for a model do not add it to
    // `GET /v1/models` (a mutating listing would make readiness probes depend
    // on request history).
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let _ = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({"model": "dynamic-model-1", "messages":[{"role":"user","content":"hi"}]}))
        .send()
        .await
        .unwrap();
    let body: Value = client()
        .get(format!("http://{addr}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        body["data"],
        json!([{"id": "mock-model", "object": "model"}]),
        "traffic-seen models must not appear in the oracle-shaped listing"
    );
}

#[tokio::test]
async fn get_model_returns_single_entry() {
    let cfg = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        models: vec!["gpt-4".to_string()],
        ..MockServerConfig::default()
    };
    let (addr, _h) = spawn_server(cfg).await;
    let resp = client()
        .get(format!("http://{addr}/v1/models/gpt-4"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(
        body,
        json!({"id":"gpt-4","object":"model","created":1_700_000_000,"owned_by":"aiperf-mock"})
    );
}

/// A client that abandons a streaming response mid-stream frees the request's
/// scheduler waiters and increments `dynamo_frontend_disconnected_clients`
/// (the oracle's `LatencySimulator.cancel()`, called from
/// the streaming generators' `finally`).
#[tokio::test]
async fn client_disconnect_mid_stream_frees_waiter_and_counts_metric() {
    let cfg = MockServerConfig {
        no_tokenizer: true,
        scheduler_enabled: true,
        scheduler_step_ms: 20.0,
        fixed_output_tokens: Some(200),
        ..MockServerConfig::default()
    };
    let (addr, _h) = spawn_server(cfg).await;
    // No connection reuse: dropping the body mid-stream closes the
    // connection, which is what the server observes as the disconnect.
    let stream_client = reqwest::Client::builder()
        .no_proxy()
        .pool_max_idle_per_host(0)
        .build()
        .unwrap();
    let mut resp = stream_client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "disconnect-probe",
            "messages": [{"role": "user", "content": "stream a long answer please"}],
            "stream": true,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    // One chunk arrives (prefill admission plus the first decode steps), then
    // the client abandons the stream mid-decode.
    let first = resp.chunk().await.unwrap();
    assert!(first.is_some(), "first SSE chunk must arrive");
    drop(resp);
    drop(stream_client);

    let scrape = client();
    let mut observed = 0.0;
    for _ in 0..50 {
        let text = scrape
            .get(format!("http://{addr}/dynamo_frontend/metrics"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        if let Some(line) = text.lines().find(|l| {
            l.starts_with("dynamo_frontend_disconnected_clients{model=\"disconnect-probe\"}")
        }) {
            observed = line.rsplit(' ').next().unwrap().parse().unwrap_or(0.0);
        }
        if observed >= 1.0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(
        observed >= 1.0,
        "disconnect must increment dynamo_frontend_disconnected_clients (got {observed})"
    );
}

#[tokio::test]
async fn get_model_404_for_unknown() {
    let cfg = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        models: vec!["only-one".to_string()],
        ..MockServerConfig::default()
    };
    let (addr, _h) = spawn_server(cfg).await;
    let resp = client()
        .get(format!("http://{addr}/v1/models/never-registered"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);
    let body: Value = resp.json().await.unwrap();
    assert!(
        body["detail"]
            .as_str()
            .unwrap()
            .to_ascii_lowercase()
            .contains("not found")
    );
}

/// A `--fast` config with every extended usage knob pinned to a distinct
/// nonzero value, so each emitted `usage` sub-field is individually assertable.
fn usage_fields_cfg() -> MockServerConfig {
    MockServerConfig {
        fast: true,
        no_tokenizer: true,
        usage_cache_write_tokens: 11,
        usage_cache_miss_tokens: 22,
        usage_cache_read_tokens: 33,
        usage_prompt_audio_tokens: 44,
        usage_completion_audio_tokens: 55,
        usage_prompt_audio_seconds: 6.5,
        usage_accepted_prediction_tokens: 77,
        usage_rejected_prediction_tokens: 88,
        usage_tool_use_prompt_tokens: 99,
        ..MockServerConfig::default()
    }
}

#[tokio::test]
async fn chat_non_streaming_emits_extended_usage_fields() {
    let (addr, _h) = spawn_server(usage_fields_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    let u = &body["usage"];
    assert_eq!(u["cache_creation_input_tokens"], 11);
    assert_eq!(u["prompt_cache_miss_tokens"], 22);
    assert_eq!(u["toolUsePromptTokenCount"], 99);
    assert_eq!(u["prompt_audio_seconds"], 6.5);
    assert_eq!(u["prompt_tokens_details"]["audio_tokens"], 44);
    assert_eq!(u["completion_tokens_details"]["audio_tokens"], 55);
    assert_eq!(
        u["completion_tokens_details"]["accepted_prediction_tokens"],
        77
    );
    assert_eq!(
        u["completion_tokens_details"]["rejected_prediction_tokens"],
        88
    );
    assert!(u.get("cache_read_input_tokens").is_none());
}

#[tokio::test]
async fn chat_streaming_usage_chunk_carries_extended_fields() {
    let (addr, _h) = spawn_server(usage_fields_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Stream please"}],
            "stream": true,
            "stream_options": {"include_usage": true},
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let text = resp.text().await.unwrap();
    let usage_frame = text
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|l| l.trim() != "[DONE]")
        .filter_map(|l| serde_json::from_str::<Value>(l.trim()).ok())
        .find(|v| v.get("usage").map(|u| !u.is_null()).unwrap_or(false))
        .expect("a streamed usage chunk");
    let u = &usage_frame["usage"];
    assert_eq!(u["cache_creation_input_tokens"], 11);
    assert_eq!(u["prompt_cache_miss_tokens"], 22);
    assert_eq!(u["toolUsePromptTokenCount"], 99);
    assert_eq!(u["prompt_audio_seconds"], 6.5);
    assert_eq!(u["prompt_tokens_details"]["audio_tokens"], 44);
    assert_eq!(u["completion_tokens_details"]["audio_tokens"], 55);
    assert_eq!(
        u["completion_tokens_details"]["accepted_prediction_tokens"],
        77
    );
    assert_eq!(
        u["completion_tokens_details"]["rejected_prediction_tokens"],
        88
    );
}

#[tokio::test]
async fn messages_usage_carries_anthropic_cache_fields() {
    let (addr, _h) = spawn_server(usage_fields_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/messages"))
        .header("x-api-key", "test")
        .header("anthropic-version", "2023-06-01")
        .json(&json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 8,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    let u = &body["usage"];
    assert!(u["input_tokens"].as_u64().unwrap() > 0);
    assert!(u["output_tokens"].as_u64().unwrap() > 0);
    assert_eq!(u["cache_read_input_tokens"], 33);
    assert_eq!(u["cache_creation_input_tokens"], 11);
}

#[tokio::test]
async fn default_usage_omits_extended_fields() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello world, this prompt has several tokens"}],
        }))
        .send()
        .await
        .unwrap();
    let body: Value = resp.json().await.unwrap();
    let u = &body["usage"];
    // The `--usage-*` extended fields stay absent unless configured.
    assert!(u.get("cache_creation_input_tokens").is_none());
    assert!(u.get("prompt_cache_miss_tokens").is_none());
    assert!(u.get("toolUsePromptTokenCount").is_none());
    assert!(u.get("prompt_audio_seconds").is_none());
    assert!(u["prompt_tokens_details"].get("audio_tokens").is_none());
    assert!(u["completion_tokens_details"].get("audio_tokens").is_none());
    // The oracle's `create_usage` always emits both detail
    // blocks: a fabricated `cached_tokens` (30-60% of the prompt) and the
    // reasoning/accepted/rejected prediction breakdown.
    let prompt_tokens = u["prompt_tokens"].as_u64().unwrap();
    let cached = u["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(
        prompt_tokens >= 5,
        "test prompt must tokenize to >= 5 tokens"
    );
    assert!(
        cached >= prompt_tokens * 30 / 100 && cached <= prompt_tokens * 60 / 100 && cached > 0,
        "fabricated cached_tokens {cached} must be 30-60% of {prompt_tokens}"
    );
    let details = &u["completion_tokens_details"];
    assert_eq!(details["reasoning_tokens"], 0);
    assert!(details["accepted_prediction_tokens"].is_number());
    assert!(details["rejected_prediction_tokens"].is_number());
}

/// `--prefix-cache-hit-rate 1.0` forces a deterministic `prompt_tokens - 1`
/// hit, so the three `--cache-reporting` modes are distinguishable on one
/// request. Not `--fast`: `apply_flags` would zero the hit rate.
fn cache_reporting_cfg(cache_reporting: CacheReporting) -> MockServerConfig {
    MockServerConfig {
        no_tokenizer: true,
        fixed_output_tokens: Some(2),
        prefix_cache_hit_rate: 1.0,
        cache_reporting,
        ..MockServerConfig::default()
    }
}

async fn chat_usage_wire(cfg: MockServerConfig) -> Value {
    let (addr, _h) = spawn_server(cfg).await;
    let resp = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello world, a prompt with several tokens"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    body["usage"].clone()
}

#[tokio::test]
async fn cache_reporting_modes_shape_the_usage_wire() {
    // `simulated` is the default and matches the oracle: a fabricated,
    // deterministic 30-60% `cached_tokens`, independent of the real
    // (here forced 100%) prefix-cache hit.
    let simulated = chat_usage_wire(cache_reporting_cfg(CacheReporting::Simulated)).await;
    let prompt_tokens = simulated["prompt_tokens"].as_u64().unwrap();
    assert!(prompt_tokens >= 2);
    let fabricated = simulated["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(
        fabricated >= prompt_tokens * 30 / 100
            && fabricated <= prompt_tokens * 60 / 100
            && fabricated > 0,
        "fabricated cached_tokens {fabricated} must be 30-60% of {prompt_tokens}"
    );

    let always = chat_usage_wire(cache_reporting_cfg(CacheReporting::Always)).await;
    let prompt_tokens = always["prompt_tokens"].as_u64().unwrap();
    assert!(prompt_tokens >= 2);
    assert_eq!(
        always["prompt_tokens_details"],
        json!({"cached_tokens": prompt_tokens - 1})
    );

    let zero = chat_usage_wire(cache_reporting_cfg(CacheReporting::Zero)).await;
    assert_eq!(zero["prompt_tokens_details"], json!({"cached_tokens": 0}));

    let off = chat_usage_wire(cache_reporting_cfg(CacheReporting::Off)).await;
    assert!(off.get("prompt_tokens_details").is_none());
    // Omission is the only wire difference from the `always` mode.
    let mut expected = always.clone();
    expected
        .as_object_mut()
        .unwrap()
        .remove("prompt_tokens_details");
    assert_eq!(off, expected);
}

fn tool_call_cfg() -> MockServerConfig {
    MockServerConfig {
        fast: true,
        no_tokenizer: true,
        tool_call_rate: 1.0,
        random_seed: Some(7),
        ..MockServerConfig::default()
    }
}

#[tokio::test]
async fn tool_call_non_streaming_emits_message_tool_calls() {
    let (addr, _h) = spawn_server(tool_call_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "What is the weather?"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    let tc = &choice["message"]["tool_calls"][0];
    assert_eq!(tc["type"], "function");
    assert!(tc["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(tc["function"]["name"], "get_weather");
    assert_eq!(tc["function"]["arguments"], r#"{"location":"NYC"}"#);
    assert!(body["usage"]["toolUsePromptTokenCount"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn tool_call_streaming_emits_delta_tool_calls() {
    let (addr, _h) = spawn_server(tool_call_cfg()).await;
    let text = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "What is the weather?"}],
            "stream": true,
            "stream_options": {"include_usage": true},
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();

    let mut name = String::new();
    let mut arguments = String::new();
    let mut saw_finish = false;
    let mut frames_with_tool_calls = 0usize;
    for line in text.lines() {
        let Some(payload) = line.strip_prefix("data: ") else {
            continue;
        };
        if payload.trim() == "[DONE]" {
            continue;
        }
        let obj: Value = match serde_json::from_str(payload.trim()) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let choice = &obj["choices"][0];
        if choice["finish_reason"] == "tool_calls" {
            saw_finish = true;
        }
        if let Some(tcs) = choice["delta"]["tool_calls"].as_array() {
            frames_with_tool_calls += 1;
            for tc in tcs {
                if let Some(n) = tc["function"]["name"].as_str() {
                    name.push_str(n);
                }
                if let Some(a) = tc["function"]["arguments"].as_str() {
                    arguments.push_str(a);
                }
            }
        }
    }
    assert!(
        frames_with_tool_calls >= 2,
        "arguments should stream across >=2 frames, got {frames_with_tool_calls}"
    );
    assert_eq!(name, "get_weather");
    assert_eq!(arguments, r#"{"location":"NYC"}"#);
    assert!(saw_finish, "a frame must carry finish_reason=tool_calls");
    assert!(text.contains("toolUsePromptTokenCount"));
}

/// An injected call is named after the response that carries it on both wire
/// shapes, so a response's call ID is reproducible from its id and distinct
/// responses never share one, with no separately drawn identity.
#[tokio::test]
async fn tool_call_ids_derive_from_their_response_ids() {
    let (addr, _h) = spawn_server(tool_call_cfg()).await;
    let url = format!("http://{addr}/v1/chat/completions");
    let request = json!({
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "What is the weather?"}],
    });

    let mut call_ids = Vec::new();
    for _ in 0..2 {
        let body: Value = client()
            .post(&url)
            .json(&request)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let response_id = body["id"].as_str().unwrap();
        let call_id = body["choices"][0]["message"]["tool_calls"][0]["id"]
            .as_str()
            .unwrap();
        assert_eq!(call_id, format!("call_{response_id}"));
        call_ids.push(call_id.to_owned());
    }
    assert_ne!(
        call_ids[0], call_ids[1],
        "distinct responses carry distinct call IDs"
    );

    let mut streaming = request.clone();
    streaming["stream"] = json!(true);
    let text = client()
        .post(&url)
        .json(&streaming)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let frames = sse_json_values(&text);
    let chunk_id = frames[0]["id"].as_str().unwrap();
    assert!(frames.iter().all(|frame| frame["id"] == chunk_id), "{text}");
    let streamed: Vec<&str> = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["tool_calls"][0]["id"].as_str())
        .collect();
    assert_eq!(streamed, [format!("call_{chunk_id}")], "{text}");
    assert!(!call_ids.iter().any(|id| id == streamed[0]));
}

#[tokio::test]
async fn scripted_chat_tool_call_stream_completes_only_after_matching_result() {
    let (addr, state, _h) = spawn_server_with_state(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        fixed_output_tokens: Some(4),
        chat_tool_script: true,
        request_capture_capacity: 3,
        ..MockServerConfig::default()
    })
    .await;
    let client = client();
    let url = format!("http://{addr}/v1/chat/completions");
    let mut messages = vec![
        json!({"role":"system","content":"Use shell"}),
        json!({"role":"user","content":"Run a command"}),
    ];
    let tools = json!([{"type":"function","function":{"name":"general_shell_v1","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"],"additionalProperties":false}}}]);
    let request = |messages: &Vec<Value>| {
        json!({
            "model":"gpt-4", "messages":messages, "tools":tools,
            "stream":true, "stream_options":{"include_usage":true}, "max_tokens":4
        })
    };

    let first = client
        .post(&url)
        .json(&request(&messages))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(first.ends_with("data: [DONE]\n\n"));
    let frames = sse_json_values(&first);
    let deltas: Vec<&Value> = frames
        .iter()
        .filter_map(|frame| {
            frame["choices"][0]["delta"]["tool_calls"][0]
                .as_object()
                .map(|_| &frame["choices"][0]["delta"]["tool_calls"][0])
        })
        .collect();
    assert_eq!(deltas.len(), 2);
    let id = deltas[0]["id"].as_str().unwrap();
    assert_eq!(id, "call_mock_shell_v1");
    assert_eq!(deltas[0]["function"]["name"], "general_shell_v1");
    let arguments = format!(
        "{}{}",
        deltas[0]["function"]["arguments"].as_str().unwrap(),
        deltas[1]["function"]["arguments"].as_str().unwrap()
    );
    assert_eq!(
        serde_json::from_str::<Value>(&arguments).unwrap(),
        json!({"command":"printf accepted > /work/command-result.txt"})
    );
    assert!(
        frames
            .iter()
            .any(|frame| frame["choices"][0]["finish_reason"] == "tool_calls")
    );
    assert!(
        frames
            .iter()
            .any(|frame| frame["usage"]["toolUsePromptTokenCount"].as_u64().is_some())
    );

    let assistant = json!({"role":"assistant","content":"", "tool_calls":[{"id":id,"type":"function","function":{"name":"general_shell_v1","arguments":arguments}}]});
    messages.push(assistant);
    messages.push(json!({"role":"tool","tool_call_id":"other-id","content":"not yet"}));
    let unmatched = client
        .post(&url)
        .json(&request(&messages))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let unmatched_frames = sse_json_values(&unmatched);
    assert!(
        unmatched_frames
            .iter()
            .any(|frame| frame["choices"][0]["finish_reason"] == "tool_calls")
    );
    assert!(
        unmatched_frames
            .iter()
            .any(|frame| { frame["choices"][0]["delta"]["tool_calls"][0]["id"] == id })
    );

    messages.pop();
    messages.push(json!({"role":"tool","tool_call_id":id,"content":"mock tool call"}));
    let final_response = client
        .post(&url)
        .json(&request(&messages))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(final_response.ends_with("data: [DONE]\n\n"));
    let final_frames = sse_json_values(&final_response);
    assert_eq!(
        final_frames
            .iter()
            .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
            .collect::<String>(),
        "accepted"
    );
    assert!(
        final_frames
            .iter()
            .any(|frame| frame["choices"][0]["finish_reason"] == "stop")
    );
    assert!(
        final_frames
            .iter()
            .all(|frame| frame["choices"][0]["delta"].get("tool_calls").is_none())
    );

    let captured = state.request_captures();
    assert_eq!(captured.len(), 3);
    let first_request: Value = serde_json::from_slice(&captured[0].body).unwrap();
    let final_request: Value = serde_json::from_slice(&captured[2].body).unwrap();
    assert_eq!(first_request["messages"], json!(&messages[..2]));
    assert_eq!(final_request["messages"], json!(messages));
    assert_eq!(final_request["messages"][2]["tool_calls"][0]["id"], id);
    assert_eq!(final_request["messages"][3]["tool_call_id"], id);
}

#[tokio::test]
async fn scripted_chat_tool_call_nonstream_and_timed_stream_agree() {
    let (addr, _h) = spawn_server(MockServerConfig {
        no_tokenizer: true,
        fixed_output_tokens: Some(2),
        ttft: 0.01,
        itl: 0.01,
        chat_tool_script: true,
        chat_tool_script_command: "printf proof > /work/custom.txt".to_owned(),
        tool_call_rate: 1.0,
        ..MockServerConfig::default()
    })
    .await;
    let client = client();
    let url = format!("http://{addr}/v1/chat/completions");
    let messages = vec![json!({"role":"user","content":"Run a shell command"})];
    let response: Value = client
        .post(&url)
        .json(&json!({"model":"gpt-4","messages":messages,"max_tokens":2}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(response["choices"][0]["finish_reason"], "tool_calls");
    let call = &response["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(call["id"], "call_mock_shell_v1");
    assert_eq!(call["function"]["name"], "general_shell_v1");
    assert_eq!(
        serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap(),
        json!({"command":"printf proof > /work/custom.txt"})
    );

    let messages = vec![
        json!({"role":"user","content":"Run a shell command"}),
        json!({"role":"assistant","content":"", "tool_calls":[call]}),
        json!({"role":"tool","tool_call_id":"call_mock_shell_v1","content":"done"}),
    ];
    let text = client
        .post(&url)
        .json(&json!({"model":"gpt-4","messages":messages,"max_tokens":2,"stream":true}))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let frames = sse_json_values(&text);
    assert!(
        frames
            .iter()
            .any(|frame| frame["choices"][0]["finish_reason"] == "stop")
    );
    assert!(
        frames
            .iter()
            .all(|frame| frame["choices"][0]["delta"].get("tool_calls").is_none())
    );
}

#[tokio::test]
async fn tool_call_disabled_by_default() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
        }))
        .send()
        .await
        .unwrap();
    let body: Value = resp.json().await.unwrap();
    assert!(body["choices"][0]["message"].get("tool_calls").is_none());
    assert_ne!(body["choices"][0]["finish_reason"], "tool_calls");
    assert!(body["usage"].get("toolUsePromptTokenCount").is_none());
}

#[tokio::test]
async fn vllm_generate_returns_token_ids_and_usage() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let input: Vec<u32> = (100..164).collect();
    let resp = client()
        .post(format!("http://{addr}/inference/v1/generate"))
        .json(&json!({
            "model": "gpt-4",
            "token_ids": input,
            "sampling_params": {"max_tokens": 8},
            "stream": false,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    let choice = &body["choices"][0];
    let out = choice["token_ids"].as_array().expect("token_ids array");
    assert_eq!(out.len(), 8, "OSL should equal the requested cap");
    assert!(out.iter().all(|v| v.is_u64()), "token_ids must be integers");
    assert_eq!(body["usage"]["prompt_tokens"], 64);
    assert_eq!(body["usage"]["completion_tokens"], 8);
    assert_eq!(body["model"], "gpt-4");
}

#[tokio::test]
async fn vllm_generate_ignore_eos_fills_max_tokens() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let input: Vec<u32> = (1..5).collect();
    let resp = client()
        .post(format!("http://{addr}/inference/v1/generate"))
        .json(&json!({
            "model": "gpt-4",
            "token_ids": input,
            "sampling_params": {"max_tokens": 20, "ignore_eos": true},
        }))
        .send()
        .await
        .unwrap();
    let body: Value = resp.json().await.unwrap();
    assert_eq!(
        body["choices"][0]["token_ids"].as_array().unwrap().len(),
        20
    );
    assert_eq!(body["choices"][0]["finish_reason"], "length");
}

#[tokio::test]
async fn sglang_generate_streams_cumulative_ids_and_rejects_non_streaming() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let response = client()
        .post(format!("http://{addr}/sglang/generate"))
        .json(&json!({
            "rid": "sglang-1",
            "input_ids": [1, 2, 3],
            "sampling_params": {"max_tokens": 3, "ignore_eos": true},
            "stream": true,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    assert!(
        response.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/event-stream")
    );
    let body = response.text().await.unwrap();
    let frames: Vec<Value> = body
        .split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).unwrap())
        .collect();
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0]["output_ids"].as_array().unwrap().len(), 1);
    assert_eq!(frames[1]["output_ids"].as_array().unwrap().len(), 2);
    assert_eq!(frames[2]["output_ids"].as_array().unwrap().len(), 3);
    assert_eq!(frames[2]["meta_info"]["prompt_tokens"], 3);
    assert_eq!(frames[2]["meta_info"]["completion_tokens"], 3);
    assert!(body.ends_with("data: [DONE]\n\n"));

    let rejected = client()
        .post(format!("http://{addr}/sglang/generate"))
        .json(&json!({"input_ids": [1], "stream": false}))
        .send()
        .await
        .unwrap();
    assert_eq!(rejected.status(), 400);
}

#[tokio::test]
async fn ollama_generate_streams_ndjson_lines_with_final_usage() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let response = client()
        .post(format!("http://{addr}/api/generate"))
        .json(&json!({"model": "llama3.2", "prompt": "hello world", "stream": true}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let content_type = response.headers()["content-type"].to_str().unwrap();
    assert!(!content_type.starts_with("text/event-stream"));
    let text = response.text().await.unwrap();
    let lines: Vec<Value> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(lines.len() > 1);
    assert!(lines[..lines.len() - 1].iter().all(|l| l["done"] == false));
    let last = lines.last().unwrap();
    assert_eq!(last["done"], true);
    assert!(last["eval_count"].as_u64().unwrap() > 0);
    assert!(last["prompt_eval_count"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn ollama_generate_non_streaming_returns_one_complete_response_object() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let response = client()
        .post(format!("http://{addr}/api/generate"))
        .json(&json!({"model": "llama3.2", "prompt": "hello world", "stream": false}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["done"], true);
    assert!(!body["response"].as_str().unwrap().is_empty());
    assert!(body["eval_count"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn ollama_chat_streams_ndjson_lines_with_final_usage() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let response = client()
        .post(format!("http://{addr}/api/chat"))
        .json(&json!({
            "model": "llama3.2",
            "messages": [{"role": "user", "content": "hello world"}],
            "stream": true,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let content_type = response.headers()["content-type"].to_str().unwrap();
    assert!(!content_type.starts_with("text/event-stream"));
    let text = response.text().await.unwrap();
    let lines: Vec<Value> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(lines.len() > 1);
    assert!(lines[..lines.len() - 1].iter().all(|l| l["done"] == false));
    let last = lines.last().unwrap();
    assert_eq!(last["done"], true);
    assert_eq!(last["message"]["role"], "assistant");
    assert!(last["eval_count"].as_u64().unwrap() > 0);
    assert!(last["prompt_eval_count"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn ollama_chat_non_streaming_returns_one_complete_response_object() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let response = client()
        .post(format!("http://{addr}/api/chat"))
        .json(&json!({
            "model": "llama3.2",
            "messages": [{"role": "user", "content": "hello world"}],
            "stream": false,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["done"], true);
    assert!(!body["message"]["content"].as_str().unwrap().is_empty());
    assert!(body["eval_count"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn sglang_generate_can_emit_incremental_ids() {
    let mut config = fast_cfg();
    config.sglang_incremental_streaming_output = true;
    let (addr, _h) = spawn_server(config).await;
    let body = client()
        .post(format!("http://{addr}/sglang/generate"))
        .json(&json!({
            "input_ids": [1, 2, 3],
            "sampling_params": {"max_new_tokens": 3, "ignore_eos": true},
            "stream": true,
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let frames: Vec<Value> = body
        .split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).unwrap())
        .collect();
    assert_eq!(frames.len(), 3);
    assert!(
        frames
            .iter()
            .all(|frame| frame["output_ids"].as_array().unwrap().len() == 1)
    );
}

#[tokio::test]
async fn responses_non_streaming_shape() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let resp = client()
        .post(format!("http://{addr}/v1/responses"))
        .json(&json!({
            "model": "gpt-4",
            "input": [{"type": "message", "role": "user",
                       "content": [{"type": "input_text",
                                    "text": "Hello there general, please describe the weather \
                                             and the seasons in a fairly long and detailed sentence."}]}],
            "max_output_tokens": 8,
            "stream": false,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["object"], "response");
    assert_eq!(body["status"], "completed");
    let content = &body["output"][0]["content"][0];
    assert_eq!(content["type"], "output_text");
    assert!(
        content["text"]
            .as_str()
            .map(|s| !s.is_empty())
            .unwrap_or(false)
    );
    assert!(body["usage"]["input_tokens"].as_u64().unwrap() > 0);
    assert_eq!(body["usage"]["output_tokens"], 8);
}

#[tokio::test]
async fn responses_streaming_emits_delta_and_completed_events() {
    let mut cfg = fast_cfg();
    cfg.fast = false;
    cfg.ttft = 0.0;
    cfg.itl = 0.0;
    cfg = cfg.apply_flags();
    let (addr, _h) = spawn_server(cfg).await;
    let resp = client()
        .post(format!("http://{addr}/v1/responses"))
        .json(&json!({
            "model": "gpt-4",
            "input": "Tell me about the weather in a longish sentence please",
            "max_output_tokens": 8,
            "stream": true,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let text = resp.text().await.unwrap();
    let deltas = text.matches("response.output_text.delta").count();
    // The `type` field and the `event:` line both mention the name, so each delta
    // frame contributes two matches; assert on the JSON `type` occurrences.
    let type_deltas = text
        .matches("\"type\":\"response.output_text.delta\"")
        .count();
    assert_eq!(type_deltas, 8, "one content delta per output token");
    assert!(deltas >= type_deltas);
    assert!(text.contains("\"type\":\"response.created\""));
    assert!(text.contains("\"type\":\"response.completed\""));
}

#[tokio::test]
async fn openai_v1_aliases_dispatch_to_openai_handlers() {
    let (addr, _h) = spawn_server(fast_cfg()).await;

    let chat: Value = client()
        .post(format!("http://{addr}/openai/v1/chat/completions"))
        .json(&json!({"model": "gpt-4", "messages": [{"role": "user", "content": "hi there"}]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(chat["object"], "chat.completion");

    let comp: Value = client()
        .post(format!("http://{addr}/openai/v1/completions"))
        .json(&json!({"model": "gpt-4", "prompt": "once upon a time"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(comp["object"], "text_completion");

    let emb: Value = client()
        .post(format!("http://{addr}/openai/v1/embeddings"))
        .json(&json!({"model": "text-embedding-3-small", "input": "hello"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(emb["object"], "list");
    assert_eq!(emb["data"][0]["object"], "embedding");

    let models: Value = client()
        .get(format!("http://{addr}/openai/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        models,
        json!({"object":"list","data":[{"id":"mock-model","object":"model"}]})
    );
}

/// The default billing matches the oracle (`_extract_prompt_tokens`):
/// user-role text only. `--usage-bill-full-prompt` opts
/// into real-server billing of the whole rendered prompt: the system
/// preamble, every assistant/tool turn, assistant `tool_calls`, and the
/// declared `tools` schema.
#[tokio::test]
async fn chat_prompt_tokens_bill_user_role_only_by_default() {
    let (addr, _h) = spawn_server(fast_cfg()).await;
    let prompt_tokens = async |body: Value| -> u64 {
        let resp = client()
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let parsed: Value = resp.json().await.unwrap();
        parsed["usage"]["prompt_tokens"].as_u64().unwrap()
    };

    let filler = "word ".repeat(100);
    let system_only = prompt_tokens(json!({
        "model": "gpt-4",
        "max_tokens": 8,
        "messages": [{"role": "system", "content": filler}],
    }))
    .await;
    assert_eq!(
        system_only, 0,
        "the oracle bills a system-only prompt as zero user tokens"
    );

    let messages = vec![
        json!({"role": "system", "content": filler}),
        json!({"role": "user", "content": "start the task"}),
    ];
    let tools = json!([{
        "type": "function",
        "function": {"name": "read_file", "description": "Read a file from the sandbox"},
    }]);
    let with_history = prompt_tokens(json!({
        "model": "gpt-4",
        "max_tokens": 8,
        "messages": messages,
        "tools": tools,
    }))
    .await;
    let user_only = prompt_tokens(json!({
        "model": "gpt-4",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "start the task"}],
    }))
    .await;
    assert_eq!(
        with_history, user_only,
        "system prompt, tools, and history must not move the default billing"
    );
}

#[tokio::test]
async fn chat_prompt_tokens_cover_every_role_and_grow_across_turns_with_opt_in() {
    let cfg = MockServerConfig {
        usage_bill_full_prompt: true,
        ..fast_cfg()
    };
    let (addr, _h) = spawn_server(cfg).await;
    let prompt_tokens = async |body: Value| -> u64 {
        let resp = client()
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let parsed: Value = resp.json().await.unwrap();
        parsed["usage"]["prompt_tokens"].as_u64().unwrap()
    };

    let filler = "word ".repeat(100);
    let system_only = prompt_tokens(json!({
        "model": "gpt-4",
        "max_tokens": 8,
        "messages": [{"role": "system", "content": filler}],
    }))
    .await;
    assert!(
        system_only > 0,
        "a system-only prompt must not be billed as zero"
    );

    let mut messages = vec![
        json!({"role": "system", "content": filler}),
        json!({"role": "user", "content": "start the task"}),
    ];
    let tools = json!([{
        "type": "function",
        "function": {"name": "read_file", "description": "Read a file from the sandbox"},
    }]);
    let mut previous = prompt_tokens(json!({
        "model": "gpt-4",
        "max_tokens": 8,
        "messages": messages,
        "tools": tools,
    }))
    .await;
    assert!(previous > system_only, "tools and the user turn must count");

    for turn in 0..3 {
        messages.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": format!("call_{turn}"),
                "type": "function",
                "function": {"name": "read_file", "arguments": "{\"path\": \"/tmp/example\"}"},
            }],
        }));
        messages.push(json!({
            "role": "tool",
            "tool_call_id": format!("call_{turn}"),
            "content": "the file contents observed on this turn",
        }));
        let current = prompt_tokens(json!({
            "model": "gpt-4",
            "max_tokens": 8,
            "messages": messages,
            "tools": tools,
        }))
        .await;
        assert!(
            current > previous,
            "turn {turn}: prompt tokens must grow with history ({previous} -> {current})"
        );
        previous = current;
    }
}

// ============================================================================
// Request-body content handling, matching the oracle's FastAPI body extraction
// ============================================================================
//
// The pinned FastAPI uses strict content types: only application/json-family
// types are parsed as JSON. Missing/empty/non-JSON types and decode errors are
// 422, unlike axum's default 415/400 rejections.

/// Minimal valid chat body for the content-type tests.
fn chat_body() -> String {
    json!({
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 2,
    })
    .to_string()
}

#[tokio::test]
async fn chat_completion_rejects_body_without_content_type() {
    let (addr, handle) = spawn_server(fast_cfg()).await;
    let response = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .body(chat_body())
        .send()
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        422,
        "the pinned oracle requires a JSON content type"
    );
    handle.abort();
}

#[tokio::test]
async fn chat_completion_malformed_json_is_unprocessable() {
    let (addr, handle) = spawn_server(fast_cfg()).await;
    let response = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body("{\"model\": ")
        .send()
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        422,
        "the oracle turns a JSON decode error into a validation error"
    );
    handle.abort();
}

#[tokio::test]
async fn chat_completion_non_json_content_type_is_unprocessable() {
    let (addr, handle) = spawn_server(fast_cfg()).await;
    let response = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .header(reqwest::header::CONTENT_TYPE, "text/plain")
        .body(chat_body())
        .send()
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        422,
        "the oracle validates raw non-JSON bytes against the model and fails"
    );
    handle.abort();
}

#[tokio::test]
async fn embeddings_rejects_body_without_content_type() {
    let (addr, handle) = spawn_server(fast_cfg()).await;
    let response = client()
        .post(format!("http://{addr}/v1/embeddings"))
        .body(json!({"model": "gpt-4", "input": "hello"}).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 422);
    handle.abort();
}

/// Every production route that extracts a typed JSON body, including native
/// extensions and collector routes beyond the Python inference oracle.
const JSON_MODEL_ROUTES: &[&str] = &[
    "/v1/chat/completions",
    "/openai/v1/chat/completions",
    "/v1/messages",
    "/v1/completions",
    "/openai/v1/completions",
    "/inference/v1/generate",
    "/sglang/generate",
    "/api/generate",
    "/api/chat",
    "/endpoints/test/invocations",
    "/endpoints/test/invocations-response-stream",
    "/v1/responses",
    "/v1/embeddings",
    "/openai/v1/embeddings",
    "/api/embed",
    "/api/embeddings",
    "/v1/chat/embeddings",
    "/v1/ranking",
    "/rerank",
    "/v2/rerank",
    "/v1/image/infer",
    "/v1/infer",
    "/v2/models/test/infer",
    "/v1/models/test:predict",
    "/v1/custom-multimodal",
    "/generate",
    "/generate_stream",
    "/v1/images/generations",
    "/rag/api/prompt",
    "/api/2.0/mlflow/experiments/create",
    "/api/2.0/mlflow/runs/create",
    "/api/2.0/mlflow/runs/log-batch",
    "/api/2.0/mlflow/runs/update",
    "/graphql",
    "/files/test/project/run/file_stream",
];

#[tokio::test]
async fn every_json_model_route_enforces_fastapi_rejection_statuses() {
    let (addr, handle) = spawn_server(fast_cfg()).await;
    for path in JSON_MODEL_ROUTES {
        for (content_type, body, expected) in [
            (None, b"{}".as_slice(), 422),
            (Some("text/plain"), b"{}".as_slice(), 422),
            (Some("application / json"), b"{}".as_slice(), 422),
            (Some("application/ json"), b"{}".as_slice(), 422),
            (Some("application/json"), b"{".as_slice(), 422),
            (Some("application/json"), [0xff].as_slice(), 400),
        ] {
            let mut request = client().post(format!("http://{addr}{path}"));
            if let Some(content_type) = content_type {
                request = request.header(reqwest::header::CONTENT_TYPE, content_type);
            }
            let response = request.body(body.to_vec()).send().await.unwrap();
            assert_eq!(
                response.status(),
                expected,
                "path={path} content_type={content_type:?} body={body:?}"
            );
        }
    }
    handle.abort();
}
