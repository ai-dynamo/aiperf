// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic fixture-API tests for the eval egress routes: no cluster, no
//! network, every Kubernetes document is a canned bounded response.

use std::collections::BTreeMap;
use std::sync::Mutex;

use crate::kube::deployment::contracts::allocation::{AllocationSlot, SLOT_SCHEMA};
use crate::kube::deployment::contracts::receipt::{
    EvalCoverage, RELEASE_RECEIPT_SCHEMA, ReceiptBinding, ReleaseReceipt, ResultDisposition,
    ResultReceipt, WriterIdentity,
};
use aiperf_eval::model::report::generation::{
    GENERATION_SCHEMA, JournalPrefix, POINTER_SCHEMA, ProjectionIdentity, PublicBlob,
    ReportGeneration, ReportPointer,
};
use serde_json::{Value, json};

use http_body_util::BodyExt as _;

use super::*;
use crate::kube::roles::forwardable_dashboard_headers;

const FIXTURE_CR: &[u8] = include_bytes!(
    "../../../../../../contracts/kubernetes/fixtures/aiperfeval-controller-only.json"
);

const CR_PATH: &str =
    "/apis/aiperf.nvidia.com/v1alpha1/namespaces/fixture-submission/aiperfevals/fixture-eval";
const SLOT_PATH: &str = "/api/v1/namespaces/fixture-control/configmaps/fixture-slot";
const RECEIPT_PATH: &str = "/api/v1/namespaces/fixture-control/configmaps/fixture-receipt";
const POD_UID: &str = "fixture-writer-pod-uid";

struct EvalFixture {
    resource: AIPerfEval,
    slot: AllocationSlot,
}

fn eval_fixture() -> EvalFixture {
    let mut resource = AIPerfEval::decode(FIXTURE_CR).unwrap();
    // Results authority tests retain the ordinary controller slot without DinD.
    resource.spec.runtime.dind_image = None;
    resource
        .metadata
        .extra
        .insert("uid".into(), json!("fixture-eval-uid"));
    let slot: AllocationSlot = serde_json::from_value(json!({
        "schema": SLOT_SCHEMA, "name":"fixture-slot",
        "controlNamespace":{"name":"fixture-control","uid":"fixture-control-uid"},
        "workloadNamespace":{"name":"fixture-workload","uid":"fixture-workload-uid"},
        "pvc":resource.spec.storage.pvc,
        "controllerServiceAccount":"fixture-controller",
        "leaseName":"fixture-lease", "progressName":"fixture-progress",
        "controllerImage":resource.spec.runtime.helper.image,
        "helper":resource.spec.runtime.helper,
        "taskCapacity":resource.spec.execution.task_capacity,
        "credentials":resource.spec.credentials,
        "results":{"url":"https://fixture-results.svc","audience":"fixture-results"}
    }))
    .unwrap();
    resource.spec.runtime.slot.sha256 = slot.digest().unwrap();
    EvalFixture { resource, slot }
}

fn writer_status(role: &str, epoch: u64) -> Value {
    json!({
        "writerEpoch": epoch,
        "writer": {
            "role": role,
            "epoch": epoch,
            "podUid": POD_UID,
            "pod": {"name": "fixture-writer", "namespace": "fixture-control", "uid": POD_UID},
        },
    })
}

fn cr_bytes(fixture: &EvalFixture, status: Value) -> Vec<u8> {
    let mut value = serde_json::to_value(&fixture.resource).unwrap();
    value["status"] = status;
    serde_json::to_vec(&value).unwrap()
}

fn slot_cm_bytes(slot: &AllocationSlot) -> Vec<u8> {
    json!({
        "metadata": {"name":"fixture-slot","namespace":"fixture-control","uid":"fixture-slot-uid"},
        "immutable": true,
        "data": {"slot.json": serde_json::to_string(slot).unwrap()},
    })
    .to_string()
    .into_bytes()
}

fn token_review_bytes(authenticated: bool, username: &str, pod_uid: Option<&str>) -> Vec<u8> {
    let extra = match pod_uid {
        Some(uid) => json!({"authentication.kubernetes.io/pod-uid": [uid]}),
        None => json!({}),
    };
    json!({
        "status": {
            "authenticated": authenticated,
            "user": {"username": username, "extra": extra},
            "audiences": ["fixture-results"],
        },
    })
    .to_string()
    .into_bytes()
}

struct FixtureApi {
    gets: BTreeMap<String, Vec<u8>>,
    get_paths: Mutex<Vec<String>>,
    review: Vec<u8>,
    reviews: Mutex<Vec<Value>>,
    access_review: Vec<u8>,
    access_reviews: Mutex<Vec<Value>>,
}

#[async_trait::async_trait]
impl ClusterApi for FixtureApi {
    async fn get(&self, path: &str) -> Result<Vec<u8>, ClusterUnavailable> {
        self.get_paths.lock().unwrap().push(path.to_owned());
        self.gets.get(path).cloned().ok_or(ClusterUnavailable)
    }

    async fn create(&self, path: &str, body: Vec<u8>) -> Result<Vec<u8>, ClusterUnavailable> {
        let document: Value = serde_json::from_slice(&body).unwrap();
        match path {
            TOKEN_REVIEWS_API => {
                self.reviews.lock().unwrap().push(document);
                Ok(self.review.clone())
            }
            SUBJECT_ACCESS_REVIEWS_API => {
                self.access_reviews.lock().unwrap().push(document);
                Ok(self.access_review.clone())
            }
            _ => panic!("unexpected create path: {path}"),
        }
    }
}

fn api(fixture: &EvalFixture, status: Value, review: Vec<u8>) -> FixtureApi {
    let mut gets = BTreeMap::new();
    gets.insert(CR_PATH.to_owned(), cr_bytes(fixture, status));
    gets.insert(SLOT_PATH.to_owned(), slot_cm_bytes(&fixture.slot));
    FixtureApi {
        gets,
        get_paths: Mutex::new(Vec::new()),
        review,
        reviews: Mutex::new(Vec::new()),
        access_review: sar_bytes(false),
        access_reviews: Mutex::new(Vec::new()),
    }
}

fn controller_api(fixture: &EvalFixture) -> FixtureApi {
    api(
        fixture,
        writer_status("controller", 7),
        token_review_bytes(
            true,
            "system:serviceaccount:fixture-control:fixture-controller",
            Some(POD_UID),
        ),
    )
}

fn key(generation: u64) -> GenerationKey {
    EvalKey::new("fixture-submission", "fixture-eval", "fixture-eval-uid")
        .unwrap()
        .generation(generation)
}

fn headers(token: Option<&str>, epoch: Option<&str>) -> hyper::HeaderMap {
    let mut headers = hyper::HeaderMap::new();
    if let Some(token) = token {
        headers.insert(
            hyper::header::AUTHORIZATION,
            format!("Bearer {token}").parse().unwrap(),
        );
    }
    if let Some(epoch) = epoch {
        headers.insert(WRITER_EPOCH_HEADER, epoch.parse().unwrap());
    }
    headers
}

fn manifest_bytes(generation: u64, json: &[u8], markdown: &[u8]) -> Vec<u8> {
    let manifest = ReportGeneration {
        schema: GENERATION_SCHEMA.to_owned(),
        generation,
        projection: ProjectionIdentity {
            projector: aiperf_eval::model::report::generation::PROJECTOR.to_owned(),
            rendering_version: "0.1.0".to_owned(),
            auxiliary_sha256: digest(b"auxiliary"),
            plan_sha256: digest(b"plan"),
            journal_prefixes: vec![JournalPrefix {
                generation: 0,
                content: PublicBlob {
                    bytes: 8,
                    sha256: digest(b"journal!"),
                },
            }],
            members: [
                (
                    PublicMember::ReportJson,
                    PublicBlob {
                        bytes: json.len() as u64,
                        sha256: digest(json),
                    },
                ),
                (
                    PublicMember::ReportMarkdown,
                    PublicBlob {
                        bytes: markdown.len() as u64,
                        sha256: digest(markdown),
                    },
                ),
            ]
            .into_iter()
            .collect(),
        },
    };
    serde_json::to_vec(&manifest).unwrap()
}

fn store() -> (tempfile::TempDir, EvalResultsStore) {
    let root = tempfile::tempdir().unwrap();
    let store = EvalResultsStore::new(root.path().canonicalize().unwrap().join("evals"));
    (root, store)
}

fn status_code(response: &Response<ResultsBody>) -> StatusCode {
    response.status()
}

fn bearer_with_audiences(audiences: Value) -> String {
    let payload = URL_SAFE_NO_PAD.encode(json!({"aud": audiences}).to_string());
    format!("e30.{payload}.signature")
}

fn writer_bearer() -> String {
    bearer_with_audiences(json!("fixture-results"))
}

async fn response_parts(response: Response<ResultsBody>) -> (StatusCode, Bytes) {
    let status = response.status();
    let body = response.into_body().collect().await.unwrap().to_bytes();
    (status, body)
}

#[test]
fn jwt_audience_claims_are_bounded_token_review_candidates() {
    assert_eq!(
        bearer_audiences(&writer_bearer()),
        Some(vec!["fixture-results".to_owned()])
    );
    assert_eq!(
        bearer_audiences(&bearer_with_audiences(json!([
            "other-service",
            "fixture-results"
        ]))),
        Some(vec![
            "other-service".to_owned(),
            "fixture-results".to_owned()
        ])
    );
    assert_eq!(
        bearer_audiences(&bearer_with_audiences(json!("a".repeat(253)))),
        Some(vec!["a".repeat(253)])
    );
    for invalid in [
        "not-a-jwt".to_owned(),
        "e30.e30.signature".to_owned(),
        bearer_with_audiences(json!([])),
        bearer_with_audiences(json!("")),
        bearer_with_audiences(json!([""])),
        bearer_with_audiences(json!("a".repeat(254))),
        bearer_with_audiences(json!("é".repeat(127))),
        bearer_with_audiences(json!("fixture\nresults")),
        bearer_with_audiences(json!("fixture\u{7f}results")),
        bearer_with_audiences(json!(["fixture-results", "fixture\u{7}results"])),
        bearer_with_audiences(json!([1])),
    ] {
        assert_eq!(bearer_audiences(&invalid), None);
    }
}

#[tokio::test]
async fn unauthenticated_upload_does_not_reveal_eval_or_writer_state() {
    let fixture = eval_fixture();
    let bogus_bearer = writer_bearer();
    let missing = EvalKey::new("fixture-submission", "missing-eval", "missing-uid").unwrap();
    let wrong_uid = EvalKey::new("fixture-submission", "fixture-eval", "recreated-uid").unwrap();

    let missing_cluster = api(
        &fixture,
        writer_status("controller", 7),
        token_review_bytes(false, "", None),
    );
    let missing_response = authorize_request(
        &missing,
        &headers(Some(&bogus_bearer), Some("7")),
        &missing_cluster,
    )
    .await
    .unwrap_err();
    let existing_cluster = api(
        &fixture,
        writer_status("controller", 7),
        token_review_bytes(false, "", None),
    );
    let existing_response = authorize_request(
        &wrong_uid,
        &headers(Some(&bogus_bearer), Some("7")),
        &existing_cluster,
    )
    .await
    .unwrap_err();

    for cluster in [&missing_cluster, &existing_cluster] {
        assert!(cluster.get_paths.lock().unwrap().is_empty());
        let reviews = cluster.reviews.lock().unwrap();
        assert_eq!(
            reviews.as_slice(),
            &[json!({
                "apiVersion": "authentication.k8s.io/v1",
                "kind": "TokenReview",
                "spec": {"token": bogus_bearer.as_str(), "audiences": ["fixture-results"]},
            })]
        );
    }
    let missing_parts = response_parts(missing_response).await;
    let existing_parts = response_parts(existing_response).await;
    assert_eq!(missing_parts, existing_parts);
    assert_eq!(missing_parts.0, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn authenticated_missing_eval_is_unavailable_but_wrong_uid_is_forbidden() {
    let fixture = eval_fixture();
    let token = writer_bearer();
    let missing = EvalKey::new("fixture-submission", "missing-eval", "missing-uid").unwrap();
    let missing_cluster = controller_api(&fixture);
    let response = authorize_request(
        &missing,
        &headers(Some(&token), Some("7")),
        &missing_cluster,
    )
    .await
    .unwrap_err();
    assert_eq!(status_code(&response), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(missing_cluster.reviews.lock().unwrap().len(), 1);

    let wrong_uid = EvalKey::new("fixture-submission", "fixture-eval", "recreated-uid").unwrap();
    let existing_cluster = controller_api(&fixture);
    let response = authorize_request(
        &wrong_uid,
        &headers(Some(&token), Some("7")),
        &existing_cluster,
    )
    .await
    .unwrap_err();
    assert_eq!(status_code(&response), StatusCode::FORBIDDEN);
    assert_eq!(existing_cluster.reviews.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn upload_requires_exact_current_pod_bound_writer() {
    let fixture = eval_fixture();
    let route = parse_route(
        "/api/v1/evals/fixture-submission/fixture-eval/fixture-eval-uid/generations/0/manifest",
    )
    .unwrap();
    let good_token = token_review_bytes(
        true,
        "system:serviceaccount:fixture-control:fixture-controller",
        Some(POD_UID),
    );

    // Missing or malformed credentials and epoch claims: 401 before any review.
    let cluster = controller_api(&fixture);
    for headers in [
        headers(None, Some("7")),
        headers(Some("has space"), Some("7")),
        headers(Some("not-a-jwt"), Some("7")),
        headers(Some("e30.e30.signature"), Some("7")),
        headers(Some("token"), None),
        headers(Some(&writer_bearer()), Some("0")),
    ] {
        let response = authorize_request(&route.key().eval, &headers, &cluster)
            .await
            .unwrap_err();
        assert_eq!(
            status_code(&response),
            StatusCode::UNAUTHORIZED,
            "headers: {headers:?}"
        );
    }
    assert!(cluster.reviews.lock().unwrap().is_empty());

    // A stale claimed epoch is still a 403 after authentication succeeds.
    let response = authorize_request(
        &route.key().eval,
        &headers(Some(&writer_bearer()), Some("8")),
        &cluster,
    )
    .await
    .unwrap_err();
    assert_eq!(status_code(&response), StatusCode::FORBIDDEN);
    assert_eq!(cluster.reviews.lock().unwrap().len(), 1);

    // Authenticated but not the admitted writer identity: 403.
    for review in [
        token_review_bytes(
            true,
            "system:serviceaccount:fixture-control:fixture-custodian",
            Some(POD_UID),
        ),
        token_review_bytes(
            true,
            "system:serviceaccount:fixture-control:fixture-controller",
            None,
        ),
        token_review_bytes(
            true,
            "system:serviceaccount:fixture-control:fixture-controller",
            Some("other-pod"),
        ),
    ] {
        let cluster = api(&fixture, writer_status("controller", 7), review);
        let response = authorize_request(
            &route.key().eval,
            &headers(Some(&writer_bearer()), Some("7")),
            &cluster,
        )
        .await
        .unwrap_err();
        assert_eq!(status_code(&response), StatusCode::FORBIDDEN);
    }

    // Unauthenticated tokens: 401. The review records the audience claim.
    let cluster = api(
        &fixture,
        writer_status("controller", 7),
        token_review_bytes(false, "", None),
    );
    let response = authorize_request(
        &route.key().eval,
        &headers(Some(&writer_bearer()), Some("7")),
        &cluster,
    )
    .await
    .unwrap_err();
    assert_eq!(status_code(&response), StatusCode::UNAUTHORIZED);
    {
        let reviews = cluster.reviews.lock().unwrap();
        assert_eq!(reviews.len(), 1);
        assert_eq!(reviews[0]["spec"]["audiences"], json!(["fixture-results"]));
        assert_eq!(reviews[0]["spec"]["token"], json!(writer_bearer()));
    }

    // The exact current controller writer is admitted.
    let cluster = api(&fixture, writer_status("controller", 7), good_token.clone());
    authorize_request(
        &route.key().eval,
        &headers(Some(&writer_bearer()), Some("7")),
        &cluster,
    )
    .await
    .unwrap();

    // Authentication and the exact writer identity do not bypass the canonical
    // slot-audience check when TokenReview attests a different audience.
    let mut wrong_audience: Value = serde_json::from_slice(&good_token).unwrap();
    wrong_audience["status"]["audiences"] = json!(["other-service"]);
    let cluster = api(
        &fixture,
        writer_status("controller", 7),
        serde_json::to_vec(&wrong_audience).unwrap(),
    );
    let response = authorize_request(
        &route.key().eval,
        &headers(Some(&writer_bearer()), Some("7")),
        &cluster,
    )
    .await
    .unwrap_err();
    assert_eq!(status_code(&response), StatusCode::FORBIDDEN);

    // Deferred and unknown writer roles refuse after authentication.
    for role in ["custodian", "unknown"] {
        let cluster = api(
            &fixture,
            writer_status(role, 8),
            token_review_bytes(
                true,
                "system:serviceaccount:fixture-control:fixture-custodian",
                Some(POD_UID),
            ),
        );
        let response = authorize_request(
            &route.key().eval,
            &headers(Some(&writer_bearer()), Some("8")),
            &cluster,
        )
        .await
        .unwrap_err();
        assert_eq!(status_code(&response), StatusCode::FORBIDDEN);
        assert_eq!(cluster.reviews.lock().unwrap().len(), 1);
    }

    // Even a controller token cannot authorize an unsupported status writer role.
    let cluster = api(&fixture, writer_status("custodian", 8), good_token);
    let response = authorize_request(
        &route.key().eval,
        &headers(Some(&writer_bearer()), Some("8")),
        &cluster,
    )
    .await
    .unwrap_err();
    assert_eq!(status_code(&response), StatusCode::FORBIDDEN);

    // A route UID naming another incarnation remains a 403 after authentication.
    let cluster = controller_api(&fixture);
    let other = EvalKey::new("fixture-submission", "fixture-eval", "recreated-uid")
        .unwrap()
        .generation(0);
    let response = authorize_request(
        &other.eval,
        &headers(Some(&writer_bearer()), Some("7")),
        &cluster,
    )
    .await
    .unwrap_err();
    assert_eq!(status_code(&response), StatusCode::FORBIDDEN);
    assert_eq!(cluster.reviews.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn upload_store_is_manifest_first_digest_idempotent_and_no_replace() {
    let (_root, store) = store();
    let key = key(0);
    let manifest = manifest_bytes(0, b"{}", b"report");
    let manifest_route = EvalRoute::Manifest(key.clone());
    let member_route = EvalRoute::Member(key.clone(), PublicMember::ReportJson);

    // Members cannot precede the manifest that fixes their identity.
    let response = upload_store(&member_route, b"{}", &store);
    assert_eq!(status_code(&response), StatusCode::CONFLICT);

    let response = upload_store(&manifest_route, &manifest, &store);
    assert_eq!(status_code(&response), StatusCode::OK);
    let response = upload_store(&manifest_route, &manifest, &store);
    assert_eq!(status_code(&response), StatusCode::OK);

    // Member bytes must match the manifest-fixed digest and length exactly.
    let response = upload_store(&member_route, b"{ }", &store);
    assert_eq!(status_code(&response), StatusCode::UNPROCESSABLE_ENTITY);
    let response = upload_store(&member_route, b"{}", &store);
    assert_eq!(status_code(&response), StatusCode::OK);

    // Contradictory manifest bytes conflict permanently; stored bytes win.
    let changed = manifest_bytes(0, b"{\"x\":1}", b"report");
    let response = upload_store(&manifest_route, &changed, &store);
    assert_eq!(status_code(&response), StatusCode::CONFLICT);
    let (bytes, _) = store.manifest(&key).unwrap().unwrap();
    assert_eq!(bytes, manifest);
}

#[tokio::test]
async fn reads_serve_exact_bytes_with_provisional_labels_until_sealed() {
    let fixture = eval_fixture();
    let (_root, store) = store();
    let key = key(0);
    let manifest = manifest_bytes(0, b"{}", b"report");
    store.put_manifest(&key, &manifest).unwrap();
    store
        .put_member(&key, PublicMember::ReportJson, b"{}".as_slice())
        .unwrap();

    let cluster = controller_api(&fixture);
    let response = read_response(EvalRoute::Manifest(key.clone()), &store, Some(&cluster)).await;
    assert_eq!(status_code(&response), StatusCode::OK);
    assert_eq!(
        response.headers().get(GENERATION_STATE_HEADER).unwrap(),
        "provisional"
    );
    assert_eq!(
        response.headers().get("etag").unwrap().to_str().unwrap(),
        format!("\"{}\"", digest(&manifest))
    );
    let body = response.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(body.as_ref(), manifest.as_slice());

    // Content-addressed manifest reads fail closed on any digest difference.
    let wrong = digest(b"other");
    let response = read_response(
        EvalRoute::ManifestDigest(key.clone(), wrong),
        &store,
        Some(&cluster),
    )
    .await;
    assert_eq!(status_code(&response), StatusCode::NOT_FOUND);
    let exact = digest(&manifest);
    let response = read_response(
        EvalRoute::ManifestDigest(key.clone(), exact),
        &store,
        Some(&cluster),
    )
    .await;
    assert_eq!(status_code(&response), StatusCode::OK);

    // Members not yet held are absent, never placeholders.
    let response = read_response(
        EvalRoute::Member(key.clone(), PublicMember::ReportMarkdown),
        &store,
        Some(&cluster),
    )
    .await;
    assert_eq!(status_code(&response), StatusCode::NOT_FOUND);
    let response = read_response(
        EvalRoute::Member(key.clone(), PublicMember::ReportJson),
        &store,
        Some(&cluster),
    )
    .await;
    assert_eq!(status_code(&response), StatusCode::OK);

    // The status document reports held state with an unsealed resolution.
    let response = read_response(EvalRoute::Status(key.clone()), &store, Some(&cluster)).await;
    assert_eq!(status_code(&response), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let document: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(document["state"], json!("provisional"));
    assert_eq!(document["sealResolution"], json!("unsealed"));
    assert_eq!(document["resultsSealed"], json!(false));
    assert_eq!(document["manifestSha256"], json!(digest(&manifest)));
    assert_eq!(document["members"]["report.json"]["held"], json!(true));
    assert_eq!(document["members"]["report.md"]["held"], json!(false));
    assert_eq!(document["complete"], json!(false));
}

#[tokio::test]
async fn member_get_streams_without_collecting_the_body() {
    use sha2::{Digest as _, Sha256};
    use std::io::Read as _;
    let (_root, store) = store();
    let key = key(0);
    let length = (32 << 20) + 1;
    let mut hash = Sha256::new();
    let block = [b'x'; 64 * 1024];
    for _ in 0..512 {
        hash.update(block);
    }
    hash.update(b"x");
    let sha256 = format!("{:x}", hash.finalize());
    let mut manifest: ReportGeneration =
        serde_json::from_slice(&manifest_bytes(0, b"{}", b"report")).unwrap();
    manifest.projection.members.insert(
        PublicMember::ReportJson,
        PublicBlob {
            bytes: length,
            sha256: sha256.clone(),
        },
    );
    store
        .put_manifest(&key, &serde_json::to_vec(&manifest).unwrap())
        .unwrap();
    store
        .put_member(
            &key,
            PublicMember::ReportJson,
            std::io::repeat(b'x').take(length),
        )
        .unwrap();
    let response = read_response(
        EvalRoute::Member(key, PublicMember::ReportJson),
        &store,
        None,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["content-length"], length.to_string());
    let mut body = response.into_body();
    let mut received = 0;
    let mut hash = Sha256::new();
    while let Some(frame) = body.frame().await {
        if let Ok(bytes) = frame.unwrap().into_data() {
            assert!(bytes.len() <= 64 * 1024);
            received += bytes.len() as u64;
            hash.update(bytes);
        }
    }
    assert_eq!(received, length);
    assert_eq!(format!("{:x}", hash.finalize()), sha256);
}

fn chunked_member(length: u64, byte: u8) -> Request<ResultsBody> {
    let stream = futures::stream::iter((0..length).step_by(64 * 1024).map(move |offset| {
        let count = (length - offset).min(64 * 1024) as usize;
        Ok(hyper::body::Frame::data(Bytes::from(vec![byte; count])))
    }));
    Request::builder()
        .method(Method::PUT)
        .body(stream_body(stream))
        .unwrap()
}

#[tokio::test]
async fn upload_spool_validates_chunks_before_promotion_and_cleans_failures() {
    let (root, store) = store();
    let key = key(0);
    store
        .put_manifest(&key, &manifest_bytes(0, b"{}", b"report"))
        .unwrap();
    let blobs = root
        .path()
        .join("evals/fixture-submission/fixture-eval/fixture-eval-uid/blobs");
    for body in [b"{".as_slice(), b"{}extra".as_slice(), b"[]".as_slice()] {
        let request = Request::new(full_body(Bytes::copy_from_slice(body)));
        let response = upload_member(request, &key, PublicMember::ReportJson, &store).await;
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(std::fs::read_dir(&blobs).unwrap().count(), 0);
    }
    let error_stream = futures::stream::iter([
        Ok(hyper::body::Frame::data(Bytes::from_static(b"{"))),
        Err::<_, Box<dyn std::error::Error + Send + Sync>>(
            std::io::Error::other("interrupted upload").into(),
        ),
    ]);
    let response = upload_member(
        Request::new(stream_body(error_stream)),
        &key,
        PublicMember::ReportJson,
        &store,
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(std::fs::read_dir(&blobs).unwrap().count(), 0);
    let response = upload_member(
        Request::new(full_body(Bytes::from_static(b"{}"))),
        &key,
        PublicMember::ReportJson,
        &store,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(std::fs::read_dir(&blobs).unwrap().count(), 1);
    // Correct offered bytes at an already occupied hash path are a real 409,
    // not a malformed-upload 422, and do not replace the stored inode.
    std::fs::write(blobs.join(digest(b"{}")), b"[]").unwrap();
    let response = upload_member(
        Request::new(full_body(Bytes::from_static(b"{}"))),
        &key,
        PublicMember::ReportJson,
        &store,
    )
    .await;
    assert_eq!(response.status(), StatusCode::CONFLICT);
    assert_eq!(std::fs::read(blobs.join(digest(b"{}"))).unwrap(), b"[]");
    assert_eq!(std::fs::read_dir(&blobs).unwrap().count(), 1);
}

#[tokio::test]
async fn upload_spool_streams_without_retaining_chunks() {
    use sha2::{Digest as _, Sha256};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Chunk {
        bytes: Vec<u8>,
        live: Arc<AtomicUsize>,
    }
    impl AsRef<[u8]> for Chunk {
        fn as_ref(&self) -> &[u8] {
            &self.bytes
        }
    }
    impl Drop for Chunk {
        fn drop(&mut self) {
            self.live.fetch_sub(1, Ordering::SeqCst);
        }
    }
    let (_root, store) = store();
    let key = key(0);
    let length = (32 << 20) + 1;
    let mut hash = Sha256::new();
    for _ in 0..512 {
        hash.update([b'x'; 64 * 1024]);
    }
    hash.update(b"x");
    let identity = PublicBlob {
        bytes: length,
        sha256: format!("{:x}", hash.finalize()),
    };
    let mut manifest: ReportGeneration =
        serde_json::from_slice(&manifest_bytes(0, b"{}", b"report")).unwrap();
    manifest
        .projection
        .members
        .insert(PublicMember::ReportJson, identity.clone());
    store
        .put_manifest(&key, &serde_json::to_vec(&manifest).unwrap())
        .unwrap();
    let live = Arc::new(AtomicUsize::new(0));
    let tracked = Arc::clone(&live);
    let stream = futures::stream::iter((0..length).step_by(64 * 1024).map(move |offset| {
        assert_eq!(
            tracked.fetch_add(1, Ordering::SeqCst),
            0,
            "consumer retained a previous body chunk"
        );
        let chunk = Chunk {
            bytes: vec![b'x'; (length - offset).min(64 * 1024) as usize],
            live: Arc::clone(&tracked),
        };
        Ok(hyper::body::Frame::data(Bytes::from_owner(chunk)))
    }));
    let response = upload_member(
        Request::new(stream_body(stream)),
        &key,
        PublicMember::ReportJson,
        &store,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(live.load(Ordering::SeqCst), 0);
    let response = upload_member(
        chunked_member(length + 1, b'x'),
        &key,
        PublicMember::ReportJson,
        &store,
    )
    .await;
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let (_, stored) = store
        .member(&key, PublicMember::ReportJson)
        .unwrap()
        .unwrap();
    assert_eq!(stored, identity);
}

#[tokio::test]
async fn corrupted_existing_storage_is_a_server_fault_not_bad_upload() {
    let (root, store) = store();
    let key = key(0);
    store
        .put_manifest(&key, &manifest_bytes(0, b"{}", b"report"))
        .unwrap();
    let manifest = root
        .path()
        .join("evals/fixture-submission/fixture-eval/fixture-eval-uid/generations/0.json");
    std::fs::write(manifest, b"not a manifest").unwrap();
    let response = upload_member(
        chunked_member(2, b'x'),
        &key,
        PublicMember::ReportJson,
        &store,
    )
    .await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let response = read_response(EvalRoute::Manifest(key), &store, None).await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let response = upload_outcome(Err(StoreError::RawCorruption));
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
}

#[cfg(unix)]
#[tokio::test]
async fn get_body_retains_the_verified_descriptor_not_the_path() {
    let (root, store) = store();
    let key = key(0);
    store
        .put_manifest(&key, &manifest_bytes(0, b"{}", b"report"))
        .unwrap();
    store
        .put_member(&key, PublicMember::ReportJson, b"{}".as_slice())
        .unwrap();
    let response = read_response(
        EvalRoute::Member(key, PublicMember::ReportJson),
        &store,
        None,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    // Remove all paths before the first body poll. Only the verified descriptor
    // can supply these bytes; reopening or eagerly collecting cannot satisfy both tests.
    root.close().unwrap();
    assert_eq!(
        response.into_body().collect().await.unwrap().to_bytes(),
        b"{}".as_slice()
    );
}

#[tokio::test]
async fn get_body_preserves_verified_bytes_after_source_mutation() {
    let (root, store) = store();
    let key = key(0);
    store
        .put_manifest(&key, &manifest_bytes(0, b"{}", b"report"))
        .unwrap();
    store
        .put_member(&key, PublicMember::ReportJson, b"{}".as_slice())
        .unwrap();
    let response = read_response(
        EvalRoute::Member(key, PublicMember::ReportJson),
        &store,
        None,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    std::fs::write(
        root.path()
            .join("evals/fixture-submission/fixture-eval/fixture-eval-uid/blobs")
            .join(digest(b"{}")),
        b"",
    )
    .unwrap();
    assert_eq!(
        response.into_body().collect().await.unwrap().to_bytes(),
        b"{}".as_slice()
    );
}

#[tokio::test]
async fn member_body_reports_unexpected_private_file_truncation() {
    use std::io::Write as _;
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(b"{}").unwrap();
    std::io::Seek::rewind(&mut file).unwrap();
    let fault = file.try_clone().unwrap();
    let identity = PublicBlob {
        bytes: 2,
        sha256: digest(b"{}"),
    };
    let response = member_response(
        file,
        &identity,
        PublicMember::ReportJson,
        GenerationState::Provisional,
    );
    fault.set_len(0).unwrap();
    assert!(response.into_body().collect().await.is_err());
}

#[tokio::test]
async fn validated_receipt_marks_only_its_generation_current() {
    let fixture = eval_fixture();
    let (_root, store) = store();
    let key = key(0);
    let manifest = manifest_bytes(0, b"{}", b"report");
    store.put_manifest(&key, &manifest).unwrap();
    store
        .put_member(&key, PublicMember::ReportJson, b"{}".as_slice())
        .unwrap();
    store
        .put_member(&key, PublicMember::ReportMarkdown, b"report".as_slice())
        .unwrap();

    let writer = || WriterIdentity {
        epoch: 7,
        pod_uid: POD_UID.to_owned(),
    };
    let receipt = ResultReceipt {
        schema: crate::kube::deployment::contracts::receipt::RESULT_RECEIPT_SCHEMA.to_owned(),
        binding: ReceiptBinding {
            eval_uid: "fixture-eval-uid".to_owned(),
            spec_sha256: fixture.resource.spec.semantic_digest().unwrap(),
            slot_sha256: fixture.slot.digest().unwrap(),
            sealing_writer: writer(),
            publishing_writer: writer(),
        },
        seal_sha256: digest(b"seal"),
        report: ReportPointer {
            schema: POINTER_SCHEMA.to_owned(),
            generation: 0,
            manifest_sha256: digest(&manifest),
        },
        journal_prefixes: vec![JournalPrefix {
            generation: 0,
            content: PublicBlob {
                bytes: 8,
                sha256: digest(b"journal!"),
            },
        }],
        custody_sha256: digest(b"custody"),
        coverage: EvalCoverage {
            requested: 1,
            inflight: 0,
            terminal: 1,
            scored: 1,
            excluded: 0,
            no_terminal: 0,
        },
        disposition: ResultDisposition::Completed,
        cleanup_unresolved: 0,
        cleanup_manifest_sha256: digest(b"cleanup"),
    };
    let receipt_cm = json!({
        "metadata": {"name":"fixture-receipt","namespace":"fixture-control","uid":"fixture-receipt-uid"},
        "immutable": true,
        "data": {"receipt.json": serde_json::to_string(&receipt).unwrap()},
    })
    .to_string()
    .into_bytes();

    let mut status = writer_status("controller", 7);
    status["resultsSealed"] = json!(true);
    status["resultReceipt"] = json!({
        "name": "fixture-receipt", "namespace": "fixture-control", "uid": "fixture-receipt-uid",
    });
    status["report"] = json!(&receipt.report);
    status["disposition"] = json!("completed");
    let mut gets = BTreeMap::new();
    gets.insert(CR_PATH.to_owned(), cr_bytes(&fixture, status));
    gets.insert(SLOT_PATH.to_owned(), slot_cm_bytes(&fixture.slot));
    gets.insert(RECEIPT_PATH.to_owned(), receipt_cm);
    let cluster = FixtureApi {
        gets,
        get_paths: Mutex::new(Vec::new()),
        review: Vec::new(),
        reviews: Mutex::new(Vec::new()),
        access_review: sar_bytes(false),
        access_reviews: Mutex::new(Vec::new()),
    };

    let response = read_response(EvalRoute::Status(key.clone()), &store, Some(&cluster)).await;
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let document: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(document["state"], json!("current"));
    assert_eq!(document["sealResolution"], json!("sealed"));
    assert_eq!(document["resultsSealed"], json!(true));
    assert_eq!(document["report"], json!(&receipt.report));
    assert!(document["report"].get("manifestSha256").is_none());
    assert_eq!(document["coverage"], json!(&receipt.coverage));
    assert_eq!(document["disposition"], json!("completed"));
    assert_eq!(document["complete"], json!(true));

    // Mutable or pruned CR projections cannot replace the validated receipt.
    let mut cluster = cluster;
    let original_cr = cluster.gets[CR_PATH].clone();
    for projected in [
        Value::Null,
        json!({"manifestSha256": "invalid"}),
        json!({"schema":"wrong", "generation":99}),
    ] {
        let mut cr: Value = serde_json::from_slice(&original_cr).unwrap();
        cr["status"]["report"] = projected;
        cr["status"]["coverage"] = json!({"requested": "not-a-count"});
        cr["status"]["disposition"] = json!("unknown");
        cluster
            .gets
            .insert(CR_PATH.into(), serde_json::to_vec(&cr).unwrap());
        let response = read_response(EvalRoute::Status(key.clone()), &store, Some(&cluster)).await;
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let document: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(document["report"], json!(&receipt.report));
        assert_eq!(document["coverage"], json!(&receipt.coverage));
        assert_eq!(document["disposition"], json!(receipt.disposition));
    }
    cluster.gets.insert(CR_PATH.into(), original_cr.clone());
    let original_receipt = cluster.gets[RECEIPT_PATH].clone();
    for (pointer, value) in [
        ("/coverage/scored", json!(2)),
        ("/disposition", json!("unknown")),
        ("/report/schema", json!("wrong")),
        ("/binding/evalUid", json!("another-uid")),
    ] {
        let mut invalid = json!(&receipt);
        *invalid.pointer_mut(pointer).unwrap() = value;
        let mut cm: Value = serde_json::from_slice(&original_receipt).unwrap();
        cm["data"]["receipt.json"] = json!(serde_json::to_string(&invalid).unwrap());
        cluster
            .gets
            .insert(RECEIPT_PATH.into(), serde_json::to_vec(&cm).unwrap());
        let response = read_response(EvalRoute::Status(key.clone()), &store, Some(&cluster)).await;
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let document: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(document.get("report").is_none());
        assert!(document.get("coverage").is_none());
        assert!(document.get("disposition").is_none());
        assert_ne!(document["state"], "current");
    }
    cluster.gets.insert(RECEIPT_PATH.into(), original_receipt);
    let mut unacknowledged: Value = serde_json::from_slice(&original_cr).unwrap();
    unacknowledged["status"]["resultsSealed"] = json!(false);
    cluster
        .gets
        .insert(CR_PATH.into(), serde_json::to_vec(&unacknowledged).unwrap());
    let response = read_response(EvalRoute::Status(key.clone()), &store, Some(&cluster)).await;
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let document: Value = serde_json::from_slice(&bytes).unwrap();
    assert!(document.get("report").is_none());
    assert!(document.get("coverage").is_none());
    assert!(document.get("disposition").is_none());
    cluster.gets.insert(CR_PATH.into(), original_cr);

    // Served bytes of the sealed generation are labelled current.
    let response = read_response(EvalRoute::Manifest(key.clone()), &store, Some(&cluster)).await;
    assert_eq!(
        response.headers().get(GENERATION_STATE_HEADER).unwrap(),
        "current"
    );

    // A different generation of the same run is retained stale history.
    let older = self::key(1);
    let response = read_response(EvalRoute::Status(older), &store, Some(&cluster)).await;
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let document: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(document["state"], json!("stale"));

    // An unacknowledged or misbound receipt never seals: a route UID naming a
    // recreated incarnation resolves nothing.
    let cluster = controller_api(&fixture);
    let wrong_uid = EvalKey::new("fixture-submission", "fixture-eval", "recreated-uid")
        .unwrap()
        .generation(0);
    let response = read_response(EvalRoute::Status(wrong_uid), &store, Some(&cluster)).await;
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let document: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(document["state"], json!("provisional"));
    assert_eq!(document["sealResolution"], json!("unavailable"));
}

#[tokio::test]
async fn terminal_view_resolves_the_sealed_publication_and_distinct_release_axis() {
    let fixture = eval_fixture();
    let (_root, store) = store();
    let key = key(0);
    let manifest = manifest_bytes(0, b"{}", b"report");
    store.put_manifest(&key, &manifest).unwrap();

    let writer = || WriterIdentity {
        epoch: 7,
        pod_uid: POD_UID.to_owned(),
    };
    let binding = ReceiptBinding {
        eval_uid: "fixture-eval-uid".to_owned(),
        spec_sha256: fixture.resource.spec.semantic_digest().unwrap(),
        slot_sha256: fixture.slot.digest().unwrap(),
        sealing_writer: writer(),
        publishing_writer: writer(),
    };
    let receipt = ResultReceipt {
        schema: crate::kube::deployment::contracts::receipt::RESULT_RECEIPT_SCHEMA.to_owned(),
        binding: binding.clone(),
        seal_sha256: digest(b"seal"),
        report: ReportPointer {
            schema: POINTER_SCHEMA.to_owned(),
            generation: 0,
            manifest_sha256: digest(&manifest),
        },
        journal_prefixes: vec![JournalPrefix {
            generation: 0,
            content: PublicBlob {
                bytes: 8,
                sha256: digest(b"journal!"),
            },
        }],
        custody_sha256: digest(b"custody"),
        coverage: EvalCoverage {
            requested: 1,
            inflight: 0,
            terminal: 1,
            scored: 1,
            excluded: 0,
            no_terminal: 0,
        },
        disposition: ResultDisposition::Completed,
        cleanup_unresolved: 0,
        cleanup_manifest_sha256: digest(b"cleanup"),
    };
    let receipt_cm = json!({
        "metadata": {"name":"fixture-receipt","namespace":"fixture-control","uid":"fixture-receipt-uid"},
        "immutable": true,
        "data": {"receipt.json": serde_json::to_string(&receipt).unwrap()},
    })
    .to_string()
    .into_bytes();
    let release_receipt = ReleaseReceipt {
        schema: RELEASE_RECEIPT_SCHEMA.to_owned(),
        binding: binding.clone(),
        custody_sha256: digest(b"custody"),
        release_manifest_sha256: digest(b"release-manifest"),
        released_resources: 1,
        pending_creates: 0,
        unresolved_resources: 0,
    };
    let release_cm = json!({
        "metadata": {"name":"fixture-release","namespace":"fixture-control","uid":"fixture-release-uid"},
        "immutable": true,
        "data": {"receipt.json": serde_json::to_string(&release_receipt).unwrap()},
    })
    .to_string()
    .into_bytes();
    const RELEASE_PATH: &str = "/api/v1/namespaces/fixture-control/configmaps/fixture-release";

    let sealed_status = |release: bool| {
        let mut status = writer_status("controller", 7);
        status["resultsSealed"] = json!(true);
        status["resultReceipt"] = json!({
            "name": "fixture-receipt", "namespace": "fixture-control", "uid": "fixture-receipt-uid",
        });
        if release {
            status["releaseReceipt"] = json!({
                "name": "fixture-release", "namespace": "fixture-control", "uid": "fixture-release-uid",
            });
        }
        status
    };
    let cluster_with = |status: Value, with_release_cm: bool| {
        let mut gets = BTreeMap::new();
        gets.insert(CR_PATH.to_owned(), cr_bytes(&fixture, status));
        gets.insert(RECEIPT_PATH.to_owned(), receipt_cm.clone());
        if with_release_cm {
            gets.insert(RELEASE_PATH.to_owned(), release_cm.clone());
        }
        FixtureApi {
            gets,
            get_paths: Mutex::new(Vec::new()),
            review: Vec::new(),
            reviews: Mutex::new(Vec::new()),
            access_review: sar_bytes(false),
            access_reviews: Mutex::new(Vec::new()),
        }
    };

    // Sealed, manifest held, no release receipt: the report axis resolves
    // from the stored publication, seal is established, and release is
    // established as still held (sealing never releases).
    let cluster = cluster_with(sealed_status(false), false);
    let view = terminal_view(&key.eval, Some(&cluster), &store).await;
    assert!(view.sealed);
    assert_eq!(
        view.report,
        Some(SealedPublication {
            generation: 0,
            manifest_sha256: digest(&manifest),
            covered_journal_generation: 0,
        })
    );
    assert_eq!(view.release, TerminalRelease::Held);

    // A validated release receipt flips only the release axis.
    let cluster = cluster_with(sealed_status(true), true);
    let view = terminal_view(&key.eval, Some(&cluster), &store).await;
    assert!(view.sealed);
    assert!(view.report.is_some());
    assert_eq!(view.release, TerminalRelease::Released);

    // A release receipt bound to another incarnation establishes nothing —
    // Unknown, never held-when-unknown (only an ABSENT reference on a sealed
    // run is established-as-held, asserted by the first case above).
    let mut wrong_uid = json!(&release_receipt);
    wrong_uid["binding"]["evalUid"] = json!("another-uid");
    let wrong_cm = json!({
        "metadata": {"name":"fixture-release","namespace":"fixture-control","uid":"fixture-release-uid"},
        "immutable": true,
        "data": {"receipt.json": serde_json::to_string(&wrong_uid).unwrap()},
    });
    let mut cluster = cluster_with(sealed_status(true), false);
    cluster
        .gets
        .insert(RELEASE_PATH.into(), serde_json::to_vec(&wrong_cm).unwrap());
    let view = terminal_view(&key.eval, Some(&cluster), &store).await;
    assert_eq!(view.release, TerminalRelease::Unknown);

    // The sealed pointer without the stored manifest never resolves the
    // report axis (the upload plane's bytes are the publication).
    let (_root2, empty_store) = self::store();
    let cluster = cluster_with(sealed_status(true), true);
    let view = terminal_view(&key.eval, Some(&cluster), &empty_store).await;
    assert!(view.sealed);
    assert_eq!(view.report, None);
    assert_eq!(view.release, TerminalRelease::Released);

    // Unsealed: nothing terminal is established.
    let cluster = cluster_with(writer_status("controller", 7), false);
    let view = terminal_view(&key.eval, Some(&cluster), &store).await;
    assert!(!view.sealed);
    assert_eq!(view.report, None);
    assert_eq!(view.release, TerminalRelease::Unknown);

    // No cluster: every axis fails closed.
    let view = terminal_view(&key.eval, None, &store).await;
    assert_eq!(view, TerminalView::default());
}

#[tokio::test]
async fn preseal_upload_contradicting_the_seal_is_never_current_or_served() {
    let fixture = eval_fixture();
    let (_root, store) = store();
    let key = key(0);
    // Pre-seal, a provisional generation with bytes B was pushed at ordinal 0.
    let provisional = manifest_bytes(0, b"{}", b"report");
    store.put_manifest(&key, &provisional).unwrap();
    store
        .put_member(&key, PublicMember::ReportJson, b"{}".as_slice())
        .unwrap();
    // The durable seal then bound ordinal 0 to DIFFERENT manifest bytes A.
    let sealed_elsewhere = manifest_bytes(0, b"{\"sealed\":true}", b"sealed report");
    let writer = || WriterIdentity {
        epoch: 7,
        pod_uid: POD_UID.to_owned(),
    };
    let receipt = ResultReceipt {
        schema: crate::kube::deployment::contracts::receipt::RESULT_RECEIPT_SCHEMA.to_owned(),
        binding: ReceiptBinding {
            eval_uid: "fixture-eval-uid".to_owned(),
            spec_sha256: fixture.resource.spec.semantic_digest().unwrap(),
            slot_sha256: fixture.slot.digest().unwrap(),
            sealing_writer: writer(),
            publishing_writer: writer(),
        },
        seal_sha256: digest(b"seal"),
        report: ReportPointer {
            schema: POINTER_SCHEMA.to_owned(),
            generation: 0,
            manifest_sha256: digest(&sealed_elsewhere),
        },
        journal_prefixes: vec![JournalPrefix {
            generation: 0,
            content: PublicBlob {
                bytes: 8,
                sha256: digest(b"journal!"),
            },
        }],
        custody_sha256: digest(b"custody"),
        coverage: EvalCoverage {
            requested: 1,
            inflight: 0,
            terminal: 1,
            scored: 1,
            excluded: 0,
            no_terminal: 0,
        },
        disposition: ResultDisposition::Completed,
        cleanup_unresolved: 0,
        cleanup_manifest_sha256: digest(b"cleanup"),
    };
    let receipt_cm = json!({
        "metadata": {"name":"fixture-receipt","namespace":"fixture-control","uid":"fixture-receipt-uid"},
        "immutable": true,
        "data": {"receipt.json": serde_json::to_string(&receipt).unwrap()},
    })
    .to_string()
    .into_bytes();
    let mut status = writer_status("controller", 7);
    status["resultsSealed"] = json!(true);
    status["resultReceipt"] = json!({
        "name": "fixture-receipt", "namespace": "fixture-control", "uid": "fixture-receipt-uid",
    });
    status["report"] = json!(&receipt.report);
    let mut gets = BTreeMap::new();
    gets.insert(CR_PATH.to_owned(), cr_bytes(&fixture, status));
    gets.insert(SLOT_PATH.to_owned(), slot_cm_bytes(&fixture.slot));
    gets.insert(RECEIPT_PATH.to_owned(), receipt_cm);
    let cluster = FixtureApi {
        gets,
        get_paths: Mutex::new(Vec::new()),
        review: Vec::new(),
        reviews: Mutex::new(Vec::new()),
        access_review: sar_bytes(false),
        access_reviews: Mutex::new(Vec::new()),
    };

    // Neither the plain nor the content-addressed manifest route serves bytes
    // that contradict the sealed manifest at its own ordinal.
    let response = read_response(EvalRoute::Manifest(key.clone()), &store, Some(&cluster)).await;
    assert_eq!(status_code(&response), StatusCode::CONFLICT);
    let response = read_response(
        EvalRoute::ManifestDigest(key.clone(), digest(&provisional)),
        &store,
        Some(&cluster),
    )
    .await;
    assert_eq!(status_code(&response), StatusCode::CONFLICT);
    let response = read_response(
        EvalRoute::Member(key.clone(), PublicMember::ReportJson),
        &store,
        Some(&cluster),
    )
    .await;
    assert_eq!(status_code(&response), StatusCode::CONFLICT);

    // Status is truthful: sealed claim observed, held bytes visibly not the
    // sealed generation, and state is provisional — never current.
    let response = read_response(EvalRoute::Status(key.clone()), &store, Some(&cluster)).await;
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let document: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(document["state"], json!("provisional"));
    assert_eq!(document["sealResolution"], json!("sealed"));
    assert_eq!(document["resultsSealed"], json!(true));
    assert_eq!(document["sealedManifestConflict"], json!(true));
    assert_eq!(document["manifestSha256"], json!(digest(&provisional)));

    // The immutable first upload is preserved: the sealed bytes cannot
    // overwrite it through a later upload, and the contradiction persists.
    let response = upload_store(&EvalRoute::Manifest(key.clone()), &sealed_elsewhere, &store);
    assert_eq!(status_code(&response), StatusCode::CONFLICT);
    let (bytes, _) = store.manifest(&key).unwrap().unwrap();
    assert_eq!(bytes, provisional);
}

#[tokio::test]
async fn route_parsing_is_a_closed_shape() {
    let base = "/api/v1/evals/fixture-submission/fixture-eval/fixture-eval-uid/generations/0";
    assert_eq!(parse_route(base), Some(EvalRoute::Status(key(0))));
    assert_eq!(
        parse_route(&format!("{base}/manifest")),
        Some(EvalRoute::Manifest(key(0)))
    );
    assert_eq!(
        parse_route(&format!("{base}/members/report.md")),
        Some(EvalRoute::Member(key(0), PublicMember::ReportMarkdown))
    );
    for path in [
        "/api/v1/evals/fixture-submission/fixture-eval/fixture-eval-uid/generations/0/members/plan.json",
        "/api/v1/evals/fixture-submission/fixture-eval/fixture-eval-uid/generations/0/manifest/nothex",
        "/api/v1/evals/fixture-submission/fixture-eval/fixture-eval-uid/generations/01",
        "/api/v1/evals/fixture-submission/fixture-eval/fixture-eval-uid",
        "/api/v1/evals/default/fixture-eval/fixture-eval-uid/generations/0",
        "/api/v1/evals/fixture-submission/../fixture-eval-uid/generations/0/manifest",
        "/api/v1/jobs",
    ] {
        assert_eq!(parse_route(path), None, "path: {path}");
    }
    let sha = digest(b"manifest");
    assert_eq!(
        parse_route(&format!("{base}/manifest/{sha}")),
        Some(EvalRoute::ManifestDigest(key(0), sha))
    );
}

#[tokio::test]
async fn unknown_eval_routes_are_not_found() {
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .await
        .unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let (socket, _) = listener.accept().await.unwrap();
        hyper::server::conn::http1::Builder::new()
            .serve_connection(
                hyper_util::rt::TokioIo::new(socket),
                hyper::service::service_fn(|request| async move {
                    Ok::<_, std::convert::Infallible>(handle(request).await)
                }),
            )
            .await
            .unwrap();
    });
    let response = reqwest::Client::builder()
        .no_proxy()
        .build()
        .unwrap()
        .get(format!("http://{address}/api/v1/evals/only-three-segments"))
        .header("connection", "close")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let _ = response.bytes().await.unwrap();
    server.await.unwrap();
}

// ---------------------------------------------------------------------------
// Observation sessions: login exchange, signed cookie, per-request
// re-authorization, and header hygiene.
// ---------------------------------------------------------------------------

const SESSION_KEY: &[u8] = b"fixture-session-signing-key-32b!";

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn session_review_bytes(authenticated: bool, username: &str, groups: &[&str]) -> Vec<u8> {
    json!({
        "status": {
            "authenticated": authenticated,
            "user": {"username": username, "groups": groups},
        },
    })
    .to_string()
    .into_bytes()
}

fn sar_bytes(allowed: bool) -> Vec<u8> {
    json!({"status": {"allowed": allowed}})
        .to_string()
        .into_bytes()
}

fn session_api(authenticated: bool, allowed: bool) -> FixtureApi {
    FixtureApi {
        gets: BTreeMap::new(),
        get_paths: Mutex::new(Vec::new()),
        review: session_review_bytes(
            authenticated,
            "system:serviceaccount:fixture-users:viewer",
            &["fixture-viewers", "fixture-users"],
        ),
        reviews: Mutex::new(Vec::new()),
        access_review: sar_bytes(allowed),
        access_reviews: Mutex::new(Vec::new()),
    }
}

fn mint_request() -> SessionMintRequest {
    SessionMintRequest {
        namespace: "fixture-submission".to_owned(),
        name: "fixture-eval".to_owned(),
    }
}

fn session_payload(sub: &str, groups: &[&str], iat: u64, exp: u64) -> SessionPayload {
    SessionPayload {
        sub: sub.to_owned(),
        groups: groups.iter().map(|group| (*group).to_owned()).collect(),
        iat,
        exp,
    }
}

#[test]
fn session_hmac_matches_rfc4231() {
    let mac = |key: &[u8], message: &[u8]| {
        session_mac(key, message)
            .expect("HMAC accepts any key length")
            .finalize()
            .into_bytes()
    };
    // RFC 4231 test case 1.
    assert_eq!(
        hex(&mac(&[0x0b; 20], b"Hi There")),
        "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
    );
    // RFC 4231 test case 2.
    assert_eq!(
        hex(&mac(b"Jefe", b"what do ya want for nothing?")),
        "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
    );
    // RFC 4231 test case 6: a key longer than the block size is hashed first.
    assert_eq!(
        hex(&mac(
            &[0xaa; 131],
            b"Test Using Larger Than Block-Size Key - Hash Key First"
        )),
        "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
    );
}

#[test]
fn session_tokens_round_trip_and_fail_closed() {
    let payload = session_payload(
        "user@example.com",
        &["team-a"],
        1_000,
        1_000 + SESSION_TTL_SECS,
    );
    let token = mint_session_token(SESSION_KEY, &payload).unwrap();
    assert!(token.starts_with("v1."));
    assert!(token.len() <= MAX_SESSION_TOKEN_BYTES);
    let verified = verify_session_token(SESSION_KEY, &token, 2_000).unwrap();
    assert_eq!(verified, payload);

    // A wrong key, a tampered payload and a tampered MAC all fail closed.
    assert!(verify_session_token(b"another-session-signing-key-32b!", &token, 2_000).is_none());
    let (prefix, mac) = token.rsplit_once('.').unwrap();
    let forged = format!(
        "v1.{}.{}",
        URL_SAFE_NO_PAD.encode(b"{\"sub\":\"root\",\"groups\":[],\"iat\":1000,\"exp\":999999}"),
        mac
    );
    assert!(verify_session_token(SESSION_KEY, &forged, 2_000).is_none());
    // Flip the FIRST MAC character: it is fully significant (the trailing
    // character of an unpadded base64 encoding carries pad bits and could
    // decode to the same bytes).
    let flipped = if mac.starts_with('A') { 'B' } else { 'A' };
    let tampered = format!("{prefix}.{flipped}{}", &mac[1..]);
    assert!(verify_session_token(SESSION_KEY, &tampered, 2_000).is_none());

    // Expiry and not-yet-issued bounds are enforced at verification time.
    assert!(verify_session_token(SESSION_KEY, &token, 1_000 + SESSION_TTL_SECS).is_none());
    assert!(verify_session_token(SESSION_KEY, &token, 999).is_none());

    // A longer-lived token than the TTL never verifies, even well signed.
    let long_lived = session_payload("user@example.com", &[], 1_000, 1_000 + SESSION_TTL_SECS + 1);
    let token = mint_session_token(SESSION_KEY, &long_lived).unwrap();
    assert!(verify_session_token(SESSION_KEY, &token, 2_000).is_none());

    // Oversized identities are refused at verify (and unmintable past the
    // cookie bound).
    let big_sub = "u".repeat(MAX_SESSION_IDENTITY_FIELD_BYTES + 1);
    let oversized = session_payload(&big_sub, &[], 1_000, 1_000 + SESSION_TTL_SECS);
    let token = mint_session_token(SESSION_KEY, &oversized).unwrap();
    assert!(verify_session_token(SESSION_KEY, &token, 2_000).is_none());
    let many_groups: Vec<String> = (0..=MAX_SESSION_GROUPS).map(|i| format!("g{i}")).collect();
    let crowded = SessionPayload {
        sub: "user@example.com".to_owned(),
        groups: many_groups,
        iat: 1_000,
        exp: 1_000 + SESSION_TTL_SECS,
    };
    let token = mint_session_token(SESSION_KEY, &crowded).unwrap();
    assert!(verify_session_token(SESSION_KEY, &token, 2_000).is_none());

    // Malformed shapes: missing version, missing MAC, empty segments.
    for token in ["", "v1.", "v1..", "v2.abc.def", "v1.abc", "not-a-token"] {
        assert!(
            verify_session_token(SESSION_KEY, token, 2_000).is_none(),
            "{token}"
        );
    }
}

#[test]
fn session_cookie_extraction_is_exact_and_bounded() {
    let mut headers = hyper::HeaderMap::new();
    headers.insert(
        hyper::header::COOKIE,
        "other=1; __Host-aiperf-eval-observe=the-token; theme=dark"
            .parse()
            .unwrap(),
    );
    assert_eq!(session_cookie(&headers).as_deref(), Some("the-token"));
    headers.append(hyper::header::COOKIE, "another=2".parse().unwrap());
    assert_eq!(session_cookie(&headers).as_deref(), Some("the-token"));
    let empty = hyper::HeaderMap::new();
    assert!(session_cookie(&empty).is_none());
    let mut wrong = hyper::HeaderMap::new();
    wrong.insert(
        hyper::header::COOKIE,
        "__Host-aiperf-eval-observe-other=x".parse().unwrap(),
    );
    assert!(session_cookie(&wrong).is_none());
}

#[tokio::test]
async fn session_mint_authenticates_authorizes_and_sets_a_locked_down_cookie() {
    let api = session_api(true, true);
    let response = session_mint_authorized(
        &api,
        SESSION_KEY,
        "viewer-token",
        &mint_request(),
        1_000_000,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers().get("cache-control").unwrap(), "no-store");
    let cookie = response
        .headers()
        .get(hyper::header::SET_COOKIE)
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    assert!(cookie.starts_with("__Host-aiperf-eval-observe="));
    for attribute in [
        "Path=/",
        "HttpOnly",
        "Secure",
        "SameSite=Strict",
        "Max-Age=28800",
    ] {
        assert!(
            cookie.contains(attribute),
            "cookie lacks {attribute}: {cookie}"
        );
    }
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let document: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(document["expiresAt"], json!(1_000_000 + SESSION_TTL_SECS));
    // The body must not carry the token or the upstream credential.
    let body_text = String::from_utf8(body.to_vec()).unwrap();
    assert!(!body_text.contains("viewer-token") && !body_text.contains("\"v1."));

    // The TokenReview authenticated the presented credential without an
    // audience claim (user credentials are not audience-bound here). Clone
    // the recordings out of the lock rather than holding a guard.
    let reviews = api.reviews.lock().unwrap().clone();
    assert_eq!(reviews.len(), 1);
    assert_eq!(reviews[0]["spec"]["token"], json!("viewer-token"));
    assert!(reviews[0]["spec"].get("audiences").is_none());

    // The SubjectAccessReview bound the reviewed identity to this exact run.
    let sars = api.access_reviews.lock().unwrap().clone();
    assert_eq!(sars.len(), 1);
    assert_eq!(
        sars[0]["spec"]["user"],
        json!("system:serviceaccount:fixture-users:viewer")
    );
    assert_eq!(
        sars[0]["spec"]["groups"],
        json!(["fixture-viewers", "fixture-users"])
    );
    assert_eq!(
        sars[0]["spec"]["resourceAttributes"],
        json!({
            "namespace": "fixture-submission",
            "verb": "get",
            "group": "aiperf.nvidia.com",
            "resource": "aiperfevals",
            "name": "fixture-eval",
        })
    );

    // The minted cookie re-authorizes the same run through a fresh SAR.
    let token = cookie["__Host-aiperf-eval-observe=".len()..]
        .split(';')
        .next()
        .unwrap();
    let mut headers = hyper::HeaderMap::new();
    headers.insert(
        hyper::header::COOKIE,
        format!("other=1; {OBSERVATION_SESSION_COOKIE}={token}")
            .parse()
            .unwrap(),
    );
    let identity = authorize_observation(
        &api,
        SESSION_KEY,
        "fixture-submission",
        "fixture-eval",
        &headers,
        1_000_100,
    )
    .await
    .unwrap();
    assert_eq!(
        identity.username,
        "system:serviceaccount:fixture-users:viewer"
    );
    assert_eq!(identity.groups, ["fixture-viewers", "fixture-users"]);
    assert_eq!(identity.expires_at_unix, 1_000_000 + SESSION_TTL_SECS);
    assert_eq!(api.access_reviews.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn session_mint_refuses_closed_at_every_step() {
    // Unauthenticated credentials: 401, and no SAR is ever attempted.
    let api = session_api(false, true);
    let response =
        session_mint_authorized(&api, SESSION_KEY, "bad-token", &mint_request(), 1_000).await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert!(response.headers().contains_key("www-authenticate"));
    assert!(!response.headers().contains_key(hyper::header::SET_COOKIE));
    assert!(api.access_reviews.lock().unwrap().is_empty());

    // Authenticated but not authorized for the run: 403, no cookie.
    let api = session_api(true, false);
    let response =
        session_mint_authorized(&api, SESSION_KEY, "viewer-token", &mint_request(), 1_000).await;
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    assert!(!response.headers().contains_key(hyper::header::SET_COOKIE));

    // Cluster outages fail closed with content-free 503s.
    let api = FixtureApi {
        gets: BTreeMap::new(),
        get_paths: Mutex::new(Vec::new()),
        review: Vec::new(),
        reviews: Mutex::new(Vec::new()),
        access_review: Vec::new(),
        access_reviews: Mutex::new(Vec::new()),
    };
    let response =
        session_mint_authorized(&api, SESSION_KEY, "viewer-token", &mint_request(), 1_000).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);

    // An identity too large for a cookie is refused before any SAR, never
    // truncated.
    let groups: Vec<String> = (0..=MAX_SESSION_GROUPS)
        .map(|i| format!("group-{i}"))
        .collect();
    let api = FixtureApi {
        gets: BTreeMap::new(),
        get_paths: Mutex::new(Vec::new()),
        review: json!({
            "status": {
                "authenticated": true,
                "user": {"username": "viewer", "groups": groups},
            },
        })
        .to_string()
        .into_bytes(),
        reviews: Mutex::new(Vec::new()),
        access_review: sar_bytes(true),
        access_reviews: Mutex::new(Vec::new()),
    };
    let response =
        session_mint_authorized(&api, SESSION_KEY, "viewer-token", &mint_request(), 1_000).await;
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    assert!(!response.headers().contains_key(hyper::header::SET_COOKIE));
    assert!(api.access_reviews.lock().unwrap().is_empty());
}

#[tokio::test]
async fn observation_authorization_rechecks_rbac_on_every_request() {
    let mut api = session_api(true, true);
    let payload = session_payload(
        "system:serviceaccount:fixture-users:viewer",
        &["fixture-viewers"],
        1_000,
        1_000 + SESSION_TTL_SECS,
    );
    let token = mint_session_token(SESSION_KEY, &payload).unwrap();
    let mut headers = hyper::HeaderMap::new();
    headers.insert(
        hyper::header::COOKIE,
        format!("{OBSERVATION_SESSION_COOKIE}={token}")
            .parse()
            .unwrap(),
    );

    // No cookie, a forged cookie and an expired cookie are all 401 before any
    // cluster access.
    let empty = hyper::HeaderMap::new();
    let response = authorize_observation(
        &api,
        SESSION_KEY,
        "fixture-submission",
        "fixture-eval",
        &empty,
        2_000,
    )
    .await
    .unwrap_err();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let mut forged_headers = hyper::HeaderMap::new();
    forged_headers.insert(
        hyper::header::COOKIE,
        format!("{OBSERVATION_SESSION_COOKIE}=v1.forged.forged")
            .parse()
            .unwrap(),
    );
    let response = authorize_observation(
        &api,
        SESSION_KEY,
        "fixture-submission",
        "fixture-eval",
        &forged_headers,
        2_000,
    )
    .await
    .unwrap_err();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let response = authorize_observation(
        &api,
        SESSION_KEY,
        "fixture-submission",
        "fixture-eval",
        &headers,
        1_000 + SESSION_TTL_SECS,
    )
    .await
    .unwrap_err();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert!(api.access_reviews.lock().unwrap().is_empty());

    // Authorized once…
    authorize_observation(
        &api,
        SESSION_KEY,
        "fixture-submission",
        "fixture-eval",
        &headers,
        2_000,
    )
    .await
    .unwrap();
    // …and RBAC revocation terminates access on the very next request, not
    // at session expiry.
    api.access_review = sar_bytes(false);
    let response = authorize_observation(
        &api,
        SESSION_KEY,
        "fixture-submission",
        "fixture-eval",
        &headers,
        2_001,
    )
    .await
    .unwrap_err();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    assert_eq!(api.access_reviews.lock().unwrap().len(), 2);
}

#[test]
fn session_route_prechecks_fail_closed_before_any_cluster_access() {
    // Method gate: only GET/HEAD/POST exist on the session route.
    let response = session_mint_precheck(&Method::GET, &hyper::HeaderMap::new()).unwrap_err();
    assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(response.headers().get("allow").unwrap(), "GET, HEAD, POST");

    // Missing or malformed credentials: 401 with a Bearer challenge.
    let response = session_mint_precheck(&Method::POST, &hyper::HeaderMap::new()).unwrap_err();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert!(response.headers().contains_key("www-authenticate"));

    // A credential without a JSON content-type is a 415 (login-CSRF
    // mitigation); with one, the precheck yields the bearer.
    let mut headers = hyper::HeaderMap::new();
    headers.insert(
        hyper::header::AUTHORIZATION,
        "Bearer viewer-token".parse().unwrap(),
    );
    let response = session_mint_precheck(&Method::POST, &headers).unwrap_err();
    assert_eq!(response.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    headers.insert(
        hyper::header::CONTENT_TYPE,
        "application/json; charset=utf-8".parse().unwrap(),
    );
    assert_eq!(
        session_mint_precheck(&Method::POST, &headers).unwrap(),
        "viewer-token"
    );

    // Bodies: strict shape, DNS labels only.
    assert!(parse_session_mint_body(br#"{"namespace":"ns","name":"run"}"#).is_ok());
    for body in [
        &br#"{"namespace":"ns","name":"run","extra":true}"#[..],
        br#"{"namespace":"ns"}"#,
        br#"{"namespace":"bad/ns","name":"run"}"#,
        br#"{"namespace":"ns","name":"UPPER"}"#,
        br#"not json"#,
        br#""#,
    ] {
        assert!(
            parse_session_mint_body(body).is_err(),
            "body must refuse: {}",
            String::from_utf8_lossy(body)
        );
    }
}

#[test]
fn session_probe_targets_are_strict_dns_labels() {
    assert_eq!(
        session_probe_target(Some("namespace=bench-ns&name=job-alpha")),
        Some(("bench-ns".to_owned(), "job-alpha".to_owned()))
    );
    assert_eq!(
        session_probe_target(Some("name=job-alpha&namespace=bench-ns")),
        Some(("bench-ns".to_owned(), "job-alpha".to_owned()))
    );
    for query in [
        None,
        Some(""),
        Some("namespace=bench-ns"),
        Some("namespace=bench-ns&name=job-alpha&extra=1=2"),
        Some("namespace=bad%2Fns&name=job-alpha"),
        Some("namespace=bench-ns&name=no_equals_sign"),
    ] {
        assert!(session_probe_target(query).is_none(), "query: {query:?}");
    }
}

#[test]
fn observation_header_hygiene_strips_identity_and_credentials() {
    let mut headers = hyper::HeaderMap::new();
    for (name, value) in [
        ("authorization", "Bearer leaked-upload-token"),
        ("proxy-authorization", "Basic czM="),
        ("x-forwarded-for", "10.0.0.1"),
        ("x-forwarded-user", "mallory"),
        ("x-auth-request-user", "mallory"),
        ("x-original-uri", "/internal"),
        ("forwarded", "for=10.0.0.1"),
        ("x-real-ip", "10.0.0.1"),
        ("connection", "keep-alive"),
        ("host", "results.example.test"),
        ("upgrade", "websocket"),
        (
            "cookie",
            "__Host-aiperf-eval-observe=session-secret; theme=dark",
        ),
        ("accept", "text/html"),
    ] {
        headers.insert(
            hyper::header::HeaderName::from_bytes(name.as_bytes()).unwrap(),
            value.parse().unwrap(),
        );
    }

    // The dashboard forward set keeps ordinary headers and unrelated cookies
    // but drops every credential and client-identity carrier (HeaderMap
    // iteration order is unspecified, so compare as a map).
    let forwarded: BTreeMap<String, String> = forwardable_dashboard_headers(&headers)
        .iter()
        .map(|(name, value)| (name.as_str().to_owned(), value.to_str().unwrap().to_owned()))
        .collect();
    assert_eq!(forwarded.len(), 2, "forwarded: {forwarded:?}");
    assert_eq!(
        forwarded.get("cookie").map(String::as_str),
        Some("theme=dark")
    );
    assert_eq!(
        forwarded.get("accept").map(String::as_str),
        Some("text/html")
    );

    // A cookie header holding only the session cookie is dropped entirely.
    let mut only_session = hyper::HeaderMap::new();
    only_session.insert(
        hyper::header::COOKIE,
        "__Host-aiperf-eval-observe=session-secret".parse().unwrap(),
    );
    assert!(forwardable_dashboard_headers(&only_session).is_empty());

    // The inbound observation boundary strips spoofable proxy identity but
    // keeps the sanctioned credential carriers (bearer at login, cookie
    // elsewhere) and ordinary headers.
    strip_client_identity_headers(&mut headers);
    assert!(headers.contains_key("authorization"));
    assert!(headers.contains_key("cookie"));
    assert!(headers.contains_key("accept"));
    for name in [
        "x-forwarded-for",
        "x-forwarded-user",
        "x-auth-request-user",
        "x-original-uri",
        "forwarded",
        "x-real-ip",
    ] {
        assert!(!headers.contains_key(name), "{name} survived stripping");
    }
}

/// The signing key is a credential re-read on every observation request, so
/// the read must stop at the key bound instead of buffering whatever the path
/// holds. This guards the bound itself: an unbounded read consumes the whole
/// fixture and the position assertion fails.
#[test]
fn session_key_read_stops_at_the_key_bound() {
    const FIXTURE_BYTES: usize = MAX_SESSION_KEY_BYTES * 64;
    let mut reader = std::io::Cursor::new(vec![b'k'; FIXTURE_BYTES]);
    let refused =
        read_session_key(&mut reader).expect_err("content past the key bound must be refused");
    assert_eq!(refused.kind(), std::io::ErrorKind::InvalidData);
    assert!(
        reader.position() <= (MAX_SESSION_KEY_PREFIX_BYTES + SESSION_KEY_CHUNK_BYTES) as u64,
        "the key read consumed {} of {FIXTURE_BYTES} bytes; the bound did not stop it",
        reader.position()
    );
    assert!(
        reader.position() < FIXTURE_BYTES as u64,
        "the key read consumed the whole fixture"
    );
}

/// A trailing CR/LF run of any length is what the caller's trim removes, so a
/// saturated read is only a key when everything after the prefix is CR/LF.
///
/// This is the lossless half of the bound: a read that simply stopped at a
/// fixed offset would report `k * 32` here, the trim would remove the newline
/// run, and a 4100-byte file the product refuses would become a working
/// signing key. A whole-file read refuses it; so must this one.
#[test]
fn session_key_read_refuses_content_hidden_behind_a_newline_run() {
    let mut contents = vec![b'k'; MIN_SESSION_KEY_BYTES];
    contents.resize(4099, b'\n');
    contents.push(b'X');
    assert_eq!(contents.len(), 4100);
    let refused = read_session_key(std::io::Cursor::new(contents))
        .expect_err("a byte hidden behind a newline run must refuse the key");
    assert_eq!(refused.kind(), std::io::ErrorKind::InvalidData);
}

/// The bound is wide enough for every key the length check accepts, including
/// a maximum-length key with the CRLF a mounted Secret may carry and a key
/// followed by a long newline run: the bounded read refuses nothing that worked
/// before it.
#[test]
fn session_key_read_accepts_every_key_the_length_check_accepts() {
    for key_len in [MIN_SESSION_KEY_BYTES, MAX_SESSION_KEY_BYTES] {
        for suffix in ["", "\n", "\r\n"] {
            let mut contents = vec![b'k'; key_len];
            contents.extend_from_slice(suffix.as_bytes());
            let mut key = read_session_key(std::io::Cursor::new(contents))
                .expect("an in-memory read cannot fail");
            while matches!(key.last(), Some(b'\r' | b'\n')) {
                key.pop();
            }
            assert_eq!(
                key.len(),
                key_len,
                "{key_len}-byte key with suffix {suffix:?} was not read whole"
            );
        }
    }
    // A long trailing newline run is still a key: refusing every saturated read
    // would reject a file that works today.
    let mut contents = vec![b'k'; MIN_SESSION_KEY_BYTES];
    contents.resize(contents.len() + 100_000, b'\n');
    let mut key = read_session_key(std::io::Cursor::new(contents))
        .expect("a long newline run is still a key");
    while matches!(key.last(), Some(b'\r' | b'\n')) {
        key.pop();
    }
    assert_eq!(key.len(), MIN_SESSION_KEY_BYTES);
}

/// The file wrapper reads the mounted path and hands the bytes to the same
/// length check; a key file that is too large is refused rather than accepted
/// as a truncated prefix.
#[test]
fn session_key_file_refuses_an_over_long_key() {
    let dir = tempfile::tempdir().expect("a temporary directory is available");
    let accepted = dir.path().join("accepted-key");
    std::fs::write(&accepted, vec![b'k'; 64]).expect("the fixture key is writable");
    let mut key = read_session_key_file(&accepted).expect("the fixture key is readable");
    while matches!(key.last(), Some(b'\r' | b'\n')) {
        key.pop();
    }
    assert_eq!(key.len(), 64);

    let oversized = dir.path().join("oversized-key");
    std::fs::write(&oversized, vec![b'k'; MAX_SESSION_KEY_BYTES * 4])
        .expect("the oversized fixture is writable");
    let refused = read_session_key_file(&oversized)
        .expect_err("an oversized key file must be refused, not truncated into a key");
    assert_eq!(refused.kind(), std::io::ErrorKind::InvalidData);

    // The same file with a newline run instead of content is still a key.
    let padded = dir.path().join("padded-key");
    let mut contents = vec![b'k'; MIN_SESSION_KEY_BYTES];
    contents.resize(contents.len() + 100_000, b'\n');
    std::fs::write(&padded, contents).expect("the padded fixture is writable");
    let mut key = read_session_key_file(&padded).expect("a long newline run is still a key");
    while matches!(key.last(), Some(b'\r' | b'\n')) {
        key.pop();
    }
    assert_eq!(key.len(), MIN_SESSION_KEY_BYTES);
}
