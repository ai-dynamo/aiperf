// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! In-memory OTLP, MLflow, and W&B collector mocks.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};

use axum::Json;
use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::IntoResponse;
use base64::Engine;
use md5::{Digest as _, Md5};
use parking_lot::Mutex;
use serde_json::{Value, json};

use crate::AppState;
use crate::handlers::MockJson;

/// Captured observability payloads exposed through [`crate::AppState`].
#[derive(Debug, Default)]
pub struct ObservabilityState {
    otel_metrics: Mutex<Vec<Vec<u8>>>,
    mlflow_experiments: Mutex<BTreeMap<String, String>>,
    mlflow_runs: Mutex<BTreeMap<String, Value>>,
    mlflow_events: Mutex<Vec<MlflowEvent>>,
    wandb_runs: Mutex<Vec<CapturedWandbRun>>,
    wandb_online: Mutex<WandbOnlineState>,
    next_experiment: AtomicU64,
    next_run: AtomicU64,
}

/// One captured MLflow interaction in server arrival order.
#[derive(Clone, Debug)]
pub enum MlflowEvent {
    /// A JSON tracking API request and the response returned by the mock.
    Request(MlflowRequest),
    /// A binary artifact proxy upload.
    Artifact(CapturedArtifact),
}

/// One captured MLflow JSON request.
#[derive(Clone, Debug)]
pub struct MlflowRequest {
    /// REST route suffix, such as `runs/log-batch`.
    pub route: String,
    /// Parsed request body.
    pub body: Value,
    /// JSON response returned by the mock.
    pub response_body: Value,
}

/// One captured MLflow artifact upload.
#[derive(Clone, Debug)]
pub struct CapturedArtifact {
    /// Artifact path below the MLflow proxy route.
    pub path: String,
    /// Uploaded bytes.
    pub body: Vec<u8>,
}

/// One AIPerf W&B datastore upload.
#[derive(Clone, Debug)]
pub struct CapturedWandbRun {
    /// W&B entity supplied by the exporter.
    pub entity: Option<String>,
    /// W&B project supplied by the exporter.
    pub project: String,
    /// W&B run id supplied by the exporter.
    pub run_id: String,
    /// Complete `.wandb` datastore bytes.
    pub body: Vec<u8>,
}

impl ObservabilityState {
    /// Snapshot raw OTLP/HTTP protobuf requests in arrival order.
    pub fn otel_metrics(&self) -> Vec<Vec<u8>> {
        self.otel_metrics.lock().clone()
    }

    /// Snapshot captured MLflow JSON calls.
    pub fn mlflow_requests(&self) -> Vec<MlflowRequest> {
        self.mlflow_events
            .lock()
            .iter()
            .filter_map(|event| match event {
                MlflowEvent::Request(request) => Some(request.clone()),
                MlflowEvent::Artifact(_) => None,
            })
            .collect()
    }

    /// Snapshot captured MLflow artifact uploads.
    pub fn mlflow_artifacts(&self) -> Vec<CapturedArtifact> {
        self.mlflow_events
            .lock()
            .iter()
            .filter_map(|event| match event {
                MlflowEvent::Request(_) => None,
                MlflowEvent::Artifact(artifact) => Some(artifact.clone()),
            })
            .collect()
    }

    /// Snapshot all MLflow interactions in server arrival order.
    pub fn mlflow_events(&self) -> Vec<MlflowEvent> {
        self.mlflow_events.lock().clone()
    }

    /// Snapshot captured W&B datastore uploads.
    pub fn wandb_runs(&self) -> Vec<CapturedWandbRun> {
        self.wandb_runs.lock().clone()
    }

    /// Snapshot accepted online W&B interactions in arrival order, excluding credentials.
    pub fn wandb_events(&self) -> Vec<WandbEvent> {
        self.wandb_online.lock().events.clone()
    }

    /// Snapshot the server-assigned artifact versions and their commit state.
    pub fn wandb_artifacts(&self) -> Vec<CapturedWandbArtifact> {
        self.wandb_online
            .lock()
            .artifacts
            .iter()
            .map(|(id, artifact)| CapturedWandbArtifact {
                id: id.clone(),
                entity: artifact.entity.clone(),
                project: artifact.project.clone(),
                run: artifact.run.clone(),
                collection: artifact.collection.clone(),
                artifact_type: artifact.artifact_type.clone(),
                digest: artifact.digest.clone(),
                version: artifact.version,
                committed: artifact.committed,
            })
            .collect()
    }

    /// Reject the next matching online operation with a deterministic HTTP status.
    /// GraphQL operation names, `file_stream`, and `upload` are supported.
    pub fn fail_next_wandb(&self, operation: &str, status: StatusCode) {
        self.wandb_online.lock().failure = Some((operation.to_string(), status));
    }
}

pub(crate) async fn receive_otel(
    State(state): State<std::sync::Arc<AppState>>,
    body: Bytes,
) -> StatusCode {
    state.observability.otel_metrics.lock().push(body.to_vec());
    StatusCode::OK
}

pub(crate) async fn mlflow_get_experiment(
    State(state): State<std::sync::Arc<AppState>>,
    Query(query): Query<BTreeMap<String, String>>,
) -> impl IntoResponse {
    let Some(name) = query.get("experiment_name") else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error_code": "INVALID_PARAMETER_VALUE"})),
        );
    };
    match state.observability.mlflow_experiments.lock().get(name) {
        Some(id) => (
            StatusCode::OK,
            Json(json!({"experiment": {"experiment_id": id, "name": name}})),
        ),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({"error_code": "RESOURCE_DOES_NOT_EXIST"})),
        ),
    }
}

pub(crate) async fn mlflow_create_experiment(
    State(state): State<std::sync::Arc<AppState>>,
    MockJson(body): MockJson<Value>,
) -> impl IntoResponse {
    let Some(name) = body.get("name").and_then(Value::as_str) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error_code": "INVALID_PARAMETER_VALUE"})),
        );
    };
    let mut experiments = state.observability.mlflow_experiments.lock();
    if experiments.contains_key(name) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error_code": "RESOURCE_ALREADY_EXISTS"})),
        );
    }
    let id = state
        .observability
        .next_experiment
        .fetch_add(1, Ordering::Relaxed)
        .to_string();
    experiments.insert(name.to_string(), id.clone());
    let response_body = json!({"experiment_id": id});
    state
        .observability
        .mlflow_events
        .lock()
        .push(MlflowEvent::Request(MlflowRequest {
            route: "experiments/create".to_string(),
            body,
            response_body: response_body.clone(),
        }));
    (StatusCode::OK, Json(response_body))
}

pub(crate) async fn mlflow_create_run(
    State(state): State<std::sync::Arc<AppState>>,
    MockJson(body): MockJson<Value>,
) -> impl IntoResponse {
    let experiment_id = body
        .get("experiment_id")
        .and_then(Value::as_str)
        .unwrap_or("0");
    let run_id = format!(
        "mock-run-{}",
        state.observability.next_run.fetch_add(1, Ordering::Relaxed)
    );
    let artifact_uri = format!("mlflow-artifacts:/{experiment_id}/{run_id}/artifacts");
    let tags = body.get("tags").cloned().unwrap_or_else(|| json!([]));
    let run = json!({
        "info": {
            "run_id": run_id,
            "experiment_id": experiment_id,
            "run_name": body.get("run_name").and_then(Value::as_str).unwrap_or(""),
            "artifact_uri": artifact_uri
        },
        "data": {
            "tags": tags
        }
    });
    state
        .observability
        .mlflow_runs
        .lock()
        .insert(run_id, run.clone());
    let response_body = json!({"run": run});
    state
        .observability
        .mlflow_events
        .lock()
        .push(MlflowEvent::Request(MlflowRequest {
            route: "runs/create".to_string(),
            body,
            response_body: response_body.clone(),
        }));
    (StatusCode::OK, Json(response_body))
}

pub(crate) async fn mlflow_get_run(
    State(state): State<std::sync::Arc<AppState>>,
    Query(query): Query<BTreeMap<String, String>>,
) -> impl IntoResponse {
    let Some(run_id) = query.get("run_id") else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error_code": "INVALID_PARAMETER_VALUE"})),
        );
    };
    let run = {
        let runs = state.observability.mlflow_runs.lock();
        runs.get(run_id).cloned()
    };
    let (status, response_body) = match run {
        Some(run) => (StatusCode::OK, json!({"run": run})),
        None => (
            StatusCode::NOT_FOUND,
            json!({"error_code": "RESOURCE_DOES_NOT_EXIST"}),
        ),
    };
    state
        .observability
        .mlflow_events
        .lock()
        .push(MlflowEvent::Request(MlflowRequest {
            route: "runs/get".to_string(),
            body: json!({"run_id": run_id}),
            response_body: response_body.clone(),
        }));
    (status, Json(response_body))
}

async fn capture_mlflow_json(
    state: std::sync::Arc<AppState>,
    route: &'static str,
    body: Value,
) -> impl IntoResponse {
    let response_body = json!({});
    state
        .observability
        .mlflow_events
        .lock()
        .push(MlflowEvent::Request(MlflowRequest {
            route: route.to_string(),
            body,
            response_body: response_body.clone(),
        }));
    (StatusCode::OK, Json(response_body))
}

pub(crate) async fn mlflow_log_batch(
    State(state): State<std::sync::Arc<AppState>>,
    MockJson(body): MockJson<Value>,
) -> impl IntoResponse {
    capture_mlflow_json(state, "runs/log-batch", body).await
}

pub(crate) async fn mlflow_update_run(
    State(state): State<std::sync::Arc<AppState>>,
    MockJson(body): MockJson<Value>,
) -> impl IntoResponse {
    capture_mlflow_json(state, "runs/update", body).await
}

pub(crate) async fn mlflow_artifact(
    State(state): State<std::sync::Arc<AppState>>,
    Path(path): Path<String>,
    body: Bytes,
) -> StatusCode {
    state
        .observability
        .mlflow_events
        .lock()
        .push(MlflowEvent::Artifact(CapturedArtifact {
            path,
            body: body.to_vec(),
        }));
    StatusCode::OK
}

pub(crate) async fn receive_wandb(
    State(state): State<std::sync::Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> StatusCode {
    let header = |name: &'static str| {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::to_string)
    };
    let Some(project) = header("x-wandb-project") else {
        return StatusCode::BAD_REQUEST;
    };
    let Some(run_id) = header("x-wandb-run-id") else {
        return StatusCode::BAD_REQUEST;
    };
    state
        .observability
        .wandb_runs
        .lock()
        .push(CapturedWandbRun {
            entity: header("x-wandb-entity"),
            project,
            run_id,
            body: body.to_vec(),
        });
    StatusCode::OK
}

/// One server-assigned artifact version, without client-selected version labels.
#[derive(Clone, Debug)]
pub struct CapturedWandbArtifact {
    /// Server-generated artifact ID.
    pub id: String,
    /// Run owner.
    pub entity: String,
    /// Project owner.
    pub project: String,
    /// Run that created this artifact.
    pub run: String,
    /// Artifact collection name.
    pub collection: String,
    /// Artifact type (for example, `run_table` or `aiperf-run`).
    pub artifact_type: String,
    /// Manifest-level digest supplied at creation.
    pub digest: String,
    /// Zero-based version assigned within the collection by the mock.
    pub version: u64,
    /// Whether the manifest and all files were registered before commit.
    pub committed: bool,
}

/// One authenticated GraphQL call, file-stream update, or signed raw-byte upload.
#[derive(Clone, Debug)]
pub enum WandbEvent {
    /// A validated SDK-shaped GraphQL mutation and its server response.
    Graphql {
        /// Mutation name.
        operation: String,
        /// Full parsed GraphQL request, without the authentication header.
        request: Value,
        /// Request variables, without the authentication header.
        variables: Value,
        /// Data returned by the mock, including server-assigned IDs.
        response: Value,
    },
    /// A validated run file-stream update.
    FileStream {
        /// Canonical run entity.
        entity: String,
        /// Canonical run project.
        project: String,
        /// Canonical run name.
        run: String,
        /// Raw parsed update, with JSON history lines still represented as strings.
        body: Value,
    },
    /// A signed PUT, retaining its exact binary bytes and upload identity.
    Upload {
        /// Run file, artifact entry, or artifact manifest.
        kind: WandbUploadKind,
        /// Raw bytes as received.
        body: Vec<u8>,
    },
}

/// Server-issued signed upload identity; never inferred from an arbitrary client path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WandbUploadKind {
    /// Run media or finalized run file.
    RunFile {
        entity: String,
        project: String,
        run: String,
        name: String,
    },
    /// One content-addressed artifact entry.
    ArtifactFile { artifact_id: String, name: String },
    /// Serialized artifact manifest.
    Manifest { artifact_id: String },
    /// One part of a multipart artifact entry upload.
    ArtifactPart { upload_id: String, part: u64 },
}

#[derive(Debug, Default)]
struct WandbOnlineState {
    events: Vec<WandbEvent>,
    runs: BTreeMap<(String, String, String), String>,
    run_files: BTreeMap<(String, String, String, String), String>,
    uploaded_acks: BTreeSet<String>,
    versions: BTreeMap<(String, String, String, String), u64>,
    artifacts: BTreeMap<String, MockWandbArtifact>,
    uploads: BTreeMap<String, MockWandbUpload>,
    multipart: BTreeMap<String, MockWandbMultipart>,
    next_id: u64,
    failure: Option<(String, StatusCode)>,
}

#[derive(Debug)]
struct MockWandbArtifact {
    entity: String,
    project: String,
    run: String,
    collection: String,
    artifact_type: String,
    digest: String,
    version: u64,
    base_artifact_id: Option<String>,
    committed: bool,
    pending_manifest: Option<String>,
    manifest_upload: Option<String>,
    manifest_digest: Option<String>,
    entries: BTreeMap<String, (String, String)>,
}

#[derive(Debug)]
struct MockWandbUpload {
    kind: WandbUploadKind,
    event_index: Option<usize>,
}

/// An in-flight SDK-shaped multipart upload for one artifact entry. The file
/// token stays byte-less until completion assembles the part bytes into it.
#[derive(Debug)]
struct MockWandbMultipart {
    artifact_id: String,
    name: String,
    storage_path: String,
    file_token: String,
    /// 1-indexed part number to its signed upload token.
    parts: BTreeMap<u64, String>,
    /// ETags issued for received parts, validated verbatim at completion.
    etags: BTreeMap<u64, String>,
}

impl WandbOnlineState {
    fn id(&mut self, prefix: &str) -> String {
        self.next_id += 1;
        format!("mock-{prefix}-{}", self.next_id)
    }

    fn reject_once(&mut self, operation: &str) -> Option<StatusCode> {
        if self
            .failure
            .as_ref()
            .is_some_and(|(name, _)| name == operation)
        {
            return self.failure.take().map(|(_, status)| status);
        }
        None
    }

    fn signed_upload(&mut self, host: &str, kind: WandbUploadKind) -> (String, String) {
        let token = self.id("upload");
        self.uploads.insert(
            token.clone(),
            MockWandbUpload {
                kind,
                event_index: None,
            },
        );
        (format!("http://{host}/mock/wandb/upload/{token}"), token)
    }

    fn upload_bytes(&self, token: &str) -> Option<&[u8]> {
        let index = self.uploads.get(token)?.event_index?;
        match self.events.get(index)? {
            WandbEvent::Upload { body, .. } => Some(body),
            _ => None,
        }
    }

    fn mutation(
        &mut self,
        operation: &str,
        vars: &Value,
        host: &str,
    ) -> Result<Value, &'static str> {
        match operation {
            "UpsertBucket" => {
                let entity = optional_name(vars, "entity")?.unwrap_or("mock-entity");
                let project = required_name(vars, "project")?;
                let run = required_name(vars, "name")?;
                if let Some(config) = vars.get("config").filter(|v| !v.is_null()) {
                    let config = config.as_str().ok_or("config must be a JSON string")?;
                    let parsed: Value =
                        serde_json::from_str(config).map_err(|_| "invalid config JSON")?;
                    if !parsed.is_object() {
                        return Err("config must be a JSON object");
                    }
                }
                let key = (entity.to_string(), project.to_string(), run.to_string());
                let (id, inserted) = match self.runs.get(&key) {
                    Some(id) => (id.clone(), false),
                    None => (self.id("bucket"), true),
                };
                if vars
                    .get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|given| given != id)
                {
                    return Err("run storage ID does not match");
                }
                self.runs.insert(key, id.clone());
                Ok(json!({"upsertBucket": {"bucket": {"id": id, "name": run,
                    "displayName": vars.get("displayName").and_then(Value::as_str).unwrap_or(run),
                    "project": {"id": format!("mock-project-{project}"), "name": project,
                        "entity": {"id": format!("mock-entity-{entity}"), "name": entity}},
                    "historyLineCount": 0}, "inserted": inserted}}))
            }
            "CreateRunFiles" => {
                let entity = required_name(vars, "entity")?;
                let project = required_name(vars, "project")?;
                let run = required_name(vars, "run")?;
                let key = (entity.to_string(), project.to_string(), run.to_string());
                let id = self.runs.get(&key).ok_or("unknown run")?.clone();
                let files = vars
                    .get("files")
                    .and_then(Value::as_array)
                    .ok_or("files must be an array")?;
                if files.is_empty() || files.len() > 512 {
                    return Err("invalid file count");
                }
                let mut seen = BTreeSet::new();
                let mut names = Vec::with_capacity(files.len());
                for item in files {
                    let name = item.as_str().ok_or("invalid file name")?;
                    valid_file_name(name)?;
                    if !seen.insert(name) {
                        return Err("duplicate run file");
                    }
                    names.push(name);
                }
                let mut result = Vec::with_capacity(names.len());
                let mut has_new_upload = false;
                for name in names {
                    let file_key = (
                        entity.to_string(),
                        project.to_string(),
                        run.to_string(),
                        name.to_string(),
                    );
                    if self.run_files.get(&file_key).is_some_and(|token| {
                        self.uploaded_acks.contains(token) && self.upload_bytes(token).is_some()
                    }) {
                        result.push(json!({"name": name, "uploadUrl": null}));
                        continue;
                    }
                    has_new_upload = true;
                    let (url, token) = self.signed_upload(
                        host,
                        WandbUploadKind::RunFile {
                            entity: entity.to_string(),
                            project: project.to_string(),
                            run: run.to_string(),
                            name: name.to_string(),
                        },
                    );
                    self.run_files.insert(file_key, token);
                    result.push(json!({"name": name, "uploadUrl": url}));
                }
                let upload_headers = has_new_upload.then(|| vec!["X-Mock-Wandb-Upload: signed"]);
                Ok(
                    json!({"createRunFiles": {"runID": id, "uploadHeaders": upload_headers, "files": result}}),
                )
            }
            "CreateArtifact" => {
                let input = vars.get("input").ok_or("missing artifact input")?;
                let entity = required_name(input, "entityName")?;
                let project = required_name(input, "projectName")?;
                let run = required_name(input, "runName")?;
                let collection = required_name(input, "artifactCollectionName")?;
                let artifact_type = required_name(input, "artifactTypeName")?;
                let digest = required_name(input, "digest")?;
                if digest.len() != 32
                    || !digest.bytes().all(|byte| byte.is_ascii_hexdigit())
                    || input["digestAlgorithm"] != "MANIFEST_MD5"
                    || input["enableDigestDeduplication"] != true
                {
                    return Err("invalid artifact manifest digest");
                }
                if !self.runs.contains_key(&(
                    entity.to_string(),
                    project.to_string(),
                    run.to_string(),
                )) {
                    return Err("unknown artifact run");
                }
                let key = (
                    entity.to_string(),
                    project.to_string(),
                    artifact_type.to_string(),
                    collection.to_string(),
                );
                if let Some((id, _)) = self.artifacts.iter().find(|(_, artifact)| {
                    artifact.committed
                        && artifact.entity == entity
                        && artifact.project == project
                        && artifact.artifact_type == artifact_type
                        && artifact.collection == collection
                        && artifact.digest == digest
                }) {
                    return Ok(
                        json!({"createArtifact": {"artifact": {"id": id, "state": "COMMITTED",
                        "artifactSequence": {"latestArtifact": {"id": id}}}}}),
                    );
                }
                let version = self.versions.get(&key).copied().unwrap_or(0);
                let latest = self
                    .artifacts
                    .iter()
                    .filter(|(_, artifact)| {
                        artifact.committed
                            && artifact.entity == entity
                            && artifact.project == project
                            && artifact.artifact_type == artifact_type
                            && artifact.collection == collection
                    })
                    .max_by_key(|(_, artifact)| artifact.version)
                    .map(|(id, artifact)| (id.clone(), artifact.version));
                if version > 0
                    && latest
                        .as_ref()
                        .is_none_or(|(_, latest_version)| *latest_version + 1 != version)
                {
                    return Err("previous artifact version is not committed");
                }
                let base_artifact_id = latest.map(|(id, _)| id);
                self.versions.insert(key, version + 1);
                let id = self.id("artifact");
                self.artifacts.insert(
                    id.clone(),
                    MockWandbArtifact {
                        entity: entity.to_string(),
                        project: project.to_string(),
                        run: run.to_string(),
                        collection: collection.to_string(),
                        artifact_type: artifact_type.to_string(),
                        digest: digest.to_string(),
                        version,
                        base_artifact_id: base_artifact_id.clone(),
                        committed: false,
                        pending_manifest: None,
                        manifest_upload: None,
                        manifest_digest: None,
                        entries: BTreeMap::new(),
                    },
                );
                Ok(
                    json!({"createArtifact": {"artifact": {"id": id, "state": "PENDING",
                    "artifactSequence": {"latestArtifact": base_artifact_id.map(|id| json!({"id": id}))}}}}),
                )
            }
            "CreateArtifactManifest" => {
                let id = required_name(vars, "artifactID")?.to_string();
                let artifact = self.artifacts.get(&id).ok_or("unknown artifact")?;
                if artifact.committed
                    || artifact.entity != required_name(vars, "entityName")?
                    || artifact.project != required_name(vars, "projectName")?
                    || artifact.run != required_name(vars, "runName")?
                    || vars.get("name").and_then(Value::as_str) != Some("wandb_manifest.json")
                    || vars.get("manifestType").and_then(Value::as_str) != Some("FULL")
                    || vars.get("baseArtifactID").and_then(Value::as_str)
                        != artifact.base_artifact_id.as_deref()
                {
                    return Err("manifest identity mismatch");
                }
                let is_upload = vars
                    .get("includeUpload")
                    .and_then(Value::as_bool)
                    .ok_or("missing includeUpload")?;
                let digest = vars
                    .get("digest")
                    .and_then(Value::as_str)
                    .ok_or("missing manifest digest")?;
                if is_upload == digest.is_empty() {
                    return Err("manifest digest/upload mismatch");
                }
                if is_upload {
                    valid_md5(digest)?;
                }
                if is_upload && artifact.pending_manifest.is_none() {
                    return Err("missing pending manifest");
                }
                let manifest_id = if is_upload {
                    artifact
                        .pending_manifest
                        .clone()
                        .ok_or("missing pending manifest")?
                } else {
                    self.id("manifest")
                };
                let file_id = self.id("manifest-file");
                let mut file = json!({"id": file_id});
                if is_upload {
                    let (url, token) = self.signed_upload(
                        host,
                        WandbUploadKind::Manifest {
                            artifact_id: id.clone(),
                        },
                    );
                    file["uploadUrl"] = json!(url);
                    file["uploadHeaders"] = json!(["X-Mock-Wandb-Upload: signed"]);
                    let artifact = self.artifacts.get_mut(&id).ok_or("unknown artifact")?;
                    artifact.manifest_upload = Some(token);
                    artifact.manifest_digest = Some(digest.to_string());
                } else {
                    self.artifacts
                        .get_mut(&id)
                        .ok_or("unknown artifact")?
                        .pending_manifest = Some(manifest_id.clone());
                }
                Ok(
                    json!({"createArtifactManifest": {"artifactManifest": {"id": manifest_id, "file": file}}}),
                )
            }
            "CreateArtifactFiles" => {
                let input = vars.get("input").ok_or("missing files input")?;
                let files = input
                    .get("artifactFiles")
                    .and_then(Value::as_array)
                    .ok_or("missing artifactFiles")?;
                if files.is_empty() || files.len() > 512 {
                    return Err("invalid artifact file count");
                }
                let mut seen = BTreeSet::new();
                let mut entries = Vec::with_capacity(files.len());
                for item in files {
                    let id = required_name(item, "artifactID")?.to_string();
                    let name = required_name(item, "name")?.to_string();
                    valid_file_name(&name)?;
                    let digest = required_name(item, "md5")?.to_string();
                    valid_md5(&digest)?;
                    let artifact = self.artifacts.get(&id).ok_or("unknown artifact")?;
                    if artifact.committed
                        || artifact.pending_manifest.as_deref()
                            != item.get("artifactManifestID").and_then(Value::as_str)
                        || artifact.entries.contains_key(&name)
                        || !seen.insert((id.clone(), name.clone()))
                    {
                        return Err("artifact file manifest mismatch");
                    }
                    let parts = valid_upload_parts(item)?;
                    entries.push((id, name, digest, parts));
                }
                let mut edges = Vec::with_capacity(entries.len());
                for (id, name, digest, parts) in entries {
                    let (url, file_token) = self.signed_upload(
                        host,
                        WandbUploadKind::ArtifactFile {
                            artifact_id: id.clone(),
                            name: name.clone(),
                        },
                    );
                    self.artifacts
                        .get_mut(&id)
                        .ok_or("unknown artifact")?
                        .entries
                        .insert(name.clone(), (digest.clone(), file_token.clone()));
                    let storage_path = format!("mock-storage/{digest}");
                    let multipart = if parts.is_empty() {
                        Value::Null
                    } else {
                        let upload_id = self.id("multipart");
                        let mut tokens = BTreeMap::new();
                        let mut offered = Vec::with_capacity(parts.len());
                        for (number, _) in &parts {
                            let (part_url, part_token) = self.signed_upload(
                                host,
                                WandbUploadKind::ArtifactPart {
                                    upload_id: upload_id.clone(),
                                    part: *number,
                                },
                            );
                            tokens.insert(*number, part_token);
                            offered.push(json!({"partNumber": number, "uploadUrl": part_url}));
                        }
                        self.multipart.insert(
                            upload_id.clone(),
                            MockWandbMultipart {
                                artifact_id: id.clone(),
                                name: name.clone(),
                                storage_path: storage_path.clone(),
                                file_token,
                                parts: tokens,
                                etags: BTreeMap::new(),
                            },
                        );
                        json!({"uploadID": upload_id, "uploadUrlParts": offered})
                    };
                    edges.push(
                        json!({"node": {"displayName": name, "storagePath": storage_path,
                        "uploadUrl": url, "uploadHeaders": ["X-Mock-Wandb-Upload: signed"],
                        "uploadMultipartUrls": multipart, "artifact": {"id": id}}}),
                    );
                }
                Ok(json!({"createArtifactFiles": {"files": {"edges": edges}}}))
            }
            "CompleteMultipartUploadArtifact" => {
                if vars.get("completeMultipartAction").and_then(Value::as_str) != Some("Complete") {
                    return Err("invalid multipart completion action");
                }
                let session = self
                    .multipart
                    .get(required_name(vars, "uploadID")?)
                    .ok_or("unknown multipart upload")?;
                if session.artifact_id != required_name(vars, "artifactID")?
                    || session.storage_path != required_name(vars, "storagePath")?
                {
                    return Err("multipart completion identity mismatch");
                }
                let completed = vars
                    .get("completedParts")
                    .and_then(Value::as_array)
                    .ok_or("missing completedParts")?;
                if completed.len() != session.parts.len() {
                    return Err("multipart completion part count mismatch");
                }
                let mut numbered = BTreeSet::new();
                for part in completed {
                    let number = part
                        .get("partNumber")
                        .and_then(Value::as_u64)
                        .ok_or("invalid completed part")?;
                    let etag = part
                        .get("hexMD5")
                        .and_then(Value::as_str)
                        .ok_or("invalid completed part")?;
                    if !numbered.insert(number)
                        || session.etags.get(&number).map(String::as_str) != Some(etag)
                    {
                        return Err("completed part does not match an uploaded part");
                    }
                }
                let upload_id = required_name(vars, "uploadID")?.to_string();
                let session = self
                    .multipart
                    .remove(&upload_id)
                    .ok_or("unknown multipart upload")?;
                let mut assembled = Vec::new();
                for token in session.parts.values() {
                    let bytes = self
                        .upload_bytes(token)
                        .ok_or("multipart part bytes missing")?;
                    assembled.extend_from_slice(bytes);
                }
                // Completion materializes the artifact entry's bytes so the
                // commit-time manifest validation sees the assembled file.
                let digest = md5_base64(&assembled);
                let index = self.events.len();
                self.events.push(WandbEvent::Upload {
                    kind: WandbUploadKind::ArtifactFile {
                        artifact_id: session.artifact_id,
                        name: session.name,
                    },
                    body: assembled,
                });
                if let Some(file) = self.uploads.get_mut(&session.file_token) {
                    if file.event_index.is_some() {
                        return Err("artifact file already uploaded");
                    }
                    file.event_index = Some(index);
                }
                Ok(json!({"completeMultipartUploadArtifact": {"digest": digest}}))
            }
            "CommitArtifact" => {
                let id = required_name(vars, "artifactID")?.to_string();
                let artifact = self.artifacts.get(&id).ok_or("unknown artifact")?;
                if artifact.committed {
                    return Err("artifact already committed");
                }
                if let Some(base_id) = &artifact.base_artifact_id {
                    let base = self.artifacts.get(base_id).ok_or("missing base artifact")?;
                    if !base.committed
                        || base.version + 1 != artifact.version
                        || base.entity != artifact.entity
                        || base.project != artifact.project
                        || base.collection != artifact.collection
                        || base.artifact_type != artifact.artifact_type
                    {
                        return Err("invalid artifact lineage");
                    }
                }
                let token = artifact
                    .manifest_upload
                    .as_ref()
                    .ok_or("missing manifest upload")?;
                let manifest = self.upload_bytes(token).ok_or("manifest bytes missing")?;
                if artifact.manifest_digest.as_deref() != Some(md5_base64(manifest).as_str()) {
                    return Err("manifest MD5 does not match uploaded bytes");
                }
                let parsed: Value =
                    serde_json::from_slice(manifest).map_err(|_| "invalid manifest JSON")?;
                if parsed["version"] != 1
                    || parsed["storagePolicy"] != "wandb-storage-policy-v1"
                    || parsed["storagePolicyConfig"]["storageLayout"] != "V2"
                {
                    return Err("invalid manifest storage policy");
                }
                let contents = parsed["contents"]
                    .as_object()
                    .ok_or("missing manifest contents")?;
                if contents.len() != artifact.entries.len() {
                    return Err("manifest entry count mismatch");
                }
                for (name, (digest, token)) in &artifact.entries {
                    let entry = contents.get(name).ok_or("missing manifest entry")?;
                    let bytes = self
                        .upload_bytes(token)
                        .ok_or("artifact file bytes missing")?;
                    if entry["digest"].as_str() != Some(digest)
                        || entry["size"].as_u64() != Some(bytes.len() as u64)
                        || entry.get("birthArtifactID").and_then(Value::as_str) != Some(id.as_str())
                        || md5_base64(bytes) != *digest
                    {
                        return Err("manifest entry does not match uploaded file");
                    }
                }
                if artifact_digest(&artifact.entries) != artifact.digest {
                    return Err("artifact digest does not match registered entries");
                }
                let artifact = self.artifacts.get_mut(&id).ok_or("unknown artifact")?;
                artifact.committed = true;
                Ok(json!({"commitArtifact": {"artifact": {"id": id, "digest": artifact.digest}}}))
            }
            _ => Err("unsupported GraphQL operation"),
        }
    }
}

fn required_name<'a>(value: &'a Value, key: &str) -> Result<&'a str, &'static str> {
    let name = value
        .get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or("missing required name")?;
    if name.len() > 512 || name.chars().any(|c| c.is_control()) {
        return Err("invalid name");
    }
    Ok(name)
}

fn optional_name<'a>(value: &'a Value, key: &str) -> Result<Option<&'a str>, &'static str> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(None),
        _ => required_name(value, key).map(Some),
    }
}

fn valid_file_name(name: &str) -> Result<(), &'static str> {
    if name.is_empty()
        || name.len() > 1024
        || name.starts_with('/')
        || name.contains('\\')
        || name
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
    {
        return Err("invalid relative file name");
    }
    Ok(())
}

fn valid_md5(value: &str) -> Result<(), &'static str> {
    if base64::engine::general_purpose::STANDARD
        .decode(value)
        .map_err(|_| "invalid MD5 base64")?
        .len()
        != 16
    {
        return Err("invalid MD5 digest length");
    }
    Ok(())
}

fn md5_base64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(Md5::digest(bytes))
}

/// Validate an SDK `uploadPartsInput`: absent or empty selects the single-PUT
/// lane; otherwise the part numbers must be exactly 1..=N (mirroring
/// core/pkg/artifacts/multipart.go) and each part carries a lowercase hex MD5.
fn valid_upload_parts(item: &Value) -> Result<Vec<(u64, String)>, &'static str> {
    let Some(value) = item.get("uploadPartsInput") else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let parts = value.as_array().ok_or("invalid uploadPartsInput")?;
    if parts.len() > 10_000 {
        return Err("too many multipart parts");
    }
    let mut result = Vec::with_capacity(parts.len());
    for (index, part) in parts.iter().enumerate() {
        let number = part
            .get("partNumber")
            .and_then(Value::as_u64)
            .ok_or("invalid multipart part number")?;
        if number != index as u64 + 1 {
            return Err("multipart part numbers must be contiguous from 1");
        }
        let hex = part
            .get("hexMD5")
            .and_then(Value::as_str)
            .ok_or("invalid multipart part hash")?;
        if hex.len() != 32
            || !hex
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
        {
            return Err("invalid multipart part hash");
        }
        result.push((number, hex.to_string()));
    }
    Ok(result)
}

fn artifact_digest(entries: &BTreeMap<String, (String, String)>) -> String {
    let mut digest = Md5::new();
    digest.update(b"wandb-artifact-manifest-v1\n");
    for (name, (file_digest, _)) in entries {
        digest.update(name.as_bytes());
        digest.update(b":");
        digest.update(file_digest.as_bytes());
        digest.update(b"\n");
    }
    format!("{:x}", digest.finalize())
}

fn valid_graphql_operation(operation: &str, query: &str) -> bool {
    let Some(compact) = compact_graphql(query) else {
        return false;
    };
    let header = format!("mutation{operation}");
    if !compact.starts_with(&header)
        || !matches!(compact.as_bytes().get(header.len()), Some(b'(' | b'{'))
    {
        return false;
    }
    let required: &[&str] = match operation {
        "UpsertBucket" => &[
            "$name:String",
            "$project:String",
            "$entity:String",
            "upsertBucket(input:{",
            "name:$name",
            "modelName:$project",
            "entityName:$entity",
            "bucket{",
            "project{",
            "entity{",
            "historyLineCount",
            "inserted",
        ],
        "CreateRunFiles" => &[
            "$entity:String!",
            "$project:String!",
            "$run:String!",
            "$files:[String!]!",
            "createRunFiles(input:{",
            "entityName:$entity",
            "projectName:$project",
            "runName:$run",
            "files:$files",
            "runID",
            "uploadHeaders",
            "files{",
            "name",
            "uploadUrl",
        ],
        "CreateArtifact" => &[
            "$input:CreateArtifactInput!",
            "createArtifact(input:$input)",
            "artifact{",
            "id",
            "state",
            "artifactSequence{",
            "latestArtifact{",
        ],
        "CreateArtifactManifest" => &[
            "$artifactID:ID!",
            "$includeUpload:Boolean!",
            "createArtifactManifest(input:{",
            "artifactID:$artifactID",
            "baseArtifactID:$baseArtifactID",
            "name:$name",
            "digest:$digest",
            "entityName:$entityName",
            "projectName:$projectName",
            "runName:$runName",
            "type:$manifestType",
            "artifactManifest{",
            "file{",
            "uploadUrl",
            "uploadHeaders",
            "@include(if:$includeUpload)",
        ],
        "CreateArtifactFiles" => &[
            "$input:CreateArtifactFilesInput!",
            "createArtifactFiles(input:$input)",
            "files{edges{node{",
            "displayName",
            "storagePath",
            "uploadUrl",
            "uploadHeaders",
            "uploadMultipartUrls{",
            "uploadID",
            "uploadUrlParts{",
            "partNumber",
            "artifact{id",
        ],
        "CompleteMultipartUploadArtifact" => &[
            "$completeMultipartAction:CompleteMultipartAction!",
            "$completedParts:[UploadPartsInput!]!",
            "$artifactID:ID!",
            "$storagePath:String!",
            "$uploadID:String!",
            "completeMultipartUploadArtifact(input:{",
            "completeMultipartAction:$completeMultipartAction",
            "completedParts:$completedParts",
            "artifactID:$artifactID",
            "storagePath:$storagePath",
            "uploadID:$uploadID",
            "digest",
        ],
        "CommitArtifact" => &[
            "$artifactID:ID!",
            "commitArtifact(input:{artifactID:$artifactID})",
            "artifact{id",
            "digest",
        ],
        _ => return false,
    };
    required.iter().all(|field| compact.contains(field))
}

// Ignore comments and string contents rather than accepting a required field
// merely because it appears in a comment or a literal. This is a bounded mock
// selection check, not a general GraphQL parser.
fn compact_graphql(query: &str) -> Option<String> {
    if query.len() > 32 * 1024 {
        return None;
    }
    let bytes = query.as_bytes();
    let mut compact = String::with_capacity(bytes.len());
    let mut stack = Vec::new();
    let mut index = 0;
    while let Some(&byte) = bytes.get(index) {
        match byte {
            b' ' | b'\t' | b'\r' | b'\n' | b',' => index += 1,
            b'#' => {
                while bytes.get(index).is_some_and(|byte| *byte != b'\n') {
                    index += 1;
                }
            }
            b'"' => {
                compact.push('"');
                index += 1;
                loop {
                    match bytes.get(index).copied()? {
                        b'\\' => index += 2,
                        b'"' => {
                            index += 1;
                            compact.push('"');
                            break;
                        }
                        _ => index += 1,
                    }
                }
            }
            b'{' | b'(' | b'[' => {
                stack.push(byte);
                compact.push(char::from(byte));
                index += 1;
            }
            b'}' | b')' | b']' => {
                let opening = stack.pop()?;
                if !matches!((opening, byte), (b'{', b'}') | (b'(', b')') | (b'[', b']')) {
                    return None;
                }
                compact.push(char::from(byte));
                index += 1;
            }
            b'A'..=b'Z'
            | b'a'..=b'z'
            | b'0'..=b'9'
            | b'_'
            | b':'
            | b'$'
            | b'!'
            | b'@'
            | b'.'
            | b'='
            | b'|' => {
                compact.push(char::from(byte));
                index += 1;
            }
            _ => return None,
        }
    }
    stack.is_empty().then_some(compact)
}

fn authenticated(headers: &HeaderMap) -> bool {
    let Some(encoded) = headers
        .get("authorization")
        .and_then(|h| h.to_str().ok())
        .and_then(|h| h.strip_prefix("Basic "))
    else {
        return false;
    };
    base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .ok()
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .is_some_and(|value| value.starts_with("api:") && value.len() > 4)
}

fn loopback_host(headers: &HeaderMap) -> Option<&str> {
    let host = headers.get("host")?.to_str().ok()?;
    let (name, port) = host.rsplit_once(':')?;
    if (name == "127.0.0.1" || name == "localhost")
        && port.parse::<u16>().is_ok_and(|port| port > 0)
    {
        Some(host)
    } else {
        None
    }
}

/// SDK-shaped GraphQL mutation receiver; no credential or signed query is captured.
pub(crate) async fn wandb_graphql(
    State(state): State<std::sync::Arc<AppState>>,
    headers: HeaderMap,
    MockJson(body): MockJson<Value>,
) -> impl IntoResponse {
    if !authenticated(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"errors": [{"message": "unauthorized"}]})),
        );
    }
    let Some(host) = loopback_host(&headers) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"errors": [{"message": "loopback host required"}]})),
        );
    };
    let Some(operation) = body.get("operationName").and_then(Value::as_str) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"errors": [{"message": "missing operationName"}]})),
        );
    };
    let Some(query) = body.get("query").and_then(Value::as_str) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"errors": [{"message": "missing mutation query"}]})),
        );
    };
    if !valid_graphql_operation(operation, query) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"errors": [{"message": "invalid mutation selection"}]})),
        );
    }
    let Some(vars) = body.get("variables").filter(|vars| vars.is_object()) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"errors": [{"message": "missing variables"}]})),
        );
    };
    let mut online = state.observability.wandb_online.lock();
    if let Some(status) = online.reject_once(operation) {
        return (
            status,
            Json(json!({"errors": [{"message": "injected W&B failure"}]})),
        );
    }
    match online.mutation(operation, vars, host) {
        Ok(response) => {
            online.events.push(WandbEvent::Graphql {
                operation: operation.to_string(),
                request: body.clone(),
                variables: vars.clone(),
                response: response.clone(),
            });
            (StatusCode::OK, Json(json!({"data": response})))
        }
        Err(message) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"errors": [{"message": message}]})),
        ),
    }
}

/// Stateful W&B file-stream receiver, preserving history/summary lines and final exit.
pub(crate) async fn wandb_file_stream(
    State(state): State<std::sync::Arc<AppState>>,
    Path((entity, project, run)): Path<(String, String, String)>,
    headers: HeaderMap,
    MockJson(body): MockJson<Value>,
) -> impl IntoResponse {
    if !authenticated(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "unauthorized"})),
        );
    }
    let mut online = state.observability.wandb_online.lock();
    if let Some(status) = online.reject_once("file_stream") {
        return (status, Json(json!({"error": "injected W&B failure"})));
    }
    if !online
        .runs
        .contains_key(&(entity.clone(), project.clone(), run.clone()))
        || !body.is_object()
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "unknown run or invalid update"})),
        );
    }
    if let Some(files) = body.get("files") {
        let Some(files) = files.as_object() else {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": "invalid files"})),
            );
        };
        for (name, lines) in files {
            if !matches!(
                name.as_str(),
                "wandb-history.jsonl" | "wandb-summary.json" | "wandb-events.jsonl" | "output.log"
            ) || !lines["offset"].is_u64()
                || !lines["content"]
                    .as_array()
                    .is_some_and(|lines| lines.iter().all(Value::is_string))
            {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": "invalid file stream lines"})),
                );
            }
            if name == "wandb-history.jsonl" || name == "wandb-summary.json" {
                for line in lines["content"].as_array().into_iter().flatten() {
                    if !line.as_str().is_some_and(|text| {
                        serde_json::from_str::<Value>(text).is_ok_and(|v| v.is_object())
                    }) {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(json!({"error": "invalid JSON line"})),
                        );
                    }
                }
            }
        }
    }
    let mut new_acks = BTreeSet::new();
    if let Some(uploaded) = body.get("uploaded") {
        let Some(uploaded) = uploaded.as_array() else {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": "invalid uploaded files"})),
            );
        };
        for name in uploaded {
            let Some(name) = name.as_str() else {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": "invalid upload name"})),
                );
            };
            let key = (
                entity.clone(),
                project.clone(),
                run.clone(),
                name.to_string(),
            );
            let Some(token) = online.run_files.get(&key) else {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": "file not registered"})),
                );
            };
            if online.upload_bytes(token).is_none() {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": "file not uploaded"})),
                );
            }
            new_acks.insert(token.clone());
        }
    }
    let exitcode = body["exitcode"].as_i64();
    let unfinished = exitcode == Some(0)
        && (online.artifacts.values().any(|artifact| {
            artifact.entity == entity
                && artifact.project == project
                && artifact.run == run
                && !artifact.committed
        }) || online.run_files.iter().any(|(key, token)| {
            key.0 == entity
                && key.1 == project
                && key.2 == run
                && (online.upload_bytes(token).is_none()
                    || !(online.uploaded_acks.contains(token) || new_acks.contains(token)))
        }));
    if body.get("complete").and_then(Value::as_bool) == Some(true)
        && (exitcode.is_none() || unfinished)
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "run has unfinished uploads"})),
        );
    }
    online.uploaded_acks.extend(new_acks);
    online.events.push(WandbEvent::FileStream {
        entity,
        project,
        run,
        body,
    });
    (StatusCode::OK, Json(json!({})))
}

/// Signed upload endpoint: the API credential must never accompany an object PUT.
///
/// A declared Content-MD5 is validated the way an object store validates it,
/// and every accepted PUT is answered with an S3-style quoted hex-MD5 ETag so
/// multipart completion can round-trip the server's own value verbatim.
pub(crate) async fn wandb_upload(
    State(state): State<std::sync::Arc<AppState>>,
    Path(token): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> (StatusCode, HeaderMap) {
    let empty = HeaderMap::new();
    if headers.contains_key("authorization")
        || headers
            .get("x-mock-wandb-upload")
            .and_then(|h| h.to_str().ok())
            != Some("signed")
    {
        return (StatusCode::UNAUTHORIZED, empty);
    }
    if let Some(given) = headers.get("content-md5").and_then(|h| h.to_str().ok())
        && given != md5_base64(&body)
    {
        return (StatusCode::BAD_REQUEST, empty);
    }
    let mut online = state.observability.wandb_online.lock();
    if let Some(status) = online.reject_once("upload") {
        return (status, empty);
    }
    let Some(upload) = online.uploads.get(&token) else {
        return (StatusCode::NOT_FOUND, empty);
    };
    if upload.event_index.is_some() {
        return (StatusCode::CONFLICT, empty);
    }
    let kind = upload.kind.clone();
    let etag = format!("\"{:x}\"", Md5::digest(&body));
    if let WandbUploadKind::ArtifactPart { upload_id, part } = &kind {
        let Some(session) = online.multipart.get_mut(upload_id) else {
            return (StatusCode::NOT_FOUND, empty);
        };
        if !session.parts.contains_key(part) || session.etags.contains_key(part) {
            return (StatusCode::CONFLICT, empty);
        }
        session.etags.insert(*part, etag.clone());
    }
    let event_index = online.events.len();
    if let Some(upload) = online.uploads.get_mut(&token) {
        upload.event_index = Some(event_index);
    }
    online.events.push(WandbEvent::Upload {
        kind,
        body: body.to_vec(),
    });
    let mut response = HeaderMap::new();
    if let Ok(value) = HeaderValue::from_str(&etag) {
        response.insert(axum::http::header::ETAG, value);
    }
    (StatusCode::OK, response)
}
