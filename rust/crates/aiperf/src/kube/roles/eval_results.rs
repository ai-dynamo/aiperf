// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public eval report-generation routes for the native results-server role.
//!
//! The results server never mounts the protected run root: trusted eval
//! writers push allowlisted public members and their manifest here, and the
//! public reads them back. Uploads carry a pod-bound projected ServiceAccount
//! token whose unverified `aud` claims supply only TokenReview candidates;
//! admission then checks the reviewed identity, canonical slot audience, and
//! current controller writer for that exact CR UID and epoch. Pushed
//! generations serve as labelled provisional progress until canonical AIPerfEval status (a
//! validated result receipt under `status.resultReceipt` with
//! `status.resultsSealed`) binds the manifest digest; the sealed generation is
//! then current. Egress is a data plane only: nothing here seals, scores or
//! releases anything.
//!
//! The observation session boundary lives here too: a browser exchanges a
//! Kubernetes credential for an HttpOnly session cookie at the single login
//! route, and the eval-observe evidence/subscription routes re-authorize
//! every request against live RBAC. See the observation-session section
//! below.

use super::{OBSERVATION_SESSION_COOKIE, is_client_identity_header};
use crate::kube::deployment::contracts::allocation::AllocationSlot;
use crate::kube::deployment::contracts::deployment::AIPerfEval;
use crate::kube::deployment::contracts::receipt::ResultReceipt;
use crate::kube::deployment::contracts::{is_dns_label, is_uid};
use crate::kube::deployment::results::auth::{
    ReviewedToken, WriterAdmission, WriterRole, authorize_upload, well_formed_token,
};
use crate::kube::deployment::results::key::{
    EvalKey, GENERATION_STATE_HEADER, GenerationKey, WRITER_EPOCH_HEADER, member_from_filename,
    parse_generation,
};
use crate::kube::deployment::results::seal::{self, GenerationState, SealInputs, SealResolution};
use crate::kube::deployment::results::store::{
    EvalResultsStore, MAX_MANIFEST_BYTES, StoreError, digest,
};
use aiperf_eval::model::report::generation::{PublicMember, is_sha256};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use bytes::Bytes;
use futures::AsyncReadExt as _;
use hmac::{Hmac, Mac};
use hyper::{Method, Request, Response, StatusCode};
use kube::api::{ListParams, PostParams};
use kube::core::Request as KubeRequest;
use serde_json::{Value, json};
use sha2::Sha256;
use std::io::Read as _;

use super::empty_head_response;
use crate::local_results::{
    BuiltResponse, ResultsBody, full_body, json_response, results_dir, stream_body,
};

/// Every Kubernetes document read here (CR, slot descriptor, receipt,
/// TokenReview) is bounded like the CLI's eval transport.
const MAX_DOCUMENT_BYTES: u64 = 1 << 20;

const EVALS_API: &str = "/apis/aiperf.nvidia.com/v1alpha1";
const TOKEN_REVIEWS_API: &str = "/apis/authentication.k8s.io/v1/tokenreviews";

/// Content-free cluster read failure; callers fail closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ClusterUnavailable;

/// The Kubernetes reads these routes need, isolated so tests can fixture them.
/// `pub(super)` so the sibling eval-observe routes share the same bounded
/// per-request API shape.
#[async_trait::async_trait]
pub(super) trait ClusterApi: Send + Sync {
    async fn get(&self, path: &str) -> Result<Vec<u8>, ClusterUnavailable>;
    async fn create(&self, path: &str, body: Vec<u8>) -> Result<Vec<u8>, ClusterUnavailable>;
}

/// The live cluster handle; construct with a per-request
/// `kube::Client::try_default()`, exactly like the upload/read sides.
pub(super) struct KubeCluster(pub(super) kube::Client);

impl KubeCluster {
    async fn read(&self, request: hyper::Request<Vec<u8>>) -> Result<Vec<u8>, ClusterUnavailable> {
        let stream = self
            .0
            .request_stream(request)
            .await
            .map_err(|_| ClusterUnavailable)?;
        let mut bytes = Vec::new();
        stream
            .take(MAX_DOCUMENT_BYTES + 1)
            .read_to_end(&mut bytes)
            .await
            .map_err(|_| ClusterUnavailable)?;
        if bytes.len() as u64 > MAX_DOCUMENT_BYTES {
            return Err(ClusterUnavailable);
        }
        Ok(bytes)
    }
}

#[async_trait::async_trait]
impl ClusterApi for KubeCluster {
    async fn get(&self, path: &str) -> Result<Vec<u8>, ClusterUnavailable> {
        let request = KubeRequest::new(path.to_owned())
            .list(&ListParams::default())
            .map_err(|_| ClusterUnavailable)?;
        self.read(request).await
    }

    async fn create(&self, path: &str, body: Vec<u8>) -> Result<Vec<u8>, ClusterUnavailable> {
        let request = KubeRequest::new(path.to_owned())
            .create(&PostParams::default(), body)
            .map_err(|_| ClusterUnavailable)?;
        self.read(request).await
    }
}

/// One parsed eval route; route segments were validated during parsing, so a
/// constructed key is safe to use as storage path segments.
#[derive(Clone, Debug, PartialEq, Eq)]
enum EvalRoute {
    /// Generation status document.
    Status(GenerationKey),
    /// Immutable manifest bytes.
    Manifest(GenerationKey),
    /// Immutable manifest bytes keyed by their exact digest.
    ManifestDigest(GenerationKey, String),
    /// One allowlisted member's exact bytes.
    Member(GenerationKey, PublicMember),
}

impl EvalRoute {
    fn key(&self) -> &GenerationKey {
        match self {
            Self::Status(key)
            | Self::Manifest(key)
            | Self::ManifestDigest(key, _)
            | Self::Member(key, _) => key,
        }
    }
}

fn parse_route(path: &str) -> Option<EvalRoute> {
    let rest = path.strip_prefix("/api/v1/evals/")?;
    let parts: Vec<&str> = rest.split('/').collect();
    let key = |parts: &[&str]| -> Option<GenerationKey> {
        let [namespace, name, uid, "generations", generation] = parts else {
            return None;
        };
        Some(
            EvalKey::new(namespace, name, uid)
                .ok()?
                .generation(parse_generation(generation).ok()?),
        )
    };
    match parts.as_slice() {
        [_, _, _, "generations", _] => key(&parts).map(EvalRoute::Status),
        [_, _, _, "generations", _, "manifest"] => key(&parts[..5]).map(EvalRoute::Manifest),
        [_, _, _, "generations", _, "manifest", sha] if is_sha256(sha) => {
            key(&parts[..5]).map(|key| EvalRoute::ManifestDigest(key, (*sha).to_owned()))
        }
        [_, _, _, "generations", _, "members", filename] => {
            let member = member_from_filename(filename)?;
            key(&parts[..5]).map(|key| EvalRoute::Member(key, member))
        }
        _ => None,
    }
}

/// Results-server entry point for every `/api/v1/evals/` route.
pub(super) async fn handle(request: Request<hyper::body::Incoming>) -> Response<ResultsBody> {
    if request.uri().path() == OBSERVATION_SESSION_PATH {
        return session_response(request).await;
    }
    let method = request.method().clone();
    let Some(route) = parse_route(request.uri().path()) else {
        return json_response(
            StatusCode::NOT_FOUND,
            json!({"detail": "unknown eval results route"}),
        );
    };
    let store = EvalResultsStore::new(results_dir("/results").join("evals"));
    match method {
        Method::GET | Method::HEAD => {
            let api = match kube::Client::try_default().await {
                Ok(client) => Some(KubeCluster(client)),
                Err(_) => None,
            };
            let api: Option<&dyn ClusterApi> = api.as_ref().map(|api| api as &dyn ClusterApi);
            let response = read_response(route, &store, api).await;
            if method == Method::HEAD {
                empty_head_response(response)
            } else {
                response
            }
        }
        Method::PUT => upload_response(request, route, &store).await,
        _ => json_response(
            StatusCode::METHOD_NOT_ALLOWED,
            json!({"detail": "eval results routes are read or upload only"}),
        ),
    }
}

// ---------------------------------------------------------------------------
// Read side: public, unauthenticated, always labelled by seal resolution.
// ---------------------------------------------------------------------------

/// Canonical status observation for one eval run, resolved live per request.
#[derive(Default)]
struct SealView {
    resolution: Option<SealResolution>,
    results_sealed: Option<bool>,
    receipt_reference: Option<Value>,
    receipt: Option<ResultReceipt>,
    /// `status.releaseReceipt`, when present: the release axis's reference,
    /// resolved separately — sealing never releases and release never seals.
    release_reference: Option<Value>,
    /// The allocation's control namespace (the receipt plane's ConfigMap
    /// home), retained for the release reference's namespace binding.
    slot_namespace: Option<String>,
}

impl SealView {
    fn label(&self) -> &'static str {
        match &self.resolution {
            Some(SealResolution::Sealed(_)) => "sealed",
            Some(SealResolution::Unsealed) => "unsealed",
            None => "unavailable",
        }
    }
}

fn status_text<'a>(value: &'a Value, pointer: &str) -> Option<&'a str> {
    value
        .pointer(pointer)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty() && value.len() as u64 <= MAX_DOCUMENT_BYTES)
}

/// Strict `status.resultReceipt` reference shape.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ReceiptReference {
    namespace: String,
    name: String,
    uid: String,
}

/// Fetches and strictly decodes the referenced immutable receipt ConfigMap.
async fn receipt_from_reference(
    api: &dyn ClusterApi,
    reference: &Value,
    slot_namespace: &str,
) -> Option<ResultReceipt> {
    let reference: ReceiptReference = serde_json::from_value(reference.clone()).ok()?;
    if reference.namespace != slot_namespace
        || !is_dns_label(&reference.name)
        || !is_uid(&reference.uid)
    {
        return None;
    }
    let bytes = api
        .get(&format!(
            "/api/v1/namespaces/{}/configmaps/{}",
            reference.namespace, reference.name
        ))
        .await
        .ok()?;
    let value: Value = serde_json::from_slice(&bytes).ok()?;
    if status_text(&value, "/metadata/uid")? != reference.uid
        || status_text(&value, "/metadata/name")? != reference.name
        || status_text(&value, "/metadata/namespace")? != reference.namespace
        || value["immutable"] != true
        || !value
            .pointer("/metadata/deletionTimestamp")
            .is_none_or(Value::is_null)
    {
        return None;
    }
    serde_json::from_str(status_text(&value, "/data/receipt.json")?).ok()
}

/// Resolves the canonical seal claim for one eval run. A resolution failure
/// never upgrades a generation: the view stays `None` (provisional label).
async fn seal_view(eval: &EvalKey, api: Option<&dyn ClusterApi>) -> SealView {
    let mut view = SealView::default();
    let Some(api) = api else { return view };
    let Ok(bytes) = api
        .get(&format!(
            "{EVALS_API}/namespaces/{}/aiperfevals/{}",
            eval.namespace, eval.name
        ))
        .await
    else {
        return view;
    };
    let Ok(value) = serde_json::from_slice::<Value>(&bytes) else {
        return view;
    };
    if status_text(&value, "/metadata/uid") != Some(eval.uid.as_str()) {
        return view;
    }
    let Ok(resource) = AIPerfEval::decode(&bytes) else {
        return view;
    };
    let status = &value["status"];
    view.results_sealed = Some(status["resultsSealed"] == true);
    view.receipt_reference = status.get("resultReceipt").cloned();
    view.release_reference = status.get("releaseReceipt").cloned();
    view.slot_namespace = Some(resource.spec.runtime.slot.namespace.clone());
    let Ok(spec_sha256) = resource.spec.semantic_digest() else {
        return view;
    };
    let inputs = SealInputs {
        eval_uid: eval.uid.clone(),
        spec_sha256,
        slot_sha256: resource.spec.runtime.slot.sha256.clone(),
        results_sealed: view.results_sealed == Some(true),
    };
    let receipt = match &view.receipt_reference {
        Some(reference) => {
            receipt_from_reference(api, reference, &resource.spec.runtime.slot.namespace).await
        }
        None => None,
    };
    view.resolution = seal::resolve_seal(receipt.as_ref(), &inputs).ok();
    if matches!(&view.resolution, Some(SealResolution::Sealed(_))) {
        view.receipt = receipt;
    }
    view
}

// ---------------------------------------------------------------------------
// Terminal axes for the observation plane: the receipt plane's established
// state (seal, release, sealed publication identity), resolved live per
// request for the eval-observe snapshot overlay. Read-only: nothing here
// mutates the store or the cluster, and a resolution gap leaves the axis
// unestablished rather than guessed.
// ---------------------------------------------------------------------------

/// The sealed publication identity, digest-verified against the stored
/// manifest bytes exactly as the upload plane wrote them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SealedPublication {
    /// Immutable sealed generation ordinal.
    pub generation: u64,
    /// SHA-256 of the exact stored manifest bytes.
    pub manifest_sha256: String,
    /// The journal generation the sealed projection consumed (the receipt's
    /// own lineage tip).
    pub covered_journal_generation: u32,
}

/// Resource-release establishment from the receipt plane, a distinct axis
/// from the seal (sealing never releases; release never seals).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum TerminalRelease {
    /// No established release fact.
    #[default]
    Unknown,
    /// The run is sealed and no release receipt exists: the allocation is
    /// established as still held.
    Held,
    /// A validated release receipt binds this run.
    Released,
}

/// The receipt plane's terminal state for one run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct TerminalView {
    /// The sealed publication, when the seal resolves AND the store holds
    /// the exact manifest.
    pub report: Option<SealedPublication>,
    /// The validated seal claim.
    pub sealed: bool,
    /// The release axis.
    pub release: TerminalRelease,
}

/// Resolves `status.releaseReceipt` to a validated release receipt bound to
/// this run — the same immutable-ConfigMap read discipline as the result
/// receipt, plus the release receipt's own CR-UID binding.
async fn release_from_reference(
    api: &dyn ClusterApi,
    reference: &Value,
    slot_namespace: &str,
    eval: &EvalKey,
) -> Option<()> {
    let reference: ReceiptReference = serde_json::from_value(reference.clone()).ok()?;
    if reference.namespace != slot_namespace
        || !is_dns_label(&reference.name)
        || !is_uid(&reference.uid)
    {
        return None;
    }
    let bytes = api
        .get(&format!(
            "/api/v1/namespaces/{}/configmaps/{}",
            reference.namespace, reference.name
        ))
        .await
        .ok()?;
    let value: Value = serde_json::from_slice(&bytes).ok()?;
    if status_text(&value, "/metadata/uid")? != reference.uid
        || status_text(&value, "/metadata/name")? != reference.name
        || status_text(&value, "/metadata/namespace")? != reference.namespace
        || value["immutable"] != true
        || !value
            .pointer("/metadata/deletionTimestamp")
            .is_none_or(Value::is_null)
    {
        return None;
    }
    let receipt: crate::kube::deployment::contracts::receipt::ReleaseReceipt =
        serde_json::from_str(status_text(&value, "/data/receipt.json")?).ok()?;
    if receipt.binding.eval_uid != eval.uid {
        return None;
    }
    receipt.validate().ok()
}

/// The receipt plane's terminal state for one run, for the eval-observe
/// snapshot overlay. Every axis fails closed: an unreachable cluster, an
/// invalid receipt, or an unheld manifest leaves the axis unestablished.
pub(super) async fn terminal_view(
    eval: &EvalKey,
    api: Option<&dyn ClusterApi>,
    store: &EvalResultsStore,
) -> TerminalView {
    let mut view = TerminalView::default();
    let seal = seal_view(eval, api).await;
    view.sealed = matches!(&seal.resolution, Some(SealResolution::Sealed(_)));
    if let (Some(SealResolution::Sealed(pointer)), Some(receipt)) =
        (&seal.resolution, &seal.receipt)
    {
        // The report axis resolves only from the stored publication: the held
        // manifest's bytes must digest to the receipt-bound pointer (the
        // upload plane's immutable write), and the receipt's own lineage
        // supplies the covered journal generation. Any gap leaves the axis
        // pending rather than presenting an unheld or unbound report.
        let key = eval.clone().generation(pointer.generation);
        let digest_matches = store
            .manifest(&key)
            .ok()
            .flatten()
            .is_some_and(|(bytes, _)| digest(&bytes) == pointer.manifest_sha256);
        if let (true, Some(tip)) = (digest_matches, receipt.journal_prefixes.last()) {
            view.report = Some(SealedPublication {
                generation: pointer.generation,
                manifest_sha256: pointer.manifest_sha256.clone(),
                covered_journal_generation: tip.generation,
            });
        }
    }
    // The release axis is distinct from seal: a validated release receipt
    // establishes Released; a sealed run with NO release reference is
    // established as still held; a present-but-invalid or unreadable
    // reference establishes nothing (Unknown — never claim held-when-
    // unknown); an unsealed run has no established release fact at all.
    view.release = match &seal.release_reference {
        Some(reference) => match (&seal.slot_namespace, api) {
            (Some(slot_namespace), Some(api)) => {
                match release_from_reference(api, reference, slot_namespace, eval).await {
                    Some(()) => TerminalRelease::Released,
                    None => TerminalRelease::Unknown,
                }
            }
            _ => TerminalRelease::Unknown,
        },
        None if view.sealed => TerminalRelease::Held,
        None => TerminalRelease::Unknown,
    };
    view
}

fn state_header(response: Response<ResultsBody>, state: GenerationState) -> Response<ResultsBody> {
    let (mut parts, body) = response.into_parts();
    parts.headers.insert(
        GENERATION_STATE_HEADER,
        hyper::header::HeaderValue::from_static(match state {
            GenerationState::Provisional => "provisional",
            GenerationState::Current => "current",
            GenerationState::Stale => "stale",
        }),
    );
    Response::from_parts(parts, body)
}

fn bytes_response(
    bytes: Vec<u8>,
    content_type: &'static str,
    etag: &str,
    state: GenerationState,
) -> Response<ResultsBody> {
    let response = Response::builder()
        .status(StatusCode::OK)
        .header("content-type", content_type)
        .header("etag", format!("\"{etag}\""))
        .header("cache-control", "no-cache")
        .body(full_body(bytes.into()))
        .or_internal_error("eval bytes response");
    state_header(response, state)
}

fn member_response(
    file: std::fs::File,
    identity: &aiperf_eval::model::report::generation::PublicBlob,
    member: PublicMember,
    state: GenerationState,
) -> Response<ResultsBody> {
    let stream = futures::stream::try_unfold(
        (tokio::fs::File::from_std(file), identity.bytes),
        |(mut file, remaining)| async move {
            use tokio::io::AsyncReadExt as _;
            type BodyError = Box<dyn std::error::Error + Send + Sync>;
            if remaining == 0 {
                return Ok::<_, BodyError>(None);
            }
            let mut buffer = vec![0; remaining.min(64 * 1024) as usize];
            let count = file.read(&mut buffer).await?;
            if count == 0 {
                return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into());
            }
            buffer.truncate(count);
            Ok(Some((
                hyper::body::Frame::data(Bytes::from(buffer)),
                (file, remaining - count as u64),
            )))
        },
    );
    let content_type = match member {
        PublicMember::ReportJson => "application/json",
        PublicMember::ReportMarkdown => "text/markdown",
    };
    let response = Response::builder()
        .status(StatusCode::OK)
        .header("content-type", content_type)
        .header("content-length", identity.bytes)
        .header("etag", format!("\"{}\"", identity.sha256))
        .header("cache-control", "no-cache")
        .body(stream_body(stream))
        .or_internal_error("eval member response");
    state_header(response, state)
}

fn not_found() -> Response<ResultsBody> {
    json_response(
        StatusCode::NOT_FOUND,
        json!({"detail": "eval public generation is not held"}),
    )
}

fn store_fault(error: StoreError) -> Response<ResultsBody> {
    match error {
        StoreError::Io { .. } | StoreError::RawCorruption => json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"detail": "eval results storage is unavailable"}),
        ),
        _ => json_response(
            StatusCode::CONFLICT,
            json!({"detail": "eval results storage contradicts the request"}),
        ),
    }
}

async fn read_response(
    route: EvalRoute,
    store: &EvalResultsStore,
    api: Option<&dyn ClusterApi>,
) -> Response<ResultsBody> {
    let (key, served) = match &route {
        EvalRoute::Status(key) => return status_response(key, store, api).await,
        EvalRoute::Manifest(key) => (key, ServedBytes::Manifest),
        EvalRoute::ManifestDigest(key, sha256) => (key, ServedBytes::ManifestDigest(sha256)),
        EvalRoute::Member(key, member) => (key, ServedBytes::Member(*member)),
    };
    // Read the stored manifest once: its exact digest binds the state label,
    // never the ordinal alone.
    let stored = match store.manifest(key) {
        Ok(stored) => stored.map(|(bytes, _)| {
            let sha256 = digest(&bytes);
            (bytes, sha256)
        }),
        Err(error) => return store_fault(error),
    };
    let stored_sha256 = stored.as_ref().map(|(_, sha256)| sha256.as_str());
    let view = seal_view(&key.eval, api).await;
    let state = seal::generation_state(view.resolution.as_ref(), key.generation, stored_sha256);
    // Held bytes contradicting the sealed manifest at its own ordinal are
    // refused, never served: the immutable first upload stays preserved and
    // visibly unconsumed.
    if seal::contradicts_seal(view.resolution.as_ref(), key.generation, stored_sha256) {
        return json_response(
            StatusCode::CONFLICT,
            json!({"detail": "stored generation bytes contradict the sealed manifest"}),
        );
    }
    match served {
        ServedBytes::Manifest => match stored {
            Some((bytes, etag)) => bytes_response(bytes, "application/json", &etag, state),
            None => not_found(),
        },
        ServedBytes::ManifestDigest(sha256) => match stored {
            Some((bytes, stored_sha256)) if stored_sha256 == sha256 => {
                bytes_response(bytes, "application/json", sha256, state)
            }
            _ => not_found(),
        },
        ServedBytes::Member(member) => {
            let owned_store = store.clone();
            let key = key.clone();
            match tokio::task::spawn_blocking(move || owned_store.member(&key, member)).await {
                Ok(Ok(Some((file, identity)))) => member_response(file, &identity, member, state),
                Ok(Ok(None)) => not_found(),
                Ok(Err(error)) => store_fault(error),
                Err(_) => cluster_unavailable(),
            }
        }
    }
}

/// What a non-status read route serves from the stored generation.
enum ServedBytes<'a> {
    /// The manifest bytes under their own digest.
    Manifest,
    /// The manifest bytes, only when their digest is exactly this one.
    ManifestDigest(&'a str),
    /// One allowlisted member's bytes.
    Member(PublicMember),
}

async fn status_response(
    key: &GenerationKey,
    store: &EvalResultsStore,
    api: Option<&dyn ClusterApi>,
) -> Response<ResultsBody> {
    let owned_store = store.clone();
    let owned_key = key.clone();
    let held = match tokio::task::spawn_blocking(move || owned_store.held(&owned_key)).await {
        Ok(Ok(held)) => held,
        Ok(Err(error)) => return store_fault(error),
        Err(_) => return cluster_unavailable(),
    };
    let view = seal_view(&key.eval, api).await;
    let stored_sha256 = held.as_ref().map(|held| held.manifest_sha256.as_str());
    let state = seal::generation_state(view.resolution.as_ref(), key.generation, stored_sha256);
    let mut document = json!({
        "namespace": key.eval.namespace,
        "name": key.eval.name,
        "uid": key.eval.uid,
        "generation": key.generation,
        "state": state.label(),
        "sealResolution": view.label(),
        "resultsSealed": view.results_sealed.unwrap_or(false),
    });
    if seal::contradicts_seal(view.resolution.as_ref(), key.generation, stored_sha256) {
        // Truthful and visible: the held bytes are not the sealed generation.
        document["sealedManifestConflict"] = json!(true);
    }
    match held {
        Some(held) => {
            document["complete"] = json!(held.is_complete());
            document["manifestSha256"] = json!(held.manifest_sha256);
            let members = held
                .members
                .iter()
                .map(|(member, entry)| {
                    (
                        member.filename().to_owned(),
                        json!({"bytes": entry.bytes, "sha256": entry.sha256, "held": entry.held}),
                    )
                })
                .collect::<serde_json::Map<_, _>>();
            document["members"] = Value::Object(members);
        }
        None => {
            document["manifestSha256"] = Value::Null;
            document["complete"] = json!(false);
            document["members"] = json!({});
        }
    }
    if let Some(receipt) = &view.receipt {
        document["report"] = json!(&receipt.report);
        document["coverage"] = json!(&receipt.coverage);
        document["disposition"] = json!(receipt.disposition);
    }
    if let Some(reference) = &view.receipt_reference {
        document["resultReceipt"] = reference.clone();
    }
    json_response(StatusCode::OK, document)
}

// ---------------------------------------------------------------------------
// Upload side: pod-bound writer tokens only; the request body is never
// authority for identity, epoch or seal state.
// ---------------------------------------------------------------------------

fn unauthorized() -> Response<ResultsBody> {
    Response::builder()
        .status(StatusCode::UNAUTHORIZED)
        .header("content-type", "application/json")
        .header("www-authenticate", "Bearer")
        .body(full_body(Bytes::from_static(
            br#"{"detail":"eval results upload requires a pod-bound writer token"}"#,
        )))
        .or_internal_error("bearer challenge response")
}

fn forbidden() -> Response<ResultsBody> {
    json_response(
        StatusCode::FORBIDDEN,
        json!({"detail": "eval results upload is not admitted for this run"}),
    )
}

fn cluster_unavailable() -> Response<ResultsBody> {
    json_response(
        StatusCode::SERVICE_UNAVAILABLE,
        json!({"detail": "eval results admission is unavailable"}),
    )
}

fn bearer_token(headers: &hyper::HeaderMap) -> Option<String> {
    let token = headers
        .get(hyper::header::AUTHORIZATION)?
        .to_str()
        .ok()?
        .strip_prefix("Bearer ")?;
    well_formed_token(token).then(|| token.to_owned())
}

/// Extracts candidate audiences for TokenReview without trusting the JWT.
/// The canonical slot's audience remains an independent authorization check.
fn bearer_audiences(token: &str) -> Option<Vec<String>> {
    let mut segments = token.split('.');
    let payload = match (
        segments.next(),
        segments.next(),
        segments.next(),
        segments.next(),
    ) {
        (Some(_header), Some(payload), Some(_signature), None) => payload,
        _ => return None,
    };
    let claims: Value = serde_json::from_slice(&URL_SAFE_NO_PAD.decode(payload).ok()?).ok()?;
    let audiences = match claims.get("aud")? {
        Value::String(audience) => vec![audience.clone()],
        Value::Array(claims) => claims
            .iter()
            .map(|claim| claim.as_str().map(str::to_owned))
            .collect::<Option<Vec<_>>>()?,
        _ => return None,
    };
    if audiences.is_empty()
        || audiences.iter().any(|audience| {
            audience.is_empty() || audience.len() > 253 || audience.chars().any(char::is_control)
        })
    {
        return None;
    }
    Some(audiences)
}

fn claimed_epoch(headers: &hyper::HeaderMap) -> Option<u64> {
    headers
        .get(WRITER_EPOCH_HEADER)?
        .to_str()
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|epoch| *epoch > 0)
}

/// Resolves the exact admitted writer for an upload claim. Every inconsistency
/// is a refusal; every cluster read failure is temporary unavailability.
#[allow(
    clippy::result_large_err,
    reason = "Authorization boundaries return ready HTTP rejections directly."
)]
async fn resolve_writer(
    api: &dyn ClusterApi,
    eval: &EvalKey,
    claimed_epoch: u64,
) -> Result<WriterAdmission, Response<ResultsBody>> {
    let bytes = api
        .get(&format!(
            "{EVALS_API}/namespaces/{}/aiperfevals/{}",
            eval.namespace, eval.name
        ))
        .await
        .map_err(|_: ClusterUnavailable| cluster_unavailable())?;
    let value: Value = serde_json::from_slice(&bytes).map_err(|_| forbidden())?;
    if status_text(&value, "/metadata/uid") != Some(eval.uid.as_str()) {
        return Err(forbidden());
    }
    let resource = AIPerfEval::decode(&bytes).map_err(|_| forbidden())?;
    let status = &value["status"];
    let writer_epoch = status["writerEpoch"].as_u64().filter(|epoch| *epoch > 0);
    let writer = status.get("writer");
    let role = writer
        .and_then(|writer| writer.get("role"))
        .and_then(Value::as_str)
        .and_then(WriterRole::from_status);
    let pod_uid = writer
        .and_then(|writer| writer.get("podUid"))
        .and_then(Value::as_str)
        .filter(|uid| is_uid(uid));
    let recorded_epoch = writer
        .and_then(|writer| writer.get("epoch"))
        .and_then(Value::as_u64);
    let (Some(WriterRole::Controller), Some(pod_uid), Some(writer_epoch), Some(recorded_epoch)) =
        (role, pod_uid, writer_epoch, recorded_epoch)
    else {
        return Err(forbidden());
    };
    if recorded_epoch != writer_epoch || claimed_epoch != writer_epoch {
        return Err(forbidden());
    }
    let slot_reference = &resource.spec.runtime.slot;
    let slot_bytes = api
        .get(&format!(
            "/api/v1/namespaces/{}/configmaps/{}",
            slot_reference.namespace, slot_reference.object.name
        ))
        .await
        .map_err(|_: ClusterUnavailable| cluster_unavailable())?;
    let slot_value: Value = serde_json::from_slice(&slot_bytes).map_err(|_| forbidden())?;
    if status_text(&slot_value, "/metadata/uid") != Some(slot_reference.object.uid.as_str())
        || slot_value["immutable"] != true
        || !slot_value
            .pointer("/metadata/deletionTimestamp")
            .is_none_or(Value::is_null)
    {
        return Err(forbidden());
    }
    let slot: AllocationSlot =
        serde_json::from_str(status_text(&slot_value, "/data/slot.json").ok_or_else(forbidden)?)
            .map_err(|_| forbidden())?;
    resource
        .spec
        .validate_slot(&slot)
        .map_err(|_| forbidden())?;
    let service_account = &slot.controller_service_account;
    Ok(WriterAdmission {
        control_namespace: slot.control_namespace.name.clone(),
        service_account: service_account.clone(),
        audience: slot.results.audience.clone(),
        pod_uid: pod_uid.to_owned(),
        epoch: writer_epoch,
    })
}

/// Reviews the presented token against its claimed candidate audiences.
async fn review_token(
    api: &dyn ClusterApi,
    token: &str,
    audiences: &[String],
) -> Result<ReviewedToken, ClusterUnavailable> {
    let body = json!({
        "apiVersion": "authentication.k8s.io/v1",
        "kind": "TokenReview",
        "spec": {"token": token, "audiences": audiences},
    });
    let bytes = api
        .create(
            TOKEN_REVIEWS_API,
            serde_json::to_vec(&body).map_err(|_| ClusterUnavailable)?,
        )
        .await?;
    let value: Value = serde_json::from_slice(&bytes).map_err(|_| ClusterUnavailable)?;
    let status = &value["status"];
    let authenticated = status["authenticated"] == true;
    let username = status_text(status, "/user/username")
        .unwrap_or_default()
        .to_owned();
    let pod_uid = status
        .pointer("/user/extra/authentication.kubernetes.io~1pod-uid")
        .and_then(Value::as_array)
        .and_then(|values| values.first())
        .and_then(Value::as_str)
        .filter(|uid| is_uid(uid))
        .map(str::to_owned);
    let audiences = status["audiences"]
        .as_array()
        .map(|audiences| {
            audiences
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    Ok(ReviewedToken {
        authenticated,
        username,
        pod_uid,
        audiences,
    })
}

/// Authenticates and authorizes a writer request against canonical status
/// and a TokenReview. Authentication precedes all run/writer resolution, so an
/// unverified caller cannot distinguish missing resources from denied ones.
/// Runs before any body bytes are consumed. `pub(super)`
/// so the eval-observe observation-push route admits its writer through the
/// exact same seam as the generation upload plane.
#[allow(
    clippy::result_large_err,
    reason = "Authorization boundaries return ready HTTP rejections directly."
)]
pub(super) async fn authorize_request(
    eval: &EvalKey,
    headers: &hyper::HeaderMap,
    api: &dyn ClusterApi,
) -> Result<WriterAdmission, Response<ResultsBody>> {
    let Some(token) = bearer_token(headers) else {
        return Err(unauthorized());
    };
    let Some(epoch) = claimed_epoch(headers) else {
        return Err(unauthorized());
    };
    let Some(audiences) = bearer_audiences(&token) else {
        return Err(unauthorized());
    };
    let reviewed = match review_token(api, &token, &audiences).await {
        Ok(reviewed) => reviewed,
        Err(_) => return Err(cluster_unavailable()),
    };
    if !reviewed.authenticated {
        return Err(unauthorized());
    }
    let admission = resolve_writer(api, eval, epoch).await?;
    // Authentication was established before resource resolution; every error
    // left here is an authenticated caller's authorization refusal.
    authorize_upload(&admission, epoch, &reviewed).map_err(|_| forbidden())?;
    Ok(admission)
}

/// Stores already-authorized upload bytes, mapping store outcomes to the
/// idempotent/conflict wire contract. Only the manifest and allowlisted
/// members accept uploads.
fn upload_store(route: &EvalRoute, body: &[u8], store: &EvalResultsStore) -> Response<ResultsBody> {
    let outcome = match route {
        EvalRoute::Manifest(key) => store
            .put_manifest(key, body)
            .map(|stored| json!({"manifestSha256": stored.manifest_sha256, "held": stored.held})),
        EvalRoute::Member(key, member) => store
            .put_member(key, *member, body)
            .map(|stored| json!({"sha256": stored.sha256, "held": stored.held})),
        EvalRoute::Status(_) | EvalRoute::ManifestDigest(..) => return upload_not_allowed(),
    };
    upload_outcome(outcome)
}

fn upload_not_allowed() -> Response<ResultsBody> {
    json_response(
        StatusCode::METHOD_NOT_ALLOWED,
        json!({"detail": "only the manifest and allowlisted members accept uploads"}),
    )
}

fn upload_outcome(outcome: Result<Value, StoreError>) -> Response<ResultsBody> {
    match outcome {
        Ok(document) => json_response(StatusCode::OK, document),
        Err(StoreError::Conflict) => json_response(
            StatusCode::CONFLICT,
            json!({"detail": "stored immutable generation bytes disagree"}),
        ),
        Err(StoreError::ManifestMissing) => json_response(
            StatusCode::CONFLICT,
            json!({"detail": "the generation manifest must be uploaded before its members"}),
        ),
        Err(StoreError::MemberMismatch) => json_response(
            StatusCode::UNPROCESSABLE_ENTITY,
            json!({"detail": "member bytes do not match the stored manifest identity"}),
        ),
        Err(StoreError::Invalid { .. }) => json_response(
            StatusCode::UNPROCESSABLE_ENTITY,
            json!({"detail": "invalid eval public generation bytes"}),
        ),
        Err(StoreError::Io { .. } | StoreError::RawCorruption) => json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"detail": "eval results storage is unavailable"}),
        ),
    }
}

async fn upload_response(
    mut request: Request<hyper::body::Incoming>,
    route: EvalRoute,
    store: &EvalResultsStore,
) -> Response<ResultsBody> {
    if !matches!(&route, EvalRoute::Manifest(_) | EvalRoute::Member(..)) {
        return upload_not_allowed();
    }
    let api = match kube::Client::try_default().await {
        Ok(client) => KubeCluster(client),
        Err(_) => return cluster_unavailable(),
    };
    if let Err(response) = authorize_request(&route.key().eval, request.headers(), &api).await {
        return response;
    }
    if let EvalRoute::Member(key, member) = &route {
        return upload_member(request, key, *member, store).await;
    }
    let body =
        match super::read_bounded_mutation_body(request.body_mut(), MAX_MANIFEST_BYTES as usize)
            .await
        {
            Ok(body) => body,
            Err(status) => {
                return json_response(status, json!({"detail": "upload body exceeds its limit"}));
            }
        };
    upload_store(&route, &body, store)
}

async fn upload_member<B>(
    mut request: Request<B>,
    key: &GenerationKey,
    member: PublicMember,
    store: &EvalResultsStore,
) -> Response<ResultsBody>
where
    B: hyper::body::Body<Data = Bytes> + Unpin,
{
    use http_body_util::BodyExt as _;
    use sha2::{Digest as _, Sha256};
    use tokio::io::{AsyncSeekExt as _, AsyncWriteExt as _};
    let expected = match store.manifest(key) {
        Ok(Some((_, manifest))) => manifest.projection.members[&member].clone(),
        Ok(None) => return upload_outcome(Err(StoreError::ManifestMissing)),
        Err(error) => return store_fault(error),
    };
    if request
        .headers()
        .get(hyper::header::CONTENT_LENGTH)
        .is_some_and(|length| {
            length
                .to_str()
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                != Some(expected.bytes)
        })
    {
        return upload_outcome(Err(StoreError::MemberMismatch));
    }
    let file = match tempfile::tempfile() {
        Ok(file) => file,
        Err(_) => return cluster_unavailable(),
    };
    let mut file = tokio::fs::File::from_std(file);
    let mut remaining = expected.bytes;
    let mut hash = Sha256::new();
    loop {
        let frame = match tokio::time::timeout(
            std::time::Duration::from_secs(10),
            request.body_mut().frame(),
        )
        .await
        {
            Ok(Some(frame)) => frame,
            Ok(None) => break,
            Err(_) => {
                return json_response(
                    StatusCode::REQUEST_TIMEOUT,
                    json!({"detail": "member upload stalled"}),
                );
            }
        };
        let frame = match frame {
            Ok(frame) => frame,
            Err(_) => {
                return json_response(
                    StatusCode::BAD_REQUEST,
                    json!({"detail": "incomplete member upload"}),
                );
            }
        };
        if let Ok(bytes) = frame.into_data() {
            if bytes.len() as u64 > remaining {
                return upload_outcome(Err(StoreError::MemberMismatch));
            }
            if file.write_all(&bytes).await.is_err() {
                return cluster_unavailable();
            }
            hash.update(&bytes);
            remaining -= bytes.len() as u64;
        }
    }
    if remaining != 0 || format!("{:x}", hash.finalize()) != expected.sha256 {
        return upload_outcome(Err(StoreError::MemberMismatch));
    }
    if file.flush().await.is_err() || file.rewind().await.is_err() {
        return cluster_unavailable();
    }
    let file = file.into_std().await;
    let owned_store = store.clone();
    let key = key.clone();
    match tokio::task::spawn_blocking(move || owned_store.put_member(&key, member, file)).await {
        Ok(result) => upload_outcome(
            result.map(|stored| json!({"sha256": stored.sha256, "held": stored.held})),
        ),
        Err(_) => cluster_unavailable(),
    }
}

// ---------------------------------------------------------------------------
// Observation sessions: the browser boundary for sensitive eval evidence.
//
// A browser exchanges a Kubernetes credential for a session cookie at exactly
// one route (`POST /api/v1/evals/session`): the credential is authenticated
// with a TokenReview, authorized for the requested run with a
// SubjectAccessReview, and answered with an HttpOnly + Secure +
// SameSite=Strict cookie carrying an HMAC-signed, TTL-bound identity. Bearer
// tokens are accepted nowhere else, never placed in URLs, and never
// forwarded onward, so they cannot leak through history, referrers or
// localStorage. Initial navigation and the WebSocket handshake both present
// the cookie, and the page never sees an upstream secret.
//
// Every evidence request and subscription handshake re-authorizes: the
// cookie's MAC and expiry are verified, then a fresh SubjectAccessReview
// binds the session identity to the run's namespace and name, so RBAC
// revocation takes effect on the next request rather than at session expiry.
// ---------------------------------------------------------------------------

/// Environment variable naming the chart-mounted session signing-key file.
pub(super) const OBSERVE_SESSION_KEY_FILE_ENV: &str = "AIPERF_EVAL_OBSERVE_SESSION_KEY_FILE";

/// The single login/exchange route.
pub(super) const OBSERVATION_SESSION_PATH: &str = "/api/v1/evals/session";

const SUBJECT_ACCESS_REVIEWS_API: &str = "/apis/authorization.k8s.io/v1/subjectaccessreviews";

/// Bounded session lifetime, enforced at both mint (Max-Age, `exp`) and
/// verify. RBAC revocation does not wait for it: every request re-checks.
const SESSION_TTL_SECS: u64 = 8 * 60 * 60;

/// Login bodies name one run; refuse anything beyond this.
const MAX_SESSION_MINT_BODY_BYTES: usize = 4 * 1024;

/// Browsers cap cookies near 4 KiB; a session token above this bound could
/// be silently dropped, so minting refuses oversized identities instead.
const MAX_SESSION_TOKEN_BYTES: usize = 3072;

/// Signing-key material bounds: 32 bytes of entropy at minimum; a mounted
/// Secret key far larger than that is a configuration error, not a key.
const MIN_SESSION_KEY_BYTES: usize = 32;
const MAX_SESSION_KEY_BYTES: usize = 4096;

/// Bytes read from the key file before the bound is decided: the largest
/// accepted key plus one, so a short read proves the file is complete and a
/// saturated read proves it is longer. The remainder is then scanned in
/// [`SESSION_KEY_CHUNK_BYTES`] steps rather than buffered.
const MAX_SESSION_KEY_PREFIX_BYTES: usize = MAX_SESSION_KEY_BYTES + 1;

/// Bytes examined per step while proving that what follows the prefix is only
/// the trailing CR/LF run the caller's trim removes.
const SESSION_KEY_CHUNK_BYTES: usize = 8 * 1024;

/// A TokenReview may attest many group memberships; sessions bound the
/// identity they carry so the cookie stays well under browser limits.
const MAX_SESSION_GROUPS: usize = 64;
const MAX_SESSION_IDENTITY_FIELD_BYTES: usize = 256;

/// Whether the eval-observation surface (session exchange included) is
/// enabled. Read per request; when off, the routes below do not exist. The
/// variable name is the deployment contract owned by
/// `aiperf::kube::deployment::results::OBSERVE_ENABLED_ENV`.
pub(super) fn observation_enabled() -> bool {
    std::env::var(crate::kube::deployment::results::OBSERVE_ENABLED_ENV)
        .ok()
        .as_deref()
        == Some("1")
}

/// The signed, TTL-bound identity a minted session carries.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SessionPayload {
    /// TokenReview `user.username`.
    sub: String,
    /// TokenReview `user.groups`, replayed into each SubjectAccessReview so
    /// group-based RBAC decides identically to the original credential.
    groups: Vec<String>,
    /// Issued-at, unix seconds.
    iat: u64,
    /// Expiry, unix seconds; `exp - iat` never exceeds [`SESSION_TTL_SECS`].
    exp: u64,
}

/// The identity one authorized observation request runs as, re-established
/// per request from the session cookie plus a fresh SubjectAccessReview.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ObservationIdentity {
    /// The session's Kubernetes username.
    pub username: String,
    /// The session's Kubernetes groups.
    pub groups: Vec<String>,
    /// Session expiry, unix seconds; after it the cookie stops verifying.
    pub expires_at_unix: u64,
}

/// Strict login body: the run the caller asks to observe. `pub(super)` so the
/// eval-observe module's tests can drive the real mint path against a fixture
/// cluster.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SessionMintRequest {
    pub(super) namespace: String,
    pub(super) name: String,
}

/// The claims a TokenReview established for a presented browser credential.
struct SessionClaims {
    authenticated: bool,
    username: String,
    groups: Vec<String>,
}

/// The session token's MAC construction: HMAC-SHA256 under the session key.
///
/// Kept local to the session-token contract rather than shared with the
/// reporting hash, so a change to either stays in its own file.
///
/// HMAC accepts a key of any length, so `None` is not expected; mint and
/// verify both treat it as a refusal, failing closed.
fn session_mac(key: &[u8], message: &[u8]) -> Option<Hmac<Sha256>> {
    let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(key).ok()?;
    mac.update(message);
    Some(mac)
}

/// Mints `v1.<base64url payload>.<base64url MAC>`, refusing identities whose
/// encoding would exceed the cookie bound.
fn mint_session_token(key: &[u8], payload: &SessionPayload) -> Option<String> {
    let body = URL_SAFE_NO_PAD.encode(serde_json::to_vec(payload).ok()?);
    let prefix = format!("v1.{body}");
    let mac = session_mac(key, prefix.as_bytes())?.finalize().into_bytes();
    let token = format!("{prefix}.{}", URL_SAFE_NO_PAD.encode(mac));
    (token.len() <= MAX_SESSION_TOKEN_BYTES).then_some(token)
}

/// Verifies the MAC before any payload byte is interpreted, then enforces
/// the identity bounds and the TTL window.
fn verify_session_token(key: &[u8], token: &str, now_unix: u64) -> Option<SessionPayload> {
    if token.len() > MAX_SESSION_TOKEN_BYTES {
        return None;
    }
    let (prefix, mac) = token.rsplit_once('.')?;
    let body = prefix.strip_prefix("v1.")?;
    if body.is_empty() || mac.is_empty() {
        return None;
    }
    let presented = URL_SAFE_NO_PAD.decode(mac).ok()?;
    // `verify_slice` recomputes the MAC and compares it in constant time; a
    // length mismatch is itself a mismatch.
    if session_mac(key, prefix.as_bytes())?
        .verify_slice(&presented)
        .is_err()
    {
        return None;
    }
    let payload: SessionPayload =
        serde_json::from_slice(&URL_SAFE_NO_PAD.decode(body).ok()?).ok()?;
    if !session_identity_bounded(&payload.sub, &payload.groups) {
        return None;
    }
    if payload.iat > now_unix || payload.exp <= now_unix {
        return None;
    }
    if payload.exp.saturating_sub(payload.iat) > SESSION_TTL_SECS {
        return None;
    }
    Some(payload)
}

/// Identity bounds, shared by mint (refuse early) and verify (fail closed).
fn session_identity_bounded(sub: &str, groups: &[String]) -> bool {
    !sub.is_empty()
        && sub.len() <= MAX_SESSION_IDENTITY_FIELD_BYTES
        && groups.len() <= MAX_SESSION_GROUPS
        && groups
            .iter()
            .all(|group| !group.is_empty() && group.len() <= MAX_SESSION_IDENTITY_FIELD_BYTES)
}

/// Extracts the session cookie from every `Cookie` header, first match wins.
fn session_cookie(headers: &hyper::HeaderMap) -> Option<String> {
    headers
        .get_all(hyper::header::COOKIE)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(';'))
        .filter_map(|pair| pair.trim().split_once('='))
        .find(|(name, _)| *name == OBSERVATION_SESSION_COOKIE)
        .map(|(_, value)| value.to_owned())
}

/// Loads the session signing key from its chart-mounted file on every use:
/// Secret rotation takes effect without a restart at the price of
/// invalidating live sessions (bounded by the TTL; users log in again).
/// Every failure is the same content-free 503 — misconfiguration fails
/// closed, never open.
#[allow(
    clippy::result_large_err,
    reason = "Authorization boundaries return ready HTTP rejections directly."
)]
pub(super) fn session_signing_key() -> Result<Vec<u8>, Response<ResultsBody>> {
    let Some(path) = std::env::var(OBSERVE_SESSION_KEY_FILE_ENV)
        .ok()
        .filter(|path| !path.is_empty())
    else {
        return Err(session_unavailable());
    };
    let mut key =
        read_session_key_file(std::path::Path::new(&path)).map_err(|_| session_unavailable())?;
    while matches!(key.last(), Some(b'\r' | b'\n')) {
        key.pop();
    }
    if !(MIN_SESSION_KEY_BYTES..=MAX_SESSION_KEY_BYTES).contains(&key.len()) {
        return Err(session_unavailable());
    }
    Ok(key)
}

/// Reads the mounted key file through the bounded read below.
///
/// The final path component is deliberately not opened `O_NOFOLLOW`: a
/// Kubernetes Secret volume mounts it through the `..data` indirection, so
/// the component the chart names *is* a symlink and refusing one would break
/// every legitimate deployment.
fn read_session_key_file(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    read_session_key(std::fs::File::open(path)?)
}

/// Reads the key without buffering a file that is not one.
///
/// The key is a credential read on **every** observation request, so the read
/// is bounded before the length check rather than after it: a path that holds
/// something other than a small key (an over-long Secret, or a results artifact
/// a misconfigured `AIPERF_EVAL_OBSERVE_SESSION_KEY_FILE` points at) must not
/// be buffered whole on each request.
///
/// The bound is **lossless**. The caller trims a trailing CR/LF run of any
/// length before checking the key's size, so a read that simply stopped at a
/// fixed offset could drop real content and let the trim hide it: a 4100-byte
/// file of 32 key bytes, 4067 newlines and one trailing byte would read back as
/// 32 key bytes and be accepted, where the whole file is refused. So a
/// saturated prefix is only a key if **everything** after it is CR/LF; any other
/// byte anywhere in the remainder is `InvalidData`, which the caller answers
/// with the same content-free refusal as an out-of-range length.
///
/// A file whose remainder is a long CR/LF run is read through to its end, so a
/// pathological all-newline file costs time, not memory. Refusing it instead
/// would reject key files that work today.
fn read_session_key(mut reader: impl std::io::Read) -> std::io::Result<Vec<u8>> {
    let mut key = Vec::new();
    (&mut reader)
        .take(MAX_SESSION_KEY_PREFIX_BYTES as u64)
        .read_to_end(&mut key)?;
    if key.len() < MAX_SESSION_KEY_PREFIX_BYTES {
        // The whole file is here; the caller's trim is the complete verdict.
        return Ok(key);
    }
    // Saturated: the file is longer than the largest acceptable key, so it can
    // still be a key only if the remainder is the trailing run the trim removes.
    let mut chunk = vec![0u8; SESSION_KEY_CHUNK_BYTES];
    loop {
        let read = reader.read(&mut chunk)?;
        if read == 0 {
            return Ok(key);
        }
        if chunk[..read]
            .iter()
            .any(|byte| !matches!(byte, b'\r' | b'\n'))
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "session signing key file carries content past the key bound",
            ));
        }
    }
}

/// Current unix time; a broken wall clock (pre-epoch) reads as 0, which
/// mints nothing useful and verifies nothing — still closed.
pub(super) fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

fn session_login_required() -> Response<ResultsBody> {
    Response::builder()
        .status(StatusCode::UNAUTHORIZED)
        .header("content-type", "application/json")
        .header("www-authenticate", "Bearer")
        .body(full_body(Bytes::from_static(
            br#"{"detail":"eval observation login requires an authenticated Kubernetes credential"}"#,
        )))
        .or_internal_error("session challenge response")
}

fn session_unauthorized() -> Response<ResultsBody> {
    json_response(
        StatusCode::UNAUTHORIZED,
        json!({"detail": "eval observation requires a current session"}),
    )
}

fn session_forbidden() -> Response<ResultsBody> {
    json_response(
        StatusCode::FORBIDDEN,
        json!({"detail": "eval observation is not authorized for this run"}),
    )
}

pub(super) fn session_unavailable() -> Response<ResultsBody> {
    json_response(
        StatusCode::SERVICE_UNAVAILABLE,
        json!({"detail": "eval observation sessions are unavailable"}),
    )
}

/// Authenticates a presented browser credential. Unlike pod-bound upload
/// tokens, user credentials are not audience-bound to this service, so the
/// review claims no audience: TokenReview authenticates, then
/// SubjectAccessReview authorizes per run.
async fn review_session_token(
    api: &dyn ClusterApi,
    token: &str,
) -> Result<SessionClaims, ClusterUnavailable> {
    let body = json!({
        "apiVersion": "authentication.k8s.io/v1",
        "kind": "TokenReview",
        "spec": {"token": token},
    });
    let bytes = api
        .create(
            TOKEN_REVIEWS_API,
            serde_json::to_vec(&body).map_err(|_| ClusterUnavailable)?,
        )
        .await?;
    let value: Value = serde_json::from_slice(&bytes).map_err(|_| ClusterUnavailable)?;
    let status = &value["status"];
    Ok(SessionClaims {
        authenticated: status["authenticated"] == true,
        username: status_text(status, "/user/username")
            .unwrap_or_default()
            .to_owned(),
        groups: status
            .pointer("/user/groups")
            .and_then(Value::as_array)
            .map(|groups| {
                groups
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default(),
    })
}

/// Reviews whether the session identity may `get` this run's AIPerfEval CR —
/// the run/namespace-scoped evidence authorization rule. Administrators
/// grant observation with ordinary RBAC on `aiperfevals` in the submission
/// namespace; nothing here grants ambient read access. `pub(super)` so an
/// established eval-observe subscription can re-run the same live check on
/// its recheck cadence.
pub(super) async fn review_subject_access(
    api: &dyn ClusterApi,
    username: &str,
    groups: &[String],
    namespace: &str,
    name: &str,
) -> Result<bool, ClusterUnavailable> {
    let body = json!({
        "apiVersion": "authorization.k8s.io/v1",
        "kind": "SubjectAccessReview",
        "spec": {
            "user": username,
            "groups": groups,
            "resourceAttributes": {
                "namespace": namespace,
                "verb": "get",
                "group": "aiperf.nvidia.com",
                "resource": "aiperfevals",
                "name": name,
            },
        },
    });
    let bytes = api
        .create(
            SUBJECT_ACCESS_REVIEWS_API,
            serde_json::to_vec(&body).map_err(|_| ClusterUnavailable)?,
        )
        .await?;
    let value: Value = serde_json::from_slice(&bytes).map_err(|_| ClusterUnavailable)?;
    // `denied` implies `allowed: false` in the API; only an explicit allow
    // authorizes.
    Ok(value["status"]["allowed"] == true)
}

/// The per-request authorization entry point for the eval-observe evidence
/// and subscription routes (including the WebSocket handshake, which
/// presents the same cookie): verify the session, then re-check live RBAC
/// for this exact run. The caller supplies the signing key and clock so the
/// check is testable and rotation-aware.
#[allow(
    clippy::result_large_err,
    reason = "Authorization boundaries return ready HTTP rejections directly."
)]
pub(super) async fn authorize_observation(
    api: &dyn ClusterApi,
    key: &[u8],
    namespace: &str,
    name: &str,
    headers: &hyper::HeaderMap,
    now_unix: u64,
) -> Result<ObservationIdentity, Response<ResultsBody>> {
    let claims = authenticate_session(key, headers, now_unix)?;
    authorize_session_claims(api, &claims, namespace, name).await
}

/// Verifies the session cookie before any cluster access: absent, forged,
/// oversized or expired sessions are refused without a TokenReview or SAR.
#[allow(
    clippy::result_large_err,
    reason = "Authorization boundaries return ready HTTP rejections directly."
)]
fn authenticate_session(
    key: &[u8],
    headers: &hyper::HeaderMap,
    now_unix: u64,
) -> Result<SessionPayload, Response<ResultsBody>> {
    let Some(token) = session_cookie(headers) else {
        return Err(session_unauthorized());
    };
    let Some(payload) = verify_session_token(key, &token, now_unix) else {
        return Err(session_unauthorized());
    };
    Ok(payload)
}

/// Re-authorizes an authenticated session against live RBAC for one run —
/// the per-request recheck that makes revocation immediate.
#[allow(
    clippy::result_large_err,
    reason = "Authorization boundaries return ready HTTP rejections directly."
)]
async fn authorize_session_claims(
    api: &dyn ClusterApi,
    claims: &SessionPayload,
    namespace: &str,
    name: &str,
) -> Result<ObservationIdentity, Response<ResultsBody>> {
    match review_subject_access(api, &claims.sub, &claims.groups, namespace, name).await {
        Ok(true) => Ok(ObservationIdentity {
            username: claims.sub.clone(),
            groups: claims.groups.clone(),
            expires_at_unix: claims.exp,
        }),
        Ok(false) => Err(session_forbidden()),
        Err(_) => Err(session_unavailable()),
    }
}

/// Method, credential-shape and content-type gates for the exchange route,
/// evaluated before any body, key or cluster access. The single sanctioned
/// credential presentation is a well-formed bearer here — never in a URL,
/// cookie or forwarded header. Requiring a JSON content-type defeats
/// cross-site form posts (login CSRF), which cannot set one without a CORS
/// preflight this server never answers.
#[allow(
    clippy::result_large_err,
    reason = "Authorization boundaries return ready HTTP rejections directly."
)]
fn session_mint_precheck(
    method: &Method,
    headers: &hyper::HeaderMap,
) -> Result<String, Response<ResultsBody>> {
    if method != Method::POST {
        let mut response = json_response(
            StatusCode::METHOD_NOT_ALLOWED,
            json!({"detail": "the eval observation session route accepts GET, HEAD and POST"}),
        );
        response.headers_mut().insert(
            hyper::header::ALLOW,
            hyper::header::HeaderValue::from_static("GET, HEAD, POST"),
        );
        return Err(response);
    }
    let Some(token) = bearer_token(headers) else {
        return Err(session_login_required());
    };
    let is_json = headers
        .get(hyper::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.starts_with("application/json"));
    if !is_json {
        return Err(json_response(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            json!({"detail": "eval observation login requires a JSON document"}),
        ));
    }
    Ok(token)
}

/// Strict body validation for the exchange: a run named by DNS labels.
#[allow(
    clippy::result_large_err,
    reason = "Authorization boundaries return ready HTTP rejections directly."
)]
fn parse_session_mint_body(body: &[u8]) -> Result<SessionMintRequest, Response<ResultsBody>> {
    let invalid = || {
        json_response(
            StatusCode::BAD_REQUEST,
            json!({"detail": "eval observation login names a run by namespace and name"}),
        )
    };
    let request: SessionMintRequest = serde_json::from_slice(body).map_err(|_| invalid())?;
    if !is_dns_label(&request.namespace) || !is_dns_label(&request.name) {
        return Err(invalid());
    }
    Ok(request)
}

/// The authenticated exchange: TokenReview, run-scoped SubjectAccessReview,
/// then the signed cookie. Split from transport concerns so the FixtureApi
/// tests drive it without a listener, key file or environment. `pub(super)`
/// so the eval-observe module's round-trip tests mint through the real path.
pub(super) async fn session_mint_authorized(
    api: &dyn ClusterApi,
    key: &[u8],
    token: &str,
    request: &SessionMintRequest,
    now_unix: u64,
) -> Response<ResultsBody> {
    let claims = match review_session_token(api, token).await {
        Ok(claims) => claims,
        Err(_) => return session_unavailable(),
    };
    if !claims.authenticated {
        return session_login_required();
    }
    if !session_identity_bounded(&claims.username, &claims.groups) {
        return session_forbidden();
    }
    match review_subject_access(
        api,
        &claims.username,
        &claims.groups,
        &request.namespace,
        &request.name,
    )
    .await
    {
        Ok(true) => {}
        Ok(false) => return session_forbidden(),
        Err(_) => return session_unavailable(),
    }
    let payload = SessionPayload {
        sub: claims.username,
        groups: claims.groups,
        iat: now_unix,
        exp: now_unix.saturating_add(SESSION_TTL_SECS),
    };
    let Some(token) = mint_session_token(key, &payload) else {
        return session_forbidden();
    };
    // The token is `v1.` plus base64url segments, so the cookie is header-safe
    // by construction; a failure is a minting defect and issues no session.
    let Ok(cookie) = hyper::header::HeaderValue::from_str(&format!(
        "{OBSERVATION_SESSION_COOKIE}={token}; Path=/; HttpOnly; Secure; SameSite=Strict; Max-Age={SESSION_TTL_SECS}"
    )) else {
        tracing::error!("eval observation session cookie is not a valid header value");
        return json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"detail": "eval observation session could not be issued"}),
        );
    };
    let mut response = json_response(StatusCode::OK, json!({"expiresAt": payload.exp}));
    response.headers_mut().insert(
        hyper::header::CACHE_CONTROL,
        hyper::header::HeaderValue::from_static("no-store"),
    );
    response
        .headers_mut()
        .insert(hyper::header::SET_COOKIE, cookie);
    response
}

/// POST exchange handler, gated on the observation surface being enabled.
async fn session_mint_response(
    mut request: Request<hyper::body::Incoming>,
) -> Response<ResultsBody> {
    let token = match session_mint_precheck(request.method(), request.headers()) {
        Ok(token) => token,
        Err(response) => return response,
    };
    // Client-injected proxy identity headers are never authority here; strip
    // them before any further processing.
    strip_client_identity_headers(request.headers_mut());
    let body =
        match super::read_bounded_mutation_body(request.body_mut(), MAX_SESSION_MINT_BODY_BYTES)
            .await
        {
            Ok(body) => body,
            Err(status) => {
                return json_response(
                    status,
                    json!({"detail": "invalid eval observation login body"}),
                );
            }
        };
    let mint = match parse_session_mint_body(&body) {
        Ok(mint) => mint,
        Err(response) => return response,
    };
    let key = match session_signing_key() {
        Ok(key) => key,
        Err(response) => return response,
    };
    let api = match kube::Client::try_default().await {
        Ok(client) => KubeCluster(client),
        Err(_) => return session_unavailable(),
    };
    session_mint_authorized(&api, &key, &token, &mint, now_unix()).await
}

/// Parses the session probe's run target (`?namespace=…&name=…`). DNS-label
/// values need no percent-decoding; anything encoded fails the label check.
fn session_probe_target(query: Option<&str>) -> Option<(String, String)> {
    let mut namespace = None;
    let mut name = None;
    for pair in query?.split('&') {
        let (key, value) = pair.split_once('=')?;
        match key {
            "namespace" => namespace = Some(value.to_owned()),
            "name" => name = Some(value.to_owned()),
            // Unknown keys refuse rather than being silently misread.
            _ => return None,
        }
    }
    let namespace = namespace.filter(|value| is_dns_label(value))?;
    let name = name.filter(|value| is_dns_label(value))?;
    Some((namespace, name))
}

/// GET/HEAD session check: the browser's pre-subscription probe. Runs the
/// same per-request authorization as every evidence request, with the cheap
/// cookie verification ordered before any cluster access.
async fn session_probe_response(request: &Request<hyper::body::Incoming>) -> Response<ResultsBody> {
    let Some((namespace, name)) = session_probe_target(request.uri().query()) else {
        return json_response(
            StatusCode::BAD_REQUEST,
            json!({"detail": "eval observation session checks name a run by namespace and name"}),
        );
    };
    let key = match session_signing_key() {
        Ok(key) => key,
        Err(response) => return response,
    };
    let claims = match authenticate_session(&key, request.headers(), now_unix()) {
        Ok(claims) => claims,
        Err(response) => return response,
    };
    let api = match kube::Client::try_default().await {
        Ok(client) => KubeCluster(client),
        Err(_) => return session_unavailable(),
    };
    match authorize_session_claims(&api, &claims, &namespace, &name).await {
        Ok(identity) => {
            let mut response = json_response(
                StatusCode::OK,
                json!({"expiresAt": identity.expires_at_unix}),
            );
            response.headers_mut().insert(
                hyper::header::CACHE_CONTROL,
                hyper::header::HeaderValue::from_static("no-store"),
            );
            response
        }
        Err(response) => response,
    }
}

/// Session route entry point: POST exchanges a credential for the cookie,
/// GET/HEAD re-authorizes the current session for one run. With the
/// observation surface gated off the route does not exist.
async fn session_response(request: Request<hyper::body::Incoming>) -> Response<ResultsBody> {
    if !observation_enabled() {
        return json_response(
            StatusCode::NOT_FOUND,
            json!({"detail": "unknown eval results route"}),
        );
    }
    let method = request.method().clone();
    if method == Method::POST {
        return session_mint_response(request).await;
    }
    if method == Method::GET || method == Method::HEAD {
        let response = session_probe_response(&request).await;
        return if method == Method::HEAD {
            empty_head_response(response)
        } else {
            response
        };
    }
    let mut response = json_response(
        StatusCode::METHOD_NOT_ALLOWED,
        json!({"detail": "the eval observation session route accepts GET, HEAD and POST"}),
    );
    response.headers_mut().insert(
        hyper::header::ALLOW,
        hyper::header::HeaderValue::from_static("GET, HEAD, POST"),
    );
    response
}

/// Strips client-supplied identity headers before an observation request is
/// processed. The session cookie is the only identity carrier this boundary
/// honors; anything a fronting proxy would have injected must not be
/// spoofable by a direct client.
pub(super) fn strip_client_identity_headers(headers: &mut hyper::HeaderMap) {
    let names: Vec<hyper::header::HeaderName> = headers
        .keys()
        .filter(|name| is_client_identity_header(name.as_str()))
        .cloned()
        .collect();
    for name in names {
        while headers.remove(&name).is_some() {}
    }
}

#[cfg(test)]
mod tests;
