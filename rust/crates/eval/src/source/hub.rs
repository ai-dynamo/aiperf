// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Native Harbor Hub wire protocols: the read plane pinned to the source named in
//! [`config::HARBOR_REVISION`], plus the upload write plane pinned to
//! [`config::HARBOR_UPLOAD_REVISION`].
//!
//! The legacy dataset service and package/auth/storage service are distinct.
//! This module owns wire requests, not task normalization, cache custody or execution.

pub mod authentication;
pub mod config;
pub mod models;
pub mod transport;
pub mod upload;

use std::{
    sync::{
        Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use reqwest::Method;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use config::{HubConfig, Service};
use models::{
    DatasetFile, DatasetSummary, DatasetTaskEdge, DatasetVersion, LegacyDataset, PackageDataset,
    TaskArchive,
};
use transport::{HttpTransport, HubRequest, HubResponse, HubTransport};

/// Independent per-response metadata bound; pagination is not a membership limit.
pub const METADATA_RESPONSE_BYTES: u64 = 64 * 1024 * 1024;
const PAGE_SIZE: usize = 1000;

/// A content-free protocol or transport failure. Response bodies are never diagnostics.
#[derive(Debug)]
pub enum HubError {
    /// Connection, timeout or bounded body-read failure.
    Transport(&'static str),
    /// Unexpected upstream response or invalid configuration.
    Protocol(&'static str),
    /// HTTP status, without any response body or private headers.
    Http(u16),
    /// Absent and inaccessible package identities are deliberately indistinguishable.
    Unavailable,
    /// Response expansion exceeded its independent byte bound.
    ResponseTooLarge,
}

impl std::fmt::Display for HubError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Transport(stage) => write!(f, "Harbor Hub transport failed: {stage}"),
            Self::Protocol(reason) => {
                write!(f, "invalid Harbor Hub response/configuration: {reason}")
            }
            Self::Http(status) => write!(f, "Harbor Hub request failed (HTTP {status})"),
            Self::Unavailable => f.write_str("Harbor Hub dataset/task not found or not accessible"),
            Self::ResponseTooLarge => f.write_str("Harbor Hub response exceeds its byte bound"),
        }
    }
}
impl std::error::Error for HubError {}

#[derive(Clone, Copy)]
enum Plane {
    Legacy,
    Packages,
}

pub(crate) struct Bearer {
    value: String,
    expires: Instant,
}

struct Call {
    method: Method,
    path: String,
    query: Vec<(String, String)>,
    body: Option<Value>,
    max_bytes: u64,
    timeout: Duration,
}

impl Call {
    fn get(path: String, query: Vec<(String, String)>) -> Self {
        Self {
            method: Method::GET,
            path,
            query,
            body: None,
            max_bytes: METADATA_RESPONSE_BYTES,
            timeout: Duration::from_secs(30),
        }
    }

    fn rpc(name: &str, body: Value) -> Self {
        Self {
            method: Method::POST,
            path: format!("rest/v1/rpc/{name}"),
            query: Vec::new(),
            body: Some(body),
            max_bytes: METADATA_RESPONSE_BYTES,
            timeout: Duration::from_secs(30),
        }
    }
}

/// One fully composed wire call, retried under [`HubClient::send_retried`].
struct Prepared {
    method: Method,
    url: url::Url,
    /// Extra service headers appended after the composed auth headers (the
    /// upload write protocol's `Prefer` values; TUS composes its own headers
    /// and does not go through `Prepared`).
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    max_bytes: u64,
    timeout: Duration,
    /// Whether 429/5xx responses retry. Reads and downloads are idempotent and
    /// retry them; the upload write plane does not — the oracle retries table
    /// writes only on transport failures and bearer expiry, so a
    /// landed-but-unacknowledged insert is never blindly replayed.
    retry_transient_status: bool,
}

/// A reusable Hub protocol client with injected HTTP and in-memory-only JWTs.
/// Intentionally not Debug: configuration can contain a personal API key.
pub struct HubClient<T = HttpTransport> {
    config: HubConfig,
    transport: T,
    bearer: Mutex<Option<Bearer>>,
    /// Draw counter for deterministic retry jitter across shared workers.
    retry_draw: AtomicU64,
    /// Test-only one-shot seam invoked between header composition and the
    /// wire send; see `send_retried`.
    #[cfg(test)]
    pre_send_hook: Mutex<Option<PreSendHook>>,
}

/// Test-only one-shot callback invoked between header composition and the
/// wire send; see `send_retried`.
#[cfg(test)]
type PreSendHook = std::sync::Arc<dyn Fn() + Send + Sync>;

/// One trial's composed request headers together with the exact bearer
/// they present (`None` when the plane presents only the publishable key).
/// See [`HubClient::headers`].
type PresentedHeaders = (Vec<(String, String)>, Option<String>);

impl HubClient<HttpTransport> {
    /// Constructs a native client using explicit service/credential configuration.
    pub fn new(config: HubConfig) -> Result<Self, HubError> {
        Ok(Self::with_transport(config, HttpTransport::new()?))
    }

    /// Constructs a native client with Harbor's defaults and environment precedence.
    pub fn from_env() -> Result<Self, HubError> {
        Self::new(HubConfig::from_env()?)
    }
}

impl<T: HubTransport> HubClient<T> {
    /// Installs an injectable wire transport; no request is issued here.
    pub fn with_transport(config: HubConfig, transport: T) -> Self {
        Self {
            config,
            transport,
            bearer: Mutex::new(None),
            retry_draw: AtomicU64::new(0),
            #[cfg(test)]
            pre_send_hook: Mutex::new(None),
        }
    }

    /// Exact legacy service URL for recorded registry provenance.
    pub fn legacy_service(&self) -> &url::Url {
        &self.config.legacy.url
    }

    /// Exact package service URL for recorded registry provenance.
    pub fn package_service(&self) -> &url::Url {
        &self.config.packages.url
    }

    /// Lists all visible legacy datasets, including pages beyond the service row cap.
    pub fn list_legacy_datasets(&self) -> Result<Vec<DatasetSummary>, HubError> {
        let rows: Vec<Value> = self.rows(
            Plane::Legacy,
            "dataset",
            vec![(
                "select".into(),
                "name,version,description,dataset_task(count)".into(),
            )],
        )?;
        rows.into_iter()
            .map(|row| {
                Ok(DatasetSummary {
                    name: text(&row, "name")?.to_owned(),
                    version: Some(text(&row, "version")?.to_owned()),
                    description: row
                        .get("description")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    task_count: row
                        .get("dataset_task")
                        .and_then(Value::as_array)
                        .and_then(|counts| counts.first())
                        .and_then(|count| count.get("count"))
                        .and_then(Value::as_u64)
                        .and_then(|count| usize::try_from(count).ok()),
                })
            })
            .collect()
    }

    /// Returns versions in upstream response order; Harbor's resolver chooses among them.
    pub fn legacy_versions(&self, name: &str) -> Result<Vec<String>, HubError> {
        let rows: Vec<Value> = self.rows(
            Plane::Legacy,
            "dataset",
            vec![
                ("select".into(), "version".into()),
                ("name".into(), format!("eq.{name}")),
            ],
        )?;
        rows.iter()
            .map(|row| text(row, "version").map(str::to_owned))
            .collect()
    }

    /// Resolves one exact legacy dataset version without fetching a task repository.
    pub fn legacy_dataset(&self, name: &str, version: &str) -> Result<LegacyDataset, HubError> {
        let value = self.json(
            Plane::Legacy,
            Call::rpc("get_dataset", json!({"p_name": name, "p_version": version})),
            false,
        )?;
        if value.is_null() {
            return Err(HubError::Unavailable);
        }
        let dataset: LegacyDataset = decode(value)?;
        if dataset.name != name || dataset.version != version {
            return Err(HubError::Protocol(
                "resolved legacy identity differs from request",
            ));
        }
        Ok(dataset)
    }

    /// Lists visible namespaced dataset packages, without resolving mutable tags.
    pub fn list_package_datasets(&self) -> Result<Vec<DatasetSummary>, HubError> {
        let rows: Vec<Value> = self.rows(
            Plane::Packages,
            "package",
            vec![
                ("select".into(), "name,org:org_id(name)".into()),
                ("type".into(), "eq.dataset".into()),
                ("order".into(), "id".into()),
            ],
        )?;
        rows.iter()
            .map(|row| {
                Ok(DatasetSummary {
                    name: format!(
                        "{}/{}",
                        text(
                            row.get("org")
                                .ok_or(HubError::Protocol("package organization missing"))?,
                            "name"
                        )?,
                        text(row, "name")?
                    ),
                    version: None,
                    description: String::new(),
                    task_count: None,
                })
            })
            .collect()
    }

    /// Resolves a namespaced dataset tag, revision or content digest and every membership edge.
    pub fn package_dataset(&self, name: &str, reference: &str) -> Result<PackageDataset, HubError> {
        let (org, short_name) = package_name(name)?;
        let reference = if reference.is_empty() {
            "latest"
        } else {
            reference
        };
        let (table, field, value, select, tagged) = if let Some(hash) =
            reference.strip_prefix("sha256:")
        {
            (
                "dataset_version",
                "content_hash",
                hash.to_owned(),
                "*,package:package_id!inner(*,org:org_id!inner(name))",
                false,
            )
        } else if reference.bytes().all(|byte| byte.is_ascii_digit()) {
            let revision = reference.trim_start_matches('0');
            (
                "dataset_version",
                "revision",
                if revision.is_empty() {
                    "0".to_owned()
                } else {
                    revision.to_owned()
                },
                "*,package:package_id!inner(*,org:org_id!inner(name))",
                false,
            )
        } else {
            (
                "dataset_version_tag",
                "tag",
                reference.to_owned(),
                "dataset_version:dataset_version_id(*),package:package_id!inner(*,org:org_id!inner(name))",
                true,
            )
        };
        let query = vec![
            ("select".into(), select.into()),
            (field.into(), format!("eq.{value}")),
            ("package.name".into(), format!("eq.{short_name}")),
            ("package.type".into(), "eq.dataset".into()),
            ("package.org.name".into(), format!("eq.{org}")),
            ("limit".into(), "1".into()),
        ];
        let value = self.json(
            Plane::Packages,
            Call::get(format!("rest/v1/{table}"), query),
            true,
        )?;
        let row = value
            .as_array()
            .and_then(|rows| rows.first())
            .ok_or(HubError::Unavailable)?;
        let version: DatasetVersion = decode(if tagged {
            row.get("dataset_version")
                .ok_or(HubError::Unavailable)?
                .clone()
        } else {
            row.clone()
        })?;
        let tasks: Vec<DatasetTaskEdge> = self.rows(Plane::Packages, "dataset_version_task", vec![
            ("select".into(), "task_version_id,task_version:task_version_id(content_hash,package:package_id(name,org:org_id(name)))".into()),
            ("dataset_version_id".into(), format!("eq.{}", version.id)), ("order".into(), "task_version_id".into()),
        ])?;
        let files: Vec<DatasetFile> = self.rows(
            Plane::Packages,
            "dataset_version_file",
            vec![
                ("select".into(), "path,storage_path,content_hash".into()),
                ("dataset_version_id".into(), format!("eq.{}", version.id)),
                ("order".into(), "path".into()),
            ],
        )?;
        Ok(PackageDataset {
            name: name.to_owned(),
            version,
            tasks,
            files,
        })
    }

    /// Resolves one exact task digest or authored ref to its storage object.
    pub fn task_archive(&self, name: &str, reference: &str) -> Result<TaskArchive, HubError> {
        let (org, short_name) = package_name(name)?;
        let value = self.json(Plane::Packages, Call::rpc("resolve_task_version", json!({"p_org": org, "p_name": short_name, "p_ref": if reference.is_empty() { "latest" } else { reference }})), true)?;
        if value.is_null() {
            return Err(HubError::Unavailable);
        }
        decode(value)
    }

    /// Downloads one bucket-relative package archive or dataset-level file.
    /// The bounded retry policy matches `Self::json`: a GET with a bounded
    /// body read is safely idempotent, so one transient failure must not abort
    /// a many-package prefetch. The caller owns its expected digest, extraction
    /// and cache publication.
    pub fn download(&self, storage_path: &str, max_bytes: u64) -> Result<Vec<u8>, HubError> {
        if storage_path
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
            || storage_path.contains('\\')
        {
            return Err(HubError::Protocol("unsafe package storage path"));
        }
        let mut url = self
            .config
            .packages
            .url
            .join("storage/v1/object/authenticated/packages/")
            .map_err(|_| HubError::Protocol("storage service URL"))?;
        url.path_segments_mut()
            .map_err(|_| HubError::Protocol("storage URL cannot hold a path"))?
            .pop_if_empty()
            .extend(storage_path.split('/'));
        let response = self.send_retried(
            Plane::Packages,
            &Prepared {
                method: Method::GET,
                headers: Vec::new(),
                url,
                body: Vec::new(),
                max_bytes,
                timeout: Duration::from_secs(120),
                retry_transient_status: true,
            },
            3,
        )?;
        success(&response)?;
        Ok(response.body)
    }

    fn service(&self, plane: Plane) -> &Service {
        match plane {
            Plane::Legacy => &self.config.legacy,
            Plane::Packages => &self.config.packages,
        }
    }

    /// Locks the bearer cache, recovering from poison: a panicked token refresh
    /// leaves a cached token that remains safe to read or replace.
    pub(crate) fn bearer_lock(&self) -> MutexGuard<'_, Option<Bearer>> {
        self.bearer.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Invalidates the cached bearer only when the cache still holds the exact
    /// token the rejected request presented. A delayed rejection of token T0,
    /// interleaved with another request's refresh, must not clear the fresher
    /// T1 that refresh installed; the single-flight exchange re-runs on the
    /// retry only when the rejected token is still the cached one.
    fn invalidate_bearer(&self, presented: Option<&str>) {
        let mut bearer = self.bearer_lock();
        if let (Some(presented), Some(cached)) = (presented, bearer.as_ref())
            && cached.value == presented
        {
            *bearer = None;
        }
    }

    /// Drops the cached bearer unconditionally — the `reset_client()` analogue
    /// the oracle's upload retry loops run between trials.
    pub(crate) fn clear_bearer(&self) {
        *self.bearer_lock() = None;
    }

    /// Composes one trial's headers and returns them with the exact bearer
    /// they present (`None` when the plane presents only the publishable
    /// key). `token()` chooses the bearer while holding the bearer lock, so
    /// the value returned here is the one embedded in `Authorization`:
    /// compare-and-clear on an auth-expired rejection must name this
    /// presented token, never a fresher one a concurrent refresh installed
    /// between header composition and the wire send.
    fn headers(&self, plane: Plane) -> Result<PresentedHeaders, HubError> {
        let service = self.service(plane);
        let bearer = if matches!(plane, Plane::Packages) {
            self.token()?
        } else {
            None
        };
        let headers = vec![
            ("apikey".into(), service.publishable_key.clone()),
            (
                "Authorization".into(),
                format!(
                    "Bearer {}",
                    bearer.as_deref().unwrap_or(&service.publishable_key)
                ),
            ),
            ("Content-Type".into(), "application/json".into()),
        ];
        Ok((headers, bearer))
    }

    /// Bounded retry delay: exponential base, a server Retry-After floor and a
    /// small deterministic spread so shared parallel workers do not retry in
    /// lockstep. The draw counter keeps injected-delay tests deterministic.
    fn retry_backoff(&self, attempt: u32, retry_after: Option<Duration>) -> Duration {
        let draw = self.retry_draw.fetch_add(1, Ordering::Relaxed);
        let jitter = Duration::from_millis((draw % 8) * 31);
        Duration::from_millis(500 << attempt).max(retry_after.unwrap_or(Duration::ZERO)) + jitter
    }

    /// Sends one request under Harbor's bounded retry policy: expired-bearer
    /// refresh (PGRST301/302/303), 429/5xx and transport retries, a Retry-After
    /// floor and deterministic jitter. Headers are recomputed per trial so a
    /// refreshed bearer reaches the retry. Only idempotent calls may retry
    /// transient statuses: the upload write plane passes `trials > 1` with
    /// `retry_transient_status` disabled, so a write retries only bearer expiry
    /// and transport failures.
    fn send_retried(
        &self,
        plane: Plane,
        prepared: &Prepared,
        trials: u32,
    ) -> Result<HubResponse, HubError> {
        for attempt in 0..trials {
            // The bearer this trial presents, captured atomically with
            // header composition for compare-and-clear invalidation: a
            // delayed rejection must name its own token, never a fresher one
            // a concurrent refresh installed after composition.
            let (mut headers, presented_bearer) = self.headers(plane)?;
            headers.extend(prepared.headers.iter().cloned());
            #[cfg(test)]
            {
                // One-shot seam for the pre-send race test: a refresh
                // interleaved here must never be cleared by this request's
                // delayed rejection.
                let hook = self
                    .pre_send_hook
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take();
                if let Some(hook) = hook {
                    hook();
                }
            }
            let result = self.transport.send(HubRequest {
                method: prepared.method.clone(),
                url: prepared.url.clone(),
                headers,
                body: prepared.body.clone(),
                max_bytes: prepared.max_bytes,
                timeout: prepared.timeout,
            });
            match result {
                Ok(response) => {
                    let auth_expired = response.status >= 400
                        && serde_json::from_slice::<Value>(&response.body)
                            .ok()
                            .and_then(|value| {
                                value.get("code").and_then(Value::as_str).map(str::to_owned)
                            })
                            .is_some_and(|code| {
                                matches!(code.as_str(), "PGRST301" | "PGRST302" | "PGRST303")
                            });
                    let transient_status = prepared.retry_transient_status
                        && matches!(response.status, 429 | 500 | 502 | 503 | 504);
                    if (auth_expired || transient_status) && attempt + 1 < trials {
                        let delay = self.retry_backoff(attempt, response.retry_after);
                        // Throttling must be visible to an operator as it happens.
                        tracing::info!(
                            method = %prepared.method,
                            path = %prepared.url.path(),
                            attempt = attempt + 1,
                            max_attempts = trials,
                            status = response.status,
                            reason = if auth_expired {
                                "bearer expired"
                            } else {
                                "retryable status"
                            },
                            retry_after_ms = response.retry_after.map(|d| d.as_millis()),
                            backoff_ms = delay.as_millis(),
                            "hub request retrying"
                        );
                        if auth_expired {
                            self.invalidate_bearer(presented_bearer.as_deref());
                        }
                        self.transport.retry_delay(delay);
                        continue;
                    }
                    return Ok(response);
                }
                Err(HubError::Transport(stage)) if attempt + 1 < trials => {
                    let delay = self.retry_backoff(attempt, None);
                    tracing::info!(
                        method = %prepared.method,
                        path = %prepared.url.path(),
                        attempt = attempt + 1,
                        max_attempts = trials,
                        reason = stage,
                        backoff_ms = delay.as_millis(),
                        "hub request retrying"
                    );
                    self.transport.retry_delay(delay);
                }
                Err(error) => return Err(error),
            }
        }
        Err(HubError::Protocol("retry state exhausted"))
    }

    fn json(&self, plane: Plane, call: Call, retry: bool) -> Result<Value, HubError> {
        let trials = if retry { 3 } else { 1 };
        let mut url = self
            .service(plane)
            .url
            .join(&call.path)
            .map_err(|_| HubError::Protocol("service request path"))?;
        if !call.query.is_empty() {
            url.query_pairs_mut().extend_pairs(
                call.query
                    .iter()
                    .map(|(name, value)| (name.as_str(), value.as_str())),
            );
        }
        let body = call
            .body
            .as_ref()
            .map(serde_json::to_vec)
            .transpose()
            .map_err(|_| HubError::Protocol("request JSON"))?
            .unwrap_or_default();
        let response = self.send_retried(
            plane,
            &Prepared {
                method: call.method,
                headers: Vec::new(),
                url,
                body,
                max_bytes: call.max_bytes,
                timeout: call.timeout,
                retry_transient_status: true,
            },
            trials,
        )?;
        success(&response)?;
        serde_json::from_slice(&response.body).map_err(|_| HubError::Protocol("response JSON"))
    }

    fn rows<R: DeserializeOwned>(
        &self,
        plane: Plane,
        table: &str,
        query: Vec<(String, String)>,
    ) -> Result<Vec<R>, HubError> {
        // Package discovery joins visibility-filtered organizations; smaller pages
        // avoid public-service statement timeouts without limiting membership.
        let page_size = if table == "package" { 100 } else { PAGE_SIZE };
        let mut rows = Vec::new();
        let mut start = 0_usize;
        loop {
            let mut query = query.clone();
            query.extend([
                ("offset".into(), start.to_string()),
                ("limit".into(), page_size.to_string()),
            ]);
            let page: Vec<R> = decode(self.json(
                plane,
                Call::get(format!("rest/v1/{table}"), query),
                matches!(plane, Plane::Packages),
            )?)?;
            let count = page.len();
            rows.extend(page);
            if count < page_size {
                return Ok(rows);
            }
            start = start
                .checked_add(page_size)
                .ok_or(HubError::Protocol("pagination offset overflow"))?;
        }
    }
}

fn text<'a>(value: &'a Value, field: &str) -> Result<&'a str, HubError> {
    value
        .get(field)
        .and_then(Value::as_str)
        .ok_or(HubError::Protocol("missing identity field"))
}

fn package_name(value: &str) -> Result<(&str, &str), HubError> {
    let (org, name) = value
        .split_once('/')
        .filter(|(org, name)| !org.is_empty() && !name.is_empty() && !name.contains('/'))
        .ok_or(HubError::Protocol("package reference must be org/name"))?;
    Ok((org, name))
}

fn decode<R: DeserializeOwned>(value: Value) -> Result<R, HubError> {
    serde_json::from_value(value).map_err(|_| HubError::Protocol("response shape"))
}

fn success(response: &HubResponse) -> Result<(), HubError> {
    match response.status {
        200..=299 => Ok(()),
        _ => Err(failure(response)),
    }
}

/// The error a non-2xx response maps to.
fn failure(response: &HubResponse) -> HubError {
    match response.status {
        404 => HubError::Unavailable,
        status => HubError::Http(status),
    }
}

#[cfg(test)]
mod tests {
    /// Bounded package prefetch shares one client across scoped threads; the
    /// blocking transport holds only Send+Sync reqwest clients.
    #[test]
    fn hub_client_over_http_transport_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<super::HubClient<super::HttpTransport>>();
    }

    /// A refresh that lands between header composition and the wire send must
    /// not be cleared by the delayed rejection of the token the request
    /// already presented: thread A composes headers presenting jwt-1 and
    /// parks at the pre-send seam while the main thread's refresh replaces
    /// the cache with jwt-2; A's auth-expired rejection must then leave jwt-2
    /// cached, and A's retry must reuse it without a third key exchange.
    #[test]
    fn a_pre_send_refresh_is_not_cleared_by_the_delayed_rejection() {
        use std::{
            sync::{
                Arc, Barrier, Mutex,
                atomic::{AtomicBool, Ordering},
            },
            time::Duration,
        };

        use serde_json::json;

        use super::{
            HubClient, HubError,
            config::HubConfig,
            transport::{HubRequest, HubResponse, HubTransport},
        };

        struct RaceFake {
            exchanges: Mutex<usize>,
            presented: Mutex<Vec<String>>,
            reject_stale: AtomicBool,
        }
        impl HubTransport for &RaceFake {
            fn send(&self, request: HubRequest) -> Result<HubResponse, HubError> {
                if request
                    .url
                    .path()
                    .ends_with("/functions/v1/api-key-exchange")
                {
                    let mut exchanges = self.exchanges.lock().unwrap();
                    *exchanges += 1;
                    return Ok(HubResponse {
                        status: 200,
                        body: serde_json::to_vec(&json!({
                            "access_token": format!("jwt-{}", *exchanges),
                            "expires_in": 3600,
                        }))
                        .unwrap(),
                        retry_after: None,
                        location: None,
                        upload_offset: None,
                    });
                }
                let presented = request
                    .headers
                    .iter()
                    .find(|(name, _)| name == "Authorization")
                    .map(|(_, value)| value.clone())
                    .unwrap_or_default();
                self.presented.lock().unwrap().push(presented.clone());
                if presented == "Bearer jwt-1" && self.reject_stale.load(Ordering::SeqCst) {
                    return Ok(HubResponse {
                        status: 401,
                        body: serde_json::to_vec(&json!({"code":"PGRST303"})).unwrap(),
                        retry_after: None,
                        location: None,
                        upload_offset: None,
                    });
                }
                Ok(HubResponse {
                    status: 200,
                    body: b"archive-bytes".to_vec(),
                    retry_after: None,
                    location: None,
                    upload_offset: None,
                })
            }
            fn retry_delay(&self, _: Duration) {}
        }

        let fake = RaceFake {
            exchanges: Mutex::new(0),
            presented: Mutex::new(Vec::new()),
            reject_stale: AtomicBool::new(false),
        };
        let mut config = HubConfig::anonymous().unwrap();
        config.api_key = Some("synthetic-personal-key".into());
        let client = HubClient::with_transport(config, &fake);
        // Prime the bearer cache: jwt-1 is exchanged and one request succeeds.
        assert_eq!(
            client.download("org/task/hash/dist.tar.gz", 64).unwrap(),
            b"archive-bytes"
        );
        fake.reject_stale.store(true, Ordering::SeqCst);
        let arrived = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        *client.pre_send_hook.lock().unwrap() = Some({
            let arrived = Arc::clone(&arrived);
            let release = Arc::clone(&release);
            Arc::new(move || {
                arrived.wait();
                release.wait();
            })
        });
        std::thread::scope(|scope| {
            let delayed = scope.spawn(|| client.download("org/task/hash/dist.tar.gz", 64));
            // Thread A has composed headers presenting jwt-1 and is parked at
            // the pre-send seam; a concurrent refresh replaces the cached
            // bearer with jwt-2 before A's request goes out.
            arrived.wait();
            client.invalidate_bearer(Some("jwt-1"));
            assert_eq!(client.token().unwrap().as_deref(), Some("jwt-2"));
            release.wait();
            assert_eq!(delayed.join().unwrap().unwrap(), b"archive-bytes");
        });
        assert_eq!(
            *fake.exchanges.lock().unwrap(),
            2,
            "the delayed rejection of the presented jwt-1 must not clear the \
             pre-send jwt-2 refresh: no third exchange ran"
        );
        assert_eq!(
            fake.presented.lock().unwrap().as_slice(),
            [
                "Bearer jwt-1".to_owned(),
                "Bearer jwt-1".to_owned(),
                "Bearer jwt-2".to_owned(),
            ]
        );
    }
}
