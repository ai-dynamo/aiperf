// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The opt-in validating admission webhook for AIPerfJob/AIPerfSweep.
//!
//! The port of the Python AIPerf operator's admission module (the validator protocol and
//! native-call wiring) plus the kopf-facing half of
//! the Python AIPerf operator's admission handler and the `kopf.WebhookServer`
//! HTTP contract itself.
//!
//! # The external contract
//!
//! The Helm chart's `clientConfig.service.path` points at `/aiperfjob` and
//! `/aiperfsweep`; kopf passes the URL suffix as the handler-id hint and its
//! registry selects handlers by EXACT id match, so [`WEBHOOK_HANDLER_ID_AIPERFJOB`]
//! / [`WEBHOOK_HANDLER_ID_AIPERFSWEEP`] are part of the chart contract. A
//! request that selects no handler (an unknown path suffix, or a resource the
//! selected handler does not serve) is an HTTP error (404 / 400), never an
//! `allowed: true` admission: a misrouted chart path must not silently disable
//! validation.
//!
//! # The failure policy decides an infrastructure failure
//!
//! The validator's `Rejected` outcome is always `allowed: false` (status code
//! 422, message = the bounded, value-free summary). An infrastructure failure
//! — a validator timeout, a crash, or an out-of-contract answer — is resolved
//! by the configured [`AdmissionFailurePolicy`]:
//!
//! - `Ignore` (the chart default) answers `allowed: true`, so the apiserver
//!   admits the object as if the webhook were absent and the create handler
//!   stays the authoritative gate.
//! - `Fail` answers `allowed: false` with a fixed, value-free denial message,
//!   so the apiserver's `failurePolicy: Fail` semantics actually reject the
//!   object on a webhook-side error instead of being silently bypassed by an
//!   `allowed: true` pass-through.
//!
//! A terminating CR (one carrying `deletionTimestamp`) skips validation
//! entirely so the finalizer-removal patch can never be blocked.
//! The create handler remains authoritative in every case: an `Ignore`d
//! pass-through only defers the same rejection to reconcile, and a `Fail`ed
//! denial never approves something the create handler would reject.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::rc::Rc;
use std::time::Duration;

use crate::operator::config::{AdmissionFailurePolicy, AdmissionSettings};
use crate::operator::engine::clock::EngineClock;
use crate::operator::engine::namespace_claim::NamespaceOwnershipStatus;
use bytes::Bytes;
use http_body_util::BodyExt as _;
use hyper::header::HeaderValue;
use hyper::{Method, Request, StatusCode};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use tracing::{error, warn};

use crate::operator::http::job_validator::{JobValidationError, validate_admitted_job};
use crate::operator::http::probe::{AcceptRetry, full_response};
use crate::operator::http::sweep_validator::{SweepValidationError, validate_admitted_sweep};

/// The namespace-claim gate admission consults per request. Unlike the
/// engine's synchronous `when=` gate it may await one point Lease read, so the
/// first object in a namespace the claim cache has not resolved yet is not
/// answered as an ownership outage.
pub type NamespaceOwnershipGate =
    Rc<dyn Fn(&str) -> Pin<Box<dyn Future<Output = NamespaceOwnershipStatus>>>>;

/// The handler id the chart's `/aiperfjob` path selects.
///
/// Part of the webhook's external contract
/// (the operator Helm chart's admission webhook template); the id
/// must equal the path suffix or validation is silently disabled.
pub const WEBHOOK_HANDLER_ID_AIPERFJOB: &str = "aiperfjob";
/// The handler id the chart's `/aiperfsweep` path selects.
pub const WEBHOOK_HANDLER_ID_AIPERFSWEEP: &str = "aiperfsweep";

/// The HTTP status kopf uses for a denied AdmissionReview (`_DENIED_ADMISSION_CODE`).
const DENIED_ADMISSION_CODE: u16 = 422;

/// The webhook request body bound.
///
/// An AdmissionReview for an UPDATE carries both `object` and `oldObject`, each
/// up to the apiserver's per-object request limit (3 MiB by default), plus the
/// review envelope, `userInfo` and managed-field overhead. The bound is two
/// maximum custom-resource payloads plus that overhead, not aiohttp's 1 MiB
/// `client_max_size`: the smaller cap rejected valid near-inline creates and
/// updates, and a terminating object's finalizer-removal update, before the
/// deletion exemption could run — which under `failurePolicy: Fail` deadlocks
/// deletion. The bound is still enforced while streaming.
const MAX_REQUEST_BODY_BYTES: usize = 8 * 1024 * 1024;

/// The independent bound on concurrently running validator children.
///
/// The webhook accepts unauthenticated connections from any source, so the
/// connection bound alone (128) would let direct callers start 128 validator
/// processes that each reserve a gigabyte-scale arena. Validation work has its
/// own small budget: a review queues (FIFO) for a permit within its own
/// validation deadline, and only a review whose deadline elapses before a
/// permit frees is an infrastructure failure resolved by the configured
/// failure policy (`Ignore` admits, `Fail` denies with the fixed summary) —
/// never an unbounded fan-out of children, and never a policy outcome merely
/// because a ninth legitimate review arrived during a short burst.
const MAX_CONCURRENT_VALIDATIONS: usize = 8;

/// The process-wide validation work permits.
static VALIDATION_WORK: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(MAX_CONCURRENT_VALIDATIONS);

/// The in-flight connection bound: one semaphore permit per accepted
/// connection, so a stalled-peer flood queues in the kernel backlog instead
/// of retaining unbounded tasks and descriptors — the chart permits webhook
/// ingress from any source (`networkpolicy.yaml`'s admission rule carries
/// no `from:`).
const MAX_CONCURRENT_CONNECTIONS: usize = 128;

/// The per-connection lifetime bound, covering the TLS handshake, the
/// request head, the bounded body read, and the handler: a peer that
/// connects and stalls cannot retain a task and descriptor past it. Set
/// comfortably above the chart's apiserver `timeoutSeconds` (10; Kubernetes
/// hard-caps it at 30) so a legitimate review never trips it.
const CONNECTION_DEADLINE_NS: i64 = 30_000_000_000;

/// The kinds the webhook can validate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AdmittedKind {
    /// An AIPerfJob.
    AIPerfJob,
    /// An AIPerfSweep.
    AIPerfSweep,
}

impl AdmittedKind {
    /// The CR kind spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AIPerfJob => "AIPerfJob",
            Self::AIPerfSweep => "AIPerfSweep",
        }
    }
}

impl std::fmt::Display for AdmittedKind {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The outcome of one pure-validation native call.
///
/// `summary` is the bounded, value-free `path: code[: message]` digest built by
/// `summarize_kube_config_rejection_diagnostics` — exactly the AdmissionReview
/// denial message; nothing else from the native role's response ever reaches
/// the caller. An allowed result has no summary; a denied result requires
/// one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ValidationResult {
    /// Whether the admitted object passed validation.
    pub allowed: bool,
    /// The denial digest; empty iff `allowed`.
    pub summary: String,
}

impl ValidationResult {
    /// An allowed outcome.
    #[must_use]
    pub fn allowed() -> Self {
        Self {
            allowed: true,
            summary: String::new(),
        }
    }

    /// A denied outcome. `summary` must be non-empty (the Python
    /// `__post_init__` invariant).
    #[must_use]
    pub fn denied(summary: String) -> Self {
        debug_assert!(
            !summary.is_empty(),
            "a denied ValidationResult must have a summary"
        );
        Self {
            allowed: false,
            summary,
        }
    }
}

/// A validator's infrastructure failure (the role could not start, timed
/// out, or answered out of contract). Callers resolve it through the
/// configured [`AdmissionFailurePolicy`]: `Ignore` admits, `Fail` denies.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct AdmissionInfraError(pub String);

/// The narrow seam between the webhook handlers and pure validation.
///
/// Implementations must never fail for an ordinary allow/deny outcome — only
/// for a genuine infrastructure failure that the caller resolves through the
/// configured [`AdmissionFailurePolicy`].
pub trait AdmissionValidator {
    /// Validate one admitted resource within `timeout_seconds`.
    fn validate<'a>(
        &'a self,
        kind: AdmittedKind,
        body: &'a Value,
        timeout_seconds: f64,
    ) -> Pin<Box<dyn Future<Output = Result<ValidationResult, AdmissionInfraError>> + 'a>>;
}

/// The production validator: dispatch to the native `--kube-validate-job` /
/// `--kube-validate-sweep` roles.
pub struct NativeRoleValidator {
    clock: EngineClock,
    binary: Option<std::path::PathBuf>,
}

impl NativeRoleValidator {
    /// A validator over the installed native binary (or `binary` when the
    /// caller resolves one explicitly).
    #[must_use]
    pub fn new(clock: EngineClock, binary: Option<&Path>) -> Self {
        Self {
            clock,
            binary: binary.map(Path::to_path_buf),
        }
    }
}

impl AdmissionValidator for NativeRoleValidator {
    fn validate<'a>(
        &'a self,
        kind: AdmittedKind,
        body: &'a Value,
        timeout_seconds: f64,
    ) -> Pin<Box<dyn Future<Output = Result<ValidationResult, AdmissionInfraError>> + 'a>> {
        Box::pin(validate_via_native_role(
            kind,
            body,
            timeout_seconds,
            &self.clock,
            self.binary.as_deref(),
        ))
    }
}

/// Invoke the pure-validation native role for one admitted resource.
///
/// A rejection maps to `ValidationResult(allowed: false, summary)`; a genuine
/// infrastructure failure (protocol/transport, including a timeout)
/// propagates so the caller resolves it through the configured
/// [`AdmissionFailurePolicy`] instead of assuming `failurePolicy: Ignore`.
pub async fn validate_via_native_role(
    kind: AdmittedKind,
    body: &Value,
    timeout_seconds: f64,
    clock: &EngineClock,
    binary: Option<&Path>,
) -> Result<ValidationResult, AdmissionInfraError> {
    match kind {
        AdmittedKind::AIPerfJob => {
            match validate_admitted_job(body, clock, binary, timeout_seconds).await {
                Ok(()) => Ok(ValidationResult::allowed()),
                Err(JobValidationError::Rejected { summary, .. }) => {
                    Ok(ValidationResult::denied(summary))
                }
                Err(JobValidationError::Protocol(error) | JobValidationError::Transport(error)) => {
                    Err(AdmissionInfraError(error))
                }
            }
        }
        AdmittedKind::AIPerfSweep => {
            match validate_admitted_sweep(body, clock, binary, timeout_seconds).await {
                Ok(()) => Ok(ValidationResult::allowed()),
                Err(SweepValidationError::Rejected { summary, .. }) => {
                    Ok(ValidationResult::denied(summary))
                }
                Err(
                    SweepValidationError::Protocol(error) | SweepValidationError::Transport(error),
                ) => Err(AdmissionInfraError(error)),
            }
        }
    }
}

/// True when the admitted object carries a deletion timestamp.
///
/// The exemption is intentionally broad: every review whose object carries a
/// deletion timestamp skips spec validation. Terminating objects still
/// receive UPDATEs — the finalizer-removal patch, `spec.cancel` control
/// writes, metadata bookkeeping — and none of them may be blocked by the
/// webhook; denying the finalizer patch deadlocks deletion.
fn is_deleting(body: &Value) -> bool {
    body.get("metadata")
        .and_then(Value::as_object)
        .is_some_and(|metadata| {
            metadata
                .get("deletionTimestamp")
                .is_some_and(|value| !value.is_null())
        })
}

/// The response payload for one review: kopf's `build_response` shape.
fn review_response(request: &Value, allowed: bool, summary: Option<&str>) -> Value {
    let mut response = json!({
        "uid": request
            .get("request")
            .and_then(|request| request.get("uid"))
            .and_then(Value::as_str)
            .unwrap_or(""),
        "allowed": allowed,
    });
    if let Some(summary) = summary {
        response["status"] = json!({
            "message": summary,
            "code": DENIED_ADMISSION_CODE,
        });
    }
    json!({
        "apiVersion": request
            .get("apiVersion")
            .and_then(Value::as_str)
            .unwrap_or("admission.k8s.io/v1"),
        "kind": request.get("kind").and_then(Value::as_str).unwrap_or("AdmissionReview"),
        "response": response,
    })
}

/// The fixed, value-free denial summary for a `Fail`-resolved infrastructure
/// failure.
///
/// The message is operator-authored and bounded — never the validator's own
/// error text, which may carry tenant-authored or environment content.
const FAIL_SUMMARY: &str = "admission webhook unavailable";

/// Run one bounded validation; `None` admits, `Some(summary)` denies with the
/// digest.
///
/// The port of the Python `_run_bounded_validation`, except that a validator
/// infrastructure failure (a timeout, a crash, or an out-of-contract answer)
/// is resolved through [`AdmissionFailurePolicy`] instead of always failing
/// open: `Ignore` logs and admits (the create handler stays authoritative),
/// while `Fail` denies with the fixed [`FAIL_SUMMARY`]
/// so the apiserver's `failurePolicy: Fail` is actually honored. The create
/// handler remains the authoritative gate either way.
async fn run_bounded_validation(
    kind: AdmittedKind,
    body: &Value,
    validator: &Rc<dyn AdmissionValidator>,
    timeout_seconds: f64,
    policy: AdmissionFailurePolicy,
    clock: &EngineClock,
) -> Option<String> {
    if is_deleting(body) {
        return None;
    }
    // One deadline bounds both the wait for a work permit and the validation
    // itself, so queueing never extends a review past its own timeout. The
    // permit is held for the whole validation, so the number of validator
    // children never exceeds the work budget whatever the connection count is.
    let inner = clock.inner();
    let budget_ns = crate::operator::http::progress_models::seconds_to_ns(timeout_seconds);
    let deadline_ns = clock.now_ns().saturating_add(budget_ns);
    // The static semaphore is never closed, so `Ok(Err(_))` cannot occur; it
    // is still resolved through the policy rather than asserted.
    let Ok(Ok(_permit)) =
        aiperf_core::clock::timeout_at(&inner, deadline_ns, VALIDATION_WORK.acquire()).await
    else {
        return resolve_infra_failure(
            policy,
            format!(
                "admission validation capacity for {kind} stayed exhausted for {timeout_seconds}s"
            ),
        );
    };
    let result = aiperf_core::clock::timeout_at(
        &inner,
        deadline_ns,
        validator.validate(kind, body, timeout_seconds),
    )
    .await;
    match result {
        Err(_) => resolve_infra_failure(
            policy,
            format!("admission validation for {kind} timed out after {timeout_seconds}s"),
        ),
        Ok(Err(error)) => {
            // logger.exception(...) in Python: the message plus the failure.
            resolve_infra_failure(
                policy,
                format!("admission validation for {kind} failed: {error}"),
            )
        }
        Ok(Ok(result)) if result.allowed => None,
        Ok(Ok(result)) => Some(result.summary),
    }
}

/// Resolve one validator infrastructure failure through the configured policy.
///
/// `Ignore` logs and admits (`None`); `Fail` logs and denies with the fixed,
/// value-free [`FAIL_SUMMARY`]. The failure detail is
/// logged for the operator only and never reaches the AdmissionReview.
fn resolve_infra_failure(policy: AdmissionFailurePolicy, detail: String) -> Option<String> {
    match policy {
        AdmissionFailurePolicy::Ignore => {
            warn!(
                "{detail}; admitting (failurePolicy: Ignore; the create handler remains \
                 authoritative)"
            );
            None
        }
        AdmissionFailurePolicy::Fail => {
            warn!(
                "{detail}; denying (failurePolicy: Fail; the create handler remains \
                 authoritative)"
            );
            Some(FAIL_SUMMARY.to_owned())
        }
    }
}

/// The webhook's per-request outcome.
enum WebhookOutcome {
    /// The AdmissionReview response body (always 200).
    Review(Value),
    /// An HTTP-level rejection: malformed requests are answered directly,
    /// kopf's "the webhook request was done improperly" channel.
    Http(u16, String),
}

/// The GVKs that carry validating handlers — kopf's `insights.webhook_resources`,
/// the set of resources with registered webhook handlers. `find_resource`
/// rejects anything else with `UnknownResourceError` (HTTP 404) before any
/// request-content check runs.
const WEBHOOK_RESOURCES: &[&str] = &[
    aiperf_core::kubernetes_contracts::vocabulary::cr::JOB_PLURAL,
    aiperf_core::kubernetes_contracts::vocabulary::cr::SWEEP_PLURAL,
];

/// Handle one webhook POST: parse the AdmissionReview, select the handler by
/// exact id, and answer the review response.
///
/// The port of kopf's `WebhookServer._serve` + `serve_admission_request` +
/// `build_response`, restricted to the operator's two validating handlers,
/// preserving its decision order:
///
/// - unparseable JSON is a 400;
/// - an invalid version/kind envelope is a 400 before resource selection;
/// - within a valid envelope, a missing/non-object `request` or a missing
///   `resource` is the uncaught `KeyError` path — a 500;
/// - a `resource` that no registered webhook handler serves is kopf's
///   `UnknownResourceError` — a 404, NOT an empty-outcome admission;
/// - missing `userInfo` / missing `object`+`oldObject` is a 400;
/// - an id or resource that selects no handler is an HTTP error (404 for an
///   unknown path suffix, 400 for a resource the handler does not serve), never
///   an `allowed: true` admission;
/// - a review that is not an `admission.k8s.io/v1` AdmissionReview with a
///   non-empty `request.uid` is a 400;
/// - a denial is `allowed: false` with `status {message: summary, code: 422}`.
async fn handle_webhook_request(
    suffix: &str,
    body_bytes: &[u8],
    validator: &Rc<dyn AdmissionValidator>,
    owns_namespace: &NamespaceOwnershipGate,
    timeout_seconds: f64,
    policy: AdmissionFailurePolicy,
    clock: &EngineClock,
) -> WebhookOutcome {
    if body_bytes.len() > MAX_REQUEST_BODY_BYTES {
        return WebhookOutcome::Http(
            StatusCode::PAYLOAD_TOO_LARGE.as_u16(),
            "request body too large".to_owned(),
        );
    }
    let request: Value = match serde_json::from_slice(body_bytes) {
        Ok(request) => request,
        Err(error) => {
            return WebhookOutcome::Http(StatusCode::BAD_REQUEST.as_u16(), error.to_string());
        }
    };
    // The envelope must be an admission.k8s.io/v1 AdmissionReview. The review
    // response echoes this version and kind, and the apiserver only sends v1 to a
    // webhook that declares `admissionReviewVersions: [v1]`, so anything else is
    // a malformed or misdirected request, not a review to answer.
    if request.get("apiVersion").and_then(Value::as_str) != Some("admission.k8s.io/v1")
        || request.get("kind").and_then(Value::as_str) != Some("AdmissionReview")
    {
        return WebhookOutcome::Http(
            StatusCode::BAD_REQUEST.as_u16(),
            "request is not an admission.k8s.io/v1 AdmissionReview".to_owned(),
        );
    }
    // find_resource's `request['request']['resource']` KeyError: uncaught by
    // kopf's `_serve`, so aiohttp answers 500.
    let Some(review_request) = request.get("request").and_then(Value::as_object) else {
        return WebhookOutcome::Http(
            StatusCode::INTERNAL_SERVER_ERROR.as_u16(),
            "Internal Server Error".to_owned(),
        );
    };
    let Some(resource) = review_request.get("resource").and_then(Value::as_object) else {
        return WebhookOutcome::Http(
            StatusCode::INTERNAL_SERVER_ERROR.as_u16(),
            "Internal Server Error".to_owned(),
        );
    };
    // AdmissionReview's GroupVersionResource spells the plural `resource`,
    // not `plural` (kopf: `plural = request_resource['resource']`).
    let (Some(group), Some(version), Some(plural)) = (
        resource.get("group").and_then(Value::as_str),
        resource.get("version").and_then(Value::as_str),
        resource.get("resource").and_then(Value::as_str),
    ) else {
        return WebhookOutcome::Http(
            StatusCode::INTERNAL_SERVER_ERROR.as_u16(),
            "Internal Server Error".to_owned(),
        );
    };
    let known_resource = group == aiperf_core::kubernetes_contracts::vocabulary::cr::GROUP
        && version == aiperf_core::kubernetes_contracts::vocabulary::cr::VERSION
        && WEBHOOK_RESOURCES.contains(&plural);
    if !known_resource {
        return WebhookOutcome::Http(
            StatusCode::NOT_FOUND.as_u16(),
            format!("The specified resource has no handlers: {resource:?}"),
        );
    }
    // serve_admission_request's MissingDataError cases (WebhookError → 400).
    if review_request.get("userInfo").is_none() {
        return WebhookOutcome::Http(
            StatusCode::BAD_REQUEST.as_u16(),
            "User info is missing from the admission request.".to_owned(),
        );
    }
    // The apiserver correlates the response by `request.uid`; a review without
    // one cannot be answered.
    if review_request
        .get("uid")
        .and_then(Value::as_str)
        .is_none_or(str::is_empty)
    {
        return WebhookOutcome::Http(
            StatusCode::BAD_REQUEST.as_u16(),
            "AdmissionReview request.uid is missing".to_owned(),
        );
    }
    let raw_body = review_request
        .get("object")
        .filter(|value| !value.is_null())
        .or_else(|| {
            review_request
                .get("oldObject")
                .filter(|value| !value.is_null())
        });
    let Some(raw_body) = raw_body else {
        return WebhookOutcome::Http(
            StatusCode::BAD_REQUEST.as_u16(),
            "Either old or new object is missing from the admission request.".to_owned(),
        );
    };

    // Handler selection: exact id match plus the resource selector
    // (group/version/resource) plus the `owns_namespace` gate — kopf's
    // `WebhooksRegistry.iter_handlers`. No match means an empty outcome set,
    // which admits.
    let kind = match suffix {
        WEBHOOK_HANDLER_ID_AIPERFJOB => Some(AdmittedKind::AIPerfJob),
        WEBHOOK_HANDLER_ID_AIPERFSWEEP => Some(AdmittedKind::AIPerfSweep),
        _ => None,
    };
    // A path that selects no handler is a routing error, not an admission:
    // answering `allowed: true` would silently disable validation for a
    // misconfigured chart route.
    let Some(kind) = kind else {
        return WebhookOutcome::Http(
            StatusCode::NOT_FOUND.as_u16(),
            format!("no admission handler for path suffix {suffix:?}"),
        );
    };
    let matches_resource = plural
        == match kind {
            AdmittedKind::AIPerfJob => {
                aiperf_core::kubernetes_contracts::vocabulary::cr::JOB_PLURAL
            }
            AdmittedKind::AIPerfSweep => {
                aiperf_core::kubernetes_contracts::vocabulary::cr::SWEEP_PLURAL
            }
        };
    if !matches_resource {
        return WebhookOutcome::Http(
            StatusCode::BAD_REQUEST.as_u16(),
            format!("the {kind} handler does not serve resource {plural:?}"),
        );
    }
    let namespace = raw_body
        .get("metadata")
        .and_then(Value::as_object)
        .and_then(|metadata| metadata.get("namespace"))
        .and_then(Value::as_str)
        .unwrap_or("");
    match owns_namespace(namespace).await {
        NamespaceOwnershipStatus::Owned => {}
        NamespaceOwnershipStatus::NotOwned => {
            return WebhookOutcome::Review(review_response(&request, true, None));
        }
        NamespaceOwnershipStatus::Unresolved => {
            // The deletion exemption must outlive an ownership outage: denying
            // a finalizer-removal patch would deadlock deletion. Every other
            // unresolved ownership question is a webhook infrastructure failure,
            // not evidence that no handler owns the object.
            if is_deleting(raw_body) {
                return WebhookOutcome::Review(review_response(&request, true, None));
            }
            let summary = resolve_infra_failure(
                policy,
                format!("namespace ownership for {kind} is unresolved"),
            );
            return WebhookOutcome::Review(review_response(
                &request,
                summary.is_none(),
                summary.as_deref(),
            ));
        }
    }

    let handler_name = match kind {
        AdmittedKind::AIPerfJob => "validate_aiperfjob",
        AdmittedKind::AIPerfSweep => "validate_aiperfsweep",
    };
    let result = crate::operator::http::metrics::track_handler(
        &clock.inner(),
        handler_name,
        // Python denies via AdmissionError, a PermanentError subclass. Infra
        // errors/timeouts are resolved through the configured failure policy,
        // so a Fail-resolved infra failure counts as a denial (Fatal).
        |_| crate::operator::http::metrics::HandlerOutcome::Fatal,
        async {
            match run_bounded_validation(kind, raw_body, validator, timeout_seconds, policy, clock)
                .await
            {
                None => Ok(()),
                Some(summary) => Err(summary),
            }
        },
    )
    .await;
    match result {
        Ok(()) => WebhookOutcome::Review(review_response(&request, true, None)),
        Err(summary) => WebhookOutcome::Review(review_response(&request, false, Some(&summary))),
    }
}

/// The bounded body read's failure classes.
enum BodyRead {
    /// The payload exceeded the `MAX_REQUEST_BODY_BYTES` bound while streaming in.
    TooLarge,
    /// The transport failed mid-body.
    Transport(String),
}

/// Read a request body with aiohttp's `client_max_size` discipline: the limit
/// is enforced while streaming, so an over-limit chunked body is rejected at
/// the bound instead of being buffered whole first.
async fn read_bounded_body(body: hyper::body::Incoming) -> Result<Bytes, BodyRead> {
    use futures::StreamExt as _;
    let mut stream = body.into_data_stream();
    let mut out = Vec::new();
    while let Some(frame) = stream.next().await {
        let chunk = frame.map_err(|error| BodyRead::Transport(error.to_string()))?;
        if out.len() + chunk.len() > MAX_REQUEST_BODY_BYTES {
            return Err(BodyRead::TooLarge);
        }
        out.extend_from_slice(&chunk);
    }
    Ok(Bytes::from(out))
}

/// The last successfully loaded identity and a cancellation-safe polling timer.
struct ReloadingTls {
    cert_file: PathBuf,
    key_file: PathBuf,
    digest: [u8; 32],
    acceptor: tokio_rustls::TlsAcceptor,
    not_after_ns: i64,
    expired: bool,
    next_check: Pin<Box<dyn Future<Output = ()>>>,
}

impl ReloadingTls {
    fn new(
        cert_file: &Path,
        key_file: &Path,
        clock: &EngineClock,
        interval: Duration,
    ) -> Result<Self, AdmissionInfraError> {
        let (cert_pem, key_pem) = read_tls_files(cert_file, key_file)?;
        let (acceptor, not_after_ns) = tls_acceptor(&cert_pem, &key_pem, clock.now_utc_ns())?;
        Ok(Self {
            cert_file: cert_file.to_owned(),
            key_file: key_file.to_owned(),
            digest: tls_files_digest(&cert_pem, &key_pem),
            acceptor,
            not_after_ns,
            expired: false,
            next_check: clock.sleep(interval),
        })
    }

    // The stored sleep survives cancellation by listener.accept() in select!,
    // so incoming connections cannot postpone certificate checks indefinitely.
    async fn reload_when_due(&mut self, clock: &EngineClock, interval: Duration) {
        self.next_check.as_mut().await;
        if let Err(error) = self.reload(clock.now_utc_ns()) {
            warn!(
                error = %error,
                "admission TLS reload failed; retaining the previous certificate"
            );
        }
        self.expired = clock.now_utc_ns() >= self.not_after_ns;
        self.next_check = clock.sleep(interval);
    }

    fn reload(&mut self, now_utc_ns: i64) -> Result<(), AdmissionInfraError> {
        let (cert_pem, key_pem) = read_tls_files(&self.cert_file, &self.key_file)?;
        let digest = tls_files_digest(&cert_pem, &key_pem);
        if digest != self.digest {
            // Publish only after both files parse and the key matches the cert.
            // Keep the old digest on failure so the next poll retries the pair.
            let (acceptor, not_after_ns) = tls_acceptor(&cert_pem, &key_pem, now_utc_ns)?;
            self.acceptor = acceptor;
            self.not_after_ns = not_after_ns;
            self.digest = digest;
        }
        Ok(())
    }
}

fn read_tls_files(
    cert_file: &Path,
    key_file: &Path,
) -> Result<(Vec<u8>, Vec<u8>), AdmissionInfraError> {
    let cert_pem = std::fs::read(cert_file)
        .map_err(|error| AdmissionInfraError(format!("webhook cert file: {error}")))?;
    let key_pem = std::fs::read(key_file)
        .map_err(|error| AdmissionInfraError(format!("webhook key file: {error}")))?;
    Ok((cert_pem, key_pem))
}

fn tls_files_digest(cert_pem: &[u8], key_pem: &[u8]) -> [u8; 32] {
    // kopf hashes the concatenated certfile/pkeyfile contents, not metadata:
    // kubelet's projected Secret updates may replace symlinks without events.
    let mut hasher = Sha256::new();
    hasher.update(cert_pem);
    hasher.update(key_pem);
    hasher.finalize().into()
}

fn tls_acceptor(
    mut cert_pem: &[u8],
    mut key_pem: &[u8],
    now_utc_ns: i64,
) -> Result<(tokio_rustls::TlsAcceptor, i64), AdmissionInfraError> {
    let certs: Vec<_> = rustls_pemfile::certs(&mut cert_pem)
        .collect::<Result<_, _>>()
        .map_err(|error| AdmissionInfraError(format!("webhook cert file: {error}")))?;
    let (_, certificate) = x509_parser::parse_x509_certificate(
        certs
            .first()
            .ok_or_else(|| AdmissionInfraError("webhook cert file has no certificate".to_owned()))?
            .as_ref(),
    )
    .map_err(|error| AdmissionInfraError(format!("webhook cert file: {error}")))?;
    let not_after_ns = certificate
        .validity()
        .not_after
        .timestamp()
        .saturating_mul(1_000_000_000);
    if now_utc_ns >= not_after_ns {
        return Err(AdmissionInfraError(
            "webhook certificate is expired (NotAfter); rotate it before serving".to_owned(),
        ));
    }
    let key = rustls_pemfile::private_key(&mut key_pem)
        .map_err(|error| AdmissionInfraError(format!("webhook key file: {error}")))?
        .ok_or_else(|| AdmissionInfraError("webhook key file has no private key".to_owned()))?;
    let tls = rustls::ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .map_err(|error| AdmissionInfraError(format!("webhook TLS config: {error}")))?;
    Ok((
        tokio_rustls::TlsAcceptor::from(std::sync::Arc::new(tls)),
        not_after_ns,
    ))
}

/// Serve the validating webhook until the returned handle is aborted.
/// Transient listener accept errors are retried with bounded backoff (see
/// `AcceptRetry`); a persistently failing listener keeps retrying at the
/// capped delay and escalates its log, because every error this loop can
/// observe is recoverable and nothing restarts a task that returns.
///
/// Mirrors `kopf.WebhookServer(addr="0.0.0.0", port=admission.PORT,
/// certfile=..., pkeyfile=...)`: HTTPS only (the chart's webhook config
/// requires TLS), one route `POST /{id}`, AdmissionReview responses.
/// `owns_namespace` is the namespace-claim gate (`when=owns_namespace` in the
/// Python registration). Must be called within the operator's `LocalSet`.
///
/// # Errors
///
/// The certificate/key files must parse; the Python startup raises
/// `kopf.PermanentError` for a missing pair, and an unreadable pair fails
/// the same way here. Binding the listener also fails startup synchronously.
pub fn start_admission_server(
    settings: &AdmissionSettings,
    validator: Rc<dyn AdmissionValidator>,
    owns_namespace: NamespaceOwnershipGate,
    clock: EngineClock,
) -> Result<tokio::task::JoinHandle<()>, AdmissionInfraError> {
    let (Some(cert_file), Some(key_file)) = (&settings.cert_file, &settings.key_file) else {
        return Err(AdmissionInfraError(
            "AIPERF_ADMISSION_WEBHOOK_ENABLED is true but \
             AIPERF_ADMISSION_WEBHOOK_CERT_FILE/KEY_FILE are unset"
                .to_owned(),
        ));
    };
    let interval = Duration::try_from_secs_f64(settings.file_check_interval_seconds)
        .ok()
        .filter(|interval| !interval.is_zero())
        .ok_or_else(|| {
            AdmissionInfraError("invalid webhook certificate polling interval".to_owned())
        })?;
    let mut tls = ReloadingTls::new(cert_file, key_file, &clock, interval)?;
    let timeout_seconds = settings.validate_timeout_seconds;
    let policy = settings.failure_policy;
    let port = settings.port;

    // Reserve the socket before spawning so the caller cannot report startup
    // success while the configured admission endpoint is unavailable.
    let listener = std::net::TcpListener::bind(("0.0.0.0", port)).map_err(|error| {
        AdmissionInfraError(format!(
            "admission webhook failed to bind 0.0.0.0:{port}: {error}"
        ))
    })?;
    listener.set_nonblocking(true).map_err(|error| {
        AdmissionInfraError(format!("webhook listener nonblocking mode: {error}"))
    })?;
    let listener = tokio::net::TcpListener::from_std(listener)
        .map_err(|error| AdmissionInfraError(format!("webhook listener registration: {error}")))?;

    let connections = std::sync::Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_CONNECTIONS));
    Ok(tokio::task::spawn_local(async move {
        // The caller drops this task's JoinHandle, so nothing restarts the
        // loop: transient accept errors retry with bounded backoff, and a
        // listener that never succeeds is reported and stops the task rather
        // than spinning on the error.
        let mut accept_retry = AcceptRetry::default();
        loop {
            // Gate accepts on connection capacity; while saturated, new
            // peers queue in the kernel backlog. Nothing closes this
            // semaphore; if something ever did, stop serving rather than spin.
            let Ok(permit) = connections.clone().acquire_owned().await else {
                error!("admission connection semaphore closed; stopping the webhook listener");
                return;
            };
            let accepted = tokio::select! {
                biased;
                () = tls.reload_when_due(&clock, interval) => continue,
                accepted = listener.accept() => accepted,
            };
            let (stream, _) = match accepted {
                Ok(accepted) => {
                    accept_retry.succeeded();
                    accepted
                }
                Err(error) => {
                    let delay = accept_retry.failed();
                    if accept_retry.is_exhausted() {
                        error!(
                            error = %error,
                            consecutive_errors = accept_retry.consecutive_errors(),
                            "admission webhook listener accept keeps failing; retrying after backoff"
                        );
                    } else {
                        warn!(
                            error = %error,
                            consecutive_errors = accept_retry.consecutive_errors(),
                            "admission webhook listener accept failed; retrying after backoff"
                        );
                    }
                    clock.sleep(delay).await;
                    continue;
                }
            };
            if tls.expired {
                // The projected Secret is past NotAfter: stop new TLS handshakes
                // while the poll loop waits for a valid replacement.
                continue;
            }
            let acceptor = tls.acceptor.clone();
            let validator = Rc::clone(&validator);
            let owns_namespace = Rc::clone(&owns_namespace);
            let clock = clock.clone();
            tokio::task::spawn_local(async move {
                // Held until the connection task ends, releasing its capacity.
                let _permit = permit;
                let timer = clock.inner();
                // One deadline covers the TLS handshake, the request head,
                // the bounded body read, and the handler: a stalled peer
                // cannot retain the task and descriptor past it. On expiry
                // the connection future is dropped and the stream closes.
                let expired = aiperf_core::clock::timeout(
                    &timer,
                    CONNECTION_DEADLINE_NS,
                    serve_connection(
                        stream,
                        acceptor,
                        validator,
                        owns_namespace,
                        timeout_seconds,
                        policy,
                        clock,
                    ),
                )
                .await
                .is_err();
                if expired {
                    tracing::debug!(
                        "admission webhook connection reached its lifetime bound; closed"
                    );
                }
            });
        }
    }))
}

/// Serve one accepted webhook connection: the TLS handshake, then HTTP/1.
async fn serve_connection(
    stream: tokio::net::TcpStream,
    acceptor: tokio_rustls::TlsAcceptor,
    validator: Rc<dyn AdmissionValidator>,
    owns_namespace: NamespaceOwnershipGate,
    timeout_seconds: f64,
    policy: AdmissionFailurePolicy,
    clock: EngineClock,
) {
    let Ok(stream) = acceptor.accept(stream).await else {
        return; // a failed TLS handshake is not a review
    };
    let service = hyper::service::service_fn(move |request: Request<hyper::body::Incoming>| {
        let validator = Rc::clone(&validator);
        let owns_namespace = Rc::clone(&owns_namespace);
        let clock = clock.clone();
        async move {
            if request.method() != Method::POST {
                return Ok::<_, std::convert::Infallible>(full_response(
                    StatusCode::METHOD_NOT_ALLOWED,
                    None,
                    "Method Not Allowed",
                ));
            }
            let suffix = request.uri().path().trim_start_matches('/').to_owned();
            let body_bytes = match read_bounded_body(request.into_body()).await {
                Ok(bytes) => bytes,
                Err(BodyRead::TooLarge) => {
                    // aiohttp's `client_max_size` applies
                    // while the payload streams in, so an
                    // over-limit chunked body is rejected at
                    // `MAX_REQUEST_BODY_BYTES`, not buffered whole first.
                    return Ok(full_response(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        None,
                        "request body too large",
                    ));
                }
                Err(BodyRead::Transport(error)) => {
                    return Ok(full_response(StatusCode::BAD_REQUEST, None, error));
                }
            };
            let outcome = handle_webhook_request(
                &suffix,
                &body_bytes,
                &validator,
                &owns_namespace,
                timeout_seconds,
                policy,
                &clock,
            )
            .await;
            let response = match outcome {
                WebhookOutcome::Review(review) => full_response(
                    StatusCode::OK,
                    Some(HeaderValue::from_static("application/json")),
                    review.to_string(),
                ),
                // Every outcome is built from a `StatusCode` constant; an
                // out-of-range code would be an internal error, not a panic.
                WebhookOutcome::Http(status, reason) => full_response(
                    StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
                    None,
                    reason,
                ),
            };
            Ok(response)
        }
    });
    let _ = hyper::server::conn::http1::Builder::new()
        .serve_connection(hyper_util::rt::TokioIo::new(stream), service)
        .await;
}

#[cfg(test)]
mod tests {

    use std::cell::RefCell;

    use super::*;

    async fn served_certificate(
        acceptor: &tokio_rustls::TlsAcceptor,
        roots: &rustls::RootCertStore,
    ) -> rustls::pki_types::CertificateDer<'static> {
        let client = rustls::ClientConfig::builder()
            .with_root_certificates(roots.clone())
            .with_no_client_auth();
        let connector = tokio_rustls::TlsConnector::from(std::sync::Arc::new(client));
        let (client_io, server_io) = tokio::io::duplex(16 * 1024);
        let (client, server) = tokio::join!(
            connector.connect("localhost".try_into().expect("server name"), client_io),
            acceptor.accept(server_io),
        );
        let client = client.expect("client handshake");
        let _server = server.expect("server handshake");
        client.get_ref().1.peer_certificates().expect("certificate")[0].clone()
    }

    #[test]
    fn certificate_not_after_is_enforced_at_load() {
        let key = rcgen::KeyPair::generate().expect("key");
        let mut expired =
            rcgen::CertificateParams::new(vec!["localhost".to_owned()]).expect("params");
        expired.not_before = rcgen::date_time_ymd(2020, 1, 1);
        expired.not_after = rcgen::date_time_ymd(2020, 1, 2);
        let expired = expired.self_signed(&key).expect("expired cert");
        // The injected clock uses UTC nanoseconds; this is after NotAfter.
        // `TlsAcceptor` is not `Debug`, so `expect_err` is unavailable.
        let Err(error) = tls_acceptor(
            expired.pem().as_bytes(),
            key.serialize_pem().as_bytes(),
            2_000_000_000_000_000_000,
        ) else {
            panic!("an expired certificate must not be served");
        };
        assert!(error.to_string().contains("NotAfter"), "{error}");

        let mut valid =
            rcgen::CertificateParams::new(vec!["localhost".to_owned()]).expect("params");
        valid.not_before = rcgen::date_time_ymd(2020, 1, 1);
        valid.not_after = rcgen::date_time_ymd(2100, 1, 1);
        let valid = valid.self_signed(&key).expect("valid cert");
        let (_acceptor, not_after_ns) =
            tls_acceptor(valid.pem().as_bytes(), key.serialize_pem().as_bytes(), 0)
                .expect("valid cert loads");
        assert!(not_after_ns > 0);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn certificate_poll_reloads_changed_files_and_retains_the_last_valid_pair() {
        if crate::operator::http::metrics::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::certificate_poll_reloads_changed_files_and_retains_the_last_valid_pair"
            ),
            &[],
        ) {
            return;
        }
        // The CLI installs this provider before starting the operator. Scope
        // the process-global test initialization to an isolated child too.
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let dir = tempfile::tempdir().expect("TLS directory");
        let cert_file = dir.path().join("tls.crt");
        let key_file = dir.path().join("tls.key");
        let first =
            rcgen::generate_simple_self_signed(vec!["localhost".to_owned()]).expect("first");
        let second =
            rcgen::generate_simple_self_signed(vec!["localhost".to_owned()]).expect("second");
        let mut roots = rustls::RootCertStore::empty();
        roots.add(first.cert.der().clone()).expect("first root");
        roots.add(second.cert.der().clone()).expect("second root");
        std::fs::write(&cert_file, first.cert.pem()).expect("cert");
        std::fs::write(&key_file, first.key_pair.serialize_pem()).expect("key");
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(sim.clone(), 0).expect("clock");
        let interval = Duration::from_secs(60);
        let mut tls = ReloadingTls::new(&cert_file, &key_file, &clock, interval).expect("TLS");
        let original_config = tls.acceptor.config().clone();
        assert_eq!(
            served_certificate(&tls.acceptor, &roots).await,
            *first.cert.der()
        );

        // Same bytes do not rebuild the SSL context.
        sim.advance_to(60_000_000_000);
        tls.reload_when_due(&clock, interval).await;
        assert!(std::sync::Arc::ptr_eq(
            &original_config,
            tls.acceptor.config()
        ));

        // A partially rotated pair cannot replace the working identity.
        std::fs::write(&cert_file, second.cert.pem()).expect("rotated cert");
        sim.advance_to(120_000_000_000);
        tls.reload_when_due(&clock, interval).await;
        assert_eq!(
            served_certificate(&tls.acceptor, &roots).await,
            *first.cert.der()
        );
        std::fs::write(&key_file, second.key_pair.serialize_pem()).expect("rotated key");

        // Cancelling the poll future (as an incoming connection does) must not
        // reset its deadline; content, not mtime or file length, triggers reload.
        assert!(futures::poll!(Box::pin(tls.reload_when_due(&clock, interval))).is_pending());
        sim.advance_to(179_999_999_999);
        assert!(futures::poll!(Box::pin(tls.reload_when_due(&clock, interval))).is_pending());
        assert_eq!(
            served_certificate(&tls.acceptor, &roots).await,
            *first.cert.der()
        );
        sim.advance_to(180_000_000_000);
        tls.reload_when_due(&clock, interval).await;
        assert_eq!(
            served_certificate(&tls.acceptor, &roots).await,
            *second.cert.der()
        );

        // Malformed and temporarily missing projected files also retain TLS.
        std::fs::write(&cert_file, "half-written PEM").expect("partial cert");
        sim.advance_to(240_000_000_000);
        tls.reload_when_due(&clock, interval).await;
        assert_eq!(
            served_certificate(&tls.acceptor, &roots).await,
            *second.cert.der()
        );
        std::fs::remove_file(&key_file).expect("missing key");
        sim.advance_to(300_000_000_000);
        tls.reload_when_due(&clock, interval).await;
        assert_eq!(
            served_certificate(&tls.acceptor, &roots).await,
            *second.cert.der()
        );
    }

    /// A scripted validator for the dispatch tests.
    struct FakeValidator(RefCell<Vec<Result<ValidationResult, AdmissionInfraError>>>);

    impl AdmissionValidator for FakeValidator {
        fn validate<'a>(
            &'a self,
            _kind: AdmittedKind,
            _body: &'a Value,
            _timeout_seconds: f64,
        ) -> Pin<Box<dyn Future<Output = Result<ValidationResult, AdmissionInfraError>> + 'a>>
        {
            let outcome = self.0.borrow_mut().remove(0);
            Box::pin(async move { outcome })
        }
    }

    fn clock() -> EngineClock {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        EngineClock::simulated(sim, 1_792_972_800_000_000_000).expect("anchor")
    }

    fn ownership(status: NamespaceOwnershipStatus) -> NamespaceOwnershipGate {
        Rc::new(
            move |_: &str| -> Pin<Box<dyn Future<Output = NamespaceOwnershipStatus>>> {
                Box::pin(std::future::ready(status))
            },
        )
    }

    fn allow_all() -> NamespaceOwnershipGate {
        ownership(NamespaceOwnershipStatus::Owned)
    }

    fn review(uid: &str, plural: &str, object: Value) -> Value {
        json!({
            "apiVersion": "admission.k8s.io/v1",
            "kind": "AdmissionReview",
            "request": {
                "uid": uid,
                "resource": {"group": "aiperf.nvidia.com", "version": "v1alpha1", "resource": plural},
                "userInfo": {"username": "system:admin"},
                "object": object,
            },
        })
    }

    fn cr_body() -> Value {
        json!({"metadata": {"name": "job", "namespace": "ns"}, "spec": {}})
    }

    struct PendingValidator;

    impl AdmissionValidator for PendingValidator {
        fn validate<'a>(
            &'a self,
            _: AdmittedKind,
            _: &'a Value,
            _: f64,
        ) -> Pin<Box<dyn Future<Output = Result<ValidationResult, AdmissionInfraError>> + 'a>>
        {
            Box::pin(std::future::pending())
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn admission_metrics_match_python_handler_names_and_outcomes() {
        if crate::operator::http::metrics::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::admission_metrics_match_python_handler_names_and_outcomes"
            ),
            &[],
        ) {
            return;
        }
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(sim.clone(), 0).expect("clock");
        let owns = allow_all();
        let pending: Rc<dyn AdmissionValidator> = Rc::new(PendingValidator);
        for (id, plural, name) in [
            (
                WEBHOOK_HANDLER_ID_AIPERFJOB,
                "aiperfjobs",
                "validate_aiperfjob",
            ),
            (
                WEBHOOK_HANDLER_ID_AIPERFSWEEP,
                "aiperfsweeps",
                "validate_aiperfsweep",
            ),
        ] {
            let request = serde_json::to_vec(&review("metrics", plural, cr_body())).expect("json");
            for result in [
                Ok(ValidationResult::allowed()),
                Ok(ValidationResult::denied("spec: invalid".to_owned())),
                Err(AdmissionInfraError("unavailable".to_owned())),
            ] {
                let allowed = match &result {
                    Ok(result) => result.allowed,
                    Err(_) => true,
                };
                let validator: Rc<dyn AdmissionValidator> =
                    Rc::new(FakeValidator(RefCell::new(vec![result])));
                let WebhookOutcome::Review(response) = handle_webhook_request(
                    id,
                    &request,
                    &validator,
                    &owns,
                    5.0,
                    AdmissionFailurePolicy::Ignore,
                    &clock,
                )
                .await
                else {
                    panic!("review")
                };
                assert_eq!(response["response"]["allowed"], allowed);
            }
            let empty: Rc<dyn AdmissionValidator> = Rc::new(FakeValidator(RefCell::new(vec![])));
            let mut body = cr_body();
            body["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:00:00Z");
            let deleting = serde_json::to_vec(&review("deleting", plural, body)).expect("json");
            let _ = handle_webhook_request(
                id,
                &deleting,
                &empty,
                &owns,
                5.0,
                AdmissionFailurePolicy::Ignore,
                &clock,
            )
            .await;
            let _ = handle_webhook_request(
                "unknown",
                &request,
                &empty,
                &owns,
                5.0,
                AdmissionFailurePolicy::Ignore,
                &clock,
            )
            .await;
            let unowned: NamespaceOwnershipGate = ownership(NamespaceOwnershipStatus::NotOwned);
            let _ = handle_webhook_request(
                id,
                &request,
                &empty,
                &unowned,
                5.0,
                AdmissionFailurePolicy::Ignore,
                &clock,
            )
            .await;

            let mut timed = Box::pin(handle_webhook_request(
                id,
                &request,
                &pending,
                &owns,
                5.0,
                AdmissionFailurePolicy::Ignore,
                &clock,
            ));
            assert!(futures::poll!(timed.as_mut()).is_pending());
            sim.advance_to(clock.now_ns() + 5_000_000_000);
            let WebhookOutcome::Review(response) = timed.await else {
                panic!("review")
            };
            assert_eq!(response["response"]["allowed"], true);

            let mut cancelled = Box::pin(handle_webhook_request(
                id,
                &request,
                &pending,
                &owns,
                5.0,
                AdmissionFailurePolicy::Ignore,
                &clock,
            ));
            assert!(futures::poll!(cancelled.as_mut()).is_pending());
            drop(cancelled);
            let text =
                String::from_utf8(crate::operator::http::metrics::operator_metrics().render())
                    .expect("utf8");
            for (outcome, count) in [("success", 4), ("fatal", 1), ("error", 1)] {
                assert!(text.contains(&format!("aiperf_operator_handler_total{{handler=\"{name}\",outcome=\"{outcome}\"}} {count}")), "{text}");
            }
            assert!(
                text.contains(&format!(
                    "aiperf_operator_handler_duration_seconds_count{{handler=\"{name}\"}} 6"
                )),
                "{text}"
            );
            assert!(
                !text.contains(&format!("handler=\"{id}\"")),
                "wire id is not the metric name"
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn an_unknown_path_is_a_routing_error_not_an_admission() {
        let validator = Rc::new(FakeValidator(RefCell::new(vec![Ok(
            ValidationResult::denied("job: invalid".to_owned()),
        )])));
        let outcome = handle_webhook_request(
            "not-a-handler",
            &serde_json::to_vec(&review("u1", "aiperfjobs", cr_body())).expect("json"),
            &(validator as Rc<dyn AdmissionValidator>),
            &allow_all(),
            5.0,
            AdmissionFailurePolicy::Ignore,
            &clock(),
        )
        .await;
        assert!(
            matches!(outcome, WebhookOutcome::Http(404, _)),
            "a path that selects no handler must not answer allowed: true"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_denial_carries_the_summary_at_422() {
        let validator = Rc::new(FakeValidator(RefCell::new(vec![Ok(
            ValidationResult::denied("spec.benchmark: invalid".to_owned()),
        )])));
        let outcome = handle_webhook_request(
            WEBHOOK_HANDLER_ID_AIPERFJOB,
            &serde_json::to_vec(&review("u2", "aiperfjobs", cr_body())).expect("json"),
            &(validator as Rc<dyn AdmissionValidator>),
            &allow_all(),
            5.0,
            AdmissionFailurePolicy::Ignore,
            &clock(),
        )
        .await;
        let WebhookOutcome::Review(body) = outcome else {
            panic!("a review");
        };
        assert_eq!(body["response"]["allowed"], json!(false));
        assert_eq!(
            body["response"]["status"],
            json!({"message": "spec.benchmark: invalid", "code": 422})
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_validator_failure_fails_open() {
        let validator = Rc::new(FakeValidator(RefCell::new(vec![Err(AdmissionInfraError(
            "boom".to_owned(),
        ))])));
        let outcome = handle_webhook_request(
            WEBHOOK_HANDLER_ID_AIPERFSWEEP,
            &serde_json::to_vec(&review("u3", "aiperfsweeps", cr_body())).expect("json"),
            &(validator as Rc<dyn AdmissionValidator>),
            &allow_all(),
            5.0,
            AdmissionFailurePolicy::Ignore,
            &clock(),
        )
        .await;
        let WebhookOutcome::Review(body) = outcome else {
            panic!("a review");
        };
        assert_eq!(body["response"]["allowed"], json!(true));
    }

    /// Every infrastructure-failure class the validator can report — a missing
    /// native binary (transport), a crashed role (transport), and an
    /// out-of-contract answer (protocol) — collapses to `AdmissionInfraError`
    /// at this seam, so all three resolve identically through the policy.
    #[tokio::test(flavor = "current_thread")]
    async fn a_validator_failure_fails_closed_under_fail_policy() {
        for detail in [
            "the native validator binary is missing",
            "the native validator crashed",
            "the native validator answered out of contract",
        ] {
            let validator = Rc::new(FakeValidator(RefCell::new(vec![Err(AdmissionInfraError(
                detail.to_owned(),
            ))])));
            let outcome = handle_webhook_request(
                WEBHOOK_HANDLER_ID_AIPERFJOB,
                &serde_json::to_vec(&review("u3-fail", "aiperfjobs", cr_body())).expect("json"),
                &(validator as Rc<dyn AdmissionValidator>),
                &allow_all(),
                5.0,
                AdmissionFailurePolicy::Fail,
                &clock(),
            )
            .await;
            let WebhookOutcome::Review(body) = outcome else {
                panic!("a review");
            };
            assert_eq!(body["response"]["allowed"], json!(false), "{detail}");
            assert_eq!(
                body["response"]["status"],
                json!({"message": FAIL_SUMMARY, "code": 422}),
                "{detail}"
            );
        }
    }

    /// An ownership outage is not a handler mismatch. Under `Fail` it must
    /// deny before validation, while `Ignore` retains the configured fail-open
    /// behavior and a definite rival claim remains outside this operator.
    #[tokio::test(flavor = "current_thread")]
    async fn unresolved_namespace_ownership_resolves_through_failure_policy() {
        let request =
            serde_json::to_vec(&review("unresolved", "aiperfjobs", cr_body())).expect("json");
        for (policy, expected_allowed) in [
            (AdmissionFailurePolicy::Ignore, true),
            (AdmissionFailurePolicy::Fail, false),
        ] {
            let validator: Rc<dyn AdmissionValidator> =
                Rc::new(FakeValidator(RefCell::new(vec![])));
            let unresolved: NamespaceOwnershipGate =
                ownership(NamespaceOwnershipStatus::Unresolved);
            let WebhookOutcome::Review(response) = handle_webhook_request(
                WEBHOOK_HANDLER_ID_AIPERFJOB,
                &request,
                &validator,
                &unresolved,
                5.0,
                policy,
                &clock(),
            )
            .await
            else {
                panic!("review")
            };
            assert_eq!(
                response["response"]["allowed"],
                json!(expected_allowed),
                "{policy:?}"
            );
            if expected_allowed {
                assert!(response["response"].get("status").is_none());
            } else {
                assert_eq!(
                    response["response"]["status"],
                    json!({"message": FAIL_SUMMARY, "code": 422})
                );
            }
        }

        // The finalizer-removal exemption remains stronger than the failure
        // policy, or an ownership outage could make an object undeletable.
        let mut deleting = cr_body();
        deleting["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:00:00Z");
        let request = serde_json::to_vec(&review("deleting-unresolved", "aiperfjobs", deleting))
            .expect("json");
        let validator: Rc<dyn AdmissionValidator> = Rc::new(FakeValidator(RefCell::new(vec![])));
        let unresolved: NamespaceOwnershipGate = ownership(NamespaceOwnershipStatus::Unresolved);
        let WebhookOutcome::Review(response) = handle_webhook_request(
            WEBHOOK_HANDLER_ID_AIPERFJOB,
            &request,
            &validator,
            &unresolved,
            5.0,
            AdmissionFailurePolicy::Fail,
            &clock(),
        )
        .await
        else {
            panic!("review")
        };
        assert_eq!(response["response"]["allowed"], json!(true));
    }

    /// A validator timeout resolves through the policy: `Ignore` admits,
    /// `Fail` denies with the fixed summary — the apiserver's
    /// `failurePolicy: Fail` must reject, not be silently bypassed.
    #[tokio::test(flavor = "current_thread")]
    async fn a_validator_timeout_resolves_through_the_policy() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(sim.clone(), 0).expect("clock");
        let pending: Rc<dyn AdmissionValidator> = Rc::new(PendingValidator);
        let request =
            serde_json::to_vec(&review("u-timeout", "aiperfjobs", cr_body())).expect("json");
        let owns = allow_all();

        for (policy, expected_allowed) in [
            (AdmissionFailurePolicy::Ignore, true),
            (AdmissionFailurePolicy::Fail, false),
        ] {
            let mut timed = Box::pin(handle_webhook_request(
                WEBHOOK_HANDLER_ID_AIPERFJOB,
                &request,
                &pending,
                &owns,
                5.0,
                policy,
                &clock,
            ));
            assert!(futures::poll!(timed.as_mut()).is_pending());
            sim.advance_to(clock.now_ns() + 5_000_000_000);
            let WebhookOutcome::Review(response) = timed.await else {
                panic!("review")
            };
            assert_eq!(
                response["response"]["allowed"],
                json!(expected_allowed),
                "{policy:?}"
            );
            if expected_allowed {
                assert!(response["response"].get("status").is_none());
            } else {
                assert_eq!(
                    response["response"]["status"],
                    json!({"message": FAIL_SUMMARY, "code": 422})
                );
            }
        }
    }

    /// The terminating-object exemption is independent of the failure policy:
    /// a deletion carrying a timestamp must never be denied, even under
    /// `Fail`, or the finalizer-removal patch deadlocks deletion.
    #[tokio::test(flavor = "current_thread")]
    async fn a_terminating_object_skips_validation_under_fail_policy_too() {
        let validator = Rc::new(FakeValidator(RefCell::new(vec![Err(AdmissionInfraError(
            "boom".to_owned(),
        ))])));
        let mut object = cr_body();
        object["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:00:00Z");
        let outcome = handle_webhook_request(
            WEBHOOK_HANDLER_ID_AIPERFJOB,
            &serde_json::to_vec(&review("u4-fail", "aiperfjobs", object)).expect("json"),
            &(validator.clone() as Rc<dyn AdmissionValidator>),
            &allow_all(),
            5.0,
            AdmissionFailurePolicy::Fail,
            &clock(),
        )
        .await;
        let WebhookOutcome::Review(body) = outcome else {
            panic!("a review");
        };
        assert_eq!(body["response"]["allowed"], json!(true));
        assert_eq!(
            validator.0.borrow().len(),
            1,
            "the validator never ran for a terminating object"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_terminating_object_skips_validation() {
        let validator = Rc::new(FakeValidator(RefCell::new(vec![])));
        let mut object = cr_body();
        object["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:00:00Z");
        let outcome = handle_webhook_request(
            WEBHOOK_HANDLER_ID_AIPERFJOB,
            &serde_json::to_vec(&review("u4", "aiperfjobs", object)).expect("json"),
            &(validator.clone() as Rc<dyn AdmissionValidator>),
            &allow_all(),
            5.0,
            AdmissionFailurePolicy::Ignore,
            &clock(),
        )
        .await;
        let WebhookOutcome::Review(body) = outcome else {
            panic!("a review");
        };
        assert_eq!(body["response"]["allowed"], json!(true));
        assert!(
            validator.0.borrow().is_empty(),
            "the validator never ran for a terminating object"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_resource_mismatch_is_a_400_without_running_the_handler() {
        let validator = Rc::new(FakeValidator(RefCell::new(vec![])));
        let outcome = handle_webhook_request(
            WEBHOOK_HANDLER_ID_AIPERFJOB,
            &serde_json::to_vec(&review("u5", "aiperfsweeps", cr_body())).expect("json"),
            &(validator.clone() as Rc<dyn AdmissionValidator>),
            &allow_all(),
            5.0,
            AdmissionFailurePolicy::Ignore,
            &clock(),
        )
        .await;
        assert!(
            matches!(outcome, WebhookOutcome::Http(400, _)),
            "a misrouted resource must not answer allowed: true"
        );
        assert!(validator.0.borrow().is_empty());
    }

    /// The envelope must be a v1 AdmissionReview carrying a request UID; the
    /// response is correlated by that UID and echoes the version and kind.
    #[tokio::test(flavor = "current_thread")]
    async fn a_malformed_envelope_or_missing_uid_is_a_400() {
        let validator: Rc<dyn AdmissionValidator> = Rc::new(FakeValidator(RefCell::new(vec![])));
        let mut cases = Vec::new();
        let mut wrong_version = review("u", "aiperfjobs", cr_body());
        wrong_version["apiVersion"] = json!("admission.k8s.io/v1beta1");
        cases.push(wrong_version);
        let mut wrong_kind = review("u", "aiperfjobs", cr_body());
        wrong_kind["kind"] = json!("Status");
        cases.push(wrong_kind);
        cases.push(review("", "aiperfjobs", cr_body()));
        let mut no_uid = review("u", "aiperfjobs", cr_body());
        no_uid["request"]
            .as_object_mut()
            .expect("request")
            .remove("uid");
        cases.push(no_uid);
        for case in cases {
            let outcome = handle_webhook_request(
                WEBHOOK_HANDLER_ID_AIPERFJOB,
                &serde_json::to_vec(&case).expect("json"),
                &validator,
                &allow_all(),
                5.0,
                AdmissionFailurePolicy::Ignore,
                &clock(),
            )
            .await;
            assert!(matches!(outcome, WebhookOutcome::Http(400, _)), "{case}");
        }
    }

    /// An UPDATE review carries `object` and `oldObject`, each up to the
    /// apiserver's per-object limit; both must fit, including the terminating
    /// object's finalizer-removal update, which the deletion exemption admits.
    #[tokio::test(flavor = "current_thread")]
    async fn a_review_with_two_maximum_size_objects_is_within_the_body_bound() {
        const { assert!(MAX_REQUEST_BODY_BYTES >= 2 * 3 * 1024 * 1024 + 1024 * 1024) };
        let validator: Rc<dyn AdmissionValidator> = Rc::new(FakeValidator(RefCell::new(vec![])));
        let mut object = cr_body();
        object["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:00:00Z");
        object["spec"] = json!({"padding": "x".repeat(3 * 1024 * 1024)});
        let mut update = review("big", "aiperfjobs", object.clone());
        update["request"]["oldObject"] = object;
        let bytes = serde_json::to_vec(&update).expect("json");
        assert!(bytes.len() > 1024 * 1024, "the fixture must exceed 1 MiB");
        let outcome = handle_webhook_request(
            WEBHOOK_HANDLER_ID_AIPERFJOB,
            &bytes,
            &validator,
            &allow_all(),
            5.0,
            AdmissionFailurePolicy::Fail,
            &clock(),
        )
        .await;
        let WebhookOutcome::Review(body) = outcome else {
            panic!("a review, not a payload-too-large error");
        };
        assert_eq!(body["response"]["allowed"], json!(true));
    }

    /// Validator children are bounded by their own small budget, independent of
    /// the connection bound: a review queues for a permit within its own
    /// deadline, resolves through the failure policy only when that deadline
    /// elapses first (starting no child), and validates once a permit frees.
    #[tokio::test(flavor = "current_thread")]
    async fn saturated_validation_capacity_queues_within_the_review_deadline() {
        // Holding every permit of the process-wide work budget would starve the
        // neighbouring tests that validate concurrently, so this one runs in an
        // isolated child process.
        if crate::operator::http::metrics::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::saturated_validation_capacity_queues_within_the_review_deadline"
            ),
            &[],
        ) {
            return;
        }
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(sim.clone(), 0).expect("clock");
        let permits = VALIDATION_WORK
            .try_acquire_many(u32::try_from(MAX_CONCURRENT_VALIDATIONS).expect("small"))
            .expect("the work budget is free in this test");
        let validator = Rc::new(FakeValidator(RefCell::new(vec![Ok(
            ValidationResult::allowed(),
        )])));
        let as_validator = validator.clone() as Rc<dyn AdmissionValidator>;
        let owns = allow_all();
        let request = serde_json::to_vec(&review("cap", "aiperfjobs", cr_body())).expect("json");

        for (policy, expected_allowed) in [
            (AdmissionFailurePolicy::Fail, false),
            (AdmissionFailurePolicy::Ignore, true),
        ] {
            let mut waiting = Box::pin(handle_webhook_request(
                WEBHOOK_HANDLER_ID_AIPERFJOB,
                &request,
                &as_validator,
                &owns,
                5.0,
                policy,
                &clock,
            ));
            assert!(
                futures::poll!(waiting.as_mut()).is_pending(),
                "a saturated budget queues the review instead of resolving it at once"
            );
            sim.advance_to(clock.now_ns() + 5_000_000_000);
            let WebhookOutcome::Review(response) = waiting.await else {
                panic!("review")
            };
            assert_eq!(
                response["response"]["allowed"],
                json!(expected_allowed),
                "{policy:?}"
            );
        }
        assert_eq!(
            validator.0.borrow().len(),
            1,
            "no validator child may start without a work permit"
        );

        // A permit freed inside the deadline admits the queued review to real
        // validation, even under `Fail`.
        let mut queued = Box::pin(handle_webhook_request(
            WEBHOOK_HANDLER_ID_AIPERFJOB,
            &request,
            &as_validator,
            &owns,
            5.0,
            AdmissionFailurePolicy::Fail,
            &clock,
        ));
        assert!(futures::poll!(queued.as_mut()).is_pending());
        drop(permits);
        let WebhookOutcome::Review(response) = queued.await else {
            panic!("review")
        };
        assert_eq!(response["response"]["allowed"], json!(true));
        assert!(
            validator.0.borrow().is_empty(),
            "the queued review ran its validation"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn an_unknown_resource_is_a_404_not_an_admission() {
        // kopf's find_resource raises UnknownResourceError before handler
        // selection: empty-outcome admission applies only to a resource that
        // carries registered webhook handlers.
        let validator: Rc<dyn AdmissionValidator> = Rc::new(FakeValidator(RefCell::new(vec![])));
        let body = review("u6", "configmaps", cr_body());
        let mut body_json = serde_json::to_value(&body).expect("json");
        body_json["request"]["resource"]["group"] = json!("");
        let outcome = handle_webhook_request(
            WEBHOOK_HANDLER_ID_AIPERFJOB,
            &serde_json::to_vec(&body_json).expect("json"),
            &validator,
            &allow_all(),
            5.0,
            AdmissionFailurePolicy::Ignore,
            &clock(),
        )
        .await;
        assert!(matches!(outcome, WebhookOutcome::Http(404, _)));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_real_job_review_runs_the_validator() {
        // The `resource` field spelling: an ordinary
        // AdmissionReview carries the plural under `resource`, and it must
        // reach the validator.
        let validator = Rc::new(FakeValidator(RefCell::new(vec![Ok(
            ValidationResult::denied("spec.benchmark: invalid".to_owned()),
        )])));
        let outcome = handle_webhook_request(
            WEBHOOK_HANDLER_ID_AIPERFJOB,
            &serde_json::to_vec(&review("u7", "aiperfjobs", cr_body())).expect("json"),
            &(validator as Rc<dyn AdmissionValidator>),
            &allow_all(),
            5.0,
            AdmissionFailurePolicy::Ignore,
            &clock(),
        )
        .await;
        let WebhookOutcome::Review(body) = outcome else {
            panic!("a review");
        };
        assert_eq!(body["response"]["allowed"], json!(false));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn malformed_bodies_are_http_errors() {
        let validator: Rc<dyn AdmissionValidator> = Rc::new(FakeValidator(RefCell::new(vec![])));
        // Not JSON → 400.
        let outcome = handle_webhook_request(
            WEBHOOK_HANDLER_ID_AIPERFJOB,
            b"not json",
            &validator,
            &allow_all(),
            5.0,
            AdmissionFailurePolicy::Ignore,
            &clock(),
        )
        .await;
        assert!(matches!(outcome, WebhookOutcome::Http(400, _)));
        // No v1 envelope → 400 before kopf's resource-selection path.
        let outcome = handle_webhook_request(
            WEBHOOK_HANDLER_ID_AIPERFJOB,
            b"{}",
            &validator,
            &allow_all(),
            5.0,
            AdmissionFailurePolicy::Ignore,
            &clock(),
        )
        .await;
        assert!(matches!(outcome, WebhookOutcome::Http(400, _)));
        // A valid envelope without a request reaches kopf's uncaught KeyError.
        for request in ["", r#", "request": null"#, r#", "request": {}"#] {
            let bytes = format!(
                r#"{{"apiVersion":"admission.k8s.io/v1","kind":"AdmissionReview"{request}}}"#
            );
            let outcome = handle_webhook_request(
                WEBHOOK_HANDLER_ID_AIPERFJOB,
                bytes.as_bytes(),
                &validator,
                &allow_all(),
                5.0,
                AdmissionFailurePolicy::Ignore,
                &clock(),
            )
            .await;
            assert!(matches!(outcome, WebhookOutcome::Http(500, _)), "{bytes}");
        }
        // Over the body bound → 413.
        let big = vec![b' '; MAX_REQUEST_BODY_BYTES + 1];
        let outcome = handle_webhook_request(
            WEBHOOK_HANDLER_ID_AIPERFJOB,
            &big,
            &validator,
            &allow_all(),
            5.0,
            AdmissionFailurePolicy::Ignore,
            &clock(),
        )
        .await;
        assert!(matches!(outcome, WebhookOutcome::Http(413, _)));
    }
}
