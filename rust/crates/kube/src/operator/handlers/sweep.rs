// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AIPerfSweep handlers: create-time provisioning, cancel mirroring, TTL
//! reap, cooperative child cancel, and the aggregation harvest.
//!
//! The port of the Python AIPerf operator's `handlers/sweep/` (create,
//! lifecycle, and the aggregate-fetch transport loop), the sweep half of the
//! Python AIPerf operator's main module (the aggregation-complete harvest),
//! its sweep validator, and the display-label half of its sweep redaction.
//! Decorator-free by design — the registrations live in `registration.rs`.
//!
//! # What deliberately lives elsewhere
//!
//! * The sweep-controller JobSet terminal-failure writer is
//!   [`crate::operator::handlers::jobset_terminal`], including its `aiperf-operator-jobset-terminal`
//!   field manager.
//! * The private staging Secret record and the private child binding are
//!   [`crate::operator::handlers::sweep::stage`] and [`crate::operator::handlers::private_sweep_child`]; this module only *creates* the staging Secret
//!   object at sweep create time.
//! * The sidecar HTTP fetch composes
//!   [`crate::operator::http::progress_client::ProgressClient`] — the
//!   operator→controller surface's one owner — rather than a second download
//!   implementation.
//! * The sweep-union read model belongs to the Python AIPerf operator's results
//!   server (consumed by its sweeps router and the UI); none of these handlers touch it, so it
//!   is not part of this module. Likewise the retired sweep redaction's recursive
//!   `redact_sweep_public_data` projection serves the API/UI surface; only
//!   `redact_sweep_display_label` feeds a handler artifact (`sweep.json`).
//!
//! # A status field is cluster data, not proof about the filesystem
//!
//! `status.runEpoch` is read back from the CR and used as a directory name
//! in the harvest. `resolve_sweep_harvest_identity` validates it against
//! the epoch grammar ([`aiperf_results::results_layout::is_epoch_key`]) before it
//! becomes a path component, and an invalid value is *refused* — the harvest
//! skips and the JobSet is kept, never resolved — because the honest epoch
//! derives from the immutable `metadata.creationTimestamp`, so a value
//! outside the grammar cannot become valid on a later tick. The Python
//! relies on the create handler having validated the epoch it stamped; the
//! port adds the fence because a status writer is not the operator. Child
//! names and namespaces read from `children.json` are likewise fenced to
//! single safe path components (by
//! [`aiperf_results::results_layout::write_child_sweep_marker`]) before
//! `<base>/<ns>/<child>/sweep.json` is written.

pub mod stage;

use std::path::Path;
use std::time::Duration;

use crate::operator::engine::fetch_client::{FetchErrorKind, fetch_clients};
use crate::operator::engine::native_role;
use crate::operator::engine::{
    client::{api_resource, object_to_value},
    error::{EngineError, HandlerError},
    events::EventType,
    handler::{HandlerArgs, HandlerOutcome},
    registry::ResourceSelector,
};
use crate::operator::handlers::reconcile::timestamp::format_timestamp;
use crate::operator::objects::{
    PodTemplateConfig, jobset::ResourceMode, names, placement::parse_image_pull_policy,
    sweep::SweepControllerSpec,
};
use aiperf_core::cpython_compat::repr::{value_is_truthy, value_repr, value_str};
use aiperf_core::kubernetes_contracts::vocabulary::{cr, jobset as jobset_vocabulary, labels};
use kube::{
    Api,
    api::{
        ApiResource, DeleteParams, DynamicObject, ListParams, Patch, PatchParams, Preconditions,
    },
    core::GroupVersionKind,
};
use serde_json::{Map, Value, json};

use crate::operator::handlers::{
    context::HandlerContext,
    identity::api_exception_reason,
    kube_ops::{self, KubeOpError},
};

/// The terminal phase set. Exact string membership, as in Python.
const TERMINAL_PHASES: [&str; 4] = ["Succeeded", "Failed", "Cancelled", "PartiallyFailed"];

/// The ownerReference `apiVersion` every sweep-owned object carries.
const AIPERF_API_VERSION: &str = "aiperf.nvidia.com/v1alpha1";

/// The field manager on the durable aggregate-ref status patch.
const AGGREGATE_REF_FIELD_MANAGER: &str = "aiperf-operator";

/// Native validation bounds.
const MAX_VALIDATION_REQUEST_BYTES: usize = 4 * 1024 * 1024;
const MAX_VALIDATION_RESPONSE_BYTES: usize = 64 * 1024;
const MAX_VALIDATION_STDERR_BYTES: usize = 64 * 1024;
/// The create path's validator budget; the
/// admission webhook passes a tighter one.
const VALIDATION_TIMEOUT_SECONDS: f64 = 60.0;
/// The role label used in validator transport messages (never carries
/// tenant-authored content).
const VALIDATOR_ROLE_LABEL: &str = "native AIPerfSweep validator";

/// The rejection-condition message bound in chars — Python's
/// `message[:32768]` is a codepoint bound, not a byte bound.
const REJECTION_MESSAGE_MAX_CHARS: usize = 32768;

/// The create/harvest retry delay (`RECONCILE.CREATE_HARVEST_RETRY_DELAY_SECONDS`).
fn harvest_retry(ctx: &HandlerContext) -> Duration {
    Duration::from_secs_f64(ctx.config().reconcile.create_harvest_retry_delay_seconds)
}

/// The consecutive-no-progress budget for the sweep harvest.
///
/// The budget counts **stagnation**, not failures. An attempt that lands
/// additional result files — a partial download that got further than the last
/// one — resets the count, so a healthy but slow or intermittently overloaded
/// cluster, which may need many attempts while still making progress, is never
/// terminalized. Only a run of attempts that change nothing on disk is bounded.
///
/// The count is reconciled against the disk before the budget is enforced, not
/// only after a returned failure: an attempt can land files and then panic or
/// be terminated, and the reservation it left behind must not be mistaken for
/// stagnation.
///
/// The default of twenty at the default 30 s
/// `CREATE_HARVEST_RETRY_DELAY_SECONDS` is a ten-minute window with no durable
/// progress after aggregation completes: long enough for a sidecar restart or a
/// transient apiserver outage, short enough that a dead sweep does not retry
/// forever. It is configurable through
/// `AIPERF_OPERATOR_RECONCILE_SWEEP_HARVEST_MAX_STAGNANT_ATTEMPTS`; the value
/// is a policy choice, not a measured constant.
///
/// # Recovery
///
/// Exhaustion is persisted as `status.harvestExhausted` and is the admission
/// guard consulted before any harvest work. The terminal write closes the
/// counting window in the same patch, so clearing that ONE field is a complete
/// recovery — the next admitted attempt starts a fresh budget even if the
/// sidecar is still broken. An operator that has fixed the underlying cause
/// re-admits the harvest with:
///
/// ```text
/// kubectl patch aiperfsweep <name> --subresource=status --type=merge \
///   -p '{"status":{"harvestExhausted":null}}'
/// ```
///
/// The related status fields and what recovery does with them:
///
/// - `harvestExhausted` — **required**. The admission gate; clearing it is what
///   re-admits the harvest.
/// - `harvestStagnantAttempts` — reset to `0` by the terminal write. Clearing
///   it as well is harmless but not necessary.
/// - `harvestProgress` — the durable-progress token. Left in place on purpose:
///   keeping it is what lets the first re-admitted attempt notice that the disk
///   has advanced in the meantime.
/// - `harvestAttempts` — a monotonic diagnostic. It accumulates across
///   attempts and is only cleared by a successful cleanup, so it is a lifetime
///   count of attempts made, not a lifetime count of failures.
///
/// The `HarvestStalled` condition keeps the count that was reached, and the
/// next successful attempt removes it.
///
/// # Scheduling the re-admission
///
/// The harvest is registered as a resume handler plus a field watch on
/// `status.aggregation.phase == Complete`. Clearing `harvestExhausted` does not
/// touch that field, so it does not by itself re-run the handler: restart the
/// operator deployment (`kubectl -n <ns> rollout restart deploy/aiperf-operator`)
/// so the resume registration re-enters the harvest. The accounting is
/// deliberately not reset on a timer: an automatic reset would re-create the
/// unbounded retry this bound exists to stop.
fn harvest_stagnation_limit(ctx: &HandlerContext) -> u64 {
    u64::try_from(ctx.config().reconcile.sweep_harvest_max_stagnant_attempts).unwrap_or(u64::MAX)
}

/// Status key: total harvest attempts started for this CR (monotonic
/// diagnostic; the durable charge for an attempt that never returned).
const SWEEP_HARVEST_ATTEMPTS_STATUS: &str = "harvestAttempts";

/// Status key: consecutive attempts that changed nothing on disk.
const SWEEP_HARVEST_STAGNANT_STATUS: &str = "harvestStagnantAttempts";

/// Status key: the durable-progress token observed after the last attempt.
const SWEEP_HARVEST_PROGRESS_STATUS: &str = "harvestProgress";

/// Status key: the admission guard set once the stagnation budget is spent.
const SWEEP_HARVEST_EXHAUSTED_STATUS: &str = "harvestExhausted";

/// The condition type recorded when the harvest stagnation budget is exhausted.
const SWEEP_HARVEST_STALLED_CONDITION: &str = "HarvestStalled";

/// The identity-fenced state retry delay (`RECONCILE.STATE_RETRY_DELAY_SECONDS`).
fn state_retry(ctx: &HandlerContext) -> Duration {
    Duration::from_secs_f64(ctx.config().reconcile.state_retry_delay_seconds)
}

/// The expired-sweep deletion retry delay (`RECONCILE.TTL_DELETE_RETRY_DELAY_SECONDS`).
fn ttl_retry(ctx: &HandlerContext) -> Duration {
    Duration::from_secs_f64(ctx.config().reconcile.ttl_delete_retry_delay_seconds)
}

/// A Python exception identity — `type(exc).__name__` — paired with the
/// exception body. The harvest commit retries embed `({type}: {body})`
/// exactly the way the oracle's `f"({type(exc).__name__}: {exc})"` does,
/// so the errors those sites format carry the identity through.
#[derive(Debug)]
struct PythonException {
    type_name: &'static str,
    body: String,
}

impl PythonException {
    fn value_error(body: impl Into<String>) -> Self {
        Self {
            type_name: "ValueError",
            body: body.into(),
        }
    }

    fn type_error(body: impl Into<String>) -> Self {
        Self {
            type_name: "TypeError",
            body: body.into(),
        }
    }

    fn os_error(body: impl Into<String>) -> Self {
        Self {
            type_name: "OSError",
            body: body.into(),
        }
    }

    /// `orjson.JSONDecodeError` — the name the oracle's `type(exc).__name__`
    /// renders for a decode failure.
    fn json_decode_error(body: impl Into<String>) -> Self {
        Self {
            type_name: "JSONDecodeError",
            body: body.into(),
        }
    }

    /// `aiohttp.ClientConnectorError` — the identity for a connect-level
    /// transport failure (the oracle's dominant case, e.g. a DNS blip).
    fn client_connector_error(body: impl Into<String>) -> Self {
        Self {
            type_name: "ClientConnectorError",
            body: body.into(),
        }
    }

    /// `aiohttp.ClientError` — the caught family name, for transport-class
    /// failures with no finer identity mapping.
    fn client_error(body: impl Into<String>) -> Self {
        Self {
            type_name: "ClientError",
            body: body.into(),
        }
    }

    fn overflow_error(body: impl Into<String>) -> Self {
        Self {
            type_name: "OverflowError",
            body: body.into(),
        }
    }
}

impl std::fmt::Display for PythonException {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}: {}", self.type_name, self.body)
    }
}

/// Map a layout error to the Python exception identity the oracle raises for
/// it: `LayoutError` documents that its dedicated variants mirror the
/// owner's `ValueError` refusals and that `OSError` maps to
/// `LayoutError::Io`.
fn layout_exception(error: aiperf_results::results_layout::LayoutError) -> PythonException {
    match error {
        aiperf_results::results_layout::LayoutError::Io(error) => {
            PythonException::os_error(error.to_string())
        }
        other => PythonException::value_error(other.to_string()),
    }
}

/// Python's `int(value)` for a JSON value: a bool IS an int (`True` → 1), a float truncates
/// toward zero, and a string parses under CPython's decimal grammar.
/// `Value::as_i64` does none of that — a string `"3"` reads as `None` there,
/// and the harvest would retry forever on a manifest the Python accepts.
///
/// The `Err` carries the CPython exception identity and body — `TypeError`
/// for a non-string/non-number, `ValueError` for an unparsable literal —
/// which the callers' retry messages embed the way `{type(exc).__name__}:
/// {exc}` does. Two gaps, both needing a hostile or broken producer:
/// CPython's unbounded integers (a value past the i64 range is refused with
/// `OverflowError` — the identity `int(float('inf'))` raises — not widened;
/// the marker schema's fields are i64) and Unicode decimal digits (only
/// ASCII parses here).
fn python_int(value: &Value) -> Result<i64, PythonException> {
    match value {
        Value::Bool(boolean) => Ok(i64::from(*boolean)),
        Value::Number(number) => {
            if let Some(integer) = number.as_i64() {
                return Ok(integer);
            }
            if let Some(unsigned) = number.as_u64() {
                return i64::try_from(unsigned).map_err(|_| {
                    PythonException::overflow_error(format!(
                        "int() result exceeds the i64 range: {}",
                        aiperf_core::cpython_compat::repr::value_repr(value)
                    ))
                });
            }
            let Some(float) = number.as_f64() else {
                return Err(PythonException::overflow_error(
                    "number is not representable as a double",
                ));
            };
            // int() truncates toward zero. NaN and the infinities cannot come
            // from a JSON document; the open interval keeps `-2^63` (i64::MIN
            // is reachable) while excluding the first unrepresentable float.
            if !(float > -9_223_372_036_854_775_808.0 && float < 9_223_372_036_854_775_808.0) {
                return Err(PythonException::overflow_error(format!(
                    "int() result exceeds the i64 range: {}",
                    aiperf_core::cpython_compat::repr::value_repr(value)
                )));
            }
            #[allow(clippy::cast_possible_truncation)] // the truncation IS int()
            Ok(float.trunc() as i64)
        }
        Value::String(text) => parse_python_int_str(text),
        other => Err(PythonException::type_error(format!(
            "int() argument must be a string, a bytes-like object or a real number, not '{}'",
            python_type_name(other)
        ))),
    }
}

/// CPython's `int(str)` base-10 grammar: surrounding ASCII whitespace, one
/// optional sign, and digits with single underscores BETWEEN them (PEP 515).
fn parse_python_int_str(text: &str) -> Result<i64, PythonException> {
    let invalid = || {
        PythonException::value_error(format!(
            "invalid literal for int() with base 10: {}",
            aiperf_core::cpython_compat::repr::python_repr_str(text)
        ))
    };
    let trimmed =
        text.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c'));
    let digits = trimmed.strip_prefix(['-', '+']).unwrap_or(trimmed);
    // Every underscore-separated part must be a nonempty run of ASCII digits:
    // "1_000" parses, "_1", "1_", and "1__0" do not.
    if digits.is_empty()
        || !digits
            .split('_')
            .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
    {
        return Err(invalid());
    }
    let compact: String = digits.chars().filter(|c| *c != '_').collect();
    let signed = if trimmed.starts_with('-') {
        format!("-{compact}")
    } else {
        compact
    };
    // CPython never fails on magnitude; the port's fields are i64, and the
    // refusal takes the closest oracle identity (`OverflowError`).
    signed.parse::<i64>().map_err(|_| {
        PythonException::overflow_error(format!(
            "int() result exceeds the i64 range: {}",
            aiperf_core::cpython_compat::repr::python_repr_str(text)
        ))
    })
}

/// The Python type name CPython's `int()` error message uses for a JSON value.
fn python_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(number) if number.as_i64().is_some() || number.as_u64().is_some() => "int",
        Value::Number(_) => "float",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// The cycle's timestamp in the operator's microsecond RFC 3339 format,
/// from the injected clock.
fn now_timestamp(ctx: &HandlerContext) -> String {
    format_timestamp(chrono::DateTime::from_timestamp_nanos(
        ctx.clock().now_utc_ns(),
    ))
}

/// The cancel-mirror condition's whole-second `strftime("%Y-%m-%dT%H:%M:%SZ")`.
/// The create/rejection paths deliberately use the
/// microsecond [`now_timestamp`] instead — the two writers differ in Python
/// and the difference is observable.
fn whole_second_timestamp(ctx: &HandlerContext) -> String {
    let nanos = ctx.clock().now_utc_ns();
    chrono::DateTime::from_timestamp(
        nanos.div_euclid(1_000_000_000),
        u32::try_from(nanos.rem_euclid(1_000_000_000)).unwrap_or(0),
    )
    .map(|instant| instant.format("%Y-%m-%dT%H:%M:%SZ").to_string())
    .unwrap_or_default()
}

/// An `Api<DynamicObject>` over one selector in one namespace.
fn dynamic_api(
    ctx: &HandlerContext,
    namespace: &str,
    selector: &ResourceSelector,
) -> Api<DynamicObject> {
    Api::namespaced_with(ctx.client().clone(), namespace, &api_resource(selector))
}

/// A core/v1 resource reference for the create-or-adopt helper.
fn core_resource(kind: &str, plural: &str) -> ApiResource {
    ApiResource::from_gvk_with_plural(&GroupVersionKind::gvk("", "v1", kind), plural)
}

/// Render a kube failure the way the Python messages embed the exception:
/// `({status}): {reason}` for an apiserver rejection — the shape this module's
/// identity/TTL/cancel/create messages use — redacted otherwise. The oracle is
/// not self-consistent: the durable-publication retry (see
/// `publication_rejection_detail`) puts the colon INSIDE the
/// parenthesis. Each call site keeps its own Python spelling.
fn api_detail(error: &kube::Error) -> String {
    match error {
        kube::Error::Api(response) => format!(
            "({}): {}",
            response.code,
            api_exception_reason(response.code, &response.reason)
        ),
        other => aiperf_core::model::exchange::redact::redact_diagnostic(other.to_string()),
    }
}

/// The oracle embeds the apiserver rejection as `({status}: {reason})` —
/// the colon inside the parenthesis, unlike this module's other messages.
fn publication_rejection_detail(response: &kube::error::ErrorResponse) -> String {
    format!(
        "({}: {})",
        response.code,
        api_exception_reason(response.code, &response.reason)
    )
}

/// The transport half of the durable-publication retry:
/// the oracle catches `(aiohttp.ClientError, ConnectionError, TimeoutError)`
/// and renders `({type(exc).__name__}: {exc})`. kube surfaces connect and
/// timeout failures through its `Service`/`HyperError` variants without
/// aiohttp's connector/timeout granularity, so the port takes the dominant
/// identity — `ClientConnectorError`, the connect failure — and the caught
/// family name for the rest. The body stays redacted where the oracle's
/// `{exc}` is not: aiohttp's exception text embeds the connection details,
/// which can carry a credential-bearing URL.
fn publication_transport_detail(error: &kube::Error) -> String {
    let body = aiperf_core::model::exchange::redact::redact_diagnostic(error.to_string());
    let exception = match error {
        kube::Error::Service(_) | kube::Error::HyperError(_) => {
            PythonException::client_connector_error(body)
        }
        _ => PythonException::client_error(body),
    };
    format!("({exception})")
}

/// The read half of the harvest identity fence: the JobSet's exact owner
/// triple does not match this callback's sweep identity.
enum IdentityRead {
    /// The JobSet is owned by another sweep incarnation (`_StaleSweepCallback`).
    Stale(String),
    /// A transient read failure (`kopf.TemporaryError`).
    Retry(HandlerError),
}

// ---------------------------------------------------------------------------
// Create
// ---------------------------------------------------------------------------

/// The K8s-wrapper fields of one admitted sweep spec.
struct KubernetesTemplate {
    image: String,
    resource_mode: ResourceMode,
    pod_template: Value,
}

/// Read only the K8s-owned wrapper fields, never benchmark/sweep authoring.
///
/// Refusals are recorded as invalid specs before any native validation or
/// Kubernetes provisioning, including when admission was bypassed.
fn kubernetes_template(spec: &Value) -> Result<KubernetesTemplate, HandlerError> {
    let image = spec
        .get("image")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let Some(image) = image else {
        return Err(HandlerError::permanent("image is required"));
    };
    // `spec.get("resourceMode", "burstable")`: the default applies only when
    // the key is ABSENT — an explicit null is not in the accepted set.
    let resource_mode = match spec.get("resourceMode") {
        None => ResourceMode::Burstable,
        Some(value) => match value.as_str().and_then(ResourceMode::parse) {
            Some(mode) => mode,
            None => {
                return Err(HandlerError::permanent(
                    "resourceMode must be one of guaranteed, burstable, or none",
                ));
            }
        },
    };
    // Validate in the operator even when the optional admission webhook was
    // unavailable. Python validates the closed PodTemplateConfig before its
    // builder reads the raw template.
    let pod_template = spec
        .get("podTemplate")
        .or_else(|| spec.get("pod_template"))
        .cloned()
        .unwrap_or_else(|| json!({}));
    let validated = PodTemplateConfig::from_value_strict(&pod_template)
        .map_err(|error| HandlerError::permanent(error.to_string()))?;
    crate::operator::handlers::create::validate_workload_security(&validated)
        .map_err(HandlerError::permanent)?;
    // Render the same alias-normalized keys that strict validation accepted,
    // without adding unset defaults to the oracle's raw template projection.
    let fields = pod_template
        .as_object()
        .ok_or_else(|| HandlerError::permanent("podTemplate must be an object"))?;
    let pod_template = Value::Object(
        fields
            .iter()
            .map(|(key, value)| {
                (
                    aiperf_core::kubernetes_contracts::to_camel(key),
                    value.clone(),
                )
            })
            .collect(),
    );
    Ok(KubernetesTemplate {
        image: image.to_owned(),
        resource_mode,
        pod_template,
    })
}

/// Derive the storage identity and fence it against the epoch grammar.
///
/// A missing/unparseable `metadata.creationTimestamp` is NOT a rejection: in
/// Python `epoch_key_from_body` raises a plain `KeyError`/`ValueError`, which
/// no `except` in `handle` catches, so kopf retries it at the default
/// backoff. [`HandlerError::Unexpected`] is that channel.
fn derive_run_epoch(body: &Value, namespace: &str, name: &str) -> Result<String, HandlerError> {
    let epoch = aiperf_results::results_layout::epoch_key_from_body(body)
        .map_err(|error| HandlerError::unexpected(error.to_string()))?;
    if aiperf_results::results_layout::is_epoch_key(&epoch) {
        return Ok(epoch);
    }
    let created = body.pointer("/metadata/creationTimestamp");
    Err(HandlerError::permanent(format!(
        "AIPerfSweep {namespace}/{name} derived an unstorable run epoch {} from \
         metadata.creationTimestamp {}",
        aiperf_core::cpython_compat::repr::python_repr_str(&epoch),
        value_repr(created.unwrap_or(&Value::Null)),
    )))
}

/// Expose an admission failure through status and an event.
///
/// Stages `phase=Failed`, `status.error`, `completionTime`, and exactly two
/// conditions, then posts the `SweepRejected` warning through the raw
/// `kopf.event` entrypoint — gated by `posting.enabled`
/// only, never the posting level. The staged patch survives the
/// [`HandlerError::Permanent`] the caller then returns — kopf applies the
/// accumulated patch on a permanent failure, and the engine matches that.
fn record_permanent_rejection(ctx: &HandlerContext, args: &HandlerArgs, message: &str) {
    let now = now_timestamp(ctx);
    let truncated: String = message.chars().take(REJECTION_MESSAGE_MAX_CHARS).collect();
    {
        let mut patch = args.patch.borrow_mut();
        patch.set_status("phase", json!("Failed"));
        patch.set_status("error", json!(message));
        patch.set_status("completionTime", json!(now));
        patch.set_status(
            "conditions",
            json!([
                {"type": "ConfigValid", "status": "True", "reason": "SpecValid",
                 "message": "The AIPerfSweep specification is structurally valid.",
                 "lastTransitionTime": now},
                {"type": "Failed", "status": "True", "reason": "SweepRejected",
                 "message": truncated, "lastTransitionTime": now},
            ]),
        );
    }
    tracing::error!(message = %message, "AIPerfSweep rejected");
    args.events
        .event(&args.body, EventType::Warning, "SweepRejected", message);
}

/// Surface structural validation failures like Python's `_record_spec_invalid`.
///
/// Mirrors [`record_permanent_rejection`]'s diagnostic half: the oracle's
/// `_record_permanent_rejection` logs and posts the `SweepRejected` warning
/// for every rejection, so a structurally invalid sweep
/// shows up in `kubectl describe` rather than only in its status.
fn record_spec_invalid(ctx: &HandlerContext, args: &HandlerArgs, error: &str) {
    let now = now_timestamp(ctx);
    let message = format!("Invalid spec: {error}");
    let detail: String = error.chars().take(REJECTION_MESSAGE_MAX_CHARS).collect();
    let failed: String = message.chars().take(REJECTION_MESSAGE_MAX_CHARS).collect();
    {
        let mut patch = args.patch.borrow_mut();
        patch.set_status("phase", json!("Failed"));
        patch.set_status("error", json!(message));
        patch.set_status("completionTime", json!(now));
        patch.set_status(
            "conditions",
            json!([
                {"type": "ConfigValid", "status": "False", "reason": "SpecInvalid",
                 "message": detail, "lastTransitionTime": now},
                {"type": "Failed", "status": "True", "reason": "SpecInvalid",
                 "message": failed, "lastTransitionTime": now},
            ]),
        );
    }
    tracing::error!(message = %message, "AIPerfSweep rejected");
    args.events
        .event(&args.body, EventType::Warning, "SweepRejected", &message);
}

/// Native-validation failure classes.
enum SweepValidationError {
    /// Exit code 2 (or a deterministic resource-cap abort): permanent
    /// rejection; `summary` is the closed, value-free diagnostic digest.
    Rejected {
        /// The bounded `path: code` summary.
        summary: String,
    },
    /// The validator's response violated its closed contract.
    Protocol,
    /// Binary resolution escapes the typed validator catches to default backoff.
    Resolution(String),
    /// The validator process could not be run or did not complete safely.
    Transport(String),
    /// The admitted CR's identity binding is invalid or unserializable —
    /// Python's plain `ValueError` out of `identity_projected_request`, which
    /// no caller catches, so it maps to the generic retry, never a rejection.
    Identity(String),
}

/// Validate one admitted AIPerfSweep through the private native
/// `--kube-validate-sweep` role.
async fn validate_admitted_sweep(
    ctx: &HandlerContext,
    body: &Value,
) -> Result<(), SweepValidationError> {
    let request_body = native_role::identity_projected_request(body, cr::SWEEP_KIND)
        .map_err(SweepValidationError::Identity)?;
    let request = serde_json::to_vec(&request_body)
        .map_err(|error| SweepValidationError::Identity(error.to_string()))?;
    if request.len() > MAX_VALIDATION_REQUEST_BYTES {
        return Err(SweepValidationError::Rejected {
            summary: "sweep: too_large".to_owned(),
        });
    }
    let binary = ctx.native_binary().map_err(|error| {
        SweepValidationError::Resolution(aiperf_core::model::exchange::redact::redact_diagnostic(
            error.to_string(),
        ))
    })?;
    let outcome = native_role::run_bounded_native_role(
        ctx.clock(),
        &binary,
        &["--kube-validate-sweep"],
        &request,
        MAX_VALIDATION_RESPONSE_BYTES,
        MAX_VALIDATION_STDERR_BYTES,
        VALIDATION_TIMEOUT_SECONDS,
        VALIDATOR_ROLE_LABEL,
    )
    .await
    .map_err(|error| match error {
        native_role::NativeRoleError::ResponseTooLarge(_) => SweepValidationError::Protocol,
        native_role::NativeRoleError::Transport(message) => {
            SweepValidationError::Transport(message)
        }
    })?;
    if outcome.return_code == 0 {
        // Exit 0 is only a verdict together with an acknowledgement bound to
        // this request: a drifted or misdirected child must not provision.
        return native_role::verify_sweep_materialization_ack(
            &outcome.stdout,
            &request,
            &request_body,
        )
        .map(drop)
        .map_err(|mismatch| {
            tracing::warn!(
                mismatch = %mismatch,
                "native sweep validator acknowledgement violated its private contract"
            );
            SweepValidationError::Protocol
        });
    }
    // A deterministic abort from an allocation not stopped by earlier fuel
    // guards would recur on every retry, so it is a permanent rejection, never
    // a transport failure the operator would retry forever.
    if native_role::is_capped_allocation_abort(outcome.return_code, &outcome.stderr) {
        return Err(SweepValidationError::Rejected {
            summary: "sweep: too_large".to_owned(),
        });
    }
    if outcome.return_code == 2 {
        // A malformed rejection payload is not a different failure mode than
        // "no diagnostics available": fall back to the fixed generic summary
        // rather than reporting a protocol violation.
        let summary = match native_role::parse_kube_config_rejection(
            &outcome.stdout,
            MAX_VALIDATION_RESPONSE_BYTES,
        ) {
            Some((diagnostics, truncated)) if !diagnostics.is_empty() => {
                native_role::summarize_kube_config_rejection_diagnostics(&diagnostics, truncated)
            }
            _ => "sweep: invalid".to_owned(),
        };
        return Err(SweepValidationError::Rejected { summary });
    }
    Err(SweepValidationError::Transport(validator_exit_message(
        outcome.return_code,
        &outcome.stderr,
    )))
}

/// The validator's non-contract exit message.
///
/// The stderr goes through [`aiperf_core::model::exchange::redact::redact_error_detail`], the
/// same projection the HTTP sweep validator applies to its own stderr. The
/// oracle's `redact_string` leaves URL userinfo (`user:pass@host`) in the
/// message verbatim; this message lands in the operator's logs and retry
/// state, so the credential-bearing form is not reproduced.
fn validator_exit_message(return_code: i32, stderr: &[u8]) -> String {
    let diagnostics = aiperf_core::model::exchange::redact::redact_error_detail(
        String::from_utf8_lossy(stderr).trim(),
    );
    if diagnostics.is_empty() {
        format!("{VALIDATOR_ROLE_LABEL} exited with code {return_code}")
    } else {
        format!("{VALIDATOR_ROLE_LABEL} exited with code {return_code}: {diagnostics}")
    }
}

/// Which create-or-adopt call site failed; the Python messages name the
/// typed-resource and JobSet paths differently.
enum ProvisionKind {
    /// ServiceAccount/Role/RoleBinding/Secret (`_create_or_skip_409`).
    Typed,
    /// The sweep-controller JobSet (`_create_or_skip_409_custom`).
    JobSet,
}

/// Map a create-or-adopt failure to the Python retry/permanent classes.
///
/// The post-409 identity block is Python's inner `except ApiException`: every
/// apiserver rejection there — the re-read's, of ANY status, or the owner
/// check's synthetic 409 — is the stale-replacement retry at the STATE_RETRY
/// delay, carried here as [`KubeOpError::StaleReplacement`]. A transport
/// failure in that block escapes the Python handler uncaught, so
/// [`KubeOpError::IdentityReadTransport`] takes the generic-backoff channel.
/// The create call's own non-409 rejections and transport failures carry the
/// CREATE_HARVEST delay. A foreign owner is permanent.
fn provision_error(ctx: &HandlerContext, kind: ProvisionKind, error: KubeOpError) -> HandlerError {
    let (create_what, stale_what) = match kind {
        ProvisionKind::Typed => ("create", "resource"),
        ProvisionKind::JobSet => ("JobSet create", "JobSet"),
    };
    match error {
        KubeOpError::ForeignOwnership(message) => HandlerError::permanent(message),
        KubeOpError::StaleReplacement(reason) => HandlerError::temporary(
            format!("waiting for stale {stale_what} replacement: {reason}"),
            state_retry(ctx),
        ),
        KubeOpError::IdentityReadTransport(detail) => HandlerError::unexpected(detail),
        KubeOpError::Api(EngineError::Api(rejection)) => HandlerError::temporary(
            format!(
                "apiserver rejected {create_what} ({}): {}",
                rejection.code,
                api_exception_reason(rejection.code, &rejection.reason)
            ),
            harvest_retry(ctx),
        ),
        KubeOpError::Api(EngineError::Transport(detail)) => HandlerError::temporary(
            format!("apiserver unreachable during {create_what}: {detail}"),
            harvest_retry(ctx),
        ),
        KubeOpError::Api(other) => HandlerError::unexpected(other),
    }
}

/// Create the least-privilege service account set used by one sweep
/// controller: ServiceAccount, Role,
/// RoleBinding, then the empty mutable staging Secret.
async fn provision_rbac(
    ctx: &HandlerContext,
    spec: &SweepControllerSpec,
) -> Result<(), HandlerError> {
    // Every derived name is validated before any create. A name the apiserver
    // would refuse is a deterministic contract violation: it is recorded as a
    // permanent rejection rather than retried forever behind a temporary error
    // (the Python AIPerf operator's `ValueError` takes the generic retry
    // channel, which never converges for a name that is too long).
    spec.validate_derived_names()
        .map_err(|error| HandlerError::permanent(error.to_string()))?;
    let secret = spec
        .staging_secret()
        .map_err(|error| HandlerError::permanent(error.to_string()))?;
    kube_ops::create_idempotent_custom_object(
        ctx,
        &core_resource("ServiceAccount", "serviceaccounts"),
        &spec.namespace,
        &spec.service_account(),
    )
    .await
    .map_err(|error| provision_error(ctx, ProvisionKind::Typed, error))?;
    kube_ops::create_idempotent_role(ctx, &spec.namespace, &spec.role())
        .await
        .map_err(|error| provision_error(ctx, ProvisionKind::Typed, error))?;
    kube_ops::create_idempotent_role_binding(ctx, &spec.namespace, &spec.role_binding())
        .await
        .map_err(|error| provision_error(ctx, ProvisionKind::Typed, error))?;
    kube_ops::create_idempotent_custom_object(
        ctx,
        &core_resource("Secret", "secrets"),
        &spec.namespace,
        &secret,
    )
    .await
    .map_err(|error| provision_error(ctx, ProvisionKind::Typed, error))
}

/// Create one parent-bound JobSet running the private native role.
async fn create_sweep_controller_jobset(
    ctx: &HandlerContext,
    spec: &SweepControllerSpec,
) -> Result<(), HandlerError> {
    let manifest = spec.to_k8s_manifest();
    let resource = ApiResource::from_gvk_with_plural(
        &GroupVersionKind::gvk(
            jobset_vocabulary::GROUP,
            jobset_vocabulary::VERSION,
            "JobSet",
        ),
        jobset_vocabulary::PLURAL,
    );
    kube_ops::create_idempotent_custom_object(ctx, &resource, &spec.namespace, &manifest)
        .await
        .map_err(|error| provision_error(ctx, ProvisionKind::JobSet, error))
}

/// Provision the parent-bound native controller without parsing its input.
pub async fn on_create(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let namespace = args.namespace().unwrap_or("").to_owned();
    let name = args.name().to_owned();
    let spec = args.spec().cloned().unwrap_or(Value::Null);

    // K8s-wrapper validation, epoch derivation, and the epoch fence. The
    // permanent rejections are recorded on the status; the epoch-derivation
    // failure (no creationTimestamp) is Python's uncaught `KeyError`, the
    // generic retry.
    let template = match kubernetes_template(&spec) {
        Ok(template) => template,
        Err(error) => {
            record_spec_invalid(ctx, &args, &error.to_string());
            return Err(HandlerError::permanent(format!(
                "AIPerfSweep spec invalid: {error}"
            )));
        }
    };
    let epoch = match derive_run_epoch(&args.body, &namespace, &name) {
        Ok(epoch) => epoch,
        Err(error) => {
            if matches!(error, HandlerError::Permanent { .. }) {
                record_permanent_rejection(ctx, &args, &error.to_string());
            }
            return Err(error);
        }
    };

    let Some(sweep_uid) = args.uid().filter(|uid| !uid.is_empty()).map(str::to_owned) else {
        let message = "AIPerfSweep metadata.uid is required";
        record_permanent_rejection(ctx, &args, message);
        return Err(HandlerError::permanent(message));
    };
    // `isinstance(generation, int) and not isinstance(generation, bool) and
    // generation >= 1`: serde's `as_i64` already excludes bools and floats.
    let generation = args
        .body
        .pointer("/metadata/generation")
        .and_then(Value::as_i64)
        .filter(|generation| *generation >= 1);
    let Some(generation) = generation else {
        let message = "AIPerfSweep metadata.generation is required";
        record_permanent_rejection(ctx, &args, message);
        return Err(HandlerError::permanent(message));
    };

    match validate_admitted_sweep(ctx, &args.body).await {
        Ok(()) => {}
        Err(SweepValidationError::Rejected { summary }) => {
            let message = format!(
                "Native Config-v2 or sweep-plan validation rejected the admitted AIPerfSweep ({summary})"
            );
            record_spec_invalid(ctx, &args, &message);
            return Err(HandlerError::permanent(format!(
                "AIPerfSweep spec invalid: {message}"
            )));
        }
        Err(SweepValidationError::Protocol) => {
            let message = "Native AIPerfSweep validation response violated its private contract";
            record_permanent_rejection(ctx, &args, message);
            return Err(HandlerError::permanent(message));
        }
        Err(SweepValidationError::Transport(error)) => {
            tracing::warn!(
                namespace,
                name,
                error,
                "Transient native sweep validator failure"
            );
            return Err(HandlerError::temporary(
                format!("Native AIPerfSweep validator unavailable: {error}"),
                harvest_retry(ctx),
            ));
        }
        Err(SweepValidationError::Identity(error) | SweepValidationError::Resolution(error)) => {
            return Err(HandlerError::unexpected(error));
        }
    }

    {
        let mut patch = args.patch.borrow_mut();
        patch.set_status("phase", json!("Pending"));
        patch.set_status("completedRuns", json!(0));
        patch.set_status("failedRuns", json!(0));
        // `int(epoch)`: the epoch passed the digit grammar, so it parses.
        patch.set_status(
            "runEpoch",
            json!(epoch.parse::<i64>().map_err(HandlerError::unexpected)?),
        );
        patch.set_status("startedAt", json!(now_timestamp(ctx)));
        patch.set_status("apiUrl", json!(sweep_api_url(ctx, &namespace, &name)));
    }

    let controller = SweepControllerSpec {
        name: name.clone(),
        namespace: namespace.clone(),
        sweep_uid: sweep_uid.clone(),
        generation,
        epoch: epoch.clone(),
        image: template.image,
        // The oracle prefers `pod_template["imagePullPolicy"]` and falls back to
        // the spec-level one, but the CRD's `spec.podTemplate`
        // is a typed object that rejects that field, so only the spec-level policy
        // is reachable;
        // podTemplate has no imagePullPolicy field.
        //
        // The value is canonicalized here exactly as the AIPerfJob path does it
        // (`create.rs`): the CRD admits a case-insensitive spelling, but the
        // rendered PodSpec does not — Kubernetes accepts only `Always`,
        // `IfNotPresent` and `Never`, so passing the authored spelling through
        // verbatim fails at Job creation with no admission-time diagnostic.
        image_pull_policy: spec
            .get("imagePullPolicy")
            .filter(|value| !value.is_null())
            .map(|value| {
                let authored = value
                    .as_str()
                    .ok_or_else(|| "imagePullPolicy must be a string".to_owned())?;
                parse_image_pull_policy(authored)
                    .map(|policy| Value::from(policy.as_str()))
                    .map_err(|error| error.to_string())
            })
            .transpose()
            .map_err(HandlerError::permanent)?,
        resource_mode: template.resource_mode,
        pod_template: template.pod_template,
        operator_base_url: ctx.config().service.base_url.clone(),
        environment: ctx.manifest().clone(),
    };
    let provisioned = match provision_rbac(ctx, &controller).await {
        Ok(()) => create_sweep_controller_jobset(ctx, &controller).await,
        Err(error) => Err(error),
    };
    if let Err(error) = provisioned {
        if matches!(error, HandlerError::Permanent { .. }) {
            record_permanent_rejection(ctx, &args, &error.to_string());
        }
        return Err(error);
    }

    let jobset_name = controller.jobset_name();
    // `controller_dns_name` validates the RFC 1123 shape of both inputs
    // because the value is fed into URLs; a valid CR name and namespace
    // cannot fail it, so a failure here is the uncaught-exception channel.
    let controller_host = names::controller_dns_name(&jobset_name, &namespace)
        .map_err(|error| HandlerError::unexpected(error.to_string()))?;
    {
        let mut patch = args.patch.borrow_mut();
        patch.set_status(
            "runtimeRef",
            json!({
                "jobSetName": jobset_name,
                "sweepControllerHost": controller_host,
            }),
        );
        patch.set_status("observedGeneration", json!(generation));
    }
    tracing::info!(namespace, name, "AIPerfSweep created");
    Ok(None)
}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

/// Stamp `status.observedGeneration` from the callback's snapshot.
///
/// Both lifecycle mirrors do this unconditionally, staging it on every
/// cancel/ttl update, terminal or not. The value goes
/// through Python's `int()` — a bool is 0/1, a float truncates, a decimal
/// string parses — and an uncoercible value raises where no `except` catches
/// it: the generic-backoff channel, not a silent skip.
fn acknowledge_generation(args: &HandlerArgs) -> Result<(), HandlerError> {
    let Some(generation) = args
        .body
        .pointer("/metadata/generation")
        .filter(|value| !value.is_null())
    else {
        return Ok(());
    };
    let generation = python_int(generation).map_err(HandlerError::unexpected)?;
    args.patch
        .borrow_mut()
        .set_status("observedGeneration", json!(generation));
    Ok(())
}

/// Mirror `spec.cancel` into `status.conditions[Cancelling]`.
///
/// On cancel=true: append (or replace) a `Cancelling=True` condition. On
/// cancel=false: clear any existing Cancelling condition (the sticky-flag
/// fix). Terminal parent phases skip the mirror entirely. The
/// sweep-controller pod observes `spec.cancel` via its own poll; this handler
/// is display-only.
pub async fn on_cancel(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let spec = args.spec().cloned().unwrap_or(Value::Null);
    // `bool(spec.get("cancel"))` — Python truthiness, so a non-empty string
    // (even "false") cancels, exactly as the Python mirror.
    let cancelling = spec.get("cancel").is_some_and(value_is_truthy);
    let status = args.body.get("status").cloned().unwrap_or(Value::Null);
    let phase = status.get("phase").and_then(Value::as_str).unwrap_or("");

    if !TERMINAL_PHASES.contains(&phase) {
        let existing = status
            .get("conditions")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut new_conditions: Vec<Value> = existing
            .iter()
            .filter(|condition| condition.get("type").and_then(Value::as_str) != Some("Cancelling"))
            .cloned()
            .collect();
        if cancelling {
            new_conditions.push(json!({
                "type": "Cancelling",
                "status": "True",
                "reason": "UserRequested",
                "message": "spec.cancel set to true",
                // Whole-second `strftime`, NOT the microsecond
                // `format_timestamp` the create path uses.
                "lastTransitionTime": whole_second_timestamp(ctx),
            }));
            args.patch
                .borrow_mut()
                .set_status("conditions", Value::Array(new_conditions));
        } else if new_conditions.len() != existing.len() {
            args.patch
                .borrow_mut()
                .set_status("conditions", Value::Array(new_conditions));
        }
    }

    acknowledge_generation(&args)?;
    Ok(None)
}

/// Acknowledge a parent-sweep TTL update consumed by the reaper timer:
/// bumps `status.observedGeneration` only.
pub async fn acknowledge_ttl_update(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let _ = ctx;
    acknowledge_generation(&args)?;
    Ok(None)
}

/// The results-service URL stamped into `status.apiUrl` for one sweep.
fn sweep_api_url(ctx: &HandlerContext, namespace: &str, name: &str) -> String {
    format!(
        "{}/api/v1/sweeps/{namespace}/{name}",
        ctx.config().service.base_url.trim_end_matches('/')
    )
}

/// Re-stamp a stale `status.apiUrl` on a live sweep when the operator starts.
///
/// The create handler stamps the URL once, so a sweep created under an older
/// chart (or an older results-service base URL) would otherwise keep a dead
/// address for the rest of its life. The Python AIPerf operator rewrites the
/// URL on every child-phase rollup tick; the native rollup runs in the
/// sweep-controller pod and has no operator base URL, so the operator repairs
/// it from the initial listing instead. The operator's base URL only changes
/// with an operator restart, which is exactly a resume cause. A terminal sweep
/// is left alone: its status is sealed, and a sweep with no phase yet is still
/// inside `on_create`, which stamps the URL itself.
pub async fn heal_api_url(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let status = args.body.get("status").and_then(Value::as_object);
    let phase = status
        .and_then(|status| status.get("phase"))
        .and_then(Value::as_str);
    match phase {
        None => return Ok(None),
        Some(phase) if TERMINAL_PHASES.contains(&phase) => return Ok(None),
        Some(_) => {}
    }
    let expected = sweep_api_url(ctx, args.namespace().unwrap_or(""), args.name());
    let current = status
        .and_then(|status| status.get("apiUrl"))
        .and_then(Value::as_str);
    if current != Some(expected.as_str()) {
        args.patch
            .borrow_mut()
            .set_status("apiUrl", json!(expected));
    }
    Ok(None)
}

/// Re-ingest a terminal sweep's durable archive on operator resume.
///
/// This cache-only path is independent of aggregation completion: terminal
/// sweeps may have no `aggregation.phase`, and replaying harvest would charge
/// attempts, fetch files or delete a JobSet. The archive reader preserves child
/// evidence; the parent verdict is never used to invent variation outcomes.
pub async fn recover_terminal_results(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let namespace = args.namespace().unwrap_or("");
    let name = args.name();
    let is_terminal = |body: &Value| {
        body.pointer("/status/phase")
            .and_then(Value::as_str)
            .is_some_and(|phase| TERMINAL_PHASES.contains(&phase))
    };
    if !is_terminal(&args.body)
        || args
            .body
            .pointer("/metadata/deletionTimestamp")
            .is_some_and(|value| !value.is_null())
        || !aiperf_core::kubernetes_contracts::vocabulary::is_dns_label(namespace)
        || !aiperf_core::kubernetes_contracts::vocabulary::is_dns_subdomain(name)
    {
        return Ok(None);
    }
    let Some(uid) = args.uid().filter(|uid| !uid.is_empty()) else {
        return Ok(None);
    };
    let Some(epoch) = normalized_run_epoch(&args.body)
        .filter(|epoch| aiperf_results::results_layout::is_epoch_key(epoch))
    else {
        return Ok(None);
    };
    let live = match dynamic_api(ctx, namespace, &ResourceSelector::aiperf_sweeps())
        .get_opt(name)
        .await
    {
        Ok(Some(live)) => object_to_value(&live),
        Ok(None) => return Ok(None),
        Err(error) => {
            return Err(HandlerError::temporary(
                format!(
                    "sweep results recovery identity read failed: {}",
                    publication_transport_detail(&error)
                ),
                harvest_retry(ctx),
            ));
        }
    };
    if live.pointer("/metadata/uid").and_then(Value::as_str) != Some(uid)
        || live.pointer("/metadata/name").and_then(Value::as_str) != Some(name)
        || live.pointer("/metadata/namespace").and_then(Value::as_str) != Some(namespace)
        || live
            .pointer("/metadata/deletionTimestamp")
            .is_some_and(|value| !value.is_null())
        || normalized_run_epoch(&live).as_deref() != Some(epoch.as_str())
        || !is_terminal(&live)
    {
        return Ok(None);
    }
    let index = ctx.index_handle();
    let base = ctx.results_dir().to_path_buf();
    let (namespace, name) = (namespace.to_owned(), name.to_owned());
    let result = tokio::task::spawn_blocking(move || {
        index.index_sweep_from_disk(&base, &namespace, &name, &epoch)
    })
    .await;
    match result {
        Ok(Ok(_)) => {}
        Ok(Err(error)) => {
            tracing::warn!(%error, "terminal sweep runs-index recovery failed; durable files remain authoritative")
        }
        Err(error) => {
            tracing::warn!(%error, "terminal sweep runs-index recovery task failed; durable files remain authoritative")
        }
    }
    Ok(None)
}

/// `status.runEpoch` as a decimal string, or `None`.
///
/// Python's `str.isdecimal()` accepts Unicode decimal digits; this accepts
/// ASCII digits only. A Unicode-digit `runEpoch` cannot survive the CRD's
/// `int64` type through the apiserver, so the narrower check changes nothing
/// reachable.
fn normalized_run_epoch(body: &Value) -> Option<String> {
    let value = body.pointer("/status/runEpoch")?;
    // `isinstance(value, bool) or not isinstance(value, (int, str))`.
    if value.is_boolean() {
        return None;
    }
    let normalized = match value {
        Value::Number(number) => number.to_string(),
        Value::String(text) => text.clone(),
        _ => return None,
    };
    // `normalized if normalized.isdecimal() else None`; `""` is not decimal.
    if normalized.is_empty() || !normalized.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    Some(normalized)
}

/// The exact parent owner reference AND all three sweep labels must match.
fn is_owned_child(child: &Value, sweep_name: &str, sweep_uid: &str, run_epoch: &str) -> bool {
    let Some(metadata) = child
        .get("metadata")
        .filter(|metadata| metadata.is_object())
    else {
        return false;
    };
    let has_uid = metadata
        .get("uid")
        .and_then(Value::as_str)
        .is_some_and(|uid| !uid.is_empty());
    if !has_uid {
        return false;
    }
    let owner_match = metadata
        .get("ownerReferences")
        .and_then(Value::as_array)
        .is_some_and(|refs| {
            refs.iter().any(|reference| {
                reference.get("apiVersion").and_then(Value::as_str) == Some(AIPERF_API_VERSION)
                    && reference.get("kind").and_then(Value::as_str) == Some(cr::SWEEP_KIND)
                    && reference.get("name").and_then(Value::as_str) == Some(sweep_name)
                    && reference.get("uid").and_then(Value::as_str) == Some(sweep_uid)
                    && reference.get("controller") == Some(&Value::Bool(true))
            })
        });
    let label_map = metadata.get("labels").and_then(Value::as_object);
    owner_match
        && label_map.is_some_and(|label_map| {
            label_map.get(labels::SWEEP).and_then(Value::as_str) == Some(sweep_name)
                && label_map.get(labels::SWEEP_UID).and_then(Value::as_str) == Some(sweep_uid)
                && label_map
                    .get(labels::SWEEP_RUN_EPOCH)
                    .and_then(Value::as_str)
                    == Some(run_epoch)
        })
}

/// Cooperative-cancel owned children before cascade GC reaps them.
///
/// OwnerReferences will SIGKILL the sweep-controller pod and child AIPerfJobs
/// anyway; flipping each child's `spec.cancel=true` gives them a brief window
/// to write partial results and shut workers down cleanly. Labels narrow
/// discovery, but only an ownerReference matching the deleting sweep's kind,
/// name, and immutable UID authorizes a patch. Listing failures are
/// best-effort; a non-race child patch failure is retried so a transient
/// apiserver error does not immediately cede to cascade deletion.
pub async fn on_delete(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let namespace = args.namespace().unwrap_or("").to_owned();
    let name = args.name().to_owned();
    let Some(uid) = args.uid().filter(|uid| !uid.is_empty()).map(str::to_owned) else {
        // kopf always supplies the uid on a delete; without it no child fence
        // is possible, so there is nothing safe to do.
        tracing::warn!(
            namespace,
            name,
            "AIPerfSweep on_delete without metadata.uid; skipping"
        );
        return Ok(None);
    };
    // No epoch → return immediately, before any apiserver call.
    let Some(run_epoch) = normalized_run_epoch(&args.body) else {
        return Ok(None);
    };
    let selector = format!(
        "{}={name},{}={uid},{}={run_epoch}",
        labels::SWEEP,
        labels::SWEEP_UID,
        labels::SWEEP_RUN_EPOCH
    );
    let api = dynamic_api(ctx, &namespace, &ResourceSelector::aiperf_jobs());
    let children = match api
        .list(&ListParams {
            label_selector: Some(selector),
            ..ListParams::default()
        })
        .await
    {
        Ok(list) => list.items,
        Err(error) => {
            tracing::warn!(
                namespace,
                name,
                error = aiperf_core::model::exchange::redact::redact_diagnostic(error.to_string()),
                "AIPerfSweep on_delete: cooperative-cancel best-effort failed"
            );
            return Ok(None);
        }
    };
    for child in &children {
        let child = object_to_value(child);
        if !is_owned_child(&child, &name, &uid, &run_epoch) {
            continue;
        }
        let metadata = child.get("metadata").cloned().unwrap_or(Value::Null);
        let child_name = metadata
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty());
        let child_uid = metadata.get("uid").and_then(Value::as_str);
        let (Some(child_name), Some(child_uid)) = (child_name, child_uid) else {
            continue;
        };
        let ops = match serde_json::from_value::<json_patch::Patch>(json!([
            {"op": "test", "path": "/metadata/uid", "value": child_uid},
            {"op": "add", "path": "/spec/cancel", "value": true},
        ])) {
            Ok(ops) => ops,
            Err(error) => return Err(HandlerError::unexpected(error)),
        };
        match api
            .patch(child_name, &PatchParams::default(), &Patch::Json::<()>(ops))
            .await
        {
            Ok(_) => {}
            Err(kube::Error::Api(response)) if matches!(response.code, 404 | 409 | 422) => {}
            Err(error @ kube::Error::Api(_)) => {
                return Err(HandlerError::temporary(
                    format!(
                        "apiserver rejected cooperative-cancel patch for {namespace}/{child_name} {}",
                        api_detail(&error)
                    ),
                    state_retry(ctx),
                ));
            }
            Err(error) => {
                return Err(HandlerError::temporary(
                    format!(
                        "apiserver unreachable during cooperative-cancel patch for \
                         {namespace}/{child_name}: {}",
                        aiperf_core::model::exchange::redact::redact_diagnostic(error.to_string())
                    ),
                    state_retry(ctx),
                ));
            }
        }
    }
    Ok(None)
}

/// The configured TTL and current age for
/// a sweep ready to reap, or `None` to skip.
///
/// `now` is the injected clock's reading; the signature stays pure so the
/// harvest-race guard and the timestamp parsing are directly testable.
fn expired_sweep_ttl(body: &Value, now: chrono::DateTime<chrono::Utc>) -> Option<(i64, f64)> {
    let spec = body.get("spec").filter(|spec| spec.is_object())?;
    let ttl = spec
        .get("ttlSecondsAfterFinished")
        .filter(|ttl| !ttl.is_null())?;
    let ttl = ttl.as_f64()?;
    if ttl < 0.0 {
        return None;
    }
    let status = body.get("status").filter(|status| status.is_object());
    let phase = status
        .and_then(|status| status.get("phase"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if !TERMINAL_PHASES.contains(&phase) {
        return None;
    }
    let aggregation = status.and_then(|status| status.get("aggregation"));
    let aggregate_ref = status.and_then(|status| status.get("aggregateRef"));
    let results_available = status.and_then(|status| status.get("resultsAvailable"));
    if aggregation
        .and_then(|aggregation| aggregation.get("phase"))
        .and_then(Value::as_str)
        == Some("Complete")
        && !(results_available == Some(&Value::Bool(true))
            && aggregate_ref.is_some_and(Value::is_object)
            && aggregate_ref
                .and_then(|reference| reference.get("url"))
                .is_some_and(value_is_truthy))
    {
        // A terminal phase is published while the only complete aggregate is
        // still in the sweep-controller's emptyDir. Reaping now can race the
        // operator's sidecar harvest and permanently lose the result. The
        // durable operator-backed ref carries `url`; the live controller ref
        // deliberately does not.
        return None;
    }
    let completed_at = status
        .and_then(|status| status.get("completionTime"))
        .filter(|value| value_is_truthy(value))
        .or_else(|| body.pointer("/metadata/creationTimestamp"))
        .and_then(Value::as_str)?;
    // Native writers emit both Z and explicit RFC 3339 offsets. Use the
    // shared Kubernetes timestamp grammar without appending a second offset,
    // then fall back to the oracle's offset-less-as-UTC reading.
    let finished = crate::operator::handlers::reconcile::timestamp::parse_timestamp(completed_at)
        .or_else(|| parse_offsetless_completed_at(completed_at))?;
    // `total_seconds()` resolves microseconds;
    // `num_milliseconds()` would truncate the sub-millisecond part of the
    // age, which is observable against a fractional `ttlSecondsAfterFinished`.
    let age_seconds = (now - finished).num_microseconds().unwrap_or(i64::MAX) as f64 / 1_000_000.0;
    if age_seconds < ttl {
        return None;
    }
    // Python `int(ttl)` truncates toward zero; `ttl >= 0` here.
    #[allow(clippy::cast_possible_truncation)]
    Some((ttl as i64, age_seconds))
}

/// Parse an offset-less sweep completion time as UTC, as the Python oracle's
/// `datetime.fromisoformat(completed_at.rstrip("Z") + "+00:00")` does.
///
/// Only the offset-less date-time shape is accepted:
/// `YYYY-MM-DD<sep>HH:MM:SS[.digits]` followed by any number of trailing `Z`s.
/// The separator can be any single character, as Python 3.11+
/// `fromisoformat` allows (`T`, `t`, space). Anything carrying an explicit
/// offset is left to `parse_timestamp`; the oracle rejects an explicit offset
/// combined with its appended `+00:00`.
fn parse_offsetless_completed_at(completed_at: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    let naive = completed_at.trim_end_matches('Z');
    let mut chars = naive.char_indices().skip(10);
    let (separator_start, separator) = chars.next()?;
    if separator_start != 10 {
        return None;
    }
    let date = &naive[..separator_start];
    let time = &naive[separator_start + separator.len_utf8()..];
    let digits_at = |text: &str, positions: &[usize]| {
        positions
            .iter()
            .all(|&index| text.as_bytes().get(index).is_some_and(u8::is_ascii_digit))
    };
    let date_shape = digits_at(date, &[0, 1, 2, 3, 5, 6, 8, 9])
        && date.as_bytes()[4] == b'-'
        && date.as_bytes()[7] == b'-';
    let (whole, fraction) = match time.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (time, None),
    };
    let time_shape = whole.len() == 8
        && digits_at(whole, &[0, 1, 3, 4, 6, 7])
        && whole.as_bytes()[2] == b':'
        && whole.as_bytes()[5] == b':'
        && fraction.is_none_or(|fraction| {
            !fraction.is_empty() && fraction.bytes().all(|byte| byte.is_ascii_digit())
        });
    if !(date_shape && time_shape) {
        return None;
    }
    let date = chrono::NaiveDate::parse_from_str(date, "%Y-%m-%d").ok()?;
    let time = chrono::NaiveTime::parse_from_str(time, "%H:%M:%S%.f").ok()?;
    Some(date.and_time(time).and_utc())
}

/// Delete an expired terminal sweep using its immutable UID precondition,
/// driven by the `cleanup_old_sweeps` timer.
///
/// The TTL is computed from the most recent transition into a terminal phase
/// (`status.completionTime` if present, else `metadata.creationTimestamp` as
/// a conservative fallback). Children's own `ttlSecondsAfterFinished` governs
/// their cleanup; the parent only reaps itself.
pub async fn maybe_reap_finished(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let namespace = args.namespace().unwrap_or("").to_owned();
    let name = args.name().to_owned();
    let now = chrono::DateTime::from_timestamp_nanos(ctx.clock().now_utc_ns());
    let Some((ttl, age_seconds)) = expired_sweep_ttl(&args.body, now) else {
        return Ok(None);
    };
    let sweep_uid = args.uid().unwrap_or("").to_owned();
    if sweep_uid.is_empty() {
        tracing::warn!(
            namespace,
            name,
            "AIPerfSweep TTL reaper skipped: metadata.uid is missing"
        );
        return Ok(None);
    }

    let api = dynamic_api(ctx, &namespace, &ResourceSelector::aiperf_sweeps());
    let params = DeleteParams {
        preconditions: Some(Preconditions {
            uid: Some(sweep_uid),
            resource_version: None,
        }),
        ..DeleteParams::default()
    };
    match api.delete(&name, &params).await {
        Ok(_) => {
            tracing::info!(
                namespace,
                name,
                ttl,
                format_args = %format_args!("{age_seconds:.0}"),
                "reaped AIPerfSweep after TTL"
            );
            Ok(None)
        }
        Err(kube::Error::Api(response)) if matches!(response.code, 404 | 409) => Ok(None),
        Err(error @ kube::Error::Api(_)) => Err(HandlerError::temporary(
            format!("apiserver rejected TTL delete {}", api_detail(&error)),
            ttl_retry(ctx),
        )),
        Err(error) => Err(HandlerError::temporary(
            format!(
                "apiserver unreachable during TTL delete: {}",
                aiperf_core::model::exchange::redact::redact_diagnostic(error.to_string())
            ),
            ttl_retry(ctx),
        )),
    }
}

// ---------------------------------------------------------------------------
// The aggregation-complete harvest
//
// The sweep-controller writes its canonical bundle to `/results/...` on an
// `emptyDir`, so the operator must pull it onto its own PVC before the JobSet
// is deleted — otherwise the per-sweep aggregate is lost with the pod.
// ---------------------------------------------------------------------------

/// Resolve the sweep harvest identity.
///
/// `None` means "skip this callback", which the Python expresses as a bare
/// `return` after logging. The identity is the `(runEpoch, metadata.uid)`
/// pair; a stale incarnation or an unowned source JobSet skips rather than
/// retries, because neither can become true on a later tick.
async fn resolve_sweep_harvest_identity(
    ctx: &HandlerContext,
    body: &Value,
    status: &Map<String, Value>,
    name: &str,
    namespace: &str,
) -> Result<Option<(String, String)>, HandlerError> {
    let aggregation = status
        .get("aggregation")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    if aggregation.get("phase").and_then(Value::as_str) != Some("Complete") {
        return Ok(None);
    }
    // `status.get("runEpoch")` then `if epoch is None` — an absent key and a
    // present `null` both skip.
    let Some(epoch) = status.get("runEpoch").filter(|value| !value.is_null()) else {
        tracing::warn!(
            namespace,
            name,
            "AIPerfSweep aggregation Complete with no status.runEpoch; skipping disk persistence"
        );
        return Ok(None);
    };
    let epoch = value_str(epoch);
    // The port's own fence — the Python oracle has none, because it
    // relies on the create handler having validated the epoch it stamped. A
    // status writer is not the operator, and the sweep-controller's
    // ServiceAccount holds `aiperfsweeps/status` patch on its own CR, so this
    // string is tenant-controlled input about to become a directory name.
    // Refusal is a SKIP, not a retry: the honest epoch derives from the
    // immutable `metadata.creationTimestamp`, so a value outside the grammar
    // cannot become valid on a later tick. The JobSet is kept; the CR's TTL
    // reaper owns the cleanup, exactly as for the skips above.
    if !aiperf_results::results_layout::is_epoch_key(&epoch) {
        tracing::warn!(
            namespace,
            name,
            epoch,
            "AIPerfSweep status.runEpoch is not an epoch key; refusing it as a harvest path"
        );
        return Ok(None);
    }
    let sweep_uid = body
        .get("metadata")
        .and_then(|metadata| metadata.get("uid"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    if sweep_uid.is_empty() {
        tracing::warn!(
            namespace,
            name,
            "AIPerfSweep aggregation callback has no metadata.uid; skipping unsafe delayed harvest"
        );
        return Ok(None);
    }
    if !sweep_parent_is_current(ctx, namespace, name, &sweep_uid).await? {
        tracing::info!(
            namespace,
            name,
            sweep_uid,
            "Skipping stale aggregate harvest for AIPerfSweep"
        );
        return Ok(None);
    }
    match owned_sweep_jobset_uid(ctx, namespace, &format!("aiperf-{name}"), name, &sweep_uid).await
    {
        Ok(_) => {}
        Err(IdentityRead::Stale(message)) => {
            tracing::info!(
                namespace,
                name,
                detail = %message,
                "Skipping stale sweep harvest callback"
            );
            return Ok(None);
        }
        Err(IdentityRead::Retry(error)) => return Err(error),
    }
    Ok(Some((epoch, sweep_uid)))
}

/// The exact owned JobSet UID,
/// `Ok(None)` on 404, or [`IdentityRead::Stale`] when a same-named JobSet is
/// owned by a different sweep incarnation.
///
/// Transient reads are [`IdentityRead::Retry`] rather than being mistaken for
/// proof that the source `emptyDir` is gone.
async fn owned_sweep_jobset_uid(
    ctx: &HandlerContext,
    namespace: &str,
    jobset_name: &str,
    sweep_name: &str,
    sweep_uid: &str,
) -> Result<Option<String>, IdentityRead> {
    let api = dynamic_api(ctx, namespace, &ResourceSelector::jobsets());
    let jobset = match api.get_opt(jobset_name).await {
        Ok(Some(jobset)) => object_to_value(&jobset),
        Ok(None) => return Ok(None),
        Err(error @ kube::Error::Api(_)) => {
            return Err(IdentityRead::Retry(HandlerError::temporary(
                format!(
                    "sweep JobSet {namespace}/{jobset_name}: identity read failed {}; retrying",
                    api_detail(&error)
                ),
                harvest_retry(ctx),
            )));
        }
        Err(error) => {
            return Err(IdentityRead::Retry(HandlerError::temporary(
                format!(
                    "sweep JobSet {namespace}/{jobset_name}: identity read failed: {}; retrying",
                    aiperf_core::model::exchange::redact::redact_diagnostic(error.to_string())
                ),
                harvest_retry(ctx),
            )));
        }
    };
    match jobset_identity(&jobset, namespace, jobset_name, sweep_name, sweep_uid) {
        JobsetIdentity::Owned(uid) => Ok(Some(uid)),
        JobsetIdentity::MissingUid => Err(IdentityRead::Retry(HandlerError::temporary(
            format!(
                "sweep JobSet {namespace}/{jobset_name}: identity read returned no \
                 metadata.uid; retrying"
            ),
            harvest_retry(ctx),
        ))),
        JobsetIdentity::Stale(message) => Err(IdentityRead::Stale(message)),
    }
}

/// The owner-fence verdict over a fetched JobSet object.
enum JobsetIdentity {
    /// Owned by this sweep incarnation; carries `str(metadata.uid)`.
    Owned(String),
    /// Owned, but `metadata.uid` is absent or null. Python raises
    /// `kopf.TemporaryError` here — never `None`, which
    /// the callers read as the 404 "JobSet gone" signal.
    MissingUid,
    /// Not owned by this sweep incarnation (`_StaleSweepCallback`).
    Stale(String),
}

/// The exact-owner check, then `str(metadata.uid)`.
fn jobset_identity(
    jobset: &Value,
    namespace: &str,
    jobset_name: &str,
    sweep_name: &str,
    sweep_uid: &str,
) -> JobsetIdentity {
    let metadata = jobset.get("metadata").cloned().unwrap_or(Value::Null);
    let owners = metadata
        .get("ownerReferences")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    // The oracle checks the `apiVersion` too. Without it a JobSet whose
    // ownerReference carries a foreign API version but the same name and uid
    // passes the fence, and `delete_sweep_jobset` then deletes a JobSet this
    // sweep does not own.
    let is_exact_owner = owners.iter().any(|owner| {
        owner.get("apiVersion").and_then(Value::as_str) == Some(AIPERF_API_VERSION)
            && owner.get("kind").and_then(Value::as_str) == Some(cr::SWEEP_KIND)
            && owner.get("name").and_then(Value::as_str) == Some(sweep_name)
            && owner.get("uid").and_then(Value::as_str) == Some(sweep_uid)
            && owner.get("controller").and_then(Value::as_bool) == Some(true)
    });
    if !is_exact_owner {
        return JobsetIdentity::Stale(format!(
            "JobSet {namespace}/{jobset_name} is not owned by AIPerfSweep {sweep_name} uid={sweep_uid}"
        ));
    }
    match metadata.get("uid").filter(|uid| !uid.is_null()) {
        None => JobsetIdentity::MissingUid,
        Some(uid) => JobsetIdentity::Owned(value_str(uid)),
    }
}

/// Whether the sweep's JobSet exists.
async fn sweep_jobset_exists(
    ctx: &HandlerContext,
    namespace: &str,
    jobset_name: &str,
    sweep_name: &str,
    sweep_uid: &str,
) -> Result<bool, IdentityRead> {
    Ok(
        owned_sweep_jobset_uid(ctx, namespace, jobset_name, sweep_name, sweep_uid)
            .await?
            .is_some(),
    )
}

/// The pure half of the parent-is-current check: the fetched
/// CR's `metadata.uid` under Python's rules — absent or null raises
/// `kopf.TemporaryError` (never the "replaced" signal); anything else
/// compares under `str()`.
fn current_parent_uid(current: &Value) -> Option<String> {
    current
        .get("metadata")
        .and_then(|metadata| metadata.get("uid"))
        .filter(|uid| !uid.is_null())
        .map(value_str)
}

/// Whether the CR at this name
/// still carries the UID the callback was invoked for.
async fn sweep_parent_is_current(
    ctx: &HandlerContext,
    namespace: &str,
    name: &str,
    sweep_uid: &str,
) -> Result<bool, HandlerError> {
    let api = dynamic_api(ctx, namespace, &ResourceSelector::aiperf_sweeps());
    match api.get_opt(name).await {
        Ok(Some(current)) => match current_parent_uid(&object_to_value(&current)) {
            // A CR whose read returned no `metadata.uid`
            // raises `kopf.TemporaryError` — it is never the "replaced"
            // signal, which would abandon the harvest and short-circuit the
            // 422 branch of the durable-ref commit.
            None => Err(HandlerError::temporary(
                format!(
                    "AIPerfSweep {namespace}/{name}: identity read returned no metadata.uid; \
                     retrying"
                ),
                harvest_retry(ctx),
            )),
            Some(current_uid) => Ok(current_uid == sweep_uid),
        },
        Ok(None) => Ok(false),
        Err(error @ kube::Error::Api(_)) => Err(HandlerError::temporary(
            format!(
                "AIPerfSweep {namespace}/{name}: identity read failed {}; retrying",
                api_detail(&error)
            ),
            harvest_retry(ctx),
        )),
        Err(error) => Err(HandlerError::temporary(
            format!(
                "AIPerfSweep {namespace}/{name}: identity read failed: {}; retrying",
                aiperf_core::model::exchange::redact::redact_diagnostic(error.to_string())
            ),
            harvest_retry(ctx),
        )),
    }
}

/// The durable sweep aggregate-ref status value.
///
/// The URL is what the results server serves the aggregate from; `host` and
/// `port` are the same endpoint split out for the dashboard, derived with
/// `urlsplit`'s rules — an invalid port raises Python's `ValueError` there,
/// which no caller catches, so it takes the generic-retry channel here.
fn durable_sweep_aggregate_ref(
    ctx: &HandlerContext,
    namespace: &str,
    name: &str,
    epoch: &str,
) -> Result<Value, HandlerError> {
    let base_url = ctx
        .config()
        .service
        .base_url
        .trim_end_matches('/')
        .to_owned();
    let (host, port) = urlsplit_host_port(&base_url)?;
    let api_path =
        format!("/api/v1/sweeps/{namespace}/{name}/epochs/{epoch}/artifacts/aggregate.json");
    Ok(json!({
        "resultsServerHost": host,
        "port": port,
        "apiPath": api_path,
        "url": format!("{base_url}{api_path}"),
    }))
}

/// `urlsplit(base_url)`'s host/port derivation, under
/// the CPython rules that are observable in the stamped ref: `\t`/`\r`/`\n`
/// are removed anywhere in the URL and leading C0 controls and spaces
/// stripped; the scheme is recognized only from `[A-Za-z][A-Za-z0-9+.-]*`
/// before the first `:` and is lowercased; the netloc exists only after
/// `//`; the hostname drops userinfo (last `@`) and IPv6 brackets and is
/// lowercased, falling back to the path's first `:`-free prefix when empty;
/// and the port must be all ASCII digits within 0-65535 — anything else is
/// the `ValueError` the Python caller leaves uncaught (the generic-retry
/// channel here), while an absent, empty, or zero port (all falsy) falls
/// back to the scheme default. Unbalanced IPv6 brackets are urlsplit's own
/// `ValueError("Invalid IPv6 URL")`.
fn urlsplit_host_port(base_url: &str) -> Result<(String, u16), HandlerError> {
    let cleaned: String = base_url
        .chars()
        .filter(|c| !matches!(c, '\t' | '\r' | '\n'))
        .collect();
    let url = cleaned.trim_start_matches(|c: char| c <= '\x20');
    let (scheme, rest) = match url.split_once(':') {
        Some((candidate, after))
            if candidate
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_alphabetic())
                && candidate
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.')) =>
        {
            (candidate.to_ascii_lowercase(), after)
        }
        _ => (String::new(), url),
    };
    // `_splitnetloc`: the netloc ends at the first of '/', '?', '#'.
    let (netloc, after_netloc) = match rest.strip_prefix("//") {
        Some(after_slashes) => {
            let end = after_slashes
                .find(['/', '?', '#'])
                .unwrap_or(after_slashes.len());
            (&after_slashes[..end], &after_slashes[end..])
        }
        None => ("", rest),
    };
    if netloc.contains('[') != netloc.contains(']') {
        return Err(HandlerError::unexpected("Invalid IPv6 URL"));
    }
    // The path drops the query and fragment.
    let path = after_netloc
        .split(['?', '#'])
        .next()
        .unwrap_or(after_netloc);
    // `_hostinfo`: userinfo goes at the LAST '@'; a '[' starts a bracketed
    // host ending at ']', with the port after the remainder's first ':';
    // otherwise host and port split at the FIRST ':' (so "a:80:90" leaves
    // the port "80:90", which is invalid).
    let hostinfo = netloc.rsplit('@').next().unwrap_or(netloc);
    let (hostname, port_text) = match hostinfo.find('[') {
        Some(open) => {
            let bracketed = &hostinfo[open + 1..];
            let (host, remainder) = match bracketed.find(']') {
                Some(close) => (&bracketed[..close], &bracketed[close + 1..]),
                None => (bracketed, ""),
            };
            let port = match remainder.find(':') {
                Some(colon) => &remainder[colon + 1..],
                None => "",
            };
            (host, port)
        }
        None => match hostinfo.find(':') {
            Some(colon) => (&hostinfo[..colon], &hostinfo[colon + 1..]),
            None => (hostinfo, ""),
        },
    };
    // `parsed.port`: None when absent or empty, otherwise all ASCII digits
    // and within range — `int()`-style coercion is NOT applied to "+80" or
    // " 80" (the isdigit check rejects both), and a huge digit string is the
    // range error, not a parse error.
    let port = if port_text.is_empty() {
        None
    } else if port_text.bytes().all(|b| b.is_ascii_digit()) {
        match port_text
            .parse::<u32>()
            .ok()
            .and_then(|port| u16::try_from(port).ok())
        {
            Some(port) => Some(port),
            None => return Err(HandlerError::unexpected("Port out of range 0-65535")),
        }
    } else {
        return Err(HandlerError::unexpected(format!(
            "Port could not be cast to integer value as {}",
            aiperf_core::cpython_compat::repr::python_repr_str(port_text)
        )));
    };
    // `parsed.hostname or parsed.path.split(":", 1)[0]`.
    let host = if hostname.is_empty() {
        path.split(':').next().unwrap_or(path).to_owned()
    } else {
        hostname.to_ascii_lowercase()
    };
    // `parsed.port or (443 if parsed.scheme == "https" else 80)`: a present
    // zero is falsy and takes the default too.
    let port = match port {
        Some(port) if port != 0 => port,
        _ => {
            if scheme == "https" {
                443
            } else {
                80
            }
        }
    };
    Ok((host, port))
}

/// Whether a parseable aggregate is on disk.
///
/// An `exists()` check is not enough: a fetch interrupted mid-stream or a
/// crash mid-write leaves a truncated `aggregate.json` that passes `exists()`
/// but is unreadable — and once the JobSet is deleted the only other copy is
/// the controller pod's `emptyDir`. A parse failure is therefore treated
/// exactly like absence.
fn sweep_aggregate_on_disk(aggregate_path: &Path) -> bool {
    match aiperf_results::results_layout::read_bounded_archive(aggregate_path) {
        Ok(bytes) => serde_json::from_slice::<Value>(&bytes).is_ok(),
        Err(_) => false,
    }
}

/// The two disk facts the zero-download harvest branches on.
struct ZeroDownloadDiskState {
    /// A parseable `aggregate.json` is present.
    on_disk: bool,
    /// The harvest-complete sentinel is present.
    sentinel_present: bool,
}

/// Gather the zero-download disk state in one blocking closure, so the
/// engine thread never performs the filesystem work itself.
fn zero_download_disk_state(aggregate_marker: &Path) -> ZeroDownloadDiskState {
    ZeroDownloadDiskState {
        on_disk: sweep_aggregate_on_disk(aggregate_marker),
        sentinel_present: aiperf_results::results_layout::sweep_harvest_sentinel_path(
            aggregate_marker,
        )
        .is_file(),
    }
}

/// Write the sweep harvest-complete sentinel.
///
/// Written from the full-success path and from the pre-sentinel recovery path
/// (`downloaded == listed == 0`), immediately before `latest.txt` and the
/// JobSet delete, so an operator that crashes between them converges on the
/// next tick.
fn write_sweep_harvest_sentinel(
    aggregate_path: &Path,
    downloaded: i64,
    listed: i64,
) -> std::io::Result<()> {
    let sentinel = aiperf_results::results_layout::sweep_harvest_sentinel_path(aggregate_path);
    let tmp = sentinel.with_extension("tmp");
    let body = serde_json::to_vec(&json!({
        "harvestComplete": true,
        "downloaded": downloaded,
        "listed": listed,
    }))
    .map_err(std::io::Error::other)?;
    let write = std::fs::write(&tmp, &body).and_then(|()| std::fs::rename(&tmp, &sentinel));
    if write.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    write
}

/// Finalize a harvested sweep archive.
///
/// Adds the operator-owned status metadata to a harvested archive. The key
/// list and its order are the Python's; `totalVariations` is back-filled only
/// when the controller did not write an integer.
fn finalize_sweep_archive(
    base_dir: &Path,
    namespace: &str,
    name: &str,
    epoch: &str,
    status: &Map<String, Value>,
) -> Result<(), PythonException> {
    let epoch_dir =
        aiperf_results::results_layout::sweep_epoch_dir(base_dir, namespace, name, epoch);
    let aggregate_path = epoch_dir.join(aiperf_results::results_layout::SWEEP_AGGREGATE_NAME);
    let bytes = aiperf_results::results_layout::read_bounded_archive(&aggregate_path)
        .map_err(|error| PythonException::os_error(error.to_string()))?;
    let mut doc: Value = serde_json::from_slice(&bytes)
        .map_err(|error| PythonException::json_decode_error(error.to_string()))?;
    let Some(doc) = doc.as_object_mut() else {
        // The oracle has no shape check: `doc[key] = value` on a non-dict
        // raises `TypeError`, which the caller's except
        // clause catches the same way.
        return Err(PythonException::type_error(
            "sweep aggregate is not a JSON object",
        ));
    };
    for key in [
        "startedAt",
        "completedAt",
        "completionTime",
        "apiUrl",
        "aggregateRef",
        "maxTotalRuns",
        "observedGeneration",
        "resultsAvailable",
    ] {
        // `if value is not None` — an absent key and a present `null` both
        // leave the controller's value alone.
        if let Some(value) = status.get(key).filter(|value| !value.is_null()) {
            doc.insert(key.to_owned(), value.clone());
        }
    }
    // `if not isinstance(doc.get("totalVariations"), int)`: a
    // bool IS an int in Python, so a controller-written `true` is kept, not
    // back-filled; a float (`5.0`) is not an int, so it is replaced.
    let doc_has_int = doc.get("totalVariations").is_some_and(|value| {
        matches!(value, Value::Bool(_)) || value.as_i64().is_some() || value.as_u64().is_some()
    });
    if !doc_has_int {
        // `int(status.get("totalVariations") or 0)`: a falsy
        // status value is 0; anything else takes the int() coercion ("5" → 5,
        // 5.9 → 5), whose failure is the caller's `except (..., ValueError)`
        // retry. `as_i64().unwrap_or(0)` did neither.
        let back_fill = match status
            .get("totalVariations")
            .filter(|value| value_is_truthy(value))
        {
            None => 0,
            Some(value) => python_int(value)?,
        };
        doc.insert("totalVariations".to_owned(), json!(back_fill));
    }
    let conditions = status
        .get("conditions")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    aiperf_results::results_layout::write_sweep_aggregate(
        base_dir,
        namespace,
        name,
        epoch,
        &Value::Object(doc.clone()),
        Some(&conditions),
    )
    .map_err(layout_exception)
}

/// The normalized path segments that name a
/// credential outright.
const SWEEP_CREDENTIAL_PATH_SEGMENTS: [&str; 23] = [
    "apikey",
    "xapikey",
    "authorization",
    "proxyauthorization",
    "token",
    "apitoken",
    "authtoken",
    "accesstoken",
    "bearertoken",
    "idtoken",
    "refreshtoken",
    "secret",
    "clientsecret",
    "password",
    "passwd",
    "credential",
    "awsaccesskeyid",
    "signature",
    "ocpapimsubscriptionkey",
    "xgoogapikey",
    "xfunctionskey",
    "aegsaskey",
    "xamzsecuritytoken",
];

/// All fourteen entries, in the oracle's order.
/// Dropping one is a redaction gap: a swept axis whose normalized name merely
/// ENDS WITH the entry (e.g. `mqsignature`) is value-redacted only by this
/// suffix match, because `redact_string`'s assignment pattern requires a word
/// boundary the concatenated name does not provide.
const SWEEP_CREDENTIAL_PATH_SUFFIXES: [&str; 14] = [
    "apikey",
    "apitoken",
    "authorization",
    "authtoken",
    "accesstoken",
    "bearertoken",
    "idtoken",
    "refreshtoken",
    "clientsecret",
    "secret",
    "password",
    "passwd",
    "credential",
    "signature",
];

/// The normalized path prefixes that begin a credential name.
const SWEEP_CREDENTIAL_PATH_PREFIXES: [&str; 7] = [
    "apikey",
    "authorization",
    "clientsecret",
    "secret",
    "password",
    "passwd",
    "credential",
];

/// Lowercase FIRST, then keep only alphanumerics — `segment.lower()` runs
/// before the `isalnum` filter. The order is observable: U+0130 (`İ`) lowercases to `i`
/// followed by U+0307, a combining mark the filter then drops, so
/// `mqsİgnature` normalizes to `mqsignature` and the `signature` suffix
/// match fires. Filtering before lowercasing keeps the mark and misses the
/// credential. `str::to_lowercase` is the same full, context-sensitive
/// mapping as `str.lower()`. Python's `str.isalnum()` is Unicode-aware, so
/// this uses `char::is_alphanumeric` rather than an ASCII test.
fn normalize_sweep_path_segment(segment: &str) -> String {
    segment
        .to_lowercase()
        .chars()
        .filter(|character| character.is_alphanumeric())
        .collect()
}

/// Split a sweep path into normalized segments.
fn sweep_path_segments(path: &str) -> Vec<String> {
    path.replace('[', ".")
        .replace(']', "")
        .split('.')
        .filter(|segment| !segment.is_empty())
        .map(normalize_sweep_path_segment)
        .collect()
}

/// Whether a sweep path names a credential.
fn is_sweep_credential_path(path: &str) -> bool {
    let segments = sweep_path_segments(path);
    // `endpoint.headers` is a credential path by position, whatever the header
    // names are.
    if segments
        .windows(2)
        .any(|pair| pair[0] == "endpoint" && pair[1] == "headers")
    {
        return true;
    }
    segments.iter().any(|segment| {
        SWEEP_CREDENTIAL_PATH_SEGMENTS.contains(&segment.as_str())
            || SWEEP_CREDENTIAL_PATH_SUFFIXES
                .iter()
                .any(|suffix| segment.ends_with(suffix))
            || SWEEP_CREDENTIAL_PATH_PREFIXES
                .iter()
                .any(|prefix| segment.starts_with(prefix))
    })
}

/// Redact credential values out of a sweep display label.
///
/// A sweep or variation display label is `k=v,k=v`; a component whose key
/// names a credential loses its value, then the whole label goes through
/// `redact_url(redact_string(...))` the way the Python's `_redact_sweep_string`
/// does for a label-shaped path.
///
/// `write_child_sweep_marker` documents that callers must pre-redact, and the
/// Python writer applies this internally — so the port must too, or a sweep
/// varying a credential-shaped parameter persists it into `sweep.json`.
fn redact_sweep_display_label(label: &str) -> String {
    let components: Vec<String> = label
        .split(',')
        .map(|component| match component.split_once('=') {
            Some((path, _value)) if is_sweep_credential_path(path.trim()) => {
                format!(
                    "{path}={}",
                    aiperf_core::model::exchange::redact::REDACTED_VALUE
                )
            }
            _ => component.to_owned(),
        })
        .collect();
    let joined = components.join(",");
    aiperf_core::model::exchange::redact::redact_url(
        &aiperf_core::model::exchange::redact::redact_string(&joined),
    )
}

/// Materialize the sweep child lineage markers.
///
/// Recreates the child `sweep.json` markers from the durable parent manifest.
/// Each refusal message is the Python's, because it becomes the text of the
/// temporary error that keeps the JobSet alive. Field reads keep the Python
/// coercions: `int()` for the index fields (a string `"3"` parses; `2.9`
/// truncates; `False` is `0`) and `str()` for the namespace, label, and child
/// epoch — a strict `as_i64`/`as_str` port would retry forever on manifests
/// the Python accepts.
fn materialize_sweep_child_lineage(
    base_dir: &Path,
    namespace: &str,
    name: &str,
    epoch: &str,
) -> Result<usize, PythonException> {
    let children_path =
        aiperf_results::results_layout::sweep_epoch_dir(base_dir, namespace, name, epoch)
            .join(aiperf_results::results_layout::SWEEP_CHILDREN_MANIFEST_NAME);
    // A missing manifest is re-raised as `ValueError`. The read is bounded
    // (`read_bounded_archive`): this runs in the operator pod against a shared
    // results volume, and an oversized record must be refused rather than
    // allocated.
    let bytes =
        aiperf_results::results_layout::read_bounded_archive(&children_path).map_err(|error| {
            match &error {
                aiperf_results::results_layout::LayoutError::Io(io)
                    if io.kind() == std::io::ErrorKind::NotFound =>
                {
                    PythonException::value_error(format!(
                        "missing sweep children manifest: {}",
                        children_path.display()
                    ))
                }
                _ => PythonException::value_error(format!(
                    "unreadable sweep children manifest: {}: {error}",
                    children_path.display()
                )),
            }
        })?;
    let doc: Value = serde_json::from_slice(&bytes)
        .map_err(|error| PythonException::json_decode_error(error.to_string()))?;
    let children = doc
        .as_object()
        .and_then(|doc| doc.get("children"))
        .and_then(Value::as_array)
        .ok_or_else(|| {
            PythonException::value_error(format!(
                "invalid sweep children manifest: {}",
                children_path.display()
            ))
        })?;
    let mut count = 0usize;
    for child in children {
        let Some(child) = child.as_object() else {
            return Err(PythonException::value_error(format!(
                "invalid child entry in sweep manifest: {}",
                children_path.display()
            )));
        };
        let child_name = child
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| {
                PythonException::value_error(format!(
                    "child entry has no name in sweep manifest: {}",
                    children_path.display()
                ))
            })?;
        // `child.get("namespace") or namespace`, stringified
        // at the call site (`str(child_namespace)`).
        let child_namespace = child
            .get("namespace")
            .filter(|value| value_is_truthy(value))
            .map_or_else(|| namespace.to_owned(), value_str);
        // Absent or null refuses with the manifest
        // message; anything else goes through `int()`, whose string and float
        // coercions `Value::as_i64` does not have.
        let Some(variation_value) = child
            .get("variation_index")
            .filter(|value| !value.is_null())
        else {
            return Err(PythonException::value_error(format!(
                "child entry has no variation_index in sweep manifest: {}",
                children_path.display()
            )));
        };
        let variation_index = python_int(variation_value)?;
        // `int(trial_value) if trial_value is not None else None` — a null check
        // only: `False` coerces to 0.
        let trial_index = child
            .get("trial_index")
            .filter(|value| !value.is_null())
            .map(python_int)
            .transpose()?;
        match aiperf_results::results_layout::write_child_sweep_marker(
            base_dir,
            &child_namespace,
            child_name,
            &aiperf_results::results_layout::ChildSweepMarker {
                sweep_name: name.to_owned(),
                variation_index,
                // `str(child.get("variation_label") or "")`.
                variation_label: redact_sweep_display_label(
                    &child
                        .get("variation_label")
                        .filter(|value| value_is_truthy(value))
                        .map_or_else(String::new, value_str),
                ),
                trial_index,
                sweep_run_epoch: epoch.to_owned(),
                // `str(child.get("child_run_epoch") or epoch)`.
                child_run_epoch: child
                    .get("child_run_epoch")
                    .filter(|value| value_is_truthy(value))
                    .map_or_else(|| epoch.to_owned(), value_str),
                variation_values: None,
            },
        ) {
            Ok(()) => count += 1,
            // The writer's path fence refused this entry. The manifest is
            // frozen once the controller writes the ready marker, so the
            // entry can never become writable on a retry — refuse just this
            // child rather than wedging the whole commit (and the JobSet
            // reap) behind it. Its lineage stays readable from the epoch's
            // `children.json`, which is the authoritative record.
            Err(aiperf_results::results_layout::LayoutError::UnsafePathComponent(component)) => {
                tracing::error!(
                    namespace,
                    name,
                    component,
                    "sweep children manifest entry names an unsafe path component; \
                     skipping its marker"
                );
            }
            Err(error) => return Err(layout_exception(error)),
        }
    }
    Ok(count)
}

/// Publish the durable sweep aggregate reference.
///
/// A UID-fenced JSON patch: the `test` op is what stops a delayed harvest
/// from stamping a replacement CR. `false` means "skip the rest of the
/// commit", which the caller propagates.
async fn publish_durable_sweep_aggregate_ref(
    ctx: &HandlerContext,
    namespace: &str,
    name: &str,
    aggregate_ref: &Value,
    sweep_uid: &str,
) -> Result<bool, HandlerError> {
    let api = dynamic_api(ctx, namespace, &ResourceSelector::aiperf_sweeps());
    let ops = match serde_json::from_value::<json_patch::Patch>(json!([
        {"op": "test", "path": "/metadata/uid", "value": sweep_uid},
        {"op": "add", "path": "/status/aggregateRef", "value": aggregate_ref},
        {"op": "add", "path": "/status/resultsAvailable", "value": true},
    ])) {
        Ok(ops) => ops,
        Err(error) => return Err(HandlerError::unexpected(error)),
    };
    let params = PatchParams {
        field_manager: Some(AGGREGATE_REF_FIELD_MANAGER.to_owned()),
        ..PatchParams::default()
    };
    match api
        .patch_status(name, &params, &Patch::Json::<()>(ops))
        .await
    {
        Ok(_) => Ok(true),
        Err(kube::Error::Api(response)) if response.code == 404 => {
            tracing::info!(
                namespace,
                name,
                sweep_uid,
                status = response.code,
                reason = %response.reason,
                "Skipping stale aggregate publication for AIPerfSweep"
            );
            Ok(false)
        }
        Err(kube::Error::Api(response)) => {
            // A 422 means the UID test rejected the patch: either the CR was
            // replaced (skip) or something else is wrong (retry).
            if response.code == 422
                && !sweep_parent_is_current(ctx, namespace, name, sweep_uid).await?
            {
                tracing::info!(
                    namespace,
                    name,
                    sweep_uid,
                    "Skipping stale aggregate publication for AIPerfSweep: UID test rejected"
                );
                return Ok(false);
            }
            Err(HandlerError::temporary(
                format!(
                    "AIPerfSweep {namespace}/{name}: durable aggregate reference \
                     publication failed {}; retrying",
                    publication_rejection_detail(&response)
                ),
                harvest_retry(ctx),
            ))
        }
        Err(error) => Err(HandlerError::temporary(
            format!(
                "AIPerfSweep {namespace}/{name}: durable aggregate reference \
                 publication failed {}; retrying",
                publication_transport_detail(&error)
            ),
            harvest_retry(ctx),
        )),
    }
}

/// Commit the sweep archive.
///
/// The ordering is the point: child lineage, then the durable ref (whose
/// refusal short-circuits the whole commit), then `latest.txt`, then the runs
/// index. **The index failure is swallowed with a warning** — the index is a
/// rebuildable cache and the durable files are authoritative, so a retry here
/// would keep the JobSet alive for a condition that is not a harvest failure.
async fn commit_sweep_archive(
    ctx: &HandlerContext,
    base_dir: &Path,
    namespace: &str,
    name: &str,
    epoch: &str,
    durable_ref: Option<&Value>,
    sweep_uid: Option<&str>,
) -> Result<bool, HandlerError> {
    let (base, namespace_owned, name_owned, epoch_owned) = (
        base_dir.to_path_buf(),
        namespace.to_owned(),
        name.to_owned(),
        epoch.to_owned(),
    );
    let lineage = tokio::task::spawn_blocking(move || {
        materialize_sweep_child_lineage(&base, &namespace_owned, &name_owned, &epoch_owned)
    })
    .await;
    match lineage {
        Ok(Ok(_)) => {}
        Ok(Err(error)) => {
            // The child-lineage error body is `({type(exc).__name__}: {exc})`.
            return Err(HandlerError::temporary(
                format!(
                    "AIPerfSweep {namespace}/{name} epoch={epoch}: child-lineage \
                     commit failed ({error}); retrying before the sweep-controller \
                     JobSet is deleted"
                ),
                harvest_retry(ctx),
            ));
        }
        Err(error) => return Err(HandlerError::unexpected(error)),
    }

    if durable_ref.is_some() || sweep_uid.is_some() {
        let (Some(durable_ref), Some(sweep_uid)) = (durable_ref, sweep_uid) else {
            return Err(HandlerError::unexpected(
                "durable_ref and sweep_uid must be provided together",
            ));
        };
        if !publish_durable_sweep_aggregate_ref(ctx, namespace, name, durable_ref, sweep_uid)
            .await?
        {
            return Ok(false);
        }
    }

    let (base, namespace_owned, name_owned, epoch_owned) = (
        base_dir.to_path_buf(),
        namespace.to_owned(),
        name.to_owned(),
        epoch.to_owned(),
    );
    let pointer = tokio::task::spawn_blocking(move || {
        aiperf_results::results_layout::write_sweep_latest(
            &base,
            &namespace_owned,
            &name_owned,
            &epoch_owned,
        )
        .map_err(layout_exception)
    })
    .await;
    match pointer {
        Ok(Ok(())) => {}
        // The latest-pointer error body is `({type(exc).__name__}: {exc})`.
        Ok(Err(error)) => {
            return Err(HandlerError::temporary(
                format!(
                    "AIPerfSweep {namespace}/{name} epoch={epoch}: latest-pointer \
                     commit failed ({error}); retrying before the sweep-controller \
                     JobSet is deleted"
                ),
                harvest_retry(ctx),
            ));
        }
        Err(error) => return Err(HandlerError::unexpected(error)),
    }

    let index = ctx.index_handle();
    let (base, namespace_owned, name_owned, epoch_owned) = (
        base_dir.to_path_buf(),
        namespace.to_owned(),
        name.to_owned(),
        epoch.to_owned(),
    );
    let ingest = tokio::task::spawn_blocking(move || {
        index.index_sweep_from_disk(&base, &namespace_owned, &name_owned, &epoch_owned)
    })
    .await;
    match ingest {
        Ok(Ok(_)) => {}
        // `except Exception` in the Python: the index is a rebuildable cache.
        Ok(Err(error)) => tracing::warn!(
            namespace,
            name,
            epoch,
            error = %error,
            "AIPerfSweep runs-index ingest failed; durable files remain authoritative"
        ),
        Err(error) => tracing::warn!(
            namespace,
            name,
            epoch,
            error = %error,
            "AIPerfSweep runs-index ingest failed; durable files remain authoritative"
        ),
    }
    Ok(true)
}

/// Delete the sweep JobSet.
///
/// Deletes only the exact JobSet owned by the harvesting sweep identity, with
/// a UID precondition. A 404 or 409 means it is already gone or already
/// replaced, which is the outcome this wanted.
async fn delete_sweep_jobset(
    ctx: &HandlerContext,
    namespace: &str,
    jobset_name: &str,
    sweep_name: &str,
    sweep_uid: &str,
) -> Result<(), HandlerError> {
    let jobset_uid =
        match owned_sweep_jobset_uid(ctx, namespace, jobset_name, sweep_name, sweep_uid).await {
            Ok(uid) => uid,
            Err(IdentityRead::Stale(message)) => {
                tracing::info!(
                    namespace,
                    jobset_name,
                    detail = %message,
                    "Skipping stale sweep JobSet delete"
                );
                return Ok(());
            }
            Err(IdentityRead::Retry(error)) => return Err(error),
        };
    let Some(jobset_uid) = jobset_uid else {
        return Ok(());
    };
    let api = dynamic_api(ctx, namespace, &ResourceSelector::jobsets());
    let params = DeleteParams {
        preconditions: Some(Preconditions {
            uid: Some(jobset_uid),
            resource_version: None,
        }),
        ..DeleteParams::default()
    };
    match api.delete(jobset_name, &params).await {
        Ok(_) => {
            tracing::info!(namespace, jobset_name, "Deleted sweep JobSet after harvest");
            Ok(())
        }
        Err(kube::Error::Api(response)) if matches!(response.code, 404 | 409) => Ok(()),
        Err(error @ kube::Error::Api(_)) => Err(HandlerError::temporary(
            format!(
                "sweep JobSet {namespace}/{jobset_name}: delete failed {}; retrying",
                api_detail(&error)
            ),
            harvest_retry(ctx),
        )),
        Err(error) => Err(HandlerError::temporary(
            format!(
                "sweep JobSet {namespace}/{jobset_name}: delete failed: {}; retrying",
                aiperf_core::model::exchange::redact::redact_diagnostic(error.to_string())
            ),
            harvest_retry(ctx),
        )),
    }
}

/// Commit an existing sweep archive and optionally delete the JobSet.
#[allow(clippy::too_many_arguments)] // mirrors the Python's keyword list
async fn commit_existing_sweep_archive(
    ctx: &HandlerContext,
    base_dir: &Path,
    namespace: &str,
    name: &str,
    epoch: &str,
    durable_ref: &Value,
    jobset_name: &str,
    sweep_uid: &str,
    delete_jobset: bool,
) -> Result<bool, HandlerError> {
    if !commit_sweep_archive(
        ctx,
        base_dir,
        namespace,
        name,
        epoch,
        Some(durable_ref),
        Some(sweep_uid),
    )
    .await?
    {
        return Ok(false);
    }
    if delete_jobset {
        delete_sweep_jobset(ctx, namespace, jobset_name, name, sweep_uid).await?;
    }
    Ok(true)
}

/// Recover a pre-sentinel sweep archive.
///
/// An archive written before harvest sentinels existed: finalize it, back-fill
/// the sentinel with `downloaded == listed == 0`, then commit. The JobSet is
/// deliberately **not** deleted here — the caller's own path owns that.
#[allow(clippy::too_many_arguments)] // mirrors the Python's keyword list
async fn recover_pre_sentinel_sweep_archive(
    ctx: &HandlerContext,
    base_dir: &Path,
    namespace: &str,
    name: &str,
    epoch: &str,
    status: &Map<String, Value>,
    durable_ref: &Value,
    aggregate_marker: &Path,
    jobset_name: &str,
    sweep_uid: &str,
) -> Result<(), HandlerError> {
    let mut finalized = status.clone();
    finalized.insert("aggregateRef".to_owned(), durable_ref.clone());
    finalized.insert("resultsAvailable".to_owned(), json!(true));
    let (base, namespace_owned, name_owned, epoch_owned, marker) = (
        base_dir.to_path_buf(),
        namespace.to_owned(),
        name.to_owned(),
        epoch.to_owned(),
        aggregate_marker.to_path_buf(),
    );
    let outcome = tokio::task::spawn_blocking(move || {
        finalize_sweep_archive(
            &base,
            &namespace_owned,
            &name_owned,
            &epoch_owned,
            &finalized,
        )?;
        write_sweep_harvest_sentinel(&marker, 0, 0)
            .map_err(|error| PythonException::os_error(error.to_string()))
    })
    .await;
    match outcome {
        Ok(Ok(())) => {}
        // The pre-sentinel error body is `({type(exc).__name__}: {exc})`.
        Ok(Err(error)) => {
            return Err(HandlerError::temporary(
                format!(
                    "AIPerfSweep {namespace}/{name} pre-sentinel archive commit \
                     failed ({error}); retrying"
                ),
                harvest_retry(ctx),
            ));
        }
        Err(error) => return Err(HandlerError::unexpected(error)),
    }
    commit_existing_sweep_archive(
        ctx,
        base_dir,
        namespace,
        name,
        epoch,
        durable_ref,
        jobset_name,
        sweep_uid,
        false,
    )
    .await?;
    Ok(())
}

/// Handle a zero-download sweep harvest.
///
/// Resolves a zero-file harvest as retry, prior success, or pre-sentinel archive.
/// The distinction is load-bearing: a partial harvest must keep the JobSet
/// alive, because the controller pod's `emptyDir` holds the only other copy.
#[allow(clippy::too_many_arguments)]
async fn handle_zero_download_sweep_harvest(
    ctx: &HandlerContext,
    listed: i64,
    base_dir: &Path,
    namespace: &str,
    name: &str,
    epoch: &str,
    status: &Map<String, Value>,
    durable_ref: &Value,
    aggregate_marker: &Path,
    jobset_name: &str,
    sweep_uid: &str,
) -> Result<(), HandlerError> {
    // Both disk facts are gathered off the engine thread, the way the other
    // two `sweep_aggregate_on_disk` call sites already do it.
    let disk = {
        let marker = aggregate_marker.to_path_buf();
        tokio::task::spawn_blocking(move || zero_download_disk_state(&marker))
            .await
            .unwrap_or(ZeroDownloadDiskState {
                on_disk: false,
                sentinel_present: false,
            })
    };
    // A sentinel-backed archive is independently proven complete. Recover it
    // before treating a failed advertised download as an incomplete harvest.
    if disk.on_disk && disk.sentinel_present {
        tracing::info!(
            namespace,
            name,
            epoch,
            "AIPerfSweep aggregate + harvest sentinel already on disk; treating as done"
        );
        commit_existing_sweep_archive(
            ctx,
            base_dir,
            namespace,
            name,
            epoch,
            durable_ref,
            jobset_name,
            sweep_uid,
            true,
        )
        .await?;
        return Ok(());
    }
    if listed > 0 {
        return Err(HandlerError::temporary(
            format!(
                "AIPerfSweep {namespace}/{name} sidecar listed {listed} file(s) \
                 but none downloaded; retrying"
            ),
            harvest_retry(ctx),
        ));
    }
    if !disk.on_disk {
        return Err(HandlerError::temporary(
            format!("AIPerfSweep {namespace}/{name} aggregate sidecar returned no files; retrying"),
            harvest_retry(ctx),
        ));
    }
    let jobset_exists =
        match sweep_jobset_exists(ctx, namespace, jobset_name, name, sweep_uid).await {
            Ok(exists) => exists,
            Err(IdentityRead::Stale(message)) => {
                tracing::info!(
                    namespace,
                    name,
                    detail = %message,
                    "Skipping stale sweep harvest callback"
                );
                return Ok(());
            }
            Err(IdentityRead::Retry(error)) => return Err(error),
        };
    if jobset_exists {
        return Err(HandlerError::temporary(
            format!(
                "AIPerfSweep {namespace}/{name} aggregate on disk without harvest \
                 sentinel and JobSet {jobset_name} still exists; retrying harvest \
                 instead of deleting"
            ),
            harvest_retry(ctx),
        ));
    }
    tracing::info!(
        namespace,
        name,
        epoch,
        jobset_name,
        "AIPerfSweep aggregate on disk without harvest sentinel and JobSet is \
         gone; treating pre-sentinel harvest as done"
    );
    recover_pre_sentinel_sweep_archive(
        ctx,
        base_dir,
        namespace,
        name,
        epoch,
        status,
        durable_ref,
        aggregate_marker,
        jobset_name,
        sweep_uid,
    )
    .await
}

/// Handle a harvest whose sidecar listing could not be obtained.
///
/// An unavailable listing is NOT an empty one: the file set is unknown, so it
/// never commits a zero-file archive on its own. It is also not a reason to
/// withhold an archive that is independently proven complete. The full-success
/// path writes `aggregate.json` and the harvest-complete sentinel together
/// before publishing `resultsAvailable`/`aggregateRef`, so an interruption
/// between those writes leaves a durable, complete archive whose only missing
/// step is publication. Recovering it here keeps a completed archive from
/// staying unpublished forever after a recoverable interruption.
///
/// The pre-sentinel policy matches the oracle: an `aggregate.json` with no
/// sentinel whose source JobSet is GONE is finalized as a pre-sentinel archive
/// (sentinel back-filled `0/0`), because the controller pod's `emptyDir` — the
/// only other copy — does not exist. A JobSet that still exists keeps the
/// retry, since more files may still arrive.
#[allow(clippy::too_many_arguments)]
async fn handle_unavailable_sweep_harvest(
    ctx: &HandlerContext,
    listed: Option<i64>,
    base_dir: &Path,
    namespace: &str,
    name: &str,
    epoch: &str,
    status: &Map<String, Value>,
    durable_ref: &Value,
    aggregate_marker: &Path,
    jobset_name: &str,
    sweep_uid: &str,
    detail: &str,
) -> Result<(), HandlerError> {
    let disk = {
        let marker = aggregate_marker.to_path_buf();
        tokio::task::spawn_blocking(move || zero_download_disk_state(&marker))
            .await
            .unwrap_or(ZeroDownloadDiskState {
                on_disk: false,
                sentinel_present: false,
            })
    };
    if disk.on_disk && disk.sentinel_present {
        tracing::info!(
            namespace,
            name,
            epoch,
            detail,
            "AIPerfSweep listing unavailable but aggregate + harvest sentinel \
             are on disk; recovering the completed archive"
        );
        commit_existing_sweep_archive(
            ctx,
            base_dir,
            namespace,
            name,
            epoch,
            durable_ref,
            jobset_name,
            sweep_uid,
            true,
        )
        .await?;
        return Ok(());
    }
    if let Some(listed) = listed.filter(|listed| *listed > 0) {
        return Err(HandlerError::temporary(
            format!(
                "AIPerfSweep {namespace}/{name} sidecar advertised {listed} file(s) \
                 but the re-listing was unavailable ({detail}); retrying"
            ),
            harvest_retry(ctx),
        ));
    }
    if !disk.on_disk {
        return Err(HandlerError::temporary(
            format!(
                "AIPerfSweep {namespace}/{name} results listing unavailable \
                 ({detail}) and no aggregate on disk; retrying"
            ),
            harvest_retry(ctx),
        ));
    }
    let jobset_exists =
        match sweep_jobset_exists(ctx, namespace, jobset_name, name, sweep_uid).await {
            Ok(exists) => exists,
            Err(IdentityRead::Stale(message)) => {
                tracing::info!(
                    namespace,
                    name,
                    detail = %message,
                    "Skipping stale sweep harvest callback"
                );
                return Ok(());
            }
            Err(IdentityRead::Retry(error)) => return Err(error),
        };
    if jobset_exists {
        return Err(HandlerError::temporary(
            format!(
                "AIPerfSweep {namespace}/{name} aggregate on disk without harvest \
                 sentinel, listing unavailable ({detail}), and JobSet \
                 {jobset_name} still exists; retrying harvest instead of deleting"
            ),
            harvest_retry(ctx),
        ));
    }
    tracing::info!(
        namespace,
        name,
        epoch,
        jobset_name,
        detail,
        "AIPerfSweep aggregate on disk without harvest sentinel, listing \
         unavailable, and JobSet is gone; treating the pre-sentinel harvest \
         as done"
    );
    recover_pre_sentinel_sweep_archive(
        ctx,
        base_dir,
        namespace,
        name,
        epoch,
        status,
        durable_ref,
        aggregate_marker,
        jobset_name,
        sweep_uid,
    )
    .await
}

/// The outcome of one sidecar harvest attempt
/// (`_aggregate_fetch.SweepAggregateFetchResult`).
enum SweepAggregateFetch {
    /// The sidecar answered. `downloaded < listed` means the harvest is
    /// PARTIAL: the sidecar advertised files that never landed on the PVC.
    Listed {
        /// Files successfully written to the operator's PVC.
        downloaded: i64,
        /// Files the sidecar advertised via `/api/results/list`.
        listed: i64,
    },
    /// The listing could not be obtained, so the file set is UNKNOWN.
    ///
    /// This is deliberately a distinct outcome, not a zero-file result: an
    /// unavailable listing must never be reported as an empty harvest. It is
    /// also not a reason to withhold an archive that is independently proven
    /// complete on disk — see [`handle_unavailable_sweep_harvest`].
    Unavailable {
        /// The advertised file count when the FIRST listing succeeded and the
        /// batch's internal re-listing failed; `None` when the first listing
        /// itself could not be obtained.
        listed: Option<i64>,
        /// The redacted failure detail.
        detail: String,
    },
}

/// Fetch the sweep aggregate onto the operator's PVC.
///
/// **The destination is `base_dir`, not the per-sweep epoch directory.** The
/// sidecar already serves the operator-mirror-shaped
/// `/results/<ns>/sweeps/<sweep>/<epoch>/...`, so downloading to `<base>`
/// re-roots the whole tree onto the operator's PVC at the expected
/// `<base>/<ns>/sweeps/<sweep>/<epoch>/aggregate.json`. Pointing `dest_dir` at
/// the per-sweep directory would double-nest the path.
///
/// A transient sidecar failure is **not** an error: the sweep-controller pod
/// may be mid-shutdown, and the caller re-triggers on the next reconcile.
async fn fetch_sweep_aggregate(
    namespace: &str,
    name: &str,
    epoch: &str,
    base_dir: &Path,
) -> Result<SweepAggregateFetch, HandlerError> {
    let jobset_name = format!("aiperf-{name}");
    let host = names::controller_dns_name(&jobset_name, namespace)
        .map_err(|error| HandlerError::unexpected(error.to_string()))?;
    let Some(clients) = fetch_clients() else {
        return Err(HandlerError::unexpected(
            "the results fetch clients are not installed",
        ));
    };
    let sidecar = clients.sidecar_client();

    // List first so the caller can compare downloaded against advertised:
    // `download_all_results` re-lists internally, and the file set is frozen
    // once the controller writes the ready marker, so the second list sees the
    // same files — or fewer on sidecar death, which the comparison catches.
    let listed = match sidecar.get_results_list(&host).await {
        Ok(Some(files)) => files,
        Ok(None) => Vec::new(),
        // An `Err` is either the decode/contract channel —
        // `json.JSONDecodeError` or the `AttributeError` from a truthy
        // non-object payload — that the oracle's `except (aiohttp.ClientError,
        // ConnectionError, TimeoutError, OSError)` tuple does NOT catch, or an
        // unavailable listing whose file set is unknown. The decode channel
        // propagates the way the oracle propagates a non-kopf exception (kopf
        // retries); flattening it into a zero-file result would let the
        // pre-sentinel recovery commit a partial harvest as complete.
        Err(error) if error.kind == FetchErrorKind::Decode => {
            return Err(HandlerError::unexpected(format!(
                "sweep-aggregate listing for {namespace}/{name} @ {host} failed: {error}"
            )));
        }
        // An unavailable listing keeps its own outcome: the file set is
        // unknown, so it is never an empty harvest, but it must not block
        // recovery of an archive that is already proven complete on disk.
        Err(error) => {
            return Ok(SweepAggregateFetch::Unavailable {
                listed: None,
                detail: format!(
                    "sweep-aggregate listing for {namespace}/{name} @ {host} failed: {error}"
                ),
            });
        }
    };
    if listed.is_empty() {
        tracing::info!(
            namespace,
            name,
            "sweep-aggregate fetch found no files (sidecar may be pre-marker)"
        );
        return Ok(SweepAggregateFetch::Listed {
            downloaded: 0,
            listed: 0,
        });
    }
    let listed_count = i64::try_from(listed.len()).unwrap_or(i64::MAX);
    let downloaded = match sidecar.download_all_results(&host, base_dir).await {
        Ok(files) => files,
        // The batch's internal re-listing hit the uncaught-in-Python decode
        // channel. That is not a zero-file harvest, so propagate for a retry
        // instead of committing an empty archive.
        Err(error) if error.kind == FetchErrorKind::Decode => {
            return Err(HandlerError::unexpected(format!(
                "sweep-aggregate download for {namespace}/{name} @ {host} failed \
                 its listing: {error}"
            )));
        }
        // The internal re-listing was unavailable. The file set IS known from
        // the first listing, but nothing landed, so this is still not an
        // empty harvest: keep the advertised count so the caller never treats
        // it as a zero-file listing.
        Err(error) if error.kind == FetchErrorKind::Unavailable => {
            return Ok(SweepAggregateFetch::Unavailable {
                listed: Some(listed_count),
                detail: format!(
                    "sweep-aggregate download for {namespace}/{name} @ {host} failed \
                     its listing: {error}"
                ),
            });
        }
        // Destination I/O and transport failures do not erase the successful
        // first listing. Preserve its count so zero-download handling retries
        // instead of treating a partial archive as a pre-sentinel success.
        Err(error) => {
            tracing::warn!(
                namespace,
                name,
                host,
                error = %error,
                "sweep-aggregate fetch failed"
            );
            return Ok(SweepAggregateFetch::Listed {
                downloaded: 0,
                listed: listed_count,
            });
        }
    };
    let listed = listed_count;
    let count = i64::try_from(downloaded.len()).unwrap_or(i64::MAX);
    if count == 0 {
        tracing::info!(
            namespace,
            name,
            "sweep-aggregate fetch returned no files (sidecar may be pre-marker)"
        );
        return Ok(SweepAggregateFetch::Listed {
            downloaded: 0,
            listed,
        });
    }
    tracing::info!(
        namespace,
        name,
        epoch,
        files = count,
        listed,
        dir = %base_dir.display(),
        "sweep-aggregate fetch ok"
    );
    Ok(SweepAggregateFetch::Listed {
        downloaded: count,
        listed,
    })
}

/// The AIPerfSweep aggregation-complete harvest.
///
/// Registered twice — as a resume handler and as a
/// `status.aggregation.phase == "Complete"` field watch — because the phase
/// can reach `Complete` either while the operator is up or before it starts.
///
/// This wrapper owns the bounded retry policy, and the policy is
/// **progress-aware**: it bounds consecutive attempts that change nothing on
/// disk, not total failures. Each attempt is reserved durably, identity-fenced,
/// *before* the harvest work starts, so a panic, an operator termination, or a
/// failed post-work status write cannot lose the charge. The persisted
/// exhaustion flag is the admission guard, consulted before any work, so an
/// operator restart cannot re-run a stalled harvest. A successful attempt
/// clears the accounting and never publishes `resultsAvailable` or an
/// `aggregateRef` it did not earn.
pub async fn on_aggregation_complete(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let namespace = args.namespace().unwrap_or("").to_owned();
    let name = args.name().to_owned();
    let body = args.body.clone();
    let status = body
        .get("status")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();

    // Identity is resolved once, before the retry accounting: a CR that is not
    // harvesting at all (phase not `Complete`, no epoch, a replaced
    // incarnation) must not consume an attempt.
    let Some((epoch, sweep_uid)) =
        resolve_sweep_harvest_identity(ctx, &body, &status, &name, &namespace).await?
    else {
        return Ok(None);
    };

    let limit = harvest_stagnation_limit(ctx);
    let mut retry = SweepHarvestRetryState::from_status(&body);

    // The admission guard. A restarted operator re-enters through the resume
    // registration, so the persisted exhausted state is consulted BEFORE any
    // harvest work: `HarvestStalled` is an admission decision, not a
    // diagnostic.
    if retry.exhausted {
        tracing::info!(
            namespace,
            name,
            attempts = retry.attempts,
            "sweep results harvest is stalled; skipping without work"
        );
        return Err(HandlerError::permanent(harvest_already_stalled_message(
            &namespace, &name,
        )));
    }

    // Reconcile the persisted progress token with what is actually on disk
    // BEFORE the stagnation budget is enforced.
    //
    // The reservation below is durable and survives a panic or an operator
    // termination, but the post-work accounting that would have recognised the
    // progress does not run in those cases. An attempt that lands result files
    // and then dies therefore leaves a charged, "stagnant" attempt behind, and
    // a run of them would terminalize a harvest that is demonstrably making
    // progress. Reading the token here makes the decision depend on the disk,
    // not on whether the previous attempt got to report.
    let token = harvest_progress_token(ctx, &namespace, &name, &epoch).await?;
    if token != retry.progress {
        retry.progress = token;
        retry.stagnant_attempts = 0;
    }

    // Reserve the attempt durably before the work. A panic or an operator
    // termination during the harvest leaves this charge in place.
    retry.attempts = retry.attempts.saturating_add(1);
    retry.stagnant_attempts = retry.stagnant_attempts.saturating_add(1);
    if retry.stagnant_attempts > limit {
        // A sweep that already published its results is not stalled; a
        // leftover counter from a successful attempt whose cleanup write
        // failed must not terminalize it.
        if sweep_harvest_published(&status) {
            retry.stagnant_attempts = 0;
        } else {
            retry.exhausted = true;
            let message = harvest_stalled_message(&namespace, &name, retry.stagnant_attempts);
            // Close the counting window in the same write that opens the
            // admission gate. `harvestExhausted` is then the ONLY field an
            // operator has to clear to re-admit the harvest; the count that
            // was reached survives in the `HarvestStalled` condition message.
            retry.stagnant_attempts = 0;
            tracing::error!(
                namespace,
                name,
                attempts = retry.attempts,
                "sweep results harvest stagnation budget exhausted"
            );
            persist_sweep_harvest_retry_state(
                ctx,
                &namespace,
                &name,
                &sweep_uid,
                &body,
                &retry,
                Some(harvest_stalled_conditions(ctx, &body, &message)),
            )
            .await?;
            return Err(HandlerError::permanent(message));
        }
    }
    // A reservation that cannot be persisted means the attempt is not charged,
    // so the work must not start.
    if !persist_sweep_harvest_retry_state(ctx, &namespace, &name, &sweep_uid, &body, &retry, None)
        .await?
    {
        return Ok(None);
    }

    match harvest_aggregation_complete(ctx, args, &epoch, &sweep_uid).await {
        Ok(outcome) => {
            if let Err(error) =
                clear_sweep_harvest_stagnation(ctx, &namespace, &name, &sweep_uid, &body, &retry)
                    .await
            {
                // Cosmetic: the sweep published its results, so a stale
                // diagnostic counter must not turn a success into a retry.
                tracing::warn!(
                    namespace,
                    name,
                    %error,
                    "could not clear sweep harvest retry state"
                );
            }
            Ok(outcome)
        }
        Err(error) => {
            let token = harvest_progress_token(ctx, &namespace, &name, &epoch).await?;
            let progressed = token != retry.progress;
            retry.progress = token;
            if progressed {
                retry.stagnant_attempts = 0;
            }
            let stalled = (!progressed && retry.stagnant_attempts >= limit)
                .then(|| harvest_stalled_message(&namespace, &name, retry.stagnant_attempts));
            if stalled.is_some() {
                retry.exhausted = true;
                // Close the counting window with the admission gate, so
                // clearing `harvestExhausted` alone re-admits the harvest.
                retry.stagnant_attempts = 0;
            }
            let conditions = stalled
                .as_deref()
                .map(|message| harvest_stalled_conditions(ctx, &body, message));
            if let Err(persist_error) = persist_sweep_harvest_retry_state(
                ctx, &namespace, &name, &sweep_uid, &body, &retry, conditions,
            )
            .await
            {
                // The reservation already charged this attempt, so a lost
                // accounting write cannot unbound the retry.
                tracing::warn!(
                    namespace,
                    name,
                    %persist_error,
                    "could not persist sweep harvest retry state"
                );
            }
            match stalled {
                Some(message) => {
                    tracing::error!(
                        namespace,
                        name,
                        attempts = retry.attempts,
                        error = %error,
                        "sweep results harvest stagnation budget exhausted"
                    );
                    Err(HandlerError::permanent(message))
                }
                None => Err(error),
            }
        }
    }
}

/// The persisted sweep-harvest retry accounting.
///
/// Every field is a non-null scalar, so a reset is expressible as plain
/// `add` operations. RFC 6902 cannot delete a member conditionally, and a
/// `remove` of an already-absent member rejects the whole patch, so the
/// snapshot-guarded merge renderer's null-omission would silently drop a
/// `null` cleanup.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct SweepHarvestRetryState {
    /// Total harvest attempts started for this CR.
    attempts: u64,
    /// Consecutive attempts that changed nothing on disk.
    stagnant_attempts: u64,
    /// The durable-progress token observed after the last attempt.
    progress: String,
    /// The admission guard: set once the stagnation budget is spent.
    exhausted: bool,
}

impl SweepHarvestRetryState {
    /// Read the accounting from a CR body, defaulting absent fields to zero.
    fn from_status(body: &Value) -> Self {
        let status = body.get("status");
        let field_u64 = |key: &str| {
            status
                .and_then(|status| status.get(key))
                .and_then(Value::as_u64)
                .unwrap_or(0)
        };
        Self {
            attempts: field_u64(SWEEP_HARVEST_ATTEMPTS_STATUS),
            stagnant_attempts: field_u64(SWEEP_HARVEST_STAGNANT_STATUS),
            progress: status
                .and_then(|status| status.get(SWEEP_HARVEST_PROGRESS_STATUS))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            exhausted: status
                .and_then(|status| status.get(SWEEP_HARVEST_EXHAUSTED_STATUS))
                .and_then(Value::as_bool)
                .unwrap_or(false),
        }
    }

    /// Whether the accounting is already in its cleared state.
    fn is_clear(&self) -> bool {
        *self == Self::default()
    }
}

/// Whether the sweep has already published its results.
fn sweep_harvest_published(status: &Map<String, Value>) -> bool {
    status.get("resultsAvailable").and_then(Value::as_bool) == Some(true)
        && status
            .get("aggregateRef")
            .and_then(Value::as_object)
            .and_then(|aggregate_ref| aggregate_ref.get("url"))
            .is_some_and(value_is_truthy)
}

/// The terminal `HarvestStalled` message.
fn harvest_stalled_message(namespace: &str, name: &str, stagnant_attempts: u64) -> String {
    format!(
        "AIPerfSweep {namespace}/{name} results harvest made no durable progress for \
         {stagnant_attempts} consecutive attempts; not retrying. Clear \
         status.{SWEEP_HARVEST_EXHAUSTED_STATUS} to re-admit the harvest."
    )
}

/// The admission-guard message for a harvest whose budget is already spent.
///
/// The terminal write closes the counting window, so the consecutive-attempt
/// count is not re-read here; it is carried by the persisted `HarvestStalled`
/// condition, which is the durable diagnostic.
fn harvest_already_stalled_message(namespace: &str, name: &str) -> String {
    format!(
        "AIPerfSweep {namespace}/{name} results harvest is stalled after exhausting its \
         stagnation budget; not retrying. Clear status.{SWEEP_HARVEST_EXHAUSTED_STATUS} to \
         re-admit the harvest."
    )
}

/// The condition list with `HarvestStalled` set to `True`.
fn harvest_stalled_conditions(ctx: &HandlerContext, body: &Value, message: &str) -> Value {
    let existing = body
        .pointer("/status/conditions")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut conditions: Vec<Value> = existing
        .iter()
        .filter(|condition| {
            condition.get("type").and_then(Value::as_str) != Some(SWEEP_HARVEST_STALLED_CONDITION)
        })
        .cloned()
        .collect();
    conditions.push(json!({
        "type": SWEEP_HARVEST_STALLED_CONDITION,
        "status": "True",
        "reason": "RetriesExhausted",
        "message": message,
        "lastTransitionTime": whole_second_timestamp(ctx),
    }));
    Value::Array(conditions)
}

/// The condition list with `HarvestStalled` removed, or `None` when it is
/// already absent.
fn cleared_harvest_conditions(body: &Value) -> Option<Value> {
    let conditions = body
        .pointer("/status/conditions")
        .and_then(Value::as_array)?;
    let remaining: Vec<Value> = conditions
        .iter()
        .filter(|condition| {
            condition.get("type").and_then(Value::as_str) != Some(SWEEP_HARVEST_STALLED_CONDITION)
        })
        .cloned()
        .collect();
    (remaining.len() != conditions.len()).then_some(Value::Array(remaining))
}

/// Persist the harvest retry accounting as an identity-fenced JSON patch.
///
/// Every retry-state mutation — the pre-work reservation, the post-work
/// accounting, the terminal condition, and the success cleanup — goes through
/// this one fenced write. A name-addressed status merge would let a delayed
/// patch charge or clear a replacement CR's retry state after a
/// delete/recreate during an awaited harvest.
///
/// Returns `false` when the CR was replaced (the UID test rejected the patch),
/// which the caller propagates as "stop this incarnation".
async fn persist_sweep_harvest_retry_state(
    ctx: &HandlerContext,
    namespace: &str,
    name: &str,
    sweep_uid: &str,
    body: &Value,
    state: &SweepHarvestRetryState,
    conditions: Option<Value>,
) -> Result<bool, HandlerError> {
    let api = dynamic_api(ctx, namespace, &ResourceSelector::aiperf_sweeps());
    let mut ops = vec![json!({
        "op": "test", "path": "/metadata/uid", "value": sweep_uid,
    })];
    // RFC 6902 `add` needs the parent to exist; a CR whose status was never
    // written would otherwise reject the whole patch.
    if body.get("status").and_then(Value::as_object).is_none() {
        ops.push(json!({"op": "add", "path": "/status", "value": {}}));
    }
    ops.push(json!({
        "op": "add",
        "path": format!("/status/{SWEEP_HARVEST_ATTEMPTS_STATUS}"),
        "value": state.attempts,
    }));
    ops.push(json!({
        "op": "add",
        "path": format!("/status/{SWEEP_HARVEST_STAGNANT_STATUS}"),
        "value": state.stagnant_attempts,
    }));
    ops.push(json!({
        "op": "add",
        "path": format!("/status/{SWEEP_HARVEST_PROGRESS_STATUS}"),
        "value": state.progress,
    }));
    ops.push(json!({
        "op": "add",
        "path": format!("/status/{SWEEP_HARVEST_EXHAUSTED_STATUS}"),
        "value": state.exhausted,
    }));
    if let Some(conditions) = conditions {
        ops.push(json!({
            "op": "add", "path": "/status/conditions", "value": conditions,
        }));
    }
    let patch = match serde_json::from_value::<json_patch::Patch>(Value::Array(ops)) {
        Ok(patch) => patch,
        Err(error) => return Err(HandlerError::unexpected(error)),
    };
    let params = PatchParams {
        field_manager: Some(AGGREGATE_REF_FIELD_MANAGER.to_owned()),
        ..PatchParams::default()
    };
    match api
        .patch_status(name, &params, &Patch::Json::<()>(patch))
        .await
    {
        Ok(_) => Ok(true),
        Err(kube::Error::Api(response)) if response.code == 404 => {
            tracing::info!(
                namespace,
                name,
                sweep_uid,
                "Skipping stale harvest retry-state write for a deleted AIPerfSweep"
            );
            Ok(false)
        }
        Err(kube::Error::Api(response)) => {
            // A 422 means the UID test rejected the patch: either the CR was
            // replaced (skip) or something else is wrong (retry).
            if response.code == 422
                && !sweep_parent_is_current(ctx, namespace, name, sweep_uid).await?
            {
                tracing::info!(
                    namespace,
                    name,
                    sweep_uid,
                    "Skipping stale harvest retry-state write: UID test rejected"
                );
                return Ok(false);
            }
            Err(HandlerError::temporary(
                format!(
                    "AIPerfSweep {namespace}/{name}: harvest retry-state write failed {}; \
                     retrying",
                    publication_rejection_detail(&response)
                ),
                harvest_retry(ctx),
            ))
        }
        Err(error) => Err(HandlerError::temporary(
            format!(
                "AIPerfSweep {namespace}/{name}: harvest retry-state write failed {error}; \
                 retrying"
            ),
            harvest_retry(ctx),
        )),
    }
}

/// Clear the harvest retry accounting and any terminal condition after a
/// successful attempt.
///
/// `reserved` is the state this attempt persisted before the work, not the
/// pre-reservation body: a first-attempt success would otherwise read an
/// already-clear body and skip the cleanup, leaving the reservation behind.
async fn clear_sweep_harvest_stagnation(
    ctx: &HandlerContext,
    namespace: &str,
    name: &str,
    sweep_uid: &str,
    body: &Value,
    reserved: &SweepHarvestRetryState,
) -> Result<bool, HandlerError> {
    let conditions = cleared_harvest_conditions(body);
    if reserved.is_clear() && conditions.is_none() {
        return Ok(true);
    }
    persist_sweep_harvest_retry_state(
        ctx,
        namespace,
        name,
        sweep_uid,
        body,
        &SweepHarvestRetryState::default(),
        conditions,
    )
    .await
}

/// The durable-progress token for one harvest attempt.
///
/// The token summarises what the harvest has actually landed on disk: the
/// number of regular files under the sweep's epoch directory plus whether the
/// aggregate marker and the harvest sentinel are present. A failed attempt that
/// added files (a partial download that got further than the last one)
/// advances the token, which is what distinguishes slow progress from
/// stagnation. Symlinks are counted only as entries, never followed.
async fn harvest_progress_token(
    ctx: &HandlerContext,
    namespace: &str,
    name: &str,
    epoch: &str,
) -> Result<String, HandlerError> {
    let epoch_dir =
        aiperf_results::results_layout::sweep_epoch_dir(ctx.results_dir(), namespace, name, epoch);
    tokio::task::spawn_blocking(move || sweep_harvest_progress_token(&epoch_dir))
        .await
        .map_err(HandlerError::unexpected)
}

/// The blocking half of [`harvest_progress_token`].
fn sweep_harvest_progress_token(epoch_dir: &Path) -> String {
    let mut files = 0_u64;
    let mut stack = vec![epoch_dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) => {
                if error.kind() != std::io::ErrorKind::NotFound {
                    tracing::warn!(directory = %dir.display(), %error, "failed to list sweep harvest directory");
                }
                continue;
            }
        };
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    tracing::warn!(directory = %dir.display(), %error, "failed to read sweep harvest directory entry");
                    continue;
                }
            };
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if file_type.is_dir() {
                stack.push(entry.path());
            } else if file_type.is_file() {
                files = files.saturating_add(1);
            }
        }
    }
    let marker = epoch_dir.join(aiperf_results::results_layout::SWEEP_AGGREGATE_NAME);
    let aggregate = marker.is_file();
    let sentinel = aiperf_results::results_layout::sweep_harvest_sentinel_path(&marker).is_file();
    format!("files={files};aggregate={aggregate};sentinel={sentinel}")
}

/// The harvest body, with no retry policy of its own.
async fn harvest_aggregation_complete(
    ctx: &HandlerContext,
    args: HandlerArgs,
    epoch: &str,
    sweep_uid: &str,
) -> HandlerOutcome {
    let namespace = args.namespace().unwrap_or("").to_owned();
    let name = args.name().to_owned();
    let body = args.body.clone();
    let status = body
        .get("status")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let epoch = epoch.to_owned();
    let sweep_uid = sweep_uid.to_owned();

    let base_dir = ctx.results_dir().to_path_buf();
    let durable_ref = durable_sweep_aggregate_ref(ctx, &namespace, &name, &epoch)?;
    let aggregate_marker =
        aiperf_results::results_layout::sweep_epoch_dir(&base_dir, &namespace, &name, &epoch)
            .join(aiperf_results::results_layout::SWEEP_AGGREGATE_NAME);
    let jobset_name = format!("aiperf-{name}");

    // The resume path: status was published but the latest/index commit or the
    // source JobSet reap did not happen. The UID-fenced commit is idempotent.
    let aggregate_ref = status
        .get("aggregateRef")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let on_disk = {
        let marker = aggregate_marker.clone();
        tokio::task::spawn_blocking(move || sweep_aggregate_on_disk(&marker))
            .await
            .map_err(HandlerError::unexpected)?
    };
    if status.get("resultsAvailable").and_then(Value::as_bool) == Some(true)
        && aggregate_ref.get("url").is_some_and(value_is_truthy)
        && on_disk
    {
        commit_existing_sweep_archive(
            ctx,
            &base_dir,
            &namespace,
            &name,
            &epoch,
            &durable_ref,
            &jobset_name,
            &sweep_uid,
            true,
        )
        .await?;
        return Ok(None);
    }

    let fetched = fetch_sweep_aggregate(&namespace, &name, &epoch, &base_dir).await?;
    let (downloaded, listed) = match fetched {
        SweepAggregateFetch::Unavailable { listed, detail } => {
            handle_unavailable_sweep_harvest(
                ctx,
                listed,
                &base_dir,
                &namespace,
                &name,
                &epoch,
                &status,
                &durable_ref,
                &aggregate_marker,
                &jobset_name,
                &sweep_uid,
                &detail,
            )
            .await?;
            return Ok(None);
        }
        SweepAggregateFetch::Listed { downloaded, listed } => (downloaded, listed),
    };
    if downloaded == 0 {
        handle_zero_download_sweep_harvest(
            ctx,
            listed,
            &base_dir,
            &namespace,
            &name,
            &epoch,
            &status,
            &durable_ref,
            &aggregate_marker,
            &jobset_name,
            &sweep_uid,
        )
        .await?;
        return Ok(None);
    }

    if downloaded < listed {
        // Some advertised sibling artifacts failed to land. The only other
        // copy lives on the controller pod's `emptyDir`, so deleting the
        // JobSet now would destroy the missing files permanently.
        tracing::error!(
            namespace,
            name,
            downloaded,
            listed,
            jobset_name,
            "AIPerfSweep harvest downloaded fewer files than advertised; keeping \
             JobSet alive for re-harvest"
        );
        return Err(HandlerError::temporary(
            format!(
                "AIPerfSweep {namespace}/{name} aggregate harvest partial \
                 ({downloaded}/{listed} files downloaded); retrying"
            ),
            harvest_retry(ctx),
        ));
    }

    let on_disk = {
        let marker = aggregate_marker.clone();
        tokio::task::spawn_blocking(move || sweep_aggregate_on_disk(&marker))
            .await
            .map_err(HandlerError::unexpected)?
    };
    if !on_disk {
        tracing::error!(
            namespace,
            name,
            downloaded,
            marker = %aggregate_marker.display(),
            "AIPerfSweep harvest fetched files but aggregate.json is missing or \
             unparsable; keeping JobSet alive for re-harvest"
        );
        return Err(HandlerError::temporary(
            format!(
                "AIPerfSweep {namespace}/{name} aggregate harvest incomplete \
                 (aggregate.json not on disk after fetch); retrying"
            ),
            harvest_retry(ctx),
        ));
    }

    // Full success: complete the operator-owned archive metadata before
    // creating the commit sentinel. A failure retains the JobSet so the next
    // reconcile can retry while the controller's emptyDir still exists.
    let mut finalized = status.clone();
    finalized.insert("aggregateRef".to_owned(), durable_ref.clone());
    finalized.insert("resultsAvailable".to_owned(), json!(true));
    let (base, namespace_owned, name_owned, epoch_owned, marker) = (
        base_dir.clone(),
        namespace.clone(),
        name.clone(),
        epoch.clone(),
        aggregate_marker.clone(),
    );
    let archive = tokio::task::spawn_blocking(move || {
        finalize_sweep_archive(
            &base,
            &namespace_owned,
            &name_owned,
            &epoch_owned,
            &finalized,
        )
        .and_then(|()| {
            write_sweep_harvest_sentinel(&marker, downloaded, listed)
                .map_err(|error| PythonException::os_error(error.to_string()))
        })
    })
    .await;
    match archive {
        Ok(Ok(())) => {}
        // The archive error body is `({type(exc).__name__}: {exc})`.
        Ok(Err(error)) => {
            return Err(HandlerError::temporary(
                format!(
                    "AIPerfSweep {namespace}/{name} archive commit failed \
                     ({error}); retrying"
                ),
                harvest_retry(ctx),
            ));
        }
        Err(error) => return Err(HandlerError::unexpected(error)),
    }

    if !commit_sweep_archive(
        ctx,
        &base_dir,
        &namespace,
        &name,
        &epoch,
        Some(&durable_ref),
        Some(&sweep_uid),
    )
    .await?
    {
        return Ok(None);
    }

    // The aggregate is on the operator's PVC, so the sweep-controller pod has
    // nothing left to serve. Deleting its JobSet reaps the pod promptly —
    // otherwise it lingers until the CR's TTL reaper fires, because the
    // results-sidecar serves until terminated and a Job pod only reaches
    // `Succeeded` once all containers terminate.
    delete_sweep_jobset(ctx, &namespace, &jobset_name, &name, &sweep_uid).await?;
    Ok(None)
}

#[cfg(test)]
mod redaction_tests {
    use super::{
        is_sweep_credential_path, normalize_sweep_path_segment, redact_sweep_display_label,
    };

    #[test]
    fn a_credential_shaped_component_loses_its_value() {
        // The key is kept, the value is not.
        //
        // The first case looks wrong and is not: `redact_string`'s own
        // `key=value` pattern swallows the rest of the line once it matches, so
        // the trailing `,model=llama` goes too. Verified against the oracle —
        // `redact_sweep_display_label("api_key=sk-live-abc123,model=llama")`
        // returns `"api_key=<redacted>"` in Python as well.
        assert_eq!(
            redact_sweep_display_label("api_key=sk-live-abc123,model=llama"),
            "api_key=<redacted>"
        );
        // The `endpoint.headers` position is a credential path whatever the
        // header is called.
        assert_eq!(
            redact_sweep_display_label("endpoint.headers.X-Custom=abc"),
            "endpoint.headers.X-Custom=<redacted>"
        );
        // A suffix match counts too.
        assert_eq!(
            redact_sweep_display_label("my.apiToken=abc"),
            "my.apiToken=<redacted>"
        );
    }

    #[test]
    fn a_signature_suffixed_key_is_a_credential_path() {
        // The credential-path suffix list includes "signature", so a sweep varying
        // `{"mqsignature": ["abc123"]}` has its
        // label value-redacted by the suffix match. The generic
        // `redact_string` assignment pattern requires a word boundary before
        // "signature" (`aiperf_core::model::exchange::redact`), which `mqsignature=`
        // does not provide — the suffix entry is the only redaction that
        // fires for it.
        assert!(is_sweep_credential_path("mqsignature"));
        assert_eq!(
            redact_sweep_display_label("mqsignature=abc123"),
            "mqsignature=<redacted>"
        );
    }

    #[test]
    fn normalization_lowercases_before_filtering_like_python() {
        // The oracle lowercases the segment FIRST and then
        // filters `isalnum`: U+0130 lowercases to `i` + U+0307 and the
        // combining mark is then dropped, so `mqsİgnature` normalizes to
        // `mqsignature` and matches the "signature" suffix. Filtering before
        // lowercasing keeps the combining mark and the suffix match the
        // oracle makes is missed.
        assert_eq!(normalize_sweep_path_segment("mqsİgnature"), "mqsignature");
        assert!(is_sweep_credential_path("mqsİgnature"));
        assert_eq!(
            redact_sweep_display_label("mqs\u{130}gnature=abc123"),
            "mqs\u{130}gnature=<redacted>"
        );
    }

    #[test]
    fn an_ordinary_label_is_left_alone() {
        assert_eq!(
            redact_sweep_display_label("model=llama,isl=128"),
            "model=llama,isl=128"
        );
        assert_eq!(redact_sweep_display_label(""), "");
    }

    #[test]
    fn the_credential_vocabulary_matches_the_python() {
        for path in [
            "apiKey",
            "X-Api-Key",
            "authorization",
            "endpoint.headers.Authorization",
            "client_secret",
            "aws_access_key_id",
            "signature",
            "x-amz-security-token",
        ] {
            assert!(
                is_sweep_credential_path(path),
                "{path} is a credential path"
            );
        }
        for path in ["model", "isl", "concurrency", "endpoint.url"] {
            assert!(
                !is_sweep_credential_path(path),
                "{path} is not a credential path"
            );
        }
    }
}

#[cfg(test)]
mod retry_message_tests {
    use super::{api_detail, publication_rejection_detail, publication_transport_detail};

    /// The oracle is not self-consistent about where the colon sits. This
    /// module's `api_detail` sites keep `({status}): {reason}`; only the
    /// durable-publication retry uses `({status}: {reason})`. Pin both so a later
    /// "consistency" sweep cannot collapse them.
    #[test]
    fn the_apiserver_rejection_spelling_is_per_call_site() {
        let response = || kube::error::ErrorResponse {
            status: "Failure".to_owned(),
            message: "the server rejected our request".to_owned(),
            reason: "Conflict".to_owned(),
            code: 409,
        };
        assert_eq!(api_detail(&kube::Error::Api(response())), "(409): Conflict");
        assert_eq!(publication_rejection_detail(&response()), "(409: Conflict)");
    }

    /// The transport half of the durable-publication retry renders the
    /// oracle's `({type(exc).__name__}: {exc})`: for an
    /// aiohttp `ClientConnectorError` the message reads `… publication
    /// failed (ClientConnectorError: Cannot connect to host …); retrying`.
    #[test]
    fn the_transport_retry_detail_carries_the_python_exception_identity() {
        let error = kube::Error::Service("client error (Connect): dns error".into());
        let detail = publication_transport_detail(&error);
        assert!(
            detail.starts_with("(ClientConnectorError: ") && detail.ends_with(')'),
            "the oracle embeds (Type: body); got {detail}"
        );
    }
}

#[cfg(test)]
mod event_gate_tests {
    use super::harvest_identity_tests::context;
    use super::{HandlerArgs, HandlerContext, json, on_create, record_permanent_rejection};
    use crate::operator::engine::error::EngineError;
    use crate::operator::engine::events::{EventApi, EventPoster, PostingSettings, spawn_poster};
    use crate::operator::engine::handler::{HandlerKind, Reason};
    use crate::operator::engine::patch::Patch;
    use serde_json::Value;
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    /// The recording event transport: every posted core/v1 Event body.
    struct Recorder(Arc<Mutex<Vec<Value>>>);

    impl EventApi for Recorder {
        fn post_event<'a>(
            &'a self,
            _namespace: &'a str,
            body: &'a Value,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<(), EngineError>> + 'a>> {
            let posted = Arc::clone(&self.0);
            Box::pin(async move {
                posted.lock().expect("events").push(body.clone());
                Ok(())
            })
        }
    }

    fn args(
        body: Value,
        events: crate::operator::engine::events::EventSink,
        ctx: &HandlerContext,
    ) -> HandlerArgs {
        HandlerArgs {
            kind: HandlerKind::Cause(Reason::Create),
            body: Rc::new(body),
            patch: Rc::new(RefCell::new(Patch::new())),
            old: Rc::new(None),
            new: Rc::new(None),
            diff: Rc::new(Vec::new()),
            initial: false,
            deleted: false,
            event_type: None,
            retry: 0,
            started_utc_ns: 0,
            runtime: Duration::ZERO,
            events,
            clock: ctx.clock().clone(),
        }
    }

    async fn assert_invalid_template(template: Value, expected: &str) {
        let (ctx, _root) = context();
        let arguments = args(
            json!({
                "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep",
                "metadata": {"name": "s", "namespace": "ns", "uid": "u",
                             "generation": 1, "creationTimestamp": "2024-01-01T00:00:00Z"},
                "spec": {"image": "img:test", "podTemplate": template},
            }),
            crate::operator::engine::events::EventSink::detached(),
            &ctx,
        );
        // A nonexistent validator and dead kube client make any bypass fail:
        // refusal must happen in the operator, before either external effect.
        let error = on_create(&ctx, arguments.clone()).await.unwrap_err();
        assert!(
            matches!(error, super::HandlerError::Permanent { .. }),
            "{error}"
        );
        let status = arguments.patch.borrow().split_overlay().1.unwrap();
        let detail = status["conditions"][0]["message"].as_str().unwrap();
        assert!(detail.contains(expected), "{detail}");
        let failed = format!("Invalid spec: {detail}");
        let now = super::now_timestamp(&ctx);
        assert_eq!(
            status,
            json!({
                "phase": "Failed", "error": failed, "completionTime": now,
                "conditions": [
                    {"type": "ConfigValid", "status": "False", "reason": "SpecInvalid",
                     "message": detail, "lastTransitionTime": now},
                    {"type": "Failed", "status": "True", "reason": "SpecInvalid",
                     "message": failed, "lastTransitionTime": now},
                ],
            })
        );
        assert_eq!(
            error.to_string(),
            format!("AIPerfSweep spec invalid: {detail}")
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn sweep_create_rejects_each_privilege_escalating_override_without_admission() {
        for field in [
            "containerSecurityContext",
            "podSecurityContext",
            "container_security_context",
            "pod_security_context",
        ] {
            for (key, value) in [
                ("privileged", json!(true)),
                ("allowPrivilegeEscalation", json!(true)),
                ("runAsNonRoot", json!(false)),
                ("runAsUser", json!(0)),
                ("runAsGroup", json!(0)),
            ] {
                assert_invalid_template(json!({field: {key: value}}), key).await;
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn sweep_create_rejects_unknown_pod_template_keys_without_admission() {
        for key in ["imagePullPolicy", "unknownField"] {
            assert_invalid_template(json!({key: "Never"}), key).await;
        }
    }

    #[test]
    fn valid_template_aliases_are_preserved_for_rendering() {
        let template = super::kubernetes_template(&json!({
            "image": "img:test",
            "pod_template": {
                "node_selector": {"gpu": "true"},
                "container_security_context": {"runAsUser": 2000},
            },
        }))
        .unwrap();
        assert_eq!(
            template.pod_template,
            json!({
                "nodeSelector": {"gpu": "true"},
                "containerSecurityContext": {"runAsUser": 2000},
            })
        );
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn native_budget_rejection_uses_the_documented_spec_invalid_bucket() {
        use std::os::unix::fs::PermissionsExt;
        let root = tempfile::tempdir().unwrap();
        let binary = root.path().join("validator");
        let response = json!({
            "schemaVersion": aiperf_core::kubernetes_contracts::diagnostics::REJECTION_SCHEMA_VERSION,
            "diagnostics": [{"path": "sweep.sweep", "code": "out_of_range",
                "message": "admitted AIPerfSweep exceeds its variation-count budget"}],
            "truncated": false,
        });
        std::fs::write(
            &binary,
            format!("#!/bin/sh\nread -r request\nprintf '%s' '{response}'\nexit 2\n"),
        )
        .unwrap();
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o700)).unwrap();
        let (ctx, _root) = super::harvest_identity_tests::context_with_binary(binary);
        let arguments = args(
            json!({
                "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep",
                "metadata": {"name": "s", "namespace": "ns", "uid": "u", "generation": 1,
                             "creationTimestamp": "2024-01-01T00:00:00Z"},
                "spec": {"image": "img:test"},
            }),
            crate::operator::engine::events::EventSink::detached(),
            &ctx,
        );
        let error = tokio::task::LocalSet::new()
            .run_until(on_create(&ctx, arguments.clone()))
            .await
            .unwrap_err();
        assert!(
            matches!(error, super::HandlerError::Permanent { .. }),
            "{error}"
        );
        let status = arguments.patch.borrow().split_overlay().1.unwrap();
        assert_eq!(status["phase"], "Failed");
        assert_eq!(status["conditions"][0]["type"], "ConfigValid");
        assert_eq!(status["conditions"][0]["status"], "False");
        assert_eq!(status["conditions"][0]["reason"], "SpecInvalid");
        assert_eq!(status["conditions"][1]["reason"], "SpecInvalid");
        assert!(
            status["error"]
                .as_str()
                .unwrap()
                .contains("variation-count budget")
        );
        assert!(status.get("runtimeRef").is_none());
    }

    /// A validator child that exits 0 with an acknowledgement for a different
    /// request (or none at all) is a broken response contract, not a passing
    /// validation: `on_create` must record `SweepRejected` and stop before
    /// provisioning RBAC or the controller JobSet.
    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn a_drifted_validator_acknowledgement_stops_provisioning() {
        use std::os::unix::fs::PermissionsExt;
        let stale = json!({
            "schemaVersion": crate::operator::engine::native_role::SWEEP_MATERIALIZATION_SCHEMA_VERSION,
            "sourceDigest": crate::operator::engine::native_role::sweep_request_digest(b"another request"),
            "sweepName": "s", "sweepNamespace": "ns", "sweepUid": "u", "sweepGeneration": 1,
        });
        for (label, stdout) in [
            ("stale digest", stale.to_string()),
            ("malformed", "not json".to_owned()),
            ("empty", String::new()),
        ] {
            let root = tempfile::tempdir().unwrap();
            let binary = root.path().join("validator");
            std::fs::write(
                &binary,
                format!("#!/bin/sh\nread -r request\nprintf '%s' '{stdout}'\nexit 0\n"),
            )
            .unwrap();
            std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o700)).unwrap();
            let (ctx, _root) = super::harvest_identity_tests::context_with_binary(binary);
            let arguments = args(
                json!({
                    "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep",
                    "metadata": {"name": "s", "namespace": "ns", "uid": "u", "generation": 1,
                                 "creationTimestamp": "2024-01-01T00:00:00Z"},
                    "spec": {"image": "img:test"},
                }),
                crate::operator::engine::events::EventSink::detached(),
                &ctx,
            );
            let error = tokio::task::LocalSet::new()
                .run_until(on_create(&ctx, arguments.clone()))
                .await
                .unwrap_err();
            assert!(
                matches!(error, super::HandlerError::Permanent { .. }),
                "{label}: {error}"
            );
            assert!(
                error.to_string().contains("violated its private contract"),
                "{label}: {error}"
            );
            let status = arguments.patch.borrow().split_overlay().1.unwrap();
            assert_eq!(status["phase"], "Failed", "{label}");
            assert_eq!(
                status["conditions"][1]["reason"], "SweepRejected",
                "{label}"
            );
            assert!(status.get("runtimeRef").is_none(), "{label}");
        }
    }

    /// `kopf.event` gates on `settings.posting.enabled` ONLY, and
    /// `SweepRejected` posts through it — never through the level-gated `kopf.warn`.
    #[tokio::test(flavor = "current_thread")]
    async fn sweep_rejected_follows_the_raw_kopf_event_gate() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let object = json!({
                    "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep",
                    "metadata": {"name": "s", "namespace": "ns", "uid": "u"},
                });
                for (label, settings, expect_posted) in [
                    (
                        "posting.enabled=false suppresses kopf.event",
                        PostingSettings {
                            enabled: false,
                            ..PostingSettings::default()
                        },
                        false,
                    ),
                    (
                        "posting.level=ERROR still posts via kopf.event",
                        PostingSettings {
                            post_normal: false,
                            post_warning: false,
                            ..PostingSettings::default()
                        },
                        true,
                    ),
                ] {
                    let (ctx, _root) = context();
                    let posted = Arc::new(Mutex::new(Vec::new()));
                    let api: Rc<dyn EventApi> = Rc::new(Recorder(Arc::clone(&posted)));
                    let poster: EventPoster = spawn_poster(api, settings, ctx.clock().clone());
                    let arguments = args(object.clone(), poster.sink(), &ctx);
                    record_permanent_rejection(&ctx, &arguments, "sweep exceeds the limit");
                    let status = arguments.patch.borrow().split_overlay().1.unwrap();
                    let now = super::now_timestamp(&ctx);
                    assert_eq!(
                        status,
                        json!({
                            "phase": "Failed",
                            "error": "sweep exceeds the limit",
                            "completionTime": now,
                            "conditions": [
                                {"type": "ConfigValid", "status": "True", "reason": "SpecValid",
                                 "message": "The AIPerfSweep specification is structurally valid.",
                                 "lastTransitionTime": now},
                                {"type": "Failed", "status": "True", "reason": "SweepRejected",
                                 "message": "sweep exceeds the limit", "lastTransitionTime": now},
                            ],
                        })
                    );
                    for _ in 0..16 {
                        tokio::task::yield_now().await;
                    }
                    let posted = posted.lock().expect("events").clone();
                    assert_eq!(
                        posted
                            .iter()
                            .any(|body| body["reason"] == json!("SweepRejected")),
                        expect_posted,
                        "{label}: {posted:?}"
                    );
                    poster.stop().await;
                }
            })
            .await;
    }

    /// A structurally invalid sweep must announce itself, not only stamp
    /// status: the oracle logs and posts `SweepRejected` for every rejection,
    /// which is what surfaces it in `kubectl describe`.
    #[tokio::test(flavor = "current_thread")]
    async fn an_invalid_spec_posts_the_sweep_rejected_warning() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (ctx, _root) = context();
                let posted = Arc::new(Mutex::new(Vec::new()));
                let api: Rc<dyn EventApi> = Rc::new(Recorder(Arc::clone(&posted)));
                let poster: EventPoster =
                    spawn_poster(api, PostingSettings::default(), ctx.clock().clone());
                let arguments = args(
                    json!({
                        "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep",
                        "metadata": {"name": "s", "namespace": "ns", "uid": "u",
                                     "generation": 1, "creationTimestamp": "2024-01-01T00:00:00Z"},
                        "spec": {"image": "img:test",
                                 "podTemplate": {"containerSecurityContext": {"privileged": true}}},
                    }),
                    poster.sink(),
                    &ctx,
                );
                let error = on_create(&ctx, arguments).await.unwrap_err();
                assert!(
                    matches!(error, super::HandlerError::Permanent { .. }),
                    "{error}"
                );
                for _ in 0..16 {
                    tokio::task::yield_now().await;
                }
                let posted = posted.lock().expect("events").clone();
                let rejected = posted
                    .iter()
                    .find(|body| body["reason"] == json!("SweepRejected"))
                    .expect("the rejection is announced as an event");
                assert_eq!(rejected["type"], json!("Warning"));
                assert!(
                    rejected["message"]
                        .as_str()
                        .is_some_and(|message| message.starts_with("Invalid spec: ")),
                    "the event carries the rejection message: {:?}",
                    rejected["message"]
                );
                poster.stop().await;
            })
            .await;
    }
}

#[cfg(test)]
mod harvest_identity_tests {
    use super::*;
    use crate::operator::config::OperatorConfig;
    use crate::operator::engine::clock::EngineClock;
    use crate::operator::objects::environment::ManifestEnvironment;
    use std::{collections::BTreeMap, rc::Rc, sync::Arc};

    /// A context whose kube client points at a dead port: any apiserver call
    /// fails, so a clean `Ok(None)` proves the refusal happened before the
    /// identity reads.
    pub(super) fn context() -> (HandlerContext, tempfile::TempDir) {
        context_with_binary(std::path::PathBuf::from("/unused/native-aiperf"))
    }

    #[allow(clippy::arc_with_non_send_sync)] // HandlerContext is deliberately LocalSet-bound.
    pub(super) fn context_with_binary(
        binary: std::path::PathBuf,
    ) -> (HandlerContext, tempfile::TempDir) {
        let root = tempfile::tempdir().unwrap();
        let index = crate::runs_index::RunsIndex::open(&root.path().join("index.sqlite")).unwrap();
        let clock = EngineClock::simulated(
            Rc::new(aiperf_core::clock::SimClock::new()),
            1_700_000_000_000_000_000,
        )
        .unwrap();
        crate::operator::handlers::fake_kube::initialize_crypto_provider();
        let client =
            kube::Client::try_from(kube::Config::new("http://127.0.0.1:1".parse().unwrap()))
                .unwrap();
        (
            HandlerContext::new(
                client,
                clock,
                Arc::new(OperatorConfig::from_map(&BTreeMap::new()).unwrap()),
                Arc::new(ManifestEnvironment::default()),
                root.path().to_owned(),
                Arc::new(index),
                Rc::new(crate::operator::engine::cancellation::CancellationRegistry::new(200)),
                Some(binary),
            ),
            root,
        )
    }

    #[tokio::test(flavor = "current_thread")]
    async fn an_epoch_outside_the_grammar_skips_the_harvest() {
        let (ctx, _root) = context();
        let body = json!({"metadata": {"uid": "sweep-uid-1"}});
        let status = json!({
            "aggregation": {"phase": "Complete"},
            "runEpoch": "../../../victim/sweeps/v/1714069323",
        });
        let resolved = resolve_sweep_harvest_identity(
            &ctx,
            &body,
            status.as_object().unwrap(),
            "victim-sweep",
            "bench",
        )
        .await;
        // Without the fence the raw string would reach `sweep_epoch_dir` and
        // the harvest would walk outside the sweep's own tree. The refusal is
        // a skip: no identity read runs (the dead client would have failed
        // it), and the JobSet is kept for the CR's TTL reaper.
        assert!(matches!(resolved, Ok(None)), "got {resolved:?}");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_non_string_epoch_is_stringified_then_fenced() {
        let (ctx, _root) = context();
        let body = json!({"metadata": {"uid": "sweep-uid-1"}});
        // A boolean `runEpoch` stringifies to Python's `True`, which is not an
        // epoch key either; the fence refuses it before any path is built.
        let status = json!({"aggregation": {"phase": "Complete"}, "runEpoch": true});
        let resolved = resolve_sweep_harvest_identity(
            &ctx,
            &body,
            status.as_object().unwrap(),
            "sweep",
            "bench",
        )
        .await;
        assert!(matches!(resolved, Ok(None)), "got {resolved:?}");
    }
}

#[cfg(test)]
mod harvest_fetch_tests {
    //! The harvest fetch's error contract: a malformed sidecar payload is the
    //! decode channel the oracle lets propagate (it catches only
    //! `(aiohttp.ClientError, ConnectionError, TimeoutError,
    //! OSError)`), so the reconcile must RETRY it — never flatten it into the
    //! zero-file result that lets the pre-sentinel recovery commit a partial
    //! harvest as complete.
    //!
    //! An unavailable listing is a third class: the file set is unknown, so it
    //! is never an empty harvest, but an `aggregate.json` plus the
    //! harvest-complete sentinel on disk is independently proven complete and
    //! must still be recovered. Conflating the two either publishes a
    //! zero-file success or strands a finished archive unpublished.

    use super::*;
    use crate::operator::config::OperatorConfig;
    use crate::operator::engine::clock::EngineClock;
    use crate::operator::engine::events::{EventApi, EventPoster, PostingSettings, spawn_poster};
    use crate::operator::engine::fetch_client::{
        FetchError, ResultsFetchClient, ResultsFetchClients, install_fetch_clients,
        uninstall_fetch_clients,
    };
    use crate::operator::engine::handler::{HandlerKind, Reason};
    use crate::operator::engine::patch::Patch;
    use crate::operator::handlers::fake_kube::FakeKube;
    use crate::operator::objects::environment::ManifestEnvironment;
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::path::Path;
    use std::pin::Pin;
    use std::rc::Rc;
    use std::sync::Arc;
    use std::time::Duration;

    const NAMESPACE: &str = "bench";
    const NAME: &str = "sweep-9";
    const UID: &str = "sweep-uid-9";
    const EPOCH: &str = "1700000000";

    /// The scripted fetch seam: the listing and the batch download each
    /// return a canned outcome.
    struct ScriptedFetch {
        list: Result<Option<Vec<Value>>, FetchError>,
        download: Result<Vec<String>, FetchError>,
    }

    impl ResultsFetchClient for ScriptedFetch {
        fn get_metrics<'a>(
            &'a self,
            _host: &'a str,
        ) -> Pin<Box<dyn std::future::Future<Output = Result<Option<Value>, FetchError>> + 'a>>
        {
            Box::pin(async { Ok(None) })
        }

        fn get_results_list<'a>(
            &'a self,
            _host: &'a str,
        ) -> Pin<Box<dyn std::future::Future<Output = Result<Option<Vec<Value>>, FetchError>> + 'a>>
        {
            let list = self.list.clone();
            Box::pin(async move { list })
        }

        fn download_all_results<'a>(
            &'a self,
            _host: &'a str,
            _dest_dir: &'a Path,
        ) -> Pin<Box<dyn std::future::Future<Output = Result<Vec<String>, FetchError>> + 'a>>
        {
            let download = self.download.clone();
            Box::pin(async move { download })
        }

        fn get_progress<'a>(
            &'a self,
            _host: &'a str,
        ) -> Pin<Box<dyn std::future::Future<Output = Result<Value, FetchError>> + 'a>> {
            Box::pin(async { Ok(json!({"phases": {}})) })
        }

        fn send_shutdown<'a>(
            &'a self,
            _host: &'a str,
        ) -> Pin<Box<dyn std::future::Future<Output = Result<bool, FetchError>> + 'a>> {
            Box::pin(async { Ok(true) })
        }
    }

    struct ScriptedCaches {
        client: Rc<ScriptedFetch>,
    }

    impl ResultsFetchClients for ScriptedCaches {
        fn acquire<'a>(
            &'a self,
            _key: &'a str,
        ) -> Pin<Box<dyn std::future::Future<Output = Rc<dyn ResultsFetchClient>> + 'a>> {
            let client: Rc<dyn ResultsFetchClient> = self.client.clone();
            Box::pin(async move { client })
        }

        fn release<'a>(
            &'a self,
            _key: &'a str,
        ) -> Pin<Box<dyn std::future::Future<Output = ()> + 'a>> {
            Box::pin(async {})
        }

        fn sidecar_client(&self) -> Rc<dyn ResultsFetchClient> {
            let client: Rc<dyn ResultsFetchClient> = self.client.clone();
            client
        }

        fn close<'a>(
            &'a self,
            _key: &'a str,
        ) -> Pin<Box<dyn std::future::Future<Output = ()> + 'a>> {
            Box::pin(async {})
        }
    }

    struct Sink;

    impl EventApi for Sink {
        fn post_event<'a>(
            &'a self,
            _namespace: &'a str,
            _body: &'a Value,
        ) -> Pin<
            Box<
                dyn std::future::Future<
                        Output = Result<(), crate::operator::engine::error::EngineError>,
                    > + 'a,
            >,
        > {
            Box::pin(async { Ok(()) })
        }
    }

    /// The aggregation-complete body the field watch hands the handler.
    fn sweep_body() -> Value {
        json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfSweep",
            "metadata": {"name": NAME, "namespace": NAMESPACE, "uid": UID},
            "spec": {"benchmark": {}, "sweep": {}},
            "status": {
                "aggregation": {"phase": "Complete"},
                "runEpoch": EPOCH,
            },
        })
    }

    #[allow(clippy::arc_with_non_send_sync)] // HandlerContext is deliberately LocalSet-bound.
    fn context(fake: &FakeKube, results_dir: &Path) -> HandlerContext {
        let index = crate::runs_index::RunsIndex::open(&results_dir.join("index.sqlite")).unwrap();
        let clock = EngineClock::simulated(
            Rc::new(aiperf_core::clock::SimClock::new()),
            1_700_000_000_000_000_000,
        )
        .unwrap();
        HandlerContext::new(
            fake.client(),
            clock,
            Arc::new(OperatorConfig::from_map(&BTreeMap::new()).unwrap()),
            Arc::new(ManifestEnvironment::default()),
            results_dir.to_path_buf(),
            Arc::new(index),
            Rc::new(crate::operator::engine::cancellation::CancellationRegistry::new(200)),
            Some(std::path::PathBuf::from("/unused/native-aiperf")),
        )
    }

    fn args(
        body: Value,
        events: crate::operator::engine::events::EventSink,
        ctx: &HandlerContext,
    ) -> HandlerArgs {
        HandlerArgs {
            kind: HandlerKind::Cause(Reason::Update),
            body: Rc::new(body),
            patch: Rc::new(RefCell::new(Patch::new())),
            old: Rc::new(None),
            new: Rc::new(None),
            diff: Rc::new(Vec::new()),
            initial: false,
            deleted: false,
            event_type: None,
            retry: 0,
            started_utc_ns: 0,
            runtime: Duration::ZERO,
            events,
            clock: ctx.clock().clone(),
        }
    }

    /// The rig: the sweep CR is live in the fake apiserver with the body's
    /// UID, the JobSet is GONE (the dangerous pre-sentinel branch), and a
    /// parseable `aggregate.json` is already on disk with no harvest
    /// sentinel — exactly the state where flattening a decode error into
    /// "zero files" commits the partial archive as done.
    struct Rig {
        ctx: HandlerContext,
        _root: tempfile::TempDir,
        aggregate: std::path::PathBuf,
        _poster: EventPoster,
        args: HandlerArgs,
    }

    fn rig(fake: &FakeKube, scripted: ScriptedFetch) -> Rig {
        let body = sweep_body();
        fake.insert(
            cr::GROUP,
            cr::VERSION,
            cr::SWEEP_PLURAL,
            NAMESPACE,
            NAME,
            body.clone(),
        );
        let root = tempfile::tempdir().unwrap();
        let epoch_dir =
            aiperf_results::results_layout::sweep_epoch_dir(root.path(), NAMESPACE, NAME, EPOCH);
        std::fs::create_dir_all(&epoch_dir).unwrap();
        let aggregate = epoch_dir.join(aiperf_results::results_layout::SWEEP_AGGREGATE_NAME);
        std::fs::write(&aggregate, b"{}").unwrap();
        // The children manifest lets pre-sentinel recovery commit run to
        // completion, so the check observes the actual
        // zero-file commit (sentinel back-filled 0/0 + status PATCH) instead
        // of stopping at an unrelated fixture gap.
        std::fs::write(
            epoch_dir.join(aiperf_results::results_layout::SWEEP_CHILDREN_MANIFEST_NAME),
            br#"{"children": []}"#,
        )
        .unwrap();
        install_fetch_clients(Rc::new(ScriptedCaches {
            client: Rc::new(scripted),
        }));
        let ctx = context(fake, root.path());
        let poster = spawn_poster(
            Rc::new(Sink),
            PostingSettings::default(),
            ctx.clock().clone(),
        );
        let args = args(body, poster.sink(), &ctx);
        Rig {
            ctx,
            _root: root,
            aggregate,
            _poster: poster,
            args,
        }
    }

    /// Whether a commit (the aggregate-ref publication or the JobSet reap)
    /// left the operator.
    ///
    /// The harvest's retry accounting is itself a status PATCH, so a bare
    /// "no PATCH" assertion would now be wrong: what must never happen on a
    /// failed attempt is the publication of completeness or the JobSet delete.
    fn committed(fake: &FakeKube) -> bool {
        fake.requests().iter().any(|request| {
            if request.method == "DELETE" {
                return true;
            }
            if request.method != "PATCH" {
                return false;
            }
            let body = request.body.to_string();
            body.contains("aggregateRef") || body.contains("resultsAvailable")
        })
    }

    /// No completeness publication or JobSet DELETE leaves the operator, the
    /// sentinel stays unwritten, and the on-disk aggregate is untouched.
    fn assert_without_commit(rig: &Rig, fake: &FakeKube) {
        assert!(
            !committed(fake),
            "no archive commit or JobSet reap may leave the operator: {:?}",
            fake.trace()
        );
        let sentinel = aiperf_results::results_layout::sweep_harvest_sentinel_path(&rig.aggregate);
        assert!(
            !sentinel.is_file(),
            "the harvest sentinel must stay unwritten: {sentinel:?}"
        );
        assert_eq!(
            std::fs::read(&rig.aggregate).unwrap(),
            b"{}",
            "the aggregate must not be finalized"
        );
    }

    /// The completed archive's status reaches the fake apiserver.
    fn assert_published(fake: &FakeKube) {
        let key = (
            cr::GROUP.to_owned(),
            cr::VERSION.to_owned(),
            cr::SWEEP_PLURAL.to_owned(),
            NAMESPACE.to_owned(),
            NAME.to_owned(),
        );
        let status = fake
            .get(&key)
            .and_then(|body| body.get("status").cloned())
            .unwrap_or(Value::Null);
        assert_eq!(
            status.get("resultsAvailable"),
            Some(&json!(true)),
            "the completed archive must be published: {status}"
        );
        assert!(
            status
                .get("aggregateRef")
                .is_some_and(|value| value.is_object()),
            "the durable aggregate ref must be published: {status}"
        );
    }

    /// The decode error never reaches a commit: the handler errs for a retry.
    fn assert_retried_without_commit(rig: &Rig, fake: &FakeKube, outcome: HandlerOutcome) {
        let error = outcome.expect_err("a decode failure must retry, never commit");
        assert!(
            matches!(error, HandlerError::Unexpected { .. }),
            "the oracle's uncaught decode channel is kopf's generic retry: {error:?}"
        );
        assert_without_commit(rig, fake);
    }

    /// A truthy non-object `/api/results/list` payload raises `AttributeError`
    /// at `data.get("files", [])` in the oracle, escaping the `except` tuple.
    #[tokio::test(flavor = "current_thread")]
    async fn a_malformed_listing_retries_instead_of_committing_a_zero_file_archive() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let rig = rig(
                    &fake,
                    ScriptedFetch {
                        list: Err(FetchError::decode("results list payload is not an object")),
                        download: Ok(Vec::new()),
                    },
                );
                let outcome = on_aggregation_complete(&rig.ctx, rig.args.clone()).await;
                uninstall_fetch_clients();
                assert_retried_without_commit(&rig, &fake, outcome);
            })
            .await;
    }

    /// The batch download's internal re-listing hits the same decode channel
    /// after the first listing succeeded.
    #[tokio::test(flavor = "current_thread")]
    async fn a_malformed_relisting_during_download_retries_instead_of_committing() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let rig = rig(
                    &fake,
                    ScriptedFetch {
                        list: Ok(Some(vec![json!({"name": "aggregate.json", "size": 2})])),
                        download: Err(FetchError::decode(
                            "results listing failed to decode: expected object",
                        )),
                    },
                );
                let outcome = on_aggregation_complete(&rig.ctx, rig.args.clone()).await;
                uninstall_fetch_clients();
                assert_retried_without_commit(&rig, &fake, outcome);
            })
            .await;
    }

    /// A destination I/O or transport failure after a nonempty first listing
    /// must not erase that listing and recover the partial archive as pre-sentinel.
    #[tokio::test(flavor = "current_thread")]
    async fn a_failed_download_after_a_nonempty_listing_retries_instead_of_committing() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let rig = rig(
                    &fake,
                    ScriptedFetch {
                        list: Ok(Some(vec![
                            json!({"name": "aggregate.json", "size": 2}),
                            json!({"name": "profile.json", "size": 2}),
                        ])),
                        download: Err(FetchError::other("destination write failed")),
                    },
                );
                let outcome = on_aggregation_complete(&rig.ctx, rig.args.clone()).await;
                uninstall_fetch_clients();
                let error = outcome.expect_err("a failed nonempty download must retry");
                assert!(
                    matches!(error, HandlerError::Temporary { .. }),
                    "the advertised files keep the harvest on the retry path: {error:?}"
                );
                assert_without_commit(&rig, &fake);
            })
            .await;
    }

    /// A failed repeated download must not strand an archive whose existing
    /// sentinel independently proves that an earlier harvest completed.
    #[tokio::test(flavor = "current_thread")]
    async fn a_failed_download_recovers_a_sentinel_backed_archive() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let rig = rig(
                    &fake,
                    ScriptedFetch {
                        list: Ok(Some(vec![
                            json!({"name": "aggregate.json", "size": 2}),
                            json!({"name": "profile.json", "size": 2}),
                        ])),
                        download: Err(FetchError::other("destination write failed")),
                    },
                );
                write_sweep_harvest_sentinel(&rig.aggregate, 2, 2).unwrap();
                assert_eq!(
                    rig.args.body.pointer("/status/resultsAvailable"),
                    None,
                    "the regression starts from an unpublished status"
                );
                let outcome = on_aggregation_complete(&rig.ctx, rig.args.clone()).await;
                uninstall_fetch_clients();
                assert!(
                    outcome.is_ok(),
                    "a sentinel-backed archive must recover, not retry: {outcome:?}"
                );
                assert_published(&fake);
            })
            .await;
    }

    /// The caught side of the oracle's `except` tuple: a transport-degraded
    /// listing (`Ok(None)`) still flows into the zero-file path, whose
    /// not-on-disk branch is the bounded harvest retry — never the decode
    /// channel's generic retry, and never a commit.
    #[tokio::test(flavor = "current_thread")]
    async fn an_unreachable_sidecar_stays_on_the_zero_file_retry_path() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let body = sweep_body();
                fake.insert(
                    cr::GROUP,
                    cr::VERSION,
                    cr::SWEEP_PLURAL,
                    NAMESPACE,
                    NAME,
                    body.clone(),
                );
                let root = tempfile::tempdir().unwrap();
                // No aggregate on disk: the zero-file path's retry branch.
                install_fetch_clients(Rc::new(ScriptedCaches {
                    client: Rc::new(ScriptedFetch {
                        list: Ok(None),
                        download: Ok(Vec::new()),
                    }),
                }));
                let ctx = context(&fake, root.path());
                let poster = spawn_poster(
                    Rc::new(Sink),
                    PostingSettings::default(),
                    ctx.clock().clone(),
                );
                let arguments = args(body, poster.sink(), &ctx);
                let outcome = on_aggregation_complete(&ctx, arguments).await;
                uninstall_fetch_clients();
                let error = outcome.expect_err("an unreachable sidecar retries");
                assert!(
                    matches!(error, HandlerError::Temporary { .. }),
                    "the oracle's caught transport set degrades to the harvest \
                     retry: {error:?}"
                );
                assert!(
                    !committed(&fake),
                    "nothing commits for an unreachable sidecar: {:?}",
                    fake.trace()
                );
                poster.stop().await;
            })
            .await;
    }

    /// The durable-completion recovery.
    ///
    /// An interruption after `aggregate.json` and the harvest-complete
    /// sentinel were written but before `resultsAvailable`/`aggregateRef` were
    /// published, followed by sidecar loss, must still publish the archive:
    /// the sentinel independently proves the harvest finished, so an
    /// unavailable listing is not a reason to keep a completed archive
    /// unpublished forever.
    #[tokio::test(flavor = "current_thread")]
    async fn an_unavailable_listing_recovers_a_sentinel_backed_archive() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let rig = rig(
                    &fake,
                    ScriptedFetch {
                        list: Err(FetchError::unavailable("sidecar is gone")),
                        download: Ok(Vec::new()),
                    },
                );
                // The full-success path writes the sentinel immediately after
                // finalizing the aggregate and before publishing status.
                write_sweep_harvest_sentinel(&rig.aggregate, 2, 2).unwrap();
                assert_eq!(
                    rig.args.body.pointer("/status/resultsAvailable"),
                    None,
                    "the regression starts from an unpublished status"
                );
                let outcome = on_aggregation_complete(&rig.ctx, rig.args.clone()).await;
                uninstall_fetch_clients();
                assert!(
                    outcome.is_ok(),
                    "a sentinel-backed archive must recover, not retry: {outcome:?}"
                );
                assert_published(&fake);
            })
            .await;
    }

    /// Without a durable archive, an unavailable listing stays a retry: the
    /// file set is unknown, so it is never a zero-file success.
    #[tokio::test(flavor = "current_thread")]
    async fn an_unavailable_listing_without_a_durable_archive_retries() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let body = sweep_body();
                fake.insert(
                    cr::GROUP,
                    cr::VERSION,
                    cr::SWEEP_PLURAL,
                    NAMESPACE,
                    NAME,
                    body.clone(),
                );
                let root = tempfile::tempdir().unwrap();
                // No aggregate on disk at all.
                install_fetch_clients(Rc::new(ScriptedCaches {
                    client: Rc::new(ScriptedFetch {
                        list: Err(FetchError::unavailable("sidecar is gone")),
                        download: Ok(Vec::new()),
                    }),
                }));
                let ctx = context(&fake, root.path());
                let poster = spawn_poster(
                    Rc::new(Sink),
                    PostingSettings::default(),
                    ctx.clock().clone(),
                );
                let arguments = args(body, poster.sink(), &ctx);
                let outcome = on_aggregation_complete(&ctx, arguments).await;
                uninstall_fetch_clients();
                let error = outcome.expect_err("an unavailable listing retries");
                assert!(
                    matches!(error, HandlerError::Temporary { .. }),
                    "an unavailable listing with no durable archive is a retry: {error:?}"
                );
                assert!(
                    !committed(&fake),
                    "nothing commits without a durable archive: {:?}",
                    fake.trace()
                );
                poster.stop().await;
            })
            .await;
    }
}

#[cfg(test)]
mod child_lineage_tests {
    use super::*;
    use std::fs;

    /// Write `children.json` for `bench/satsweep/1714069323` under `dir`.
    fn seed_manifest(dir: &Path, children: &str) {
        let epoch_dir =
            aiperf_results::results_layout::sweep_epoch_dir(dir, "bench", "satsweep", "1714069323");
        fs::create_dir_all(&epoch_dir).unwrap();
        fs::write(
            epoch_dir.join(aiperf_results::results_layout::SWEEP_CHILDREN_MANIFEST_NAME),
            children,
        )
        .unwrap();
    }

    /// Materialize and read back the one child's `sweep.json`.
    fn materialized_marker(dir: &Path, namespace: &str, child: &str) -> Value {
        let count =
            materialize_sweep_child_lineage(dir, "bench", "satsweep", "1714069323").unwrap();
        assert_eq!(count, 1);
        serde_json::from_slice(
            &fs::read(dir.join(namespace).join(child).join("sweep.json")).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn materialize_skips_path_escaping_children_but_keeps_honest_ones() {
        let dir = tempfile::tempdir().unwrap();
        seed_manifest(
            dir.path(),
            r#"{"children": [
                {"name": "child-0", "namespace": "bench", "variation_index": 0},
                {"name": "cron.d", "namespace": "../../../../etc", "variation_index": 1},
                {"name": "..", "namespace": "bench", "variation_index": 2}
            ]}"#,
        );
        let count =
            materialize_sweep_child_lineage(dir.path(), "bench", "satsweep", "1714069323").unwrap();
        assert_eq!(count, 1, "only the honest child's marker is written");
        assert!(dir.path().join("bench/child-0/sweep.json").is_file());
        // The fenced entries wrote nothing, inside or outside the tree —
        // `bench/../sweep.json` would have landed at the tree root.
        assert!(!dir.path().join("etc").exists());
        assert!(!dir.path().join("sweep.json").exists());
    }

    #[test]
    fn materialize_coerces_the_index_fields_like_python_int() {
        // `int("3")` is 3, `int(2.9)` is 2, `int(True)` is 1;
        // a strict `as_i64` port retried each forever.
        for (value, expected) in [(r#""3""#, 3), ("2.9", 2), ("true", 1), ("3", 3)] {
            let dir = tempfile::tempdir().unwrap();
            seed_manifest(
                dir.path(),
                &format!(r#"{{"children": [{{"name": "child-0", "variation_index": {value}}}]}}"#),
            );
            let marker = materialized_marker(dir.path(), "bench", "child-0");
            assert_eq!(
                marker["variation_index"],
                json!(expected),
                "variation_index {value}"
            );
        }
    }

    #[test]
    fn materialize_coerces_trial_index_with_a_null_check_only() {
        // `int(trial_value) if trial_value is not None else None`:
        // `False` coerces to 0, a string parses, and an
        // absent key stays null.
        let dir = tempfile::tempdir().unwrap();
        seed_manifest(
            dir.path(),
            r#"{"children": [
                {"name": "child-false", "variation_index": 0, "trial_index": false},
                {"name": "child-str", "variation_index": 0, "trial_index": "1"},
                {"name": "child-none", "variation_index": 0}
            ]}"#,
        );
        let count =
            materialize_sweep_child_lineage(dir.path(), "bench", "satsweep", "1714069323").unwrap();
        assert_eq!(count, 3);
        for (child, expected) in [
            ("child-false", json!(0)),
            ("child-str", json!(1)),
            ("child-none", Value::Null),
        ] {
            let marker: Value = serde_json::from_slice(
                &fs::read(dir.path().join("bench").join(child).join("sweep.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(marker["trial_index"], expected, "{child}");
        }
    }

    #[test]
    fn materialize_stringifies_non_string_fields_the_python_way() {
        // `str(child_namespace)`, `str(child.get("variation_label") or "")`,
        // `str(child.get("child_run_epoch") or epoch)`.
        let dir = tempfile::tempdir().unwrap();
        seed_manifest(
            dir.path(),
            r#"{"children": [
                {"name": "child-0", "namespace": 123, "variation_index": 0,
                 "variation_label": 5, "child_run_epoch": 1714069500}
            ]}"#,
        );
        let marker = materialized_marker(dir.path(), "123", "child-0");
        assert_eq!(marker["variation_label"], json!("5"));
        assert_eq!(marker["child_run_epoch"], json!("1714069500"));
    }

    #[test]
    fn a_signature_suffixed_axis_loses_its_value_before_the_marker_write() {
        // Sweeping `{"mqsignature": ["abc123"]}` produces the variation label
        // `mqsignature=abc123`; the oracle value-redacts it (the "signature"
        // credential-path suffix) before the `sweep.json` write. The generic `redact_string`
        // assignment regex requires a word boundary before "signature", which
        // `mqsignature=` does not provide — without the suffix entry the
        // value persists on disk.
        let dir = tempfile::tempdir().unwrap();
        seed_manifest(
            dir.path(),
            r#"{"children": [{"name": "child-0", "variation_index": 0,
                 "variation_label": "mqsignature=abc123"}]}"#,
        );
        let marker = materialized_marker(dir.path(), "bench", "child-0");
        assert_eq!(marker["variation_label"], json!("mqsignature=<redacted>"));
        let raw = fs::read_to_string(dir.path().join("bench/child-0/sweep.json")).unwrap();
        assert!(
            !raw.contains("abc123"),
            "the credential value must not persist in sweep.json: {raw}"
        );
    }

    #[test]
    fn materialize_rejects_an_uncoercible_variation_index_the_python_way() {
        let dir = tempfile::tempdir().unwrap();
        seed_manifest(
            dir.path(),
            r#"{"children": [{"name": "child-0", "variation_index": "abc"}]}"#,
        );
        let error = materialize_sweep_child_lineage(dir.path(), "bench", "satsweep", "1714069323")
            .expect_err("int('abc') raises in Python too");
        // The oracle's retry embeds `({type(exc).__name__}: {exc})`,
        // so the error carries the exception identity.
        assert_eq!(
            error.to_string(),
            "ValueError: invalid literal for int() with base 10: 'abc'"
        );
    }
}

#[cfg(test)]
mod archive_commit_retry_tests {
    use super::*;
    use std::fs;

    /// The child-lineage commit retry embeds
    /// `({type(exc).__name__}: {exc})`, not the bare exception body.
    #[tokio::test(flavor = "current_thread")]
    async fn the_child_lineage_retry_names_the_python_exception_type() {
        let (ctx, root) = super::harvest_identity_tests::context();
        let epoch_dir = aiperf_results::results_layout::sweep_epoch_dir(
            root.path(),
            "bench",
            "satsweep",
            "1714069323",
        );
        fs::create_dir_all(&epoch_dir).unwrap();
        // No children.json on disk: the lineage materialization fails the way
        // the oracle's `ValueError("missing sweep children manifest: ...")`
        // does.
        let error = commit_sweep_archive(
            &ctx,
            root.path(),
            "bench",
            "satsweep",
            "1714069323",
            None,
            None,
        )
        .await
        .expect_err("a missing children manifest keeps the JobSet alive for a retry");
        let HandlerError::Temporary { message, .. } = error else {
            panic!("expected a temporary error, got {error:?}");
        };
        assert_eq!(
            message,
            format!(
                "AIPerfSweep bench/satsweep epoch=1714069323: child-lineage commit \
                 failed (ValueError: missing sweep children manifest: {}); retrying \
                 before the sweep-controller JobSet is deleted",
                epoch_dir
                    .join(aiperf_results::results_layout::SWEEP_CHILDREN_MANIFEST_NAME)
                    .display()
            )
        );
    }
}

#[cfg(test)]
mod archive_finalize_tests {
    use super::*;
    use std::fs;

    /// Seed `aggregate.json` for the sweep, finalize against `status`, and
    /// read the rewritten aggregate back.
    fn finalized(dir: &Path, doc: &str, status: Value) -> Value {
        let epoch_dir =
            aiperf_results::results_layout::sweep_epoch_dir(dir, "bench", "satsweep", "1714069323");
        fs::create_dir_all(&epoch_dir).unwrap();
        fs::write(
            epoch_dir.join(aiperf_results::results_layout::SWEEP_AGGREGATE_NAME),
            doc,
        )
        .unwrap();
        finalize_sweep_archive(
            dir,
            "bench",
            "satsweep",
            "1714069323",
            status.as_object().unwrap(),
        )
        .unwrap();
        serde_json::from_slice(
            &fs::read(epoch_dir.join(aiperf_results::results_layout::SWEEP_AGGREGATE_NAME))
                .unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn a_controller_written_bool_total_variations_survives() {
        // `isinstance(doc.get("totalVariations"), int)`: a
        // bool IS an int in Python, so the controller's value is kept.
        let dir = tempfile::tempdir().unwrap();
        let doc = finalized(
            dir.path(),
            r#"{"totalVariations": true}"#,
            json!({"totalVariations": 5}),
        );
        assert_eq!(doc["totalVariations"], json!(true));
    }

    #[test]
    fn a_float_total_variations_in_the_doc_is_back_filled() {
        // A float is NOT an int, so the status value replaces it.
        let dir = tempfile::tempdir().unwrap();
        let doc = finalized(
            dir.path(),
            r#"{"totalVariations": 5.0}"#,
            json!({"totalVariations": 7}),
        );
        assert_eq!(doc["totalVariations"], json!(7));
    }

    #[test]
    fn the_status_back_fill_coerces_like_python_int() {
        // `int(status.get("totalVariations") or 0)`.
        for (status, expected) in [
            (json!({"totalVariations": "5"}), 5),
            (json!({"totalVariations": 5.9}), 5),
            (json!({"totalVariations": true}), 1),
            (json!({"totalVariations": ""}), 0),
            (json!({"totalVariations": null}), 0),
            (json!({}), 0),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let doc = finalized(dir.path(), r#"{"phase": "Succeeded"}"#, status.clone());
            assert_eq!(doc["totalVariations"], json!(expected), "status {status}");
        }
    }

    #[test]
    fn an_uncoercible_status_total_variations_fails_the_commit() {
        // `int("abc")` raises; the caller's `except (..., ValueError)` turns
        // it into the archive-commit retry.
        let dir = tempfile::tempdir().unwrap();
        let epoch_dir = aiperf_results::results_layout::sweep_epoch_dir(
            dir.path(),
            "bench",
            "satsweep",
            "1714069323",
        );
        fs::create_dir_all(&epoch_dir).unwrap();
        fs::write(
            epoch_dir.join(aiperf_results::results_layout::SWEEP_AGGREGATE_NAME),
            r#"{"phase": "Succeeded"}"#,
        )
        .unwrap();
        let error = finalize_sweep_archive(
            dir.path(),
            "bench",
            "satsweep",
            "1714069323",
            json!({"totalVariations": "abc"}).as_object().unwrap(),
        )
        .expect_err("int('abc') raises in Python too");
        // The archive-commit retry embeds `({type(exc).__name__}: {exc})`,
        // so the error carries the exception identity.
        assert_eq!(
            error.to_string(),
            "ValueError: invalid literal for int() with base 10: 'abc'"
        );
    }
}

#[cfg(test)]
mod zero_download_tests {
    use super::*;
    use std::fs;

    #[test]
    fn the_disk_state_distinguishes_absent_truncated_and_complete() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("aggregate.json");

        // Nothing on disk: both facts are false (the retry branch).
        let state = zero_download_disk_state(&marker);
        assert!(!state.on_disk && !state.sentinel_present);

        // A truncated aggregate parses as absence, sentinel or not.
        fs::write(&marker, b"{").unwrap();
        let state = zero_download_disk_state(&marker);
        assert!(!state.on_disk && !state.sentinel_present);
        fs::write(
            aiperf_results::results_layout::sweep_harvest_sentinel_path(&marker),
            b"{}",
        )
        .unwrap();
        let state = zero_download_disk_state(&marker);
        assert!(!state.on_disk && state.sentinel_present);

        // A parseable aggregate with its sentinel: the done branch.
        fs::write(&marker, br#"{"phase": "Succeeded"}"#).unwrap();
        let state = zero_download_disk_state(&marker);
        assert!(state.on_disk && state.sentinel_present);
    }
}

#[cfg(test)]
mod validator_message_tests {
    use super::*;

    #[test]
    fn the_exit_message_redacts_stderr_with_redact_error_detail() {
        // Oracle-probed (via `redact_string`): an assignment secret is
        // redacted...
        assert_eq!(
            validator_exit_message(1, b"password: hunter2"),
            "native AIPerfSweep validator exited with code 1: password: <redacted>"
        );
        // ...and so is URL userinfo, which the oracle's `redact_string` leaves
        // in the message (a deliberate hardening over the oracle).
        assert_eq!(
            validator_exit_message(
                1,
                b"dial tcp https://user:secretpass@10.0.0.1:8080/path: connect: refused"
            ),
            "native AIPerfSweep validator exited with code 1: \
             dial tcp https://<redacted>@10.0.0.1:8080/path: connect: refused"
        );
        // An empty stderr carries no colon suffix.
        assert_eq!(
            validator_exit_message(137, b""),
            "native AIPerfSweep validator exited with code 137"
        );
    }
}

#[cfg(test)]
mod aggregate_ref_tests {
    use super::*;

    /// Every expectation in these two tests was probed against CPython 3.14's
    /// `urlsplit` (the oracle interpreter's rules).
    #[test]
    fn host_and_port_follow_urlsplit() {
        for (base_url, expected) in [
            (
                "http://aiperf-operator.aiperf:8081",
                ("aiperf-operator.aiperf".to_owned(), 8081),
            ),
            // The hostname is lowercased and userinfo-free.
            (
                "http://USER:PASS@Example.COM:8081/x",
                ("example.com".to_owned(), 8081),
            ),
            // Bracketed IPv6 keeps its colons and drops the brackets.
            ("http://[::1]:8080", ("::1".to_owned(), 8080)),
            // A present zero port is falsy: the scheme default applies.
            ("http://host:0", ("host".to_owned(), 80)),
            ("HTTPS://Host:0/path", ("host".to_owned(), 443)),
            ("http://host:", ("host".to_owned(), 80)),
            ("http://host:080", ("host".to_owned(), 80)),
            // No `//` means no netloc: the host falls back to the path's
            // first ':'-free prefix — even when that is the whole path or a
            // bogus "scheme" prefix ate the real host. Misconfigured, and
            // identically misconfigured in Python.
            ("example.com/x", ("example.com/x".to_owned(), 80)),
            ("example.com:8080/x", ("8080/x".to_owned(), 80)),
            // A scheme-relative URL has a netloc with no scheme.
            ("//host:99/p", ("host".to_owned(), 99)),
            // urlsplit strips ASCII tab/CR/LF anywhere.
            ("http://ho\tst:80/x", ("host".to_owned(), 80)),
        ] {
            assert_eq!(
                urlsplit_host_port(base_url).unwrap(),
                expected,
                "{base_url}"
            );
        }
    }

    #[test]
    fn an_invalid_port_or_ipv6_netloc_raises_like_urlsplit() {
        for (base_url, expected) in [
            (
                "http://host:abc",
                "Port could not be cast to integer value as 'abc'",
            ),
            ("http://host:99999", "Port out of range 0-65535"),
            // `isdigit` rejects what `int()` would have accepted.
            (
                "http://host:+80",
                "Port could not be cast to integer value as '+80'",
            ),
            (
                "http://host: 80",
                "Port could not be cast to integer value as ' 80'",
            ),
            // The host splits at the FIRST ':', leaving an invalid port.
            (
                "http://a:80:90",
                "Port could not be cast to integer value as '80:90'",
            ),
            ("http://[::1", "Invalid IPv6 URL"),
        ] {
            let error = urlsplit_host_port(base_url).expect_err("must raise");
            assert!(
                matches!(&error, HandlerError::Unexpected { .. }),
                "the ValueError takes the uncaught channel: {error:?}"
            );
            assert_eq!(error.to_string(), expected, "{base_url}");
        }
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::harvest_identity_tests::context;
    use super::*;
    use crate::operator::engine::{
        events::EventSink,
        handler::{HandlerKind, Reason},
        patch::Patch,
    };
    use std::{cell::RefCell, rc::Rc};

    fn handler_args(ctx: &HandlerContext, body: Value) -> HandlerArgs {
        HandlerArgs {
            kind: HandlerKind::Cause(Reason::Create),
            body: Rc::new(body),
            patch: Rc::new(RefCell::new(Patch::new())),
            old: Rc::new(None),
            new: Rc::new(None),
            diff: Rc::new(Vec::new()),
            initial: false,
            deleted: false,
            event_type: None,
            retry: 0,
            started_utc_ns: ctx.clock().now_utc_ns(),
            runtime: Duration::ZERO,
            events: EventSink::detached(),
            clock: ctx.clock().clone(),
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn observed_generation_takes_the_int_coercion() {
        let (ctx, _root) = context();
        // `int(generation)`: a bool is 0/1, a
        // float truncates, a decimal string parses.
        for (generation, expected) in [(json!(true), 1), (json!(5.9), 5), (json!("7"), 7)] {
            let args = handler_args(&ctx, json!({"metadata": {"generation": generation}}));
            acknowledge_generation(&args).unwrap();
            assert_eq!(
                args.patch.borrow().overlay["status"]["observedGeneration"],
                json!(expected),
                "generation {generation}"
            );
        }
        // An absent or null generation stages nothing; an uncoercible one is
        // Python's uncaught `ValueError` — the generic-backoff channel.
        let args = handler_args(&ctx, json!({"metadata": {}}));
        acknowledge_generation(&args).unwrap();
        assert!(args.patch.borrow().is_empty());
        let args = handler_args(&ctx, json!({"metadata": {"generation": null}}));
        acknowledge_generation(&args).unwrap();
        assert!(args.patch.borrow().is_empty());
        let args = handler_args(&ctx, json!({"metadata": {"generation": "abc"}}));
        let error = acknowledge_generation(&args).expect_err("int('abc') raises");
        assert!(
            matches!(error, HandlerError::Unexpected { .. }),
            "{error:?}"
        );
    }

    #[test]
    fn sweep_ttl_accepts_native_rfc3339_offsets_and_rejects_invalid_timestamps() {
        let finished = chrono::DateTime::from_timestamp(1_700_000_000, 123_456_789).unwrap();
        let now = finished + chrono::Duration::seconds(1);
        // This is the controller's actual formatter, with deterministic time.
        let native = finished.to_rfc3339();
        assert!(native.ends_with("+00:00"));
        for completed_at in [
            native.as_str(),
            "2023-11-14T22:13:20.123456789Z",
            "2023-11-15T00:13:20.123456789+02:00",
            // The oracle's `fromisoformat(ts.rstrip("Z") + "+00:00")` reads
            // offset-less values as UTC, strips every trailing `Z`, and
            // accepts any single date/time separator (Python 3.11+).
            "2023-11-14T22:13:20.123456789",
            "2023-11-14T22:13:20.123456789ZZ",
            "2023-11-14t22:13:20.123456789",
            "2023-11-14 22:13:20.123456789Z",
        ] {
            let body = json!({"spec": {"ttlSecondsAfterFinished": 0}, "status": {
                "phase": "Succeeded", "completionTime": completed_at,
                "aggregation": {"phase": "Complete"}, "resultsAvailable": true,
                "aggregateRef": {"url": "http://operator/api/epochs/1"}
            }});
            assert_eq!(
                expired_sweep_ttl(&body, now),
                Some((0, 1.0)),
                "{completed_at}"
            );
        }
        for completed_at in [
            "not-a-timestamp",
            "2023-11-14T22:13:20+00:00+00:00",
            "2023-11-14T22:13:20+02:00Z",
            "2023-11-14T2:13:20",
        ] {
            let body = json!({"spec": {"ttlSecondsAfterFinished": 0}, "status": {"phase": "Failed", "completionTime": completed_at}});
            assert_eq!(expired_sweep_ttl(&body, now), None);
        }
        let body = json!({"metadata": {"creationTimestamp": native}, "spec": {"ttlSecondsAfterFinished": 0}, "status": {"phase": "Failed"}});
        assert_eq!(expired_sweep_ttl(&body, now), Some((0, 1.0)));
    }

    #[test]
    fn the_ttl_age_keeps_total_seconds_microsecond_resolution() {
        // `total_seconds()` resolves microseconds; the
        // millisecond truncation read this age as exactly 60.0 and skipped
        // the reap.
        let body = json!({
            "spec": {"ttlSecondsAfterFinished": 60.0004},
            "status": {"phase": "Succeeded", "completionTime": "2026-01-01T00:00:00.99955Z"},
        });
        let now = chrono::DateTime::parse_from_rfc3339("2026-01-01T00:01:01Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        let reap = expired_sweep_ttl(&body, now);
        // age = 60.00045 >= ttl = 60.0004; `int(ttl)` truncates to 60.
        assert_eq!(reap.map(|(ttl, _)| ttl), Some(60));
        // And just under the boundary: no reap.
        let body = json!({
            "spec": {"ttlSecondsAfterFinished": 60.0004},
            "status": {"phase": "Succeeded", "completionTime": "2026-01-01T00:00:00.99966Z"},
        });
        assert_eq!(expired_sweep_ttl(&body, now), None);
    }
}

#[cfg(test)]
mod python_coercion_tests {
    use super::*;

    #[test]
    fn python_int_coerces_bools_floats_and_strings() {
        assert_eq!(python_int(&json!(true)).unwrap(), 1);
        assert_eq!(python_int(&json!(false)).unwrap(), 0);
        assert_eq!(python_int(&json!(2.9)).unwrap(), 2);
        assert_eq!(python_int(&json!(-2.9)).unwrap(), -2);
        assert_eq!(python_int(&json!(5.0)).unwrap(), 5);
        assert_eq!(python_int(&json!(42)).unwrap(), 42);
        assert_eq!(python_int(&json!(" 5 ")).unwrap(), 5);
        assert_eq!(python_int(&json!("+5")).unwrap(), 5);
        assert_eq!(python_int(&json!("-5")).unwrap(), -5);
        assert_eq!(python_int(&json!("1_000")).unwrap(), 1000);
    }

    #[test]
    fn python_int_rejects_with_the_cpython_identities_and_bodies() {
        // The retry messages embed `{type(exc).__name__}: {exc}`,
        // so the error carries both the CPython
        // exception identity and its body.
        for (bad, expected) in [
            (
                "1__0",
                "ValueError: invalid literal for int() with base 10: '1__0'",
            ),
            (
                "_1",
                "ValueError: invalid literal for int() with base 10: '_1'",
            ),
            (
                "1_",
                "ValueError: invalid literal for int() with base 10: '1_'",
            ),
            ("", "ValueError: invalid literal for int() with base 10: ''"),
            (
                "  ",
                "ValueError: invalid literal for int() with base 10: '  '",
            ),
            (
                "5.0",
                "ValueError: invalid literal for int() with base 10: '5.0'",
            ),
            (
                "0x10",
                "ValueError: invalid literal for int() with base 10: '0x10'",
            ),
        ] {
            assert_eq!(
                python_int(&json!(bad)).unwrap_err().to_string(),
                expected,
                "{bad}"
            );
        }
        assert_eq!(
            python_int(&json!([1])).unwrap_err().to_string(),
            "TypeError: int() argument must be a string, a bytes-like object or a \
             real number, not 'list'"
        );
        assert_eq!(
            python_int(&json!({"a": 1})).unwrap_err().to_string(),
            "TypeError: int() argument must be a string, a bytes-like object or a \
             real number, not 'dict'"
        );
    }
}

#[cfg(test)]
mod identity_fence_tests {
    use super::*;

    #[test]
    fn value_str_renders_bools_and_null_the_python_way() {
        // `str(True)` is `"True"`, not JSON's `true`.
        assert_eq!(value_str(&Value::Bool(true)), "True");
        assert_eq!(value_str(&Value::Bool(false)), "False");
        assert_eq!(value_str(&Value::Null), "None");
        assert_eq!(value_str(&json!("1714069323")), "1714069323");
        assert_eq!(value_str(&json!(1714069323)), "1714069323");
        assert_eq!(value_str(&json!(5.0)), "5.0");
        // `str()` of a container is its repr.
        assert_eq!(value_str(&json!(["a", 1])), "['a', 1]");
    }

    fn owned_jobset(uid: Value) -> Value {
        json!({
            "metadata": {
                "name": "aiperf-satsweep",
                "uid": uid,
                "ownerReferences": [{
                    "apiVersion": "aiperf.nvidia.com/v1alpha1",
                    "kind": "AIPerfSweep",
                    "name": "satsweep",
                    "uid": "sweep-uid-1",
                    "controller": true,
                }],
            }
        })
    }

    #[test]
    fn an_owned_jobset_yields_its_stringified_uid() {
        match jobset_identity(
            &owned_jobset(json!("jobset-uid-9")),
            "bench",
            "aiperf-satsweep",
            "satsweep",
            "sweep-uid-1",
        ) {
            JobsetIdentity::Owned(uid) => assert_eq!(uid, "jobset-uid-9"),
            other => panic!("expected Owned, got {}", identity_label(&other)),
        }
        // `return str(jobset_uid)` coerces a non-string uid.
        match jobset_identity(
            &owned_jobset(json!(123)),
            "bench",
            "aiperf-satsweep",
            "satsweep",
            "sweep-uid-1",
        ) {
            JobsetIdentity::Owned(uid) => assert_eq!(uid, "123"),
            other => panic!("expected Owned, got {}", identity_label(&other)),
        }
    }

    #[test]
    fn an_owned_jobset_without_a_uid_is_a_retry_never_the_gone_signal() {
        // The oracle raises `kopf.TemporaryError`; returning `None`
        // here would let the zero-download path commit a pre-sentinel archive
        // while the JobSet still exists.
        let null_uid = owned_jobset(Value::Null);
        let mut absent_uid = owned_jobset(json!("jobset-uid-9"));
        absent_uid["metadata"]
            .as_object_mut()
            .unwrap()
            .remove("uid");
        for jobset in [null_uid, absent_uid] {
            assert!(matches!(
                jobset_identity(
                    &jobset,
                    "bench",
                    "aiperf-satsweep",
                    "satsweep",
                    "sweep-uid-1"
                ),
                JobsetIdentity::MissingUid
            ));
        }
    }

    #[test]
    fn a_foreign_owned_jobset_is_stale() {
        let mut jobset = owned_jobset(json!("jobset-uid-9"));
        jobset["metadata"]["ownerReferences"][0]["uid"] = json!("other-sweep");
        match jobset_identity(
            &jobset,
            "bench",
            "aiperf-satsweep",
            "satsweep",
            "sweep-uid-1",
        ) {
            JobsetIdentity::Stale(message) => assert_eq!(
                message,
                "JobSet bench/aiperf-satsweep is not owned by AIPerfSweep satsweep uid=sweep-uid-1"
            ),
            other => panic!("expected Stale, got {}", identity_label(&other)),
        }
    }

    fn identity_label(identity: &JobsetIdentity) -> &'static str {
        match identity {
            JobsetIdentity::Owned(_) => "Owned",
            JobsetIdentity::MissingUid => "MissingUid",
            JobsetIdentity::Stale(_) => "Stale",
        }
    }

    #[test]
    fn a_parent_read_without_a_uid_is_a_retry_never_replacement() {
        // `current_uid is None` raises; it is not `False`.
        assert_eq!(current_parent_uid(&json!({"metadata": {}})), None);
        assert_eq!(
            current_parent_uid(&json!({"metadata": {"uid": null}})),
            None
        );
        assert_eq!(
            current_parent_uid(&json!({"metadata": {"uid": "sweep-uid-1"}})),
            Some("sweep-uid-1".to_owned())
        );
        // `str(current_uid) == sweep_uid` coerces non-strings.
        assert_eq!(
            current_parent_uid(&json!({"metadata": {"uid": true}})),
            Some("True".to_owned())
        );
    }
}

#[cfg(test)]
mod provision_error_tests {
    use super::harvest_identity_tests::context;
    use super::*;
    use crate::operator::engine::error::ApiRejection;

    #[tokio::test(flavor = "current_thread")]
    async fn a_rejected_identity_reread_is_the_stale_replacement_retry() {
        let (ctx, _root) = context();
        // Python's inner handler catches ANY ApiException out of the post-409
        // block — including a 404 for an object that
        // vanished between the conflicting create and the re-read — and
        // always raises the stale-replacement text at the STATE_RETRY delay.
        let error = provision_error(
            &ctx,
            ProvisionKind::Typed,
            KubeOpError::StaleReplacement("NotFound".to_owned()),
        );
        let HandlerError::Temporary { message, delay } = error else {
            panic!("expected a temporary retry, got {error:?}");
        };
        assert_eq!(message, "waiting for stale resource replacement: NotFound");
        assert_eq!(delay, Some(state_retry(&ctx)));
        assert_ne!(delay, Some(harvest_retry(&ctx)), "not the create delay");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_transport_identity_reread_failure_is_the_uncaught_channel() {
        let (ctx, _root) = context();
        // The inner handler catches only ApiException; a transport failure in
        // the re-read propagates out of `_create_or_skip_409` uncaught, which
        // is kopf's generic backoff — the Unexpected channel.
        let error = provision_error(
            &ctx,
            ProvisionKind::JobSet,
            KubeOpError::IdentityReadTransport("connection reset".to_owned()),
        );
        assert!(
            matches!(error, HandlerError::Unexpected { .. }),
            "got {error:?}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_create_rejection_keeps_the_create_harvest_channel() {
        let (ctx, _root) = context();
        let error = provision_error(
            &ctx,
            ProvisionKind::JobSet,
            KubeOpError::Api(EngineError::Api(ApiRejection {
                code: 403,
                reason: "Forbidden".to_owned(),
            })),
        );
        let HandlerError::Temporary { message, delay } = error else {
            panic!("expected a temporary retry, got {error:?}");
        };
        assert_eq!(message, "apiserver rejected JobSet create (403): Forbidden");
        assert_eq!(delay, Some(harvest_retry(&ctx)));
    }
}

/// The parent sweep lifecycle handlers against the fake apiserver: the
/// cooperative-cancel `on_delete`, the `spec.cancel` display mirror, and the
/// TTL reaper.
#[cfg(test)]
mod sweep_lifecycle_tests {
    use super::*;
    use crate::operator::config::OperatorConfig;
    use crate::operator::engine::clock::EngineClock;
    use crate::operator::engine::events::{EventApi, PostingSettings, spawn_poster};
    use crate::operator::engine::handler::{HandlerKind, Reason};
    use crate::operator::engine::patch::Patch;
    use crate::operator::handlers::fake_kube::FakeKube;
    use crate::operator::objects::environment::ManifestEnvironment;
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::path::Path;
    use std::pin::Pin;
    use std::rc::Rc;
    use std::sync::Arc;
    use std::time::Duration;

    const NAMESPACE: &str = "bench";
    const NAME: &str = "sweep-1";
    const UID: &str = "sweep-uid-1";
    const EPOCH: &str = "1700000000";

    /// A no-op event transport: these handlers never post.
    struct Sink;

    impl EventApi for Sink {
        fn post_event<'a>(
            &'a self,
            _namespace: &'a str,
            _body: &'a Value,
        ) -> Pin<
            Box<
                dyn std::future::Future<
                        Output = Result<(), crate::operator::engine::error::EngineError>,
                    > + 'a,
            >,
        > {
            Box::pin(async { Ok(()) })
        }
    }

    #[allow(clippy::arc_with_non_send_sync)] // HandlerContext is deliberately LocalSet-bound.
    fn context(fake: &FakeKube, results_dir: &Path) -> HandlerContext {
        let index = crate::runs_index::RunsIndex::open(&results_dir.join("index.sqlite")).unwrap();
        let clock = EngineClock::simulated(
            Rc::new(aiperf_core::clock::SimClock::new()),
            1_700_000_000_000_000_000,
        )
        .unwrap();
        HandlerContext::new(
            fake.client(),
            clock,
            Arc::new(OperatorConfig::from_map(&BTreeMap::new()).unwrap()),
            Arc::new(ManifestEnvironment::default()),
            results_dir.to_path_buf(),
            Arc::new(index),
            Rc::new(crate::operator::engine::cancellation::CancellationRegistry::new(200)),
            Some(std::path::PathBuf::from("/unused/native-aiperf")),
        )
    }

    fn args(
        body: Value,
        events: crate::operator::engine::events::EventSink,
        ctx: &HandlerContext,
    ) -> HandlerArgs {
        HandlerArgs {
            kind: HandlerKind::Cause(Reason::Update),
            body: Rc::new(body),
            patch: Rc::new(RefCell::new(Patch::new())),
            old: Rc::new(None),
            new: Rc::new(None),
            diff: Rc::new(Vec::new()),
            initial: false,
            deleted: false,
            event_type: None,
            retry: 0,
            started_utc_ns: 0,
            runtime: Duration::ZERO,
            events,
            clock: ctx.clock().clone(),
        }
    }

    fn sweep_body(status: Value) -> Value {
        json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep",
            "metadata": {"name": NAME, "namespace": NAMESPACE, "uid": UID},
            "spec": {"benchmark": {}, "sweep": {}},
            "status": status,
        })
    }

    /// An AIPerfJob child carrying the sweep labels and `owner_uid` as its
    /// controlling owner reference.
    fn child(name: &str, owner_uid: &str) -> Value {
        json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
            "metadata": {
                "name": name, "namespace": NAMESPACE, "uid": format!("{name}-uid"),
                "ownerReferences": [{
                    "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep",
                    "name": NAME, "uid": owner_uid, "controller": true,
                }],
                "labels": {
                    "aiperf.nvidia.com/sweep": NAME,
                    "aiperf.nvidia.com/sweep-uid": UID,
                    "aiperf.nvidia.com/sweep-run-epoch": EPOCH,
                },
            },
            "spec": {"cancel": false},
        })
    }

    fn insert_child(fake: &FakeKube, name: &str, owner_uid: &str) {
        fake.insert(
            "aiperf.nvidia.com",
            "v1alpha1",
            "aiperfjobs",
            NAMESPACE,
            name,
            child(name, owner_uid),
        );
    }

    fn child_key(name: &str) -> crate::operator::handlers::fake_kube::ObjectKey {
        (
            "aiperf.nvidia.com".into(),
            "v1alpha1".into(),
            "aiperfjobs".into(),
            NAMESPACE.into(),
            name.into(),
        )
    }

    #[tokio::test(flavor = "current_thread")]
    async fn on_delete_cooperatively_cancels_only_owned_children() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let root = tempfile::tempdir().unwrap();
                let ctx = context(&fake, root.path());
                let poster = spawn_poster(
                    Rc::new(Sink),
                    PostingSettings::default(),
                    ctx.clock().clone(),
                );
                // Both children match the label selector; only the first is
                // owned by THIS sweep incarnation.
                insert_child(&fake, "sweep-1-v00-t0", UID);
                insert_child(&fake, "sweep-1-v01-t0", "someone-else");

                let body = sweep_body(json!({"runEpoch": EPOCH}));
                let outcome = on_delete(&ctx, args(body, poster.sink(), &ctx)).await;
                outcome.expect("the cooperative cancel is best-effort");

                let patches: Vec<_> = fake
                    .requests()
                    .into_iter()
                    .filter(|request| request.method == "PATCH")
                    .collect();
                assert_eq!(patches.len(), 1, "only the owned child is patched");
                let patch = &patches[0];
                assert!(
                    patch.path.contains("sweep-1-v00-t0"),
                    "the owned child is patched: {}",
                    patch.path
                );
                assert_eq!(
                    patch.body,
                    json!([
                        {"op": "test", "path": "/metadata/uid", "value": "sweep-1-v00-t0-uid"},
                        {"op": "add", "path": "/spec/cancel", "value": true},
                    ])
                );
                assert_eq!(
                    fake.get(&child_key("sweep-1-v00-t0")).unwrap()["spec"]["cancel"],
                    json!(true),
                    "the owned child's spec.cancel flipped"
                );
                assert_eq!(
                    fake.get(&child_key("sweep-1-v01-t0")).unwrap()["spec"]["cancel"],
                    json!(false),
                    "a foreign-owned child is never touched"
                );
                poster.stop().await;
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn on_delete_swallows_a_listing_failure() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let root = tempfile::tempdir().unwrap();
                let ctx = context(&fake, root.path());
                let poster = spawn_poster(
                    Rc::new(Sink),
                    PostingSettings::default(),
                    ctx.clock().clone(),
                );
                insert_child(&fake, "sweep-1-v00-t0", UID);
                // The collection GET fails: the cooperative cancel is
                // best-effort and must not raise.
                fake.reply(
                    Some("GET"),
                    Some("/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfjobs"),
                    503,
                    json!({"kind": "Status", "reason": "ServiceUnavailable", "code": 503}),
                );

                let body = sweep_body(json!({"runEpoch": EPOCH}));
                on_delete(&ctx, args(body, poster.sink(), &ctx))
                    .await
                    .expect("a listing failure is swallowed");
                assert!(
                    !fake
                        .requests()
                        .iter()
                        .any(|request| request.method == "PATCH"),
                    "no child is patched when the listing fails"
                );
                poster.stop().await;
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn on_delete_skips_without_a_uid_or_an_epoch() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let root = tempfile::tempdir().unwrap();
                let ctx = context(&fake, root.path());
                let poster = spawn_poster(
                    Rc::new(Sink),
                    PostingSettings::default(),
                    ctx.clock().clone(),
                );
                insert_child(&fake, "sweep-1-v00-t0", UID);

                // No metadata.uid: no child fence is possible.
                let mut no_uid = sweep_body(json!({"runEpoch": EPOCH}));
                no_uid["metadata"].as_object_mut().unwrap().remove("uid");
                on_delete(&ctx, args(no_uid, poster.sink(), &ctx))
                    .await
                    .expect("skips without a uid");

                // A non-decimal epoch: skip before any apiserver call.
                let no_epoch = sweep_body(json!({"runEpoch": "not-an-epoch"}));
                on_delete(&ctx, args(no_epoch, poster.sink(), &ctx))
                    .await
                    .expect("skips without a valid epoch");

                assert!(
                    fake.requests().is_empty(),
                    "neither skip reached the apiserver: {:?}",
                    fake.requests()
                );
                poster.stop().await;
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn on_cancel_mirrors_and_clears_the_cancelling_condition() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let root = tempfile::tempdir().unwrap();
                let ctx = context(&fake, root.path());
                let poster = spawn_poster(
                    Rc::new(Sink),
                    PostingSettings::default(),
                    ctx.clock().clone(),
                );

                // cancel=true appends a Cancelling=True condition and
                // acknowledges the reconciled generation.
                let mut body = sweep_body(json!({"phase": "Running"}));
                body["metadata"]["generation"] = json!(4);
                body["spec"]["cancel"] = json!(true);
                let arguments = args(body, poster.sink(), &ctx);
                let patch = Rc::clone(&arguments.patch);
                on_cancel(&ctx, arguments).await.expect("cancel mirrors");
                let overlay = patch.borrow().overlay.clone();
                let conditions = overlay["status"]["conditions"].as_array().unwrap();
                assert_eq!(conditions.len(), 1);
                assert_eq!(conditions[0]["type"], json!("Cancelling"));
                assert_eq!(conditions[0]["status"], json!("True"));
                assert_eq!(conditions[0]["reason"], json!("UserRequested"));
                assert_eq!(
                    conditions[0]["lastTransitionTime"],
                    json!(whole_second_timestamp(&ctx)),
                    "the mirror uses the whole-second spelling"
                );
                assert_eq!(overlay["status"]["observedGeneration"], json!(4));

                // cancel=false clears an existing Cancelling condition.
                let mut body = sweep_body(json!({
                    "phase": "Running",
                    "conditions": [
                        {"type": "Cancelling", "status": "True"},
                        {"type": "Other", "status": "True"},
                    ],
                }));
                body["metadata"]["generation"] = json!(5);
                body["spec"]["cancel"] = json!(false);
                let arguments = args(body, poster.sink(), &ctx);
                let patch = Rc::clone(&arguments.patch);
                on_cancel(&ctx, arguments).await.expect("cancel clears");
                let overlay = patch.borrow().overlay.clone();
                let conditions = overlay["status"]["conditions"].as_array().unwrap();
                assert_eq!(
                    conditions.len(),
                    1,
                    "only the Cancelling condition is dropped"
                );
                assert_eq!(conditions[0]["type"], json!("Other"));
                assert_eq!(overlay["status"]["observedGeneration"], json!(5));

                // A terminal phase skips the mirror but still acks.
                let mut body = sweep_body(json!({
                    "phase": "Succeeded",
                    "conditions": [{"type": "Cancelling", "status": "True"}],
                }));
                body["metadata"]["generation"] = json!(6);
                body["spec"]["cancel"] = json!(true);
                let arguments = args(body, poster.sink(), &ctx);
                let patch = Rc::clone(&arguments.patch);
                on_cancel(&ctx, arguments).await.expect("terminal skips");
                let overlay = patch.borrow().overlay.clone();
                assert!(
                    overlay["status"].get("conditions").is_none(),
                    "a terminal sweep never rewrites conditions"
                );
                assert_eq!(overlay["status"]["observedGeneration"], json!(6));

                // A non-empty string is truthy in Python: "false" cancels.
                let mut body = sweep_body(json!({"phase": "Running"}));
                body["metadata"]["generation"] = json!(7);
                body["spec"]["cancel"] = json!("false");
                let arguments = args(body, poster.sink(), &ctx);
                let patch = Rc::clone(&arguments.patch);
                on_cancel(&ctx, arguments)
                    .await
                    .expect("truthy string cancels");
                let overlay = patch.borrow().overlay.clone();
                assert_eq!(
                    overlay["status"]["conditions"][0]["type"],
                    json!("Cancelling"),
                    "\"false\" is a truthy string"
                );

                poster.stop().await;
            })
            .await;
    }

    /// The `(ttl, age)` verdict for one body at the simulated anchor.
    fn reap_verdict(body: &Value) -> Option<(i64, f64)> {
        expired_sweep_ttl(
            body,
            chrono::DateTime::from_timestamp_nanos(1_700_000_000_000_000_000),
        )
    }

    #[tokio::test(flavor = "current_thread")]
    async fn maybe_reap_finished_deletes_an_expired_terminal_sweep() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let root = tempfile::tempdir().unwrap();
                let ctx = context(&fake, root.path());
                let poster = spawn_poster(
                    Rc::new(Sink),
                    PostingSettings::default(),
                    ctx.clock().clone(),
                );
                // Terminal, finished an hour ago, ttl 1800s: eligible.
                let mut body = sweep_body(json!({
                    "phase": "Succeeded",
                    "completionTime": "2023-11-14T21:13:20Z",
                }));
                body["spec"]["ttlSecondsAfterFinished"] = json!(1800);
                fake.insert(
                    cr::GROUP,
                    cr::VERSION,
                    cr::SWEEP_PLURAL,
                    NAMESPACE,
                    NAME,
                    body.clone(),
                );

                maybe_reap_finished(&ctx, args(body, poster.sink(), &ctx))
                    .await
                    .expect("the TTL delete runs");

                let deletes: Vec<_> = fake
                    .requests()
                    .into_iter()
                    .filter(|request| request.method == "DELETE")
                    .collect();
                assert_eq!(deletes.len(), 1, "exactly one delete");
                assert_eq!(
                    deletes[0].path.split('?').next().unwrap(),
                    "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfsweeps/sweep-1"
                );
                assert_eq!(
                    deletes[0].body.pointer("/preconditions/uid"),
                    Some(&json!(UID)),
                    "the delete is fenced on the immutable UID"
                );
                poster.stop().await;
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn maybe_reap_finished_gates_on_phase_ttl_and_age() {
        // Below the TTL.
        let mut below = sweep_body(json!({
            "phase": "Succeeded",
            "completionTime": "2023-11-14T22:03:20Z",
        }));
        below["spec"]["ttlSecondsAfterFinished"] = json!(1800);
        assert_eq!(reap_verdict(&below), None, "age 600s < ttl 1800s");

        // Non-terminal phase.
        let mut pending = sweep_body(json!({
            "phase": "Pending",
            "completionTime": "2023-11-14T21:13:20Z",
        }));
        pending["spec"]["ttlSecondsAfterFinished"] = json!(1);
        assert_eq!(
            reap_verdict(&pending),
            None,
            "a non-terminal phase never reaps"
        );

        // No TTL.
        let absent = sweep_body(json!({
            "phase": "Succeeded",
            "completionTime": "2023-11-14T21:13:20Z",
        }));
        assert_eq!(reap_verdict(&absent), None, "an unset TTL is a no-op");

        // A negative TTL is a no-op.
        let mut negative = sweep_body(json!({
            "phase": "Succeeded",
            "completionTime": "2023-11-14T21:13:20Z",
        }));
        negative["spec"]["ttlSecondsAfterFinished"] = json!(-1);
        assert_eq!(reap_verdict(&negative), None, "a negative TTL never reaps");

        // Sub-second completionTime still parses.
        let mut subsec = sweep_body(json!({
            "phase": "Succeeded",
            "completionTime": "2023-11-14T21:13:20.500000Z",
        }));
        subsec["spec"]["ttlSecondsAfterFinished"] = json!(1800);
        assert_eq!(
            reap_verdict(&subsec).map(|(ttl, _)| ttl),
            Some(1800),
            "a fractional-second completionTime is parsed"
        );

        // No completionTime: fall back to metadata.creationTimestamp.
        let mut fallback = sweep_body(json!({"phase": "Succeeded"}));
        fallback["metadata"]["creationTimestamp"] = json!("2023-11-14T21:13:20Z");
        fallback["spec"]["ttlSecondsAfterFinished"] = json!(1800);
        assert_eq!(
            reap_verdict(&fallback).map(|(ttl, _)| ttl),
            Some(1800),
            "the creationTimestamp fallback still reaps"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn maybe_reap_finished_waits_for_a_durable_aggregate() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let root = tempfile::tempdir().unwrap();
                let ctx = context(&fake, root.path());
                let poster = spawn_poster(
                    Rc::new(Sink),
                    PostingSettings::default(),
                    ctx.clock().clone(),
                );
                // A complete aggregate still only in the controller's emptyDir:
                // reaping now would lose it. The live controller ref carries no
                // `url`.
                let mut body = sweep_body(json!({
                    "phase": "Succeeded",
                    "completionTime": "2023-11-14T21:13:20Z",
                    "aggregation": {"phase": "Complete"},
                    "resultsAvailable": false,
                    "aggregateRef": {"apiPath": "/api/results/files/bench/sweeps/sweep-1/1/aggregate.json"},
                }));
                body["spec"]["ttlSecondsAfterFinished"] = json!(0);
                fake.insert(
                    cr::GROUP,
                    cr::VERSION,
                    cr::SWEEP_PLURAL,
                    NAMESPACE,
                    NAME,
                    body.clone(),
                );

                maybe_reap_finished(&ctx, args(body, poster.sink(), &ctx))
                    .await
                    .expect("the guard is a clean no-op");
                assert!(
                    !fake
                        .requests()
                        .iter()
                        .any(|request| request.method == "DELETE"),
                    "the emptyDir-only aggregate keeps the sweep alive"
                );
                poster.stop().await;
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn maybe_reap_finished_accepts_an_operator_backed_aggregate() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let root = tempfile::tempdir().unwrap();
                let ctx = context(&fake, root.path());
                let poster = spawn_poster(
                    Rc::new(Sink),
                    PostingSettings::default(),
                    ctx.clock().clone(),
                );
                // The operator published its durable ref (with a `url`), so the
                // TTL starts applying, including the native writer's explicit offset.
                let mut body = sweep_body(json!({
                    "phase": "Succeeded",
                    "completionTime": "2023-11-14T21:13:20+00:00",
                    "aggregation": {"phase": "Complete"},
                    "resultsAvailable": true,
                    "aggregateRef": {
                        "apiPath": "/api/v1/sweeps/bench/sweep-1/epochs/1700000000/artifacts/aggregate.json",
                        "url": "http://aiperf-operator:8081/api/v1/sweeps/bench/sweep-1/epochs/1700000000/artifacts/aggregate.json",
                    },
                }));
                body["spec"]["ttlSecondsAfterFinished"] = json!(0);
                fake.insert(
                    cr::GROUP,
                    cr::VERSION,
                    cr::SWEEP_PLURAL,
                    NAMESPACE,
                    NAME,
                    body.clone(),
                );

                maybe_reap_finished(&ctx, args(body, poster.sink(), &ctx))
                    .await
                    .expect("the durable ref lets the reap run");
                assert!(
                    fake.requests()
                        .iter()
                        .any(|request| request.method == "DELETE"),
                    "the operator-backed aggregate lets the TTL reap"
                );
                poster.stop().await;
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn maybe_reap_finished_treats_gone_as_done_and_outage_as_retry() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let root = tempfile::tempdir().unwrap();
                let ctx = context(&fake, root.path());
                let poster = spawn_poster(
                    Rc::new(Sink),
                    PostingSettings::default(),
                    ctx.clock().clone(),
                );
                let mut body = sweep_body(json!({
                    "phase": "Succeeded",
                    "completionTime": "2023-11-14T21:13:20Z",
                }));
                body["spec"]["ttlSecondsAfterFinished"] = json!(0);
                fake.insert(
                    cr::GROUP,
                    cr::VERSION,
                    cr::SWEEP_PLURAL,
                    NAMESPACE,
                    NAME,
                    body.clone(),
                );

                // A 409 (stale UID precondition) is the desired outcome.
                fake.reply(
                    Some("DELETE"),
                    Some("/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfsweeps/sweep-1"),
                    409,
                    json!({"kind": "Status", "reason": "Conflict", "code": 409}),
                );
                maybe_reap_finished(&ctx, args(body.clone(), poster.sink(), &ctx))
                    .await
                    .expect("a stale-UID conflict is a safe no-op");

                // A 503 is a transient outage: retry, never a silent success.
                fake.reply(
                    Some("DELETE"),
                    Some("/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfsweeps/sweep-1"),
                    503,
                    json!({"kind": "Status", "reason": "ServiceUnavailable", "code": 503}),
                );
                let error = maybe_reap_finished(&ctx, args(body, poster.sink(), &ctx))
                    .await
                    .expect_err("an outage retries");
                let HandlerError::Temporary { message, .. } = error else {
                    panic!("expected a transient retry, got {error:?}");
                };
                assert!(message.contains("TTL delete"), "{message}");
                poster.stop().await;
            })
            .await;
    }
}

/// The durable aggregate publication and the harvest JobSet delete fence.
#[cfg(test)]
mod aggregate_fencing_tests {
    use super::*;
    use crate::operator::config::OperatorConfig;
    use crate::operator::engine::clock::EngineClock;
    use crate::operator::handlers::fake_kube::FakeKube;
    use crate::operator::objects::environment::ManifestEnvironment;
    use std::collections::BTreeMap;
    use std::path::Path;
    use std::rc::Rc;
    use std::sync::Arc;

    const NAMESPACE: &str = "bench";
    const NAME: &str = "sweep-1";
    const UID: &str = "sweep-uid-1";
    const JOBSET: &str = "aiperf-sweep-1";

    #[allow(clippy::arc_with_non_send_sync)] // HandlerContext is deliberately LocalSet-bound.
    fn context(fake: &FakeKube, results_dir: &Path) -> HandlerContext {
        let index = crate::runs_index::RunsIndex::open(&results_dir.join("index.sqlite")).unwrap();
        let clock = EngineClock::simulated(
            Rc::new(aiperf_core::clock::SimClock::new()),
            1_700_000_000_000_000_000,
        )
        .unwrap();
        HandlerContext::new(
            fake.client(),
            clock,
            Arc::new(OperatorConfig::from_map(&BTreeMap::new()).unwrap()),
            Arc::new(ManifestEnvironment::default()),
            results_dir.to_path_buf(),
            Arc::new(index),
            Rc::new(crate::operator::engine::cancellation::CancellationRegistry::new(200)),
            Some(std::path::PathBuf::from("/unused/native-aiperf")),
        )
    }

    fn sweep_body() -> Value {
        json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep",
            "metadata": {"name": NAME, "namespace": NAMESPACE, "uid": UID},
            "spec": {"benchmark": {}, "sweep": {}},
            // A real CR always carries a status object, and the aggregate
            // publication patches into it: a JSON-patch `add` needs its parent
            // path to exist, so an absent `status` would be a 422 the live
            // apiserver never produces.
            "status": {},
        })
    }

    fn durable_ref() -> Value {
        json!({
            "apiPath": "/api/v1/sweeps/bench/sweep-1/epochs/1700000000/artifacts/aggregate.json",
            "url": "http://aiperf-operator:8081/api/v1/sweeps/bench/sweep-1/epochs/1700000000/artifacts/aggregate.json",
        })
    }

    fn owned_jobset(owner_uid: &str) -> Value {
        json!({
            "apiVersion": "jobset.x-k8s.io/v1alpha2", "kind": "JobSet",
            "metadata": {
                "name": JOBSET, "namespace": NAMESPACE, "uid": "jobset-uid-1",
                "ownerReferences": [{
                    "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep",
                    "name": NAME, "uid": owner_uid, "controller": true,
                }],
            },
        })
    }

    #[tokio::test(flavor = "current_thread")]
    async fn publish_durable_ref_uses_the_uid_fenced_patch() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let root = tempfile::tempdir().unwrap();
                let ctx = context(&fake, root.path());
                fake.insert(
                    cr::GROUP,
                    cr::VERSION,
                    cr::SWEEP_PLURAL,
                    NAMESPACE,
                    NAME,
                    sweep_body(),
                );

                let published =
                    publish_durable_sweep_aggregate_ref(&ctx, NAMESPACE, NAME, &durable_ref(), UID)
                        .await
                        .expect("the publication lands");
                assert!(published, "a successful patch reports true");

                let patch = fake
                    .requests()
                    .into_iter()
                    .find(|request| request.method == "PATCH")
                    .expect("the status patch left the operator");
                assert_eq!(
                    patch.path.split('?').next().expect("path"),
                    "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfsweeps/sweep-1/status",
                    "the patch targets the status subresource"
                );
                assert!(
                    patch.path.contains("fieldManager=aiperf-operator"),
                    "the field manager is pinned: {}",
                    patch.path
                );
                assert_eq!(
                    patch.body,
                    json!([
                        {"op": "test", "path": "/metadata/uid", "value": UID},
                        {"op": "add", "path": "/status/aggregateRef", "value": durable_ref()},
                        {"op": "add", "path": "/status/resultsAvailable", "value": true},
                    ])
                );
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn publish_durable_ref_skips_a_replaced_or_absent_cr() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let root = tempfile::tempdir().unwrap();
                let ctx = context(&fake, root.path());

                // The CR is gone: a 404 is the stale-replacement skip.
                let published =
                    publish_durable_sweep_aggregate_ref(&ctx, NAMESPACE, NAME, &durable_ref(), UID)
                        .await
                        .expect("a 404 is a clean skip");
                assert!(!published);

                // The CR was replaced: the UID test rejects the patch (422)
                // and the live CR carries a different UID.
                let mut replaced = sweep_body();
                replaced["metadata"]["uid"] = json!("replacement-uid");
                fake.insert(
                    cr::GROUP,
                    cr::VERSION,
                    cr::SWEEP_PLURAL,
                    NAMESPACE,
                    NAME,
                    replaced,
                );
                fake.reply(
                    Some("PATCH"),
                    Some("/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfsweeps/sweep-1/status"),
                    422,
                    json!({"kind": "Status", "reason": "UnprocessableEntity", "code": 422}),
                );
                let published =
                    publish_durable_sweep_aggregate_ref(&ctx, NAMESPACE, NAME, &durable_ref(), UID)
                        .await
                        .expect("a replaced CR is a clean skip");
                assert!(!published, "the stale publication is skipped, not retried");
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn delete_sweep_jobset_deletes_only_the_owned_jobset() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let root = tempfile::tempdir().unwrap();
                let ctx = context(&fake, root.path());
                fake.insert(
                    "jobset.x-k8s.io",
                    "v1alpha2",
                    "jobsets",
                    NAMESPACE,
                    JOBSET,
                    owned_jobset(UID),
                );

                delete_sweep_jobset(&ctx, NAMESPACE, JOBSET, NAME, UID)
                    .await
                    .expect("the owned JobSet is deleted");

                let deletes: Vec<_> = fake
                    .requests()
                    .into_iter()
                    .filter(|request| request.method == "DELETE")
                    .collect();
                assert_eq!(deletes.len(), 1);
                assert_eq!(
                    deletes[0].path.split('?').next().unwrap(),
                    "/apis/jobset.x-k8s.io/v1alpha2/namespaces/bench/jobsets/aiperf-sweep-1"
                );
                assert_eq!(
                    deletes[0].body.pointer("/preconditions/uid"),
                    Some(&json!("jobset-uid-1")),
                    "the delete is fenced on the JobSet UID"
                );
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn delete_sweep_jobset_never_touches_a_foreign_owner() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let fake = FakeKube::start().await;
                let root = tempfile::tempdir().unwrap();
                let ctx = context(&fake, root.path());
                // The JobSet at this name belongs to a replacement sweep.
                fake.insert(
                    "jobset.x-k8s.io",
                    "v1alpha2",
                    "jobsets",
                    NAMESPACE,
                    JOBSET,
                    owned_jobset("replacement-uid"),
                );

                delete_sweep_jobset(&ctx, NAMESPACE, JOBSET, NAME, UID)
                    .await
                    .expect("a foreign JobSet is a clean skip");
                assert!(
                    !fake
                        .requests()
                        .iter()
                        .any(|request| request.method == "DELETE"),
                    "a foreign-owned JobSet is never deleted"
                );
                assert!(
                    fake.get(&(
                        "jobset.x-k8s.io".into(),
                        "v1alpha2".into(),
                        "jobsets".into(),
                        NAMESPACE.into(),
                        JOBSET.into(),
                    ))
                    .is_some(),
                    "the foreign JobSet survives"
                );

                // A 409 on the owned JobSet is the desired outcome too.
                fake.insert(
                    "jobset.x-k8s.io",
                    "v1alpha2",
                    "jobsets",
                    NAMESPACE,
                    JOBSET,
                    owned_jobset(UID),
                );
                fake.reply(
                    Some("DELETE"),
                    Some("/apis/jobset.x-k8s.io/v1alpha2/namespaces/bench/jobsets/aiperf-sweep-1"),
                    409,
                    json!({"kind": "Status", "reason": "Conflict", "code": 409}),
                );
                delete_sweep_jobset(&ctx, NAMESPACE, JOBSET, NAME, UID)
                    .await
                    .expect("a 409 is a clean skip");
            })
            .await;
    }
}
