// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The AIPerfEval domain handlers: admission, custody, receipts, lifecycle.
//!
//! Port of the Python AIPerf operator's eval modules (status, custody,
//! allocation, materializer, receipts, initialize, and the eval half of
//! the eval lifecycle handlers).
//!
//! # The load-bearing discipline
//!
//! A staged patch is not a write. Every status mutation here is an
//! acknowledged compare-and-swap: read the live CR, merge-patch `status`
//! under the live UID and resourceVersion, and require an exact read-back
//! (`acknowledge_cr`). Claim acquisition is a resourceVersion CAS over the
//! slot's prebound claim ConfigMap, gated by a durably retained reservation
//! in CR status. Absence of a Pod or object is never treated as termination,
//! sealing, or release; `resultsSealed`/`resourcesReleased` are set only from
//! validated receipts.
//!
//! # Error taxonomy
//!
//! The Python exception classes are load-bearing: which class escapes a flow
//! decides whether the handler marks admission blocked, retries on the
//! reconcile delay, or falls to kopf's default backoff. [`EvalError`]
//! reproduces the classes one variant each, and `FlowError` adds the
//! lifecycle layer's `kopf.TemporaryError` (`_retry`). Handler entry points
//! map `FlowError::Retry` to [`HandlerError::Temporary`] with the configured
//! create-harvest delay and every other failure to [`HandlerError::Unexpected`]
//! (kopf's default backoff for a non-kopf exception), except where a flow
//! catches a class explicitly — those catches are ported next to the flow.

use std::collections::BTreeSet;
use std::time::Duration;

use crate::operator::engine::error::HandlerError;
use crate::operator::engine::handler::{HandlerArgs, HandlerOutcome};
use aiperf_core::cpython_compat::repr::value_is_truthy;
use kube::api::{
    ApiResource, DeleteParams, DynamicObject, ListParams, Patch, PatchParams, PostParams,
    Preconditions,
};
use kube::core::GroupVersionKind;
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

use crate::operator::engine::native_role;
use crate::operator::handlers::context::HandlerContext;

// ---------------------------------------------------------------------------
// Error taxonomy
// ---------------------------------------------------------------------------

/// The Python eval exception taxonomy, one variant per class.
///
/// Subclass relationships are encoded as match-order obligations at the
/// catch sites: `ControllerMayHaveStarted` ⊂ `CustodyConflict`,
/// `SlotOccupied` ⊂ `CustodyConflict`, `ClaimUnresolved` ⊂
/// `CustodyUnavailable`. The flows that catch a superclass explicitly name
/// every subclass variant so the mapping is visible.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EvalError {
    /// `EvalCustodyConflict`: a live name, UID or immutable create intent
    /// belongs to different custody.
    #[error("{0}")]
    CustodyConflict(String),
    /// `EvalControllerMayHaveStarted`: a live Lease holder prevents a
    /// no-execution fence.
    #[error("{0}")]
    ControllerMayHaveStarted(String),
    /// `EvalCustodyUnavailable`: exact API evidence is not yet available;
    /// retain existing finalizers/custody.
    #[error("{0}")]
    CustodyUnavailable(String),
    /// `EvalCustodyRejected`: authenticated API admission refused an effect;
    /// do not blindly retry it.
    #[error("{0}")]
    CustodyRejected(String),
    /// `EvalSlotDenied`: the administrator registry does not authorize this
    /// submission/slot tuple.
    #[error("{0}")]
    SlotDenied(String),
    /// `EvalSlotOccupied`: the referenced slot's claim is owned by another
    /// run; never stolen.
    #[error("{0}")]
    SlotOccupied(String),
    /// `EvalClaimUnresolved`: a retained reservation cannot yet prove whether
    /// acquisition completed.
    #[error("{0}")]
    ClaimUnresolved(String),
    /// `EvalMaterializationRejected`: permanent content-free native admission
    /// rejection.
    #[error("{0}")]
    MaterializationRejected(String),
    /// `EvalMaterializationProtocolError`: native output violated its strict
    /// request-bound process contract.
    #[error("{0}")]
    MaterializationProtocol(String),
    /// `EvalMaterializationTransportError`: the bounded native helper failed
    /// before a usable response.
    #[error("{0}")]
    MaterializationTransport(String),
    /// `EvalReceiptRejected`: permanent content-free native receipt rejection.
    #[error("{0}")]
    ReceiptRejected(String),
    /// `EvalReceiptProtocolError`: native validator output violated its
    /// contract.
    #[error("{0}")]
    ReceiptProtocol(String),
    /// `EvalReceiptTransportError`: the bounded native validator failed
    /// before a usable response.
    #[error("{0}")]
    ReceiptTransport(String),
    /// An uncaught Python exception (`ValueError`, `orjson.JSONDecodeError`,
    /// `KeyError`): no flow catches it, so it reaches kopf's default backoff.
    /// Kept distinct from the taxonomy classes so flow-local `catch` arms
    /// cannot accidentally swallow it.
    #[error("{0}")]
    Unexpected(String),
}

/// The lifecycle layer's failure: an eval class, or a `kopf.TemporaryError`
/// from `_retry` (the configured create-harvest delay).
#[derive(Debug)]
enum FlowError {
    /// An eval exception class.
    Eval(EvalError),
    /// `_retry(message)`: `kopf.TemporaryError` with
    /// `RECONCILE.CREATE_HARVEST_RETRY_DELAY_SECONDS`.
    Retry(String),
}

impl From<EvalError> for FlowError {
    fn from(error: EvalError) -> Self {
        Self::Eval(error)
    }
}

type FlowResult<T> = Result<T, FlowError>;

/// `_retry(message)`.
fn retry(message: impl Into<String>) -> FlowError {
    FlowError::Retry(message.into())
}

/// Map a flow failure to the engine's handler error vocabulary.
///
/// `TemporaryError` carries the configured create-harvest delay; every other
/// failure is a non-kopf exception, which kopf retries at the handler's
/// (default) backoff — [`HandlerError::Unexpected`].
fn flow_outcome(ctx: &HandlerContext, result: FlowResult<()>) -> HandlerOutcome {
    match result {
        Ok(()) => Ok(None),
        Err(FlowError::Retry(message)) => Err(HandlerError::temporary(
            message,
            Duration::from_secs_f64(ctx.config().reconcile.create_harvest_retry_delay_seconds),
        )),
        Err(FlowError::Eval(error)) => Err(HandlerError::unexpected(error.to_string())),
    }
}

/// `_bounded_reason`: the exception message, bounded to 512 characters
/// (Python `len`, i.e. codepoints; the truncation keeps 511 plus `…`).
fn bounded_reason(message: &str) -> String {
    if message.chars().count() <= 512 {
        return message.to_owned();
    }
    let kept: String = message.chars().take(511).collect();
    format!("{kept}…")
}

/// `_api_failure` for the custody module: an API status of
/// {400, 401, 403, 422} is a permanent admission rejection; anything else is
/// unavailable evidence. Non-API (transport) kube errors behave like the
/// Python's uncaught non-`ApiException`: retried at the default backoff,
/// redacted.
fn custody_api_failure(error: kube::Error, message: &'static str) -> EvalError {
    classify_api(
        error,
        message,
        "eval custody API admission rejected the operation",
    )
}

/// `_api_failure` for the status module.
fn status_api_failure(error: kube::Error) -> EvalError {
    classify_api(
        error,
        "eval status acknowledgement is unavailable",
        "eval status API admission rejected the operation",
    )
}

/// `_api_failure` for the allocation module.
fn allocation_api_failure(error: kube::Error) -> EvalError {
    classify_api(
        error,
        "eval allocation observation or CAS is unavailable",
        "eval allocation API admission rejected the operation",
    )
}

fn classify_api(
    error: kube::Error,
    unavailable: &'static str,
    rejected: &'static str,
) -> EvalError {
    match error {
        kube::Error::Api(status) if matches!(status.code, 400 | 401 | 403 | 422) => {
            EvalError::CustodyRejected(rejected.to_owned())
        }
        kube::Error::Api(_) => EvalError::CustodyUnavailable(unavailable.to_owned()),
        other => unexpected_transport(other),
    }
}

/// The one conversion for a non-`Api` kube failure: the Python's uncaught
/// non-`ApiException` channel — kopf's default backoff ([`EvalError::Unexpected`])
/// with the exception text redacted. Every eval kube call site that maps a
/// transport failure onto `Unexpected` routes through here, so the redaction
/// policy cannot drift between neighbors.
fn unexpected_transport(error: kube::Error) -> EvalError {
    EvalError::Unexpected(aiperf_core::model::exchange::redact::redact_error_detail(
        &error.to_string(),
    ))
}

// ---------------------------------------------------------------------------
// JSON helpers — one per Python module, because each module's `_object` /
// `_text` / `_digest` / `_count` raises its own class with its own message.
// ---------------------------------------------------------------------------

/// eval_status `_object`.
fn status_object(value: Option<&Value>) -> Result<Map<String, Value>, EvalError> {
    match value {
        Some(Value::Object(object)) => Ok(object.clone()),
        _ => Err(EvalError::CustodyConflict(
            "eval status observation is incomplete".to_owned(),
        )),
    }
}

/// eval_status `_text`.
fn status_text(value: Option<&Value>) -> Result<String, EvalError> {
    match value {
        Some(Value::String(text)) if !text.is_empty() => Ok(text.clone()),
        _ => Err(EvalError::CustodyConflict(
            "eval status identity is incomplete".to_owned(),
        )),
    }
}

/// A lowercase 64-hex digest, or the caller's conflict.
fn digest_text(value: Option<&Value>, message: &'static str) -> Result<String, EvalError> {
    match value {
        Some(Value::String(text))
            if text.len() == 64
                && text
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()) =>
        {
            Ok(text.clone())
        }
        _ => Err(EvalError::CustodyConflict(message.to_owned())),
    }
}

/// eval_status `_digest`.
fn status_digest(value: Option<&Value>) -> Result<String, EvalError> {
    digest_text(value, "eval status digest binding is invalid")
}

/// A JSON integer in `0..=u64::MAX` (Python `type(value) is int` in range):
/// serde rejects bools and floats from `as_u64`, matching `type is not int`.
fn json_count(value: Option<&Value>, message: &'static str) -> Result<u64, EvalError> {
    match value.and_then(Value::as_u64) {
        Some(count) => Ok(count),
        None => Err(EvalError::CustodyConflict(message.to_owned())),
    }
}

/// eval_status `_count`.
fn status_count(value: Option<&Value>) -> Result<u64, EvalError> {
    json_count(value, "eval status counter binding is invalid")
}

/// eval_custody `_object`.
fn custody_object(value: Option<&Value>) -> Result<Map<String, Value>, EvalError> {
    match value {
        Some(Value::Object(object)) => Ok(object.clone()),
        _ => Err(EvalError::CustodyUnavailable(
            "eval custody observation is incomplete".to_owned(),
        )),
    }
}

/// eval_custody `_text`.
fn custody_text(value: Option<&Value>) -> Result<String, EvalError> {
    match value {
        Some(Value::String(text)) if !text.is_empty() => Ok(text.clone()),
        _ => Err(EvalError::CustodyUnavailable(
            "eval custody identity is incomplete".to_owned(),
        )),
    }
}

/// eval_allocation `_object`.
fn allocation_object(value: Option<&Value>) -> Result<Map<String, Value>, EvalError> {
    match value {
        Some(Value::Object(object)) => Ok(object.clone()),
        _ => Err(EvalError::CustodyRejected(
            "eval allocation document requires an object".to_owned(),
        )),
    }
}

/// eval_allocation `_text`.
fn allocation_text(value: Option<&Value>) -> Result<String, EvalError> {
    match value {
        Some(Value::String(text)) if !text.is_empty() => Ok(text.clone()),
        _ => Err(EvalError::CustodyRejected(
            "eval allocation identity is incomplete".to_owned(),
        )),
    }
}

/// Python `dict.get(key, {})`: absent is an empty object, present-non-object
/// is the status module's conflict.
fn status_object_or_empty<'a>(
    object: &'a Map<String, Value>,
    key: &str,
    empty: &'a Map<String, Value>,
) -> Result<&'a Map<String, Value>, EvalError> {
    match object.get(key) {
        None => Ok(empty),
        Some(Value::Object(found)) => Ok(found),
        Some(_) => Err(EvalError::CustodyConflict(
            "eval status observation is incomplete".to_owned(),
        )),
    }
}

/// The same, with the custody module's class.
fn custody_object_or_empty<'a>(
    object: &'a Map<String, Value>,
    key: &str,
    empty: &'a Map<String, Value>,
) -> Result<&'a Map<String, Value>, EvalError> {
    match object.get(key) {
        None => Ok(empty),
        Some(Value::Object(found)) => Ok(found),
        Some(_) => Err(EvalError::CustodyUnavailable(
            "eval custody observation is incomplete".to_owned(),
        )),
    }
}

/// Python `value is True`.
fn is_true(value: Option<&Value>) -> bool {
    matches!(value, Some(Value::Bool(true)))
}

/// Python scalar `==`: `Value` equality plus the numeric tower coercion
/// (`False == 0`, `True == 1`, `1 == 1.0`). Non-numeric mismatches stay
/// unequal; integral floats compare exactly within the i128 range.
fn python_scalar_eq(left: &Value, right: &Value) -> bool {
    if left == right {
        return true;
    }
    fn as_integral(value: &Value) -> Option<i128> {
        match value {
            Value::Bool(b) => Some((*b).into()),
            Value::Number(number) => number
                .as_i64()
                .map(i128::from)
                .or_else(|| number.as_u64().map(i128::from))
                .or_else(|| {
                    number
                        .as_f64()
                        .filter(|f| f.is_finite() && f.fract() == 0.0 && f.abs() < 1.7e38)
                        .map(|f| f as i128)
                }),
            _ => None,
        }
    }
    match (as_integral(left), as_integral(right)) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

/// Python `value == 0` for a JSON scalar (`False` and `0.0` are zero).
fn json_is_zero(value: Option<&Value>) -> bool {
    match value {
        Some(Value::Bool(b)) => !b,
        Some(other) => other.as_f64() == Some(0.0),
        None => false,
    }
}

/// Python `value != integer` (an absent, null, or non-numeric value differs).
fn json_ne_int(value: Option<&Value>, target: u64) -> bool {
    !match value {
        Some(v) if !v.is_null() => python_scalar_eq(v, &Value::from(target)),
        _ => false,
    }
}

/// Python `type(value) is int` for a JSON value (bool excluded by serde).
fn is_json_int(value: Option<&Value>) -> bool {
    value.is_some_and(|value| value.is_i64() || value.is_u64())
}

// ---------------------------------------------------------------------------
// Exact Kubernetes quantity comparison
// ---------------------------------------------------------------------------

/// The Python AIPerf `parse_quantity_exact`, reduced to what
/// `_contains` needs: exact quantity equality. Python parses with
/// `decimal.Decimal` at 256 digits of precision, so equality is exact
/// decimal-rational equality; this port compares the factored form
/// `±digits × 2^p2 × 5^p5` with arbitrary-precision digit-string arithmetic
/// instead of a decimal crate. A parse failure or an out-of-bounds
/// exponent compares unequal, exactly as Python's `except (ValueError,
/// TypeError, ArithmeticError): return False`.
fn quantity_equal(left: &str, right: &str) -> bool {
    match (parse_quantity(left), parse_quantity(right)) {
        (Some(a), Some(b)) => a.numeric_eq(&b),
        _ => false,
    }
}

/// A parsed quantity as `sign × digits × 2^p2 × 5^p5`, with `digits`
/// carrying no leading or trailing zeros (empty digits is zero).
#[derive(Debug)]
struct Quantity {
    negative: bool,
    digits: Vec<u8>,
    p2: i64,
    p5: i64,
}

/// Parse `([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)([a-zA-Z]*)`
/// and apply the Kubernetes suffix scale, enforcing the Python bounds:
/// input ≤ 128 chars, `abs(Decimal(number).adjusted()) ≤ 128`.
fn parse_quantity(value: &str) -> Option<Quantity> {
    if value.len() > 128 {
        return None;
    }
    let bytes = value.as_bytes();
    let mut at = 0;
    let negative = match bytes.first() {
        Some(b'-') => {
            at += 1;
            true
        }
        Some(b'+') => {
            at += 1;
            false
        }
        _ => false,
    };
    let int_start = at;
    while at < bytes.len() && bytes[at].is_ascii_digit() {
        at += 1;
    }
    let int_digits = &bytes[int_start..at];
    let mut frac_digits: &[u8] = b"";
    if at < bytes.len() && bytes[at] == b'.' {
        at += 1;
        let frac_start = at;
        while at < bytes.len() && bytes[at].is_ascii_digit() {
            at += 1;
        }
        frac_digits = &bytes[frac_start..at];
    }
    // `(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)`: a bare "." is not a number.
    if int_digits.is_empty() && frac_digits.is_empty() {
        return None;
    }
    let mut exponent: i64 = 0;
    // The exponent group is optional and the regex backtracks: `1E` and `1Ei`
    // take `E`/`Ei` as the suffix while `1e5` has an exponent. Consume the
    // marker only when an optionally-signed digit run follows.
    if at < bytes.len() && matches!(bytes[at], b'e' | b'E') {
        let mut probe = at + 1;
        if probe < bytes.len() && matches!(bytes[probe], b'-' | b'+') {
            probe += 1;
        }
        let digits_start = probe;
        while probe < bytes.len() && bytes[probe].is_ascii_digit() {
            probe += 1;
        }
        if probe > digits_start {
            let exp_negative = bytes[at + 1] == b'-' && digits_start == at + 2;
            // Saturate: any exponent past the adjusted() bound is a rejection.
            for &digit in &bytes[digits_start..probe] {
                exponent = exponent
                    .saturating_mul(10)
                    .saturating_add(i64::from(digit - b'0'));
                if exponent > 1_000_000 {
                    exponent = 1_000_000;
                    break;
                }
            }
            if exp_negative {
                exponent = -exponent;
            }
            at = probe;
        }
    }
    let suffix = std::str::from_utf8(&bytes[at..]).ok()?;
    if !suffix.bytes().all(|byte| byte.is_ascii_alphabetic()) {
        return None;
    }
    // `10^k = 2^k × 5^k`; the binary suffixes are exact powers of 1024.
    let (dp2, dp5): (i64, i64) = match suffix {
        "" => (0, 0),
        "n" => (-9, -9),
        "u" => (-6, -6),
        "m" => (-3, -3),
        "k" | "K" => (3, 3),
        "M" => (6, 6),
        "G" => (9, 9),
        "T" => (12, 12),
        "P" => (15, 15),
        "E" => (18, 18),
        "Ki" => (10, 0),
        "Mi" => (20, 0),
        "Gi" => (30, 0),
        "Ti" => (40, 0),
        "Pi" => (50, 0),
        "Ei" => (60, 0),
        _ => return None,
    };
    // Decimal's adjusted(): the exponent of the most significant digit of the
    // coefficient, i.e. `fraction_exponent + significant_len - 1`; a zero
    // coefficient has one significant digit (`Decimal("0.00").adjusted()
    // == -2`).
    let fraction_exponent = exponent - i64::try_from(frac_digits.len()).ok()?;
    let mut digits: Vec<u8> = int_digits
        .iter()
        .chain(frac_digits)
        .map(|byte| byte - b'0')
        .collect();
    let leading = digits.iter().take_while(|&&digit| digit == 0).count();
    digits.drain(..leading);
    let significant = digits.len().max(1) as i64;
    let adjusted = fraction_exponent + significant - 1;
    if adjusted.abs() > 128 {
        return None;
    }
    // Normalize: strip trailing zeros into the 2/5 exponents so two spellings
    // of one value reduce to the same factors.
    let trailing = digits.iter().rev().take_while(|&&digit| digit == 0).count();
    let trailing = if digits.is_empty() { 0 } else { trailing };
    digits.truncate(digits.len() - trailing);
    let stripped = i64::try_from(trailing).ok()?;
    Some(Quantity {
        negative: negative && !digits.is_empty(),
        digits,
        p2: fraction_exponent + dp2 + stripped,
        p5: fraction_exponent + dp5 + stripped,
    })
}

impl Quantity {
    /// Exact numeric equality: same sign, and the digit strings agree after
    /// each side is scaled up by the non-negative 2/5 exponent difference.
    /// Both products are then plain integers, whose canonical decimal
    /// spellings are unique.
    fn numeric_eq(&self, other: &Self) -> bool {
        if self.digits.is_empty() || other.digits.is_empty() {
            return self.digits.is_empty() && other.digits.is_empty();
        }
        if self.negative != other.negative {
            return false;
        }
        let (left_two, right_two) = split_shift(self.p2, other.p2);
        let (left_five, right_five) = split_shift(self.p5, other.p5);
        self.scaled(left_two, left_five) == other.scaled(right_two, right_five)
    }

    /// Multiply the digits by `2^n` or `5^n` (`n ≥ 0`), schoolbook on decimal
    /// digits.
    fn scaled(&self, by_two: i64, by_five: i64) -> Vec<u8> {
        let mut digits = self.digits.clone();
        for _ in 0..by_two {
            multiply_digits(&mut digits, 2);
        }
        for _ in 0..by_five {
            multiply_digits(&mut digits, 5);
        }
        digits
    }
}

/// Split a possibly-negative exponent difference into non-negative shifts for
/// each side.
fn split_shift(left: i64, right: i64) -> (i64, i64) {
    if left >= right {
        (left - right, 0)
    } else {
        (0, right - left)
    }
}

/// Multiply decimal digits (little workhorse for the factored comparison).
fn multiply_digits(digits: &mut Vec<u8>, factor: u8) {
    let mut carry = 0u8;
    for digit in digits.iter_mut().rev() {
        let product = *digit * factor + carry;
        *digit = product % 10;
        carry = product / 10;
    }
    while carry > 0 {
        digits.insert(0, carry % 10);
        carry /= 10;
    }
}

// ---------------------------------------------------------------------------
// Shared value types
// ---------------------------------------------------------------------------

/// `eval_custody.ApiIdentity`: UID custody, never readiness or termination
/// proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApiIdentity {
    pub name: String,
    pub namespace: String,
    pub uid: String,
}

impl ApiIdentity {
    /// `dataclasses.asdict` — `{"name", "namespace", "uid"}` in field order.
    fn status_value(&self) -> Value {
        json!({"name": self.name, "namespace": self.namespace, "uid": self.uid})
    }
}

/// `eval_custody._identity`: extract an identity from a live object.
fn identity_of(body: &Value) -> Result<ApiIdentity, EvalError> {
    let metadata = custody_object(body.get("metadata"))?;
    Ok(ApiIdentity {
        name: custody_text(metadata.get("name"))?,
        namespace: custody_text(metadata.get("namespace"))?,
        uid: custody_text(metadata.get("uid"))?,
    })
}

// ---------------------------------------------------------------------------
// Kubernetes API surface
// ---------------------------------------------------------------------------

/// The typed clients of one eval reconcile (`eval_lifecycle._Clients`).
///
/// `kube::Api` handles are cheap clones over the shared client, so they are
/// built per call site rather than cached.
#[derive(Clone)]
struct Clients {
    client: kube::Client,
}

impl Clients {
    fn new(client: &kube::Client) -> Self {
        Self {
            client: client.clone(),
        }
    }

    fn config_maps(&self, namespace: &str) -> kube::Api<DynamicObject> {
        namespaced(&self.client, namespace, "", "v1", "ConfigMap", "configmaps")
    }

    fn pods(&self, namespace: &str) -> kube::Api<DynamicObject> {
        namespaced(&self.client, namespace, "", "v1", "Pod", "pods")
    }

    fn pvcs(&self, namespace: &str) -> kube::Api<DynamicObject> {
        namespaced(
            &self.client,
            namespace,
            "",
            "v1",
            "PersistentVolumeClaim",
            "persistentvolumeclaims",
        )
    }

    fn leases(&self, namespace: &str) -> kube::Api<DynamicObject> {
        namespaced(
            &self.client,
            namespace,
            "coordination.k8s.io",
            "v1",
            "Lease",
            "leases",
        )
    }

    fn namespaces(&self) -> kube::Api<DynamicObject> {
        let resource = ApiResource::from_gvk_with_plural(
            &GroupVersionKind::gvk("", "v1", "Namespace"),
            "namespaces",
        );
        kube::Api::all_with(self.client.clone(), &resource)
    }

    fn evals(&self, namespace: &str) -> kube::Api<DynamicObject> {
        use aiperf_core::kubernetes_contracts::vocabulary::cr;
        namespaced(
            &self.client,
            namespace,
            cr::GROUP,
            cr::VERSION,
            cr::EVAL_KIND,
            cr::EVAL_PLURAL,
        )
    }
}

fn namespaced(
    client: &kube::Client,
    namespace: &str,
    group: &str,
    version: &str,
    kind: &str,
    plural: &str,
) -> kube::Api<DynamicObject> {
    let resource =
        ApiResource::from_gvk_with_plural(&GroupVersionKind::gvk(group, version, kind), plural);
    kube::Api::namespaced_with(client.clone(), namespace, &resource)
}

/// Read one object as a plain JSON value (`sanitize_for_serialization`).
async fn read_object(api: &kube::Api<DynamicObject>, name: &str) -> Result<Value, kube::Error> {
    let object = api.get(name).await?;
    Ok(crate::operator::engine::client::object_to_value(&object))
}

/// Merge-patch one object; the body carries its own `metadata.uid` /
/// `metadata.resourceVersion` preconditions, exactly as the Python SDK calls
/// with `_content_type="application/merge-patch+json"`.
async fn merge_patch(
    api: &kube::Api<DynamicObject>,
    name: &str,
    body: Value,
) -> Result<Value, kube::Error> {
    let patched = api
        .patch(name, &PatchParams::default(), &Patch::Merge(body))
        .await?;
    Ok(crate::operator::engine::client::object_to_value(&patched))
}

/// Create one object from a plain JSON body.
async fn create_object(api: &kube::Api<DynamicObject>, body: &Value) -> Result<Value, kube::Error> {
    let object: DynamicObject =
        serde_json::from_value(body.clone()).map_err(kube::Error::SerdeError)?;
    let created = api.create(&PostParams::default(), &object).await?;
    Ok(crate::operator::engine::client::object_to_value(&created))
}

/// Delete one object under exact UID/resourceVersion preconditions.
async fn delete_object(
    api: &kube::Api<DynamicObject>,
    identity: &ApiIdentity,
    resource_version: &str,
) -> Result<(), kube::Error> {
    let params = DeleteParams {
        preconditions: Some(Preconditions {
            uid: Some(identity.uid.clone()),
            resource_version: Some(resource_version.to_owned()),
        }),
        ..DeleteParams::default()
    };
    api.delete(&identity.name, &params).await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Custody
// ---------------------------------------------------------------------------

/// `AUXILIARY_CONTROL_OBJECTS` — every control object whose create is a
/// durably reserved single POST, in declaration order.
const AUXILIARY_CONTROL_OBJECTS: [&str; 5] =
    ["bootstrap", "workloadAnchor", "lease", "progress", "intent"];

/// The finalizer guarding the role Pod and (with the intent ConfigMap) the
/// create-intent custody chain.
const ROLE_POD_FINALIZER: &str = "aiperf.nvidia.com/eval-role-custody";
/// The workload anchor's custody finalizer.
const ANCHOR_FINALIZER: &str = "aiperf.nvidia.com/eval-allocation-custody";
/// The intent ConfigMap's custody finalizer.
const INTENT_FINALIZER: &str = "aiperf.nvidia.com/eval-intent-custody";
/// The dispatch-reservation annotation on the intent ConfigMap.
const DISPATCHED_ANNOTATION: &str = "aiperf.nvidia.com/eval-role-create-dispatched";

/// `eval_custody._contains`: permit API defaults, not changes to authored
/// identity or effect fields. Lists compare element-wise without extending
/// the path; resource quantities under `resources.{requests,limits}` compare
/// by exact value, not spelling.
fn contains(expected: &Value, observed: &Value, path: &mut Vec<String>) -> bool {
    if let Value::Object(expected_map) = expected {
        let Some(observed_map) = observed.as_object() else {
            return false;
        };
        return expected_map.iter().all(|(key, value)| {
            observed_map.contains_key(key) && {
                path.push(key.clone());
                let held = contains(value, &observed_map[key], path);
                path.pop();
                held
            }
        });
    }
    if let Value::Array(expected_list) = expected {
        let Some(observed_list) = observed.as_array() else {
            return false;
        };
        return expected_list.len() == observed_list.len()
            && expected_list
                .iter()
                .zip(observed_list.iter())
                .all(|(left, right)| contains(left, right, path));
    }
    // Python `expected == observed`, including the numeric tower (`1 ==
    // True`, `1 == 1.0`).
    if python_scalar_eq(expected, observed) {
        return true;
    }
    if path.len() >= 3
        && path[path.len() - 3] == "resources"
        && matches!(path[path.len() - 2].as_str(), "requests" | "limits")
        && let (Some(expected_text), Some(observed_text)) = (expected.as_str(), observed.as_str())
    {
        return quantity_equal(expected_text, observed_text);
    }
    false
}

/// `eval_custody.AdmissionFence`: positive no-admission observation, never
/// physical writer termination.
#[derive(Clone, Debug, PartialEq, Eq)]
struct AdmissionFence {
    epoch: u64,
    lease: ApiIdentity,
    holder_identity: String,
    resource_version: String,
}

impl AdmissionFence {
    /// The exact API witness retained before its Lease may be retired.
    fn status_value(&self) -> Value {
        json!({
            "epoch": self.epoch,
            "lease": self.lease.status_value(),
            "holderIdentity": self.holder_identity,
            "resourceVersion": self.resource_version,
        })
    }
}

/// `admission_fence_holder`: bind a foreign holder to this admission and the
/// exact acknowledged Lease. The digest is `sha256(orjson.dumps([eval_uid,
/// writer_epoch, asdict(lease)]))`; serde's compact serialization is
/// byte-compatible with orjson for these ASCII-only payloads.
fn admission_fence_holder(
    eval_uid: &str,
    writer_epoch: u64,
    lease: &ApiIdentity,
) -> Result<String, EvalError> {
    custody_text(Some(&Value::String(eval_uid.to_owned())))?;
    if writer_epoch == 0 {
        return Err(EvalError::CustodyConflict(
            "eval admission fence epoch is invalid".to_owned(),
        ));
    }
    for value in [&lease.name, &lease.namespace, &lease.uid] {
        custody_text(Some(&Value::String(value.clone())))?;
    }
    let digest = Sha256::digest(json!([eval_uid, writer_epoch, lease.status_value()]).to_string());
    // Native writer holders have the disjoint prefix `ae-` followed by hex.
    Ok(format!("ae-no-admission-{}", hex(&digest)))
}

/// Lowercase hex of a digest.
fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// `has_reserved_auxiliary_creates`: all auxiliary POSTs have reservations,
/// not UID or cleanup proof.
fn has_reserved_auxiliary_creates(status: &Map<String, Value>) -> bool {
    let Some(Value::Object(reservations)) = status.get("controlCreatesDispatched") else {
        return false;
    };
    reservations.len() == AUXILIARY_CONTROL_OBJECTS.len()
        && AUXILIARY_CONTROL_OBJECTS
            .iter()
            .all(|kind| reservations.get(*kind) == Some(&Value::Bool(true)))
}

/// `closed_predispatch_creates`: positive dispatch-protocol closure before
/// any role-intent reservation. Returns the retained reservation map when the
/// closure proves no role intent was ever reserved, `None` when there is no
/// such cut, and conflicts on malformed or contradicting custody.
fn closed_predispatch_creates(
    status: &Map<String, Value>,
    eval_uid: &str,
) -> Result<Option<Map<String, Value>>, EvalError> {
    let empty = Map::new();
    let Some(closure) = status
        .get("controlCreatesClosed")
        .filter(|closure| !closure.is_null())
    else {
        return Ok(None);
    };
    let epoch = match status.get("writerEpoch").and_then(Value::as_u64) {
        Some(epoch) if epoch >= 1 => epoch,
        _ => {
            return Err(EvalError::CustodyConflict(
                "eval control-create closure binding differs".to_owned(),
            ));
        }
    };
    if closure != &json!({"evalUid": eval_uid, "writerEpoch": epoch}) {
        return Err(EvalError::CustodyConflict(
            "eval control-create closure binding differs".to_owned(),
        ));
    }
    let reservations = custody_object(status.get("controlCreatesDispatched"))?;
    if reservations.iter().any(|(key, value)| {
        !AUXILIARY_CONTROL_OBJECTS.contains(&key.as_str()) || !is_true(Some(value))
    }) {
        return Err(EvalError::CustodyConflict(
            "eval closed control-create reservations are malformed".to_owned(),
        ));
    }
    let custody = custody_object_or_empty(status, "controlCustody", &empty)?;
    if custody
        .keys()
        .any(|key| !AUXILIARY_CONTROL_OBJECTS.contains(&key.as_str()) && key != "pod")
    {
        return Err(EvalError::CustodyConflict(
            "eval closed control custody is malformed".to_owned(),
        ));
    }
    if custody
        .keys()
        .any(|key| key != "pod" && !reservations.contains_key(key))
    {
        return Err(EvalError::CustodyConflict(
            "eval closed control custody lacks a reservation".to_owned(),
        ));
    }
    if reservations.contains_key("intent") {
        // The independent role-intent CAS still needs the Lease fence.
        return Ok(None);
    }
    if custody.contains_key("intent")
        || custody.contains_key("pod")
        || status.get("writer").is_some_and(|value| !value.is_null())
        || status
            .get("writerTermination")
            .is_some_and(|value| !value.is_null())
    {
        return Err(EvalError::CustodyConflict(
            "eval predispatch closure contradicts role custody".to_owned(),
        ));
    }
    Ok(Some(reservations))
}

/// `has_resolved_predispatch_cut`: a closed no-role dispatch cut with every
/// reserved create UID retained.
fn has_resolved_predispatch_cut(
    status: &Map<String, Value>,
    eval_uid: &str,
) -> Result<bool, EvalError> {
    let Some(reservations) = closed_predispatch_creates(status, eval_uid)? else {
        return Ok(false);
    };
    let empty = Map::new();
    let custody = custody_object_or_empty(status, "controlCustody", &empty)?;
    Ok(reservations.keys().all(|kind| {
        custody
            .get(kind)
            .and_then(Value::as_object)
            .is_some_and(|identity| {
                ["name", "namespace", "uid"].iter().all(|key| {
                    identity
                        .get(*key)
                        .and_then(Value::as_str)
                        .is_some_and(|value| !value.is_empty())
                })
            })
    }))
}

/// `retained_admission_fence`: decode the acknowledged positive closure
/// against its retained Lease/epoch.
fn retained_admission_fence(
    status: &Map<String, Value>,
    eval_uid: &str,
) -> Result<Option<AdmissionFence>, EvalError> {
    // Python `status.get("admissionFence") is None`: an explicit null is as
    // unfenced as an absent key.
    let value = status.get("admissionFence").filter(|v| !v.is_null());
    let Some(value) = value else {
        return Ok(None);
    };
    let value = custody_object(Some(value))?;
    let lease = custody_object(value.get("lease"))?;
    let identity = ApiIdentity {
        name: custody_text(lease.get("name"))?,
        namespace: custody_text(lease.get("namespace"))?,
        uid: custody_text(lease.get("uid"))?,
    };
    let Some(epoch) = status.get("writerEpoch").and_then(Value::as_u64) else {
        return Err(EvalError::CustodyConflict(
            "eval retained admission fence epoch is invalid".to_owned(),
        ));
    };
    let holder = admission_fence_holder(eval_uid, epoch, &identity)?;
    let fence_epoch_ok = is_json_int(value.get("epoch"))
        && value.get("epoch").and_then(Value::as_u64) == Some(epoch);
    let custody = custody_object(status.get("controlCustody"))?;
    if !fence_epoch_ok
        || custody.get("lease") != Some(&identity.status_value())
        || value.get("holderIdentity") != Some(&Value::String(holder.clone()))
    {
        return Err(EvalError::CustodyConflict(
            "eval retained admission fence binding differs".to_owned(),
        ));
    }
    Ok(Some(AdmissionFence {
        epoch,
        lease: identity,
        holder_identity: holder,
        resource_version: custody_text(value.get("resourceVersion"))?,
    }))
}

/// `immutable_config_map`: create or adopt identical immutable evidence,
/// never overwrite a conflict.
async fn immutable_config_map(
    clients: &Clients,
    body: &Value,
    may_create: bool,
    observed_uid: Option<&str>,
) -> Result<ApiIdentity, EvalError> {
    let metadata = custody_object(body.get("metadata"))?;
    let name = custody_text(metadata.get("name"))?;
    let namespace = custody_text(metadata.get("namespace"))?;
    let api = clients.config_maps(&namespace);
    let observed = match if observed_uid.is_some() || !may_create {
        read_object(&api, &name).await
    } else {
        create_object(&api, body).await
    } {
        Ok(value) => value,
        Err(error) => {
            let kube::Error::Api(status) = &error else {
                return Err(custody_api_failure(
                    error,
                    "eval evidence creation is unavailable",
                ));
            };
            if status.code != 409 {
                return Err(custody_api_failure(
                    error,
                    "eval evidence creation is unavailable",
                ));
            }
            read_object(&api, &name).await.map_err(|error| {
                custody_api_failure(error, "eval evidence adoption is unavailable")
            })?
        }
    };
    if observed.get("immutable") != Some(&Value::Bool(true))
        || !contains(body, &observed, &mut Vec::new())
    {
        return Err(EvalError::CustodyConflict(
            "eval immutable evidence differs at an occupied name".to_owned(),
        ));
    }
    let identity = identity_of(&observed)?;
    if identity.name != name
        || identity.namespace != namespace
        || observed_uid.is_some_and(|uid| identity.uid != uid)
        || deletion_timestamp_of(&observed).is_some()
    {
        return Err(EvalError::CustodyConflict(
            "eval evidence API identity differs".to_owned(),
        ));
    }
    Ok(identity)
}

/// `provision_mutable_config_map`: create or observe the operator-owned
/// mutable progress object. Custody here is exact name/UID identity and
/// absence of deletion only, never content.
async fn provision_mutable_config_map(
    clients: &Clients,
    body: &Value,
    may_create: bool,
    observed_uid: Option<&str>,
) -> Result<ApiIdentity, EvalError> {
    let metadata = custody_object(body.get("metadata"))?;
    let name = custody_text(metadata.get("name"))?;
    let namespace = custody_text(metadata.get("namespace"))?;
    if body.get("immutable") == Some(&Value::Bool(true)) {
        return Err(EvalError::CustodyConflict(
            "eval progress object must stay mutable".to_owned(),
        ));
    }
    let api = clients.config_maps(&namespace);
    let observed = match if observed_uid.is_some() || !may_create {
        read_object(&api, &name).await
    } else {
        create_object(&api, body).await
    } {
        Ok(value) => value,
        Err(error) => {
            let kube::Error::Api(status) = &error else {
                return Err(custody_api_failure(
                    error,
                    "eval progress object creation is unavailable",
                ));
            };
            if status.code != 409 {
                return Err(custody_api_failure(
                    error,
                    "eval progress object creation is unavailable",
                ));
            }
            read_object(&api, &name).await.map_err(|error| {
                custody_api_failure(error, "eval progress object observation is unavailable")
            })?
        }
    };
    let identity = identity_of(&observed)?;
    let observed_metadata = custody_object(observed.get("metadata"))?;
    if identity.name != name
        || identity.namespace != namespace
        || observed_uid.is_some_and(|uid| identity.uid != uid)
        || deletion_timestamp_of(&observed).is_some()
        || observed.get("immutable") == Some(&Value::Bool(true))
        || !contains(
            &Value::Object(metadata),
            &Value::Object(observed_metadata),
            &mut Vec::new(),
        )
    {
        return Err(EvalError::CustodyConflict(
            "eval progress object identity differs".to_owned(),
        ));
    }
    Ok(identity)
}

/// `persist_initial_lease`: create or observe this writer's initial Lease
/// without clearing a live holder. Never updates an existing Lease.
async fn persist_initial_lease(
    clients: &Clients,
    body: &Value,
    may_create: bool,
    observed_uid: Option<&str>,
) -> Result<ApiIdentity, EvalError> {
    let metadata = custody_object(body.get("metadata"))?;
    let name = custody_text(metadata.get("name"))?;
    let namespace = custody_text(metadata.get("namespace"))?;
    let api = clients.leases(&namespace);
    let observed = match if observed_uid.is_some() || !may_create {
        read_object(&api, &name).await
    } else {
        create_object(&api, body).await
    } {
        Ok(value) => value,
        Err(error) => {
            let kube::Error::Api(status) = &error else {
                return Err(custody_api_failure(
                    error,
                    "eval Lease creation is unavailable",
                ));
            };
            if status.code != 409 {
                return Err(custody_api_failure(
                    error,
                    "eval Lease creation is unavailable",
                ));
            }
            read_object(&api, &name).await.map_err(|error| {
                custody_api_failure(error, "eval Lease observation is unavailable")
            })?
        }
    };
    let identity = identity_of(&observed)?;
    if identity.name != name
        || identity.namespace != namespace
        || observed_uid.is_some_and(|uid| identity.uid != uid)
        || deletion_timestamp_of(&observed).is_some()
        || !contains(body, &observed, &mut Vec::new())
    {
        return Err(EvalError::CustodyConflict(
            "eval Lease belongs to different writer custody".to_owned(),
        ));
    }
    Ok(identity)
}

/// `metadata.deletionTimestamp`, treating a JSON null as absent (Python's
/// `.get(...) is not None`).
fn deletion_timestamp_of(body: &Value) -> Option<&Value> {
    body.get("metadata")
        .and_then(|metadata| metadata.get("deletionTimestamp"))
        .filter(|value| !value.is_null())
}

/// `fence_initial_lease`: CAS an unacquired Lease to a permanent
/// no-admission holder. A native winner can never be fenced here, even after
/// expiry.
async fn fence_initial_lease(
    clients: &Clients,
    identity: &ApiIdentity,
    eval_uid: &str,
    writer_epoch: u64,
) -> Result<AdmissionFence, EvalError> {
    let holder = admission_fence_holder(eval_uid, writer_epoch, identity)?;
    let api = clients.leases(&identity.namespace);
    let mut observed = read_object(&api, &identity.name)
        .await
        .map_err(|error| custody_api_failure(error, "eval admission Lease is unavailable"))?;

    // `witness`: the exact API observation retained before the Lease may be
    // retired.
    fn witness(
        body: &Value,
        identity: &ApiIdentity,
        holder: &str,
        epoch: u64,
    ) -> Result<AdmissionFence, EvalError> {
        let metadata = custody_object(body.get("metadata"))?;
        if identity_of(body)? != *identity || deletion_timestamp_of(body).is_some() {
            return Err(EvalError::CustodyConflict(
                "eval admission Lease custody differs".to_owned(),
            ));
        }
        Ok(AdmissionFence {
            epoch,
            lease: identity.clone(),
            holder_identity: holder.to_owned(),
            resource_version: custody_text(metadata.get("resourceVersion"))?,
        })
    }

    let observed_fence = witness(&observed, identity, &holder, writer_epoch)?;
    let mut spec = custody_object(observed.get("spec"))?;
    let current = spec.get("holderIdentity").cloned().unwrap_or(Value::Null);
    if current == Value::String(holder.clone()) {
        return Ok(observed_fence);
    }
    if !current.is_null() && current != Value::String(String::new()) {
        return Err(EvalError::ControllerMayHaveStarted(
            "eval controller start cannot be disproved".to_owned(),
        ));
    }
    spec.insert("holderIdentity".to_owned(), Value::String(holder.clone()));
    observed["spec"] = Value::Object(spec);
    let object: DynamicObject = serde_json::from_value(observed)
        .map_err(|error| EvalError::Unexpected(error.to_string()))?;
    let confirmed = api
        .replace(&identity.name, &PostParams::default(), &object)
        .await
        .map_err(|error| custody_api_failure(error, "eval admission fence is unconfirmed"))?;
    let confirmed = crate::operator::engine::client::object_to_value(&confirmed);
    let confirmed_fence = witness(&confirmed, identity, &holder, writer_epoch)?;
    if custody_object(confirmed.get("spec"))?.get("holderIdentity") != Some(&Value::String(holder))
    {
        return Err(EvalError::CustodyConflict(
            "eval admission fence was not acknowledged".to_owned(),
        ));
    }
    Ok(confirmed_fence)
}

/// The control-object kinds `_retire_exact_control_object` can retire.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FencedKind {
    Pod,
    Lease,
    Bootstrap,
    WorkloadAnchor,
    Progress,
    Intent,
}

impl FencedKind {
    /// Parse the Python `kind` literal.
    fn parse(kind: &str) -> Result<Self, EvalError> {
        match kind {
            "pod" => Ok(Self::Pod),
            "lease" => Ok(Self::Lease),
            "bootstrap" => Ok(Self::Bootstrap),
            "workloadAnchor" => Ok(Self::WorkloadAnchor),
            "progress" => Ok(Self::Progress),
            "intent" => Ok(Self::Intent),
            _ => Err(EvalError::CustodyRejected(
                "eval fenced cleanup kind is invalid".to_owned(),
            )),
        }
    }

    /// The operator's own finalizer on this kind, when one exists.
    fn finalizer(self) -> Option<&'static str> {
        match self {
            Self::Pod => Some(ROLE_POD_FINALIZER),
            Self::WorkloadAnchor => Some(ANCHOR_FINALIZER),
            Self::Intent => Some(INTENT_FINALIZER),
            Self::Lease | Self::Bootstrap | Self::Progress => None,
        }
    }

    fn api(&self, clients: &Clients, namespace: &str) -> kube::Api<DynamicObject> {
        match self {
            Self::Pod => clients.pods(namespace),
            Self::Lease => clients.leases(namespace),
            _ => clients.config_maps(namespace),
        }
    }
}

/// `retire_predispatch_control_object`: retire an acknowledged single POST
/// only behind positive no-dispatch closure.
async fn retire_predispatch_control_object(
    clients: &Clients,
    identity: &ApiIdentity,
    status: &Map<String, Value>,
    eval_uid: &str,
    kind: &str,
) -> Result<(), EvalError> {
    let kind = FencedKind::parse(kind)?;
    let empty = Map::new();
    if !has_resolved_predispatch_cut(status, eval_uid)?
        || custody_object_or_empty(status, "controlCustody", &empty)?.get(kind_name(kind))
            != Some(&identity.status_value())
    {
        return Err(EvalError::CustodyConflict(
            "eval predispatch retirement lacks qualified custody".to_owned(),
        ));
    }
    let fence = retained_admission_fence(status, eval_uid)?;
    if custody_object_or_empty(status, "controlCustody", &empty)?.contains_key("lease") {
        let Some(fence) = fence else {
            return Err(EvalError::CustodyConflict(
                "eval predispatch Lease fence is missing".to_owned(),
            ));
        };
        retire_fenced_control_object(clients, identity, &fence, kind).await
    } else {
        retire_exact_control_object(clients, identity, kind).await
    }
}

fn kind_name(kind: FencedKind) -> &'static str {
    match kind {
        FencedKind::Pod => "pod",
        FencedKind::Lease => "lease",
        FencedKind::Bootstrap => "bootstrap",
        FencedKind::WorkloadAnchor => "workloadAnchor",
        FencedKind::Progress => "progress",
        FencedKind::Intent => "intent",
    }
}

/// `retire_fenced_control_object`: confirm API retirement only after the
/// caller has acknowledged admission closure. The retained fence, not
/// absence, proves no engine could be admitted.
async fn retire_fenced_control_object(
    clients: &Clients,
    identity: &ApiIdentity,
    fence: &AdmissionFence,
    kind: FencedKind,
) -> Result<(), EvalError> {
    let leases = clients.leases(&fence.lease.namespace);
    match read_object(&leases, &fence.lease.name).await {
        Ok(live_lease) => {
            if identity_of(&live_lease)? != fence.lease
                || live_lease
                    .get("spec")
                    .and_then(|spec| spec.get("holderIdentity"))
                    != Some(&Value::String(fence.holder_identity.clone()))
            {
                return Err(EvalError::CustodyConflict(
                    "eval retained admission Lease has changed".to_owned(),
                ));
            }
        }
        Err(kube::Error::Api(status)) if status.code == 404 => {}
        Err(error) => {
            return Err(custody_api_failure(
                error,
                "eval retained admission fence is unavailable",
            ));
        }
    }
    if kind == FencedKind::Pod && identity.namespace != fence.lease.namespace {
        return Err(EvalError::CustodyConflict(
            "eval fenced Pod control namespace differs".to_owned(),
        ));
    }
    if kind == FencedKind::Lease && *identity != fence.lease {
        return Err(EvalError::CustodyConflict(
            "eval fenced Lease identity differs".to_owned(),
        ));
    }
    retire_exact_control_object(clients, identity, kind).await
}

/// `_retire_exact_control_object`: retire a qualified exact UID, preserving
/// all unrelated finalizers. DELETE under UID/version preconditions, then
/// release only the operator's own finalizer, then require observed absence.
async fn retire_exact_control_object(
    clients: &Clients,
    identity: &ApiIdentity,
    kind: FencedKind,
) -> Result<(), EvalError> {
    let api = kind.api(clients, &identity.namespace);

    async fn observe(
        api: &kube::Api<DynamicObject>,
        identity: &ApiIdentity,
    ) -> Result<Option<Value>, EvalError> {
        match read_object(api, &identity.name).await {
            Ok(value) => {
                if identity_of(&value)? != *identity {
                    return Err(EvalError::CustodyConflict(
                        "eval fenced control object was replaced".to_owned(),
                    ));
                }
                Ok(Some(value))
            }
            Err(kube::Error::Api(status)) if status.code == 404 => Ok(None),
            Err(error) => Err(custody_api_failure(
                error,
                "eval fenced control observation is unavailable",
            )),
        }
    }

    let Some(current) = observe(&api, identity).await? else {
        return Ok(());
    };
    let metadata = custody_object(current.get("metadata"))?;
    // A lost response/404 requires another qualified observation, not a
    // fabricated successful cleanup: raw API failures from the delete/patch
    // are the "unconfirmed" class, while the inner observations keep their
    // own ("observation is unavailable") — matching the Python try/except,
    // which catches only `ApiException` from the effect calls.
    let unconfirmed = |error: kube::Error| {
        custody_api_failure(error, "eval fenced control retirement is unconfirmed")
    };
    if deletion_timestamp_of(&current).is_none() {
        delete_object(
            &api,
            identity,
            &custody_text(metadata.get("resourceVersion"))?,
        )
        .await
        .map_err(unconfirmed)?;
    }
    let Some(current) = observe(&api, identity).await? else {
        return Ok(());
    };
    let metadata = custody_object(current.get("metadata"))?;
    if deletion_timestamp_of(&current).is_none() {
        return Err(EvalError::CustodyUnavailable(
            "eval fenced deletion was not observed".to_owned(),
        ));
    }
    let finalizers = match metadata.get("finalizers") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(finalizers)) => finalizers.clone(),
        Some(_) => {
            return Err(EvalError::CustodyConflict(
                "eval fenced finalizer observation is malformed".to_owned(),
            ));
        }
    };
    if let Some(finalizer) = kind.finalizer()
        && finalizers
            .iter()
            .any(|value| value.as_str() == Some(finalizer))
    {
        let remaining: Vec<Value> = finalizers
            .iter()
            .filter(|value| value.as_str() != Some(finalizer))
            .cloned()
            .collect();
        let confirmed = merge_patch(
            &api,
            &identity.name,
            json!({
                "metadata": {
                    "uid": identity.uid,
                    "resourceVersion": custody_text(metadata.get("resourceVersion"))?,
                    "finalizers": remaining,
                }
            }),
        )
        .await
        .map_err(unconfirmed)?;
        if identity_of(&confirmed)? != *identity {
            return Err(EvalError::CustodyConflict(
                "eval fenced finalizer response identity differs".to_owned(),
            ));
        }
    }
    if observe(&api, identity).await?.is_some() {
        return Err(EvalError::CustodyUnavailable(
            "eval fenced control object is still present".to_owned(),
        ));
    }
    Ok(())
}

/// `persist_role_intent`: sync API create intent before attempting a role
/// Pod effect.
async fn persist_role_intent(
    clients: &Clients,
    materialized: &NativeEvalMaterialization,
    may_create: bool,
    observed_uid: Option<&str>,
) -> Result<ApiIdentity, EvalError> {
    let pod = &materialized.role_pod;
    let pod_bytes =
        serde_json::to_vec(pod).map_err(|error| EvalError::Unexpected(error.to_string()))?;
    if hex(&Sha256::digest(&pod_bytes)) != materialized.role_intent_sha256 {
        return Err(EvalError::CustodyConflict(
            "eval role create intent digest differs".to_owned(),
        ));
    }
    let metadata = custody_object(pod.get("metadata"))?;
    let body = json!({
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {
            "name": format!("{}-intent", custody_text(metadata.get("name"))?),
            "namespace": custody_text(metadata.get("namespace"))?,
            "annotations": custody_object(metadata.get("annotations"))?,
            "finalizers": [INTENT_FINALIZER],
        },
        "immutable": true,
        "data": {
            "intent.json": String::from_utf8(pod_bytes)
                .map_err(|error| EvalError::Unexpected(error.to_string()))?,
            "intentSha256": materialized.role_intent_sha256,
        }
    });
    immutable_config_map(clients, &body, may_create, observed_uid).await
}

/// `create_role_pod`: create once or observe a dispatched intent; never
/// replace a known UID.
async fn create_role_pod(
    clients: &Clients,
    materialized: &NativeEvalMaterialization,
    intent: &ApiIdentity,
    observed_uid: Option<&str>,
) -> Result<ApiIdentity, EvalError> {
    let expected = &materialized.role_pod;
    let metadata = custody_object(expected.get("metadata"))?;
    let name = custody_text(metadata.get("name"))?;
    let namespace = custody_text(metadata.get("namespace"))?;
    if intent.name != format!("{name}-intent")
        || intent.namespace != namespace
        || intent.uid.is_empty()
    {
        return Err(EvalError::CustodyConflict(
            "eval role has no matching persisted create intent".to_owned(),
        ));
    }
    // Re-read the immutable intent by UID before the Pod effect. A caller-held
    // name alone or a replaced receipt cannot stand in for this custody record.
    let maps = clients.config_maps(&namespace);
    let live_intent = read_object(&maps, &intent.name)
        .await
        .map_err(|error| custody_api_failure(error, "eval role create intent is unavailable"))?;
    if identity_of(&live_intent)? != *intent
        || live_intent.get("immutable") != Some(&Value::Bool(true))
    {
        return Err(EvalError::CustodyConflict(
            "eval role create intent identity changed".to_owned(),
        ));
    }
    let expected_bytes =
        serde_json::to_vec(expected).map_err(|error| EvalError::Unexpected(error.to_string()))?;
    let data = custody_object(live_intent.get("data"))?;
    if data
        .get("intent.json")
        .and_then(Value::as_str)
        .map(str::as_bytes)
        != Some(expected_bytes.as_slice())
        || data.get("intentSha256").and_then(Value::as_str)
            != Some(materialized.role_intent_sha256.as_str())
    {
        return Err(EvalError::CustodyConflict(
            "eval role create intent content differs".to_owned(),
        ));
    }
    let intent_metadata = custody_object(live_intent.get("metadata"))?;
    let annotations = custody_object(intent_metadata.get("annotations"))?;
    let is_dispatched = annotations
        .get(DISPATCHED_ANNOTATION)
        .and_then(Value::as_str)
        == Some("true");
    let may_create = if observed_uid.is_none() && !is_dispatched {
        let resource_version = custody_text(intent_metadata.get("resourceVersion"))?;
        let reserved = merge_patch(
            &maps,
            &intent.name,
            json!({
                "metadata": {
                    "uid": intent.uid,
                    "resourceVersion": resource_version,
                    "annotations": {DISPATCHED_ANNOTATION: "true"},
                }
            }),
        )
        .await
        .map_err(|error| {
            custody_api_failure(error, "eval role dispatch reservation is unavailable")
        })?;
        let reserved_annotations = custody_object(
            reserved
                .get("metadata")
                .and_then(|metadata| metadata.get("annotations")),
        )?;
        if identity_of(&reserved)? != *intent
            || reserved_annotations
                .get(DISPATCHED_ANNOTATION)
                .and_then(Value::as_str)
                != Some("true")
        {
            return Err(EvalError::CustodyConflict(
                "eval role dispatch reservation was not confirmed".to_owned(),
            ));
        }
        // Only the acknowledged CAS winner may issue this epoch's single POST.
        // A timeout after reservation but before POST remains ambiguous; a
        // later reconcile may observe a Pod, but cannot manufacture a
        // replacement.
        true
    } else {
        false
    };
    let pods = clients.pods(&namespace);
    let observed = match if may_create {
        create_object(&pods, expected).await
    } else {
        read_object(&pods, &name).await
    } {
        Ok(value) => value,
        Err(error) => {
            if let kube::Error::Api(status) = &error {
                if status.code == 404 && !may_create {
                    // A retained UID or dispatch marker means this epoch may
                    // already have acted. Absence or Lease expiry cannot
                    // authorize replacement.
                    return Err(EvalError::CustodyConflict(
                        "previous eval role is absent; custody remains".to_owned(),
                    ));
                }
                if status.code == 409 && may_create {
                    // This call just reserved the only dispatch. An occupied
                    // Pod name predating it has no provenance through this
                    // intent protocol.
                    return Err(EvalError::CustodyConflict(
                        "eval role name was occupied before dispatch".to_owned(),
                    ));
                }
            }
            return Err(custody_api_failure(
                error,
                "eval role creation or observation is unavailable",
            ));
        }
    };
    let identity = identity_of(&observed)?;
    if identity.name != name
        || identity.namespace != namespace
        || observed_uid.is_some_and(|uid| identity.uid != uid)
        || !contains(expected, &observed, &mut Vec::new())
    {
        return Err(EvalError::CustodyConflict(
            "eval role identity or immutable create intent differs".to_owned(),
        ));
    }
    Ok(identity)
}

/// `release_role_pod_finalizer`: remove the operator's role-Pod finalizer
/// after termination was recorded. UID/version-preconditioned; a replaced or
/// already-released Pod is a conflict on the next reconcile, never a silent
/// pass.
async fn release_role_pod_finalizer(
    clients: &Clients,
    identity: &ApiIdentity,
) -> Result<(), EvalError> {
    let pods = clients.pods(&identity.namespace);
    let observed = read_object(&pods, &identity.name).await.map_err(|error| {
        custody_api_failure(error, "eval role finalizer observation is unavailable")
    })?;
    let current = identity_of(&observed)?;
    let metadata = custody_object(observed.get("metadata"))?;
    let finalizers = metadata.get("finalizers");
    if current != *identity {
        return Err(EvalError::CustodyConflict(
            "eval role Pod identity changed before release".to_owned(),
        ));
    }
    let Some(Value::Array(finalizers)) = finalizers else {
        return Err(EvalError::CustodyConflict(
            "eval role Pod finalizer custody differs".to_owned(),
        ));
    };
    if !finalizers
        .iter()
        .any(|value| value.as_str() == Some(ROLE_POD_FINALIZER))
    {
        return Err(EvalError::CustodyConflict(
            "eval role Pod finalizer custody differs".to_owned(),
        ));
    }
    let remaining: Vec<Value> = finalizers
        .iter()
        .filter(|value| value.as_str() != Some(ROLE_POD_FINALIZER))
        .cloned()
        .collect();
    let patched = merge_patch(
        &pods,
        &identity.name,
        json!({
            "metadata": {
                "uid": identity.uid,
                "resourceVersion": custody_text(metadata.get("resourceVersion"))?,
                "finalizers": remaining,
            }
        }),
    )
    .await
    .map_err(|error| custody_api_failure(error, "eval role finalizer release is unavailable"))?;
    let patched_metadata = custody_object(patched.get("metadata"))?;
    let still_present = match patched_metadata.get("finalizers") {
        None | Some(Value::Null) => false,
        Some(Value::Array(list)) => list
            .iter()
            .any(|value| value.as_str() == Some(ROLE_POD_FINALIZER)),
        Some(_) => false,
    };
    if identity_of(&patched)? != *identity || still_present {
        return Err(EvalError::CustodyConflict(
            "eval role finalizer release was not acknowledged".to_owned(),
        ));
    }
    Ok(())
}

/// `retire_terminal_control_object`: retire exact control custody after
/// qualified terminal release. Receipt-qualified absence retires this control
/// object only, never task termination.
async fn retire_terminal_control_object(
    clients: &Clients,
    identity: &ApiIdentity,
    kind: &str,
) -> Result<(), EvalError> {
    // `workloadAnchor` and `intent` retire through the fenced path's exact
    // object protocol (their finalizers are the operator's own).
    if matches!(kind, "workloadAnchor" | "intent") {
        return retire_exact_control_object(clients, identity, FencedKind::parse(kind)?).await;
    }
    let (api, label) = match kind {
        "lease" => (clients.leases(&identity.namespace), "Lease"),
        "progress" => (clients.config_maps(&identity.namespace), "progress"),
        _ => {
            return Err(EvalError::CustodyRejected(
                "eval terminal control kind is invalid".to_owned(),
            ));
        }
    };
    let observed = match read_object(&api, &identity.name).await {
        Ok(value) => value,
        Err(kube::Error::Api(status)) if status.code == 404 => return Ok(()),
        Err(error) => {
            return Err(custody_api_failure(
                error,
                match label {
                    "Lease" => "eval terminal Lease observation is unavailable",
                    _ => "eval terminal progress observation is unavailable",
                },
            ));
        }
    };
    if identity_of(&observed)? != *identity {
        return Err(EvalError::CustodyConflict(format!(
            "eval terminal {label} identity differs"
        )));
    }
    let metadata = custody_object(observed.get("metadata"))?;
    if deletion_timestamp_of(&observed).is_some() {
        return Err(EvalError::CustodyUnavailable(format!(
            "eval terminal {label} is still deleting"
        )));
    }
    let version = custody_text(metadata.get("resourceVersion"))?;
    let outcome = async {
        delete_object(&api, identity, &version).await?;
        read_object(&api, &identity.name).await
    }
    .await;
    let remaining = match outcome {
        Ok(value) => value,
        Err(kube::Error::Api(status)) if status.code == 404 => return Ok(()),
        Err(error) => {
            return Err(custody_api_failure(
                error,
                match label {
                    "Lease" => "eval terminal Lease retirement is unavailable",
                    _ => "eval terminal progress retirement is unavailable",
                },
            ));
        }
    };
    if identity_of(&remaining)? != *identity {
        return Err(EvalError::CustodyConflict(format!(
            "eval terminal {label} was replaced during retirement"
        )));
    }
    Err(EvalError::CustodyUnavailable(format!(
        "eval terminal {label} retirement is not yet confirmed"
    )))
}

// ---------------------------------------------------------------------------
// Allocation
// ---------------------------------------------------------------------------

/// `eval_allocation._MAX_DOCUMENT_BYTES`.
const MAX_DOCUMENT_BYTES: usize = 1024 * 1024;
/// The claim document's schema (`eval_allocation._CLAIM_SCHEMA`).
const CLAIM_SCHEMA: &str = "aiperf.eval.allocation-claim/1";
/// The claim-admission record's schema.
const CLAIM_ADMISSION_SCHEMA: &str = "aiperf.eval.claim-admission/1";
/// The admitted allocation binding's schema (`eval_status._BINDING_SCHEMA`).
const BINDING_SCHEMA: &str = "aiperf.eval.admission-status/1";
/// The no-execution receipt's schema (`eval_status._NO_EXECUTION_SCHEMA`).
const NO_EXECUTION_SCHEMA: &str = "aiperf.eval.no-execution-receipt/1";

/// `EvalAllocation`: acknowledged ownership, not CR status persistence or
/// permission to dispatch.
#[derive(Clone, Debug)]
struct EvalAllocation {
    claim: ApiIdentity,
    writer_epoch: u64,
    materialized: NativeEvalMaterialization,
}

/// `EvalClaimReservation`: one exact old-version claim CAS; retries never
/// acquire under a new version.
#[derive(Clone, Debug, PartialEq, Eq)]
struct EvalClaimReservation {
    eval_uid: String,
    spec_sha256: String,
    slot_sha256: String,
    claim: ApiIdentity,
    resource_version: String,
    writer_epoch: u64,
}

impl EvalClaimReservation {
    /// `status_value`: portable identity only; never a source or
    /// credential-bearing document.
    fn status_value(&self) -> Value {
        json!({
            "evalUid": self.eval_uid,
            "specSha256": self.spec_sha256,
            "slotSha256": self.slot_sha256,
            "claim": self.claim.status_value(),
            "resourceVersion": self.resource_version,
            "writerEpoch": self.writer_epoch,
        })
    }

    /// `from_status`: decode the complete immutable reservation before using
    /// its authority. The key set is exact, the epoch is `1..=2^64-1`, and
    /// both digests are 64 lowercase hex characters. Non-object/non-string
    /// inputs raise the allocation module's `_object`/`_text` class
    /// (`EvalCustodyRejected`); shape, epoch and digest mismatches are
    /// conflicts.
    fn from_status(value: &Value) -> Result<Self, EvalError> {
        let record = allocation_object(Some(value))?;
        let exact: BTreeSet<&str> = [
            "evalUid",
            "specSha256",
            "slotSha256",
            "claim",
            "resourceVersion",
            "writerEpoch",
        ]
        .into_iter()
        .collect();
        let identity = allocation_object(record.get("claim"))?;
        if record.keys().map(String::as_str).collect::<BTreeSet<_>>() != exact
            || identity.keys().map(String::as_str).collect::<BTreeSet<_>>()
                != ["name", "namespace", "uid"].into_iter().collect()
        {
            return Err(EvalError::CustodyConflict(
                "eval claim reservation shape differs".to_owned(),
            ));
        }
        let Some(epoch) = record
            .get("writerEpoch")
            .and_then(Value::as_u64)
            .filter(|epoch| *epoch >= 1)
        else {
            return Err(EvalError::CustodyConflict(
                "eval claim reservation epoch differs".to_owned(),
            ));
        };
        let spec_sha256 = allocation_text(record.get("specSha256"))?;
        let slot_sha256 = allocation_text(record.get("slotSha256"))?;
        for digest in [&spec_sha256, &slot_sha256] {
            if digest.len() != 64
                || !digest
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
            {
                return Err(EvalError::CustodyConflict(
                    "eval claim reservation digest differs".to_owned(),
                ));
            }
        }
        Ok(Self {
            eval_uid: allocation_text(record.get("evalUid"))?,
            spec_sha256,
            slot_sha256,
            claim: ApiIdentity {
                name: allocation_text(identity.get("name"))?,
                namespace: allocation_text(identity.get("namespace"))?,
                uid: allocation_text(identity.get("uid"))?,
            },
            resource_version: allocation_text(record.get("resourceVersion"))?,
            writer_epoch: epoch,
        })
    }

    /// `matches_candidate`: a later GET may change only the observed version,
    /// never the operation.
    fn matches_candidate(&self, candidate: &Self) -> bool {
        self.eval_uid == candidate.eval_uid
            && self.spec_sha256 == candidate.spec_sha256
            && self.slot_sha256 == candidate.slot_sha256
            && self.claim == candidate.claim
            && self.writer_epoch == candidate.writer_epoch
    }
}

/// The writer epoch of a claim returned by [`decode_claim`]. The strict
/// decoder already requires it, so a missing epoch is a custody conflict
/// rather than a reachable state.
fn claim_writer_epoch(claim: &Map<String, Value>) -> Result<u64, EvalError> {
    claim
        .get("writerEpoch")
        .and_then(Value::as_u64)
        .ok_or_else(|| EvalError::CustodyConflict("eval claim writer epoch is missing".to_owned()))
}

/// `_claim`: the strict claim decoder. Runs in every caller before any use.
fn decode_claim(body: &Value, digest: &str) -> Result<Map<String, Value>, EvalError> {
    if body.get("immutable") == Some(&Value::Bool(true)) {
        return Err(EvalError::CustodyConflict(
            "eval allocation claim is immutable".to_owned(),
        ));
    }
    let claim = allocation_document(body, "claim.json")?;
    let epoch = claim.get("writerEpoch").and_then(Value::as_u64);
    let owner = claim.get("ownerUid");
    let valid = claim.keys().map(String::as_str).collect::<BTreeSet<_>>()
        == ["schema", "slotSha256", "ownerUid", "writerEpoch"]
            .into_iter()
            .collect()
        && claim.get("schema").and_then(Value::as_str) == Some(CLAIM_SCHEMA)
        && claim.get("slotSha256").and_then(Value::as_str) == Some(digest)
        && epoch.is_some()
        && match owner {
            None | Some(Value::Null) => true,
            Some(Value::String(owner)) => !owner.is_empty() && epoch != Some(0),
            Some(_) => false,
        };
    if !valid {
        return Err(EvalError::CustodyConflict(
            "eval allocation claim binding differs".to_owned(),
        ));
    }
    Ok(claim)
}

/// `_live_metadata`: bind the exact live identity (name, namespace when
/// scoped, no deletion) and require a UID.
fn live_metadata<'a>(
    body: &'a Value,
    name: &str,
    namespace: Option<&str>,
) -> Result<&'a Map<String, Value>, EvalError> {
    let metadata = body
        .get("metadata")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            EvalError::CustodyRejected("eval allocation document requires an object".to_owned())
        })?;
    if metadata.get("name").and_then(Value::as_str) != Some(name)
        || namespace.is_some_and(|ns| metadata.get("namespace").and_then(Value::as_str) != Some(ns))
        || deletion_timestamp_of(body).is_some()
    {
        return Err(EvalError::CustodyConflict(
            "eval allocation live identity differs or is deleting".to_owned(),
        ));
    }
    allocation_text(metadata.get("uid"))?;
    Ok(metadata)
}

/// `_document`: a bounded, strictly parsed JSON document from a ConfigMap
/// data key.
fn allocation_document(body: &Value, key: &str) -> Result<Map<String, Value>, EvalError> {
    let data = allocation_object(body.get("data"))?;
    let raw = allocation_text(data.get(key))?;
    if raw.len() > MAX_DOCUMENT_BYTES {
        return Err(EvalError::CustodyRejected(
            "eval allocation document exceeds its bound".to_owned(),
        ));
    }
    match serde_json::from_str::<Value>(&raw) {
        Ok(Value::Object(document)) => Ok(document),
        _ => Err(EvalError::CustodyRejected(
            "eval allocation document is invalid".to_owned(),
        )),
    }
}

/// `_verify_live_slot`: confirm the live namespace/PVC UIDs and the Bound
/// phase before any claim effect.
async fn verify_live_slot(clients: &Clients, slot: &Map<String, Value>) -> Result<(), EvalError> {
    for key in ["controlNamespace", "workloadNamespace"] {
        let expected = allocation_object(slot.get(key))?;
        let name = allocation_text(expected.get("name"))?;
        let live = read_object(&clients.namespaces(), &name)
            .await
            .map_err(allocation_api_failure)?;
        let metadata = live_metadata(&live, &name, None)?;
        if metadata.get("uid") != expected.get("uid") {
            return Err(EvalError::CustodyConflict(
                "eval allocation namespace UID differs".to_owned(),
            ));
        }
    }
    let control = allocation_text(allocation_object(slot.get("controlNamespace"))?.get("name"))?;
    let expected = allocation_object(slot.get("pvc"))?;
    let name = allocation_text(expected.get("name"))?;
    let live = read_object(&clients.pvcs(&control), &name)
        .await
        .map_err(allocation_api_failure)?;
    let metadata = live_metadata(&live, &name, Some(&control))?;
    if metadata.get("uid") != expected.get("uid") {
        return Err(EvalError::CustodyConflict(
            "eval allocation PVC UID differs".to_owned(),
        ));
    }
    if live
        .get("status")
        .and_then(|status| status.get("phase"))
        .and_then(Value::as_str)
        != Some("Bound")
    {
        return Err(EvalError::CustodyUnavailable(
            "eval allocation PVC is not Bound".to_owned(),
        ));
    }
    Ok(())
}

/// `_AdmittedClaim`: registry-authorized slot descriptor and live claim
/// observation.
struct AdmittedClaim {
    owner: String,
    control: String,
    digest: String,
    slot: Map<String, Value>,
    claim_name: String,
    claim_identity: ApiIdentity,
    claim_body: Value,
}

/// `_admitted_claim`: authorize the registry tuple and observe the exact
/// descriptor and claim.
async fn admitted_claim(
    clients: &Clients,
    body: &Value,
    profiles: &[crate::operator::config::EvalSlotAdmission],
) -> Result<AdmittedClaim, EvalError> {
    let metadata = allocation_object(body.get("metadata"))?;
    let spec = allocation_object(body.get("spec"))?;
    let reference = allocation_object(allocation_object(spec.get("runtime"))?.get("slot"))?;
    let descriptor = allocation_object(reference.get("object"))?;
    let control = allocation_text(reference.get("namespace"))?;
    let slot_name = allocation_text(descriptor.get("name"))?;
    admit_slot(
        profiles,
        &control,
        &slot_name,
        &allocation_text(metadata.get("namespace"))?,
    )?;
    let owner = allocation_text(metadata.get("uid"))?;
    let digest = allocation_text(reference.get("sha256"))?;
    if digest.len() != 64
        || !digest
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
    {
        return Err(EvalError::CustodyRejected(
            "eval allocation digest is invalid".to_owned(),
        ));
    }
    let claim_name = format!("ae-{}-claim", &digest[..32]);
    let maps = clients.config_maps(&control);
    let live = read_object(&maps, &slot_name)
        .await
        .map_err(allocation_api_failure)?;
    let slot_metadata = live_metadata(&live, &slot_name, Some(&control))?;
    if slot_metadata.get("uid") != descriptor.get("uid")
        || live.get("immutable") != Some(&Value::Bool(true))
    {
        return Err(EvalError::CustodyConflict(
            "eval allocation descriptor UID or immutability differs".to_owned(),
        ));
    }
    let slot = allocation_document(&live, "slot.json")?;
    let current = read_object(&maps, &claim_name)
        .await
        .map_err(allocation_api_failure)?;
    let claim_metadata = live_metadata(&current, &claim_name, Some(&control))?;
    // The strict claim decoder runs in every caller before any use; it runs
    // here as well so a malformed claim is rejected at admission.
    decode_claim(&current, &digest)?;
    // Built before the literal: `claim_name` and `control` move into it.
    let claim_identity = ApiIdentity {
        name: claim_name.clone(),
        namespace: control.clone(),
        uid: allocation_text(claim_metadata.get("uid"))?,
    };
    Ok(AdmittedClaim {
        owner,
        control,
        digest,
        slot,
        claim_name,
        claim_identity,
        claim_body: current,
    })
}

/// `admit_slot`: authorize before descriptor lookup, claim CAS, or any
/// resource creation.
fn admit_slot(
    profiles: &[crate::operator::config::EvalSlotAdmission],
    control_namespace: &str,
    slot_name: &str,
    submission_namespace: &str,
) -> Result<(), EvalError> {
    let matches: Vec<_> = profiles
        .iter()
        .filter(|profile| {
            profile.control_namespace == control_namespace && profile.name == slot_name
        })
        .collect();
    if matches.len() != 1
        || !matches[0]
            .submission_namespaces
            .iter()
            .any(|namespace| namespace == submission_namespace)
    {
        return Err(EvalError::SlotDenied(
            "eval allocation is not authorized for this submission".to_owned(),
        ));
    }
    Ok(())
}

/// `_cas_claim`: resourceVersion-CAS the claim and require exact acknowledged
/// read-back.
async fn cas_claim(
    clients: &Clients,
    admitted: &AdmittedClaim,
    desired: &Map<String, Value>,
    resource_version: Option<&str>,
) -> Result<(), EvalError> {
    let version = match resource_version {
        Some(version) => version.to_owned(),
        None => allocation_text(
            allocation_object(admitted.claim_body.get("metadata"))?.get("resourceVersion"),
        )?,
    };
    let desired_bytes = serde_json::to_string(&Value::Object(desired.clone()))
        .map_err(|error| EvalError::Unexpected(error.to_string()))?;
    let acknowledged = merge_patch(
        &clients.config_maps(&admitted.control),
        &admitted.claim_name,
        json!({
            "metadata": {
                "uid": admitted.claim_identity.uid,
                "resourceVersion": version,
            },
            "data": {"claim.json": desired_bytes},
        }),
    )
    .await
    .map_err(allocation_api_failure)?;
    let confirmed = live_metadata(&acknowledged, &admitted.claim_name, Some(&admitted.control))?;
    if confirmed.get("uid").and_then(Value::as_str) != Some(admitted.claim_identity.uid.as_str())
        || decode_claim(&acknowledged, &admitted.digest)? != *desired
    {
        return Err(EvalError::CustodyConflict(
            "eval allocation CAS was not confirmed".to_owned(),
        ));
    }
    Ok(())
}

/// `claim_admission_record`: decode the single claim-admission authority,
/// including its immutable grant.
fn claim_admission_record(
    status: &Map<String, Value>,
    eval_uid: &str,
) -> Result<(Map<String, Value>, Option<EvalClaimReservation>), EvalError> {
    let record = allocation_object(status.get("claimAdmission"))?;
    let allowed: BTreeSet<&str> = ["schema", "evalUid", "closed", "reservation", "settlement"]
        .into_iter()
        .collect();
    if !record
        .keys()
        .map(String::as_str)
        .all(|key| allowed.contains(key))
        || record.get("schema").and_then(Value::as_str) != Some(CLAIM_ADMISSION_SCHEMA)
        || record.get("evalUid").and_then(Value::as_str) != Some(eval_uid)
        || !matches!(record.get("closed"), Some(Value::Bool(_)))
    {
        return Err(EvalError::CustodyConflict(
            "eval claim admission binding differs".to_owned(),
        ));
    }
    let reservation = match record.get("reservation") {
        Some(value) => Some(EvalClaimReservation::from_status(value)?),
        None => None,
    };
    if let Some(reservation) = &reservation
        && reservation.eval_uid != eval_uid
    {
        return Err(EvalError::CustodyConflict(
            "eval claim reservation owner differs".to_owned(),
        ));
    }
    Ok((record, reservation))
}

/// `prepare_eval_allocation`: authorize, natively validate, verify live UIDs,
/// then claim one prebound object. Only fresh controller admission is
/// composed here; an existing same-owner claim is observed, never advanced.
async fn prepare_eval_allocation(
    ctx: &HandlerContext,
    clients: &Clients,
    body: &Value,
    admission: &EvalAdmissionStatus,
) -> Result<EvalAllocation, EvalError> {
    // `_object(body.get("metadata"))`: validates the shape; the identity reads
    // below go through `deletion_timestamp_of`/`admitted_claim`.
    allocation_object(body.get("metadata"))?;
    let spec = allocation_object(body.get("spec"))?;
    if deletion_timestamp_of(body).is_some() || is_true(spec.get("cancel")) {
        return Err(EvalError::CustodyRejected(
            "eval allocation does not start a cancelled or deleting run".to_owned(),
        ));
    }
    // Resume/recovery is unsupported: any nonzero `spec.resumeEpoch` is
    // refused. Python compares `spec.get("resumeEpoch", 0) != 0`: absent,
    // integer zero, `0.0` and `false` all compare equal to zero and pass; a
    // present null or anything else is refused.
    match spec.get("resumeEpoch") {
        None => {}
        Some(Value::Bool(false)) => {}
        Some(value) if value.as_f64() == Some(0.0) => {}
        Some(_) => {
            return Err(EvalError::CustodyRejected(
                "eval resume is unsupported; create a new AIPerfEval".to_owned(),
            ));
        }
    }
    let admitted = admitted_claim(clients, body, &ctx.config().eval.slot_registry).await?;
    let claim = decode_claim(&admitted.claim_body, &admitted.digest)?;
    let current_owner = claim.get("ownerUid").and_then(Value::as_str);
    if current_owner.is_some_and(|owner| owner != admitted.owner) {
        return Err(EvalError::SlotOccupied(
            "eval allocation is occupied; custody remains".to_owned(),
        ));
    }
    let mut epoch = claim_writer_epoch(&claim)?;
    if current_owner.is_none() {
        if epoch == u64::MAX {
            return Err(EvalError::CustodyConflict(
                "eval allocation writer epoch is exhausted".to_owned(),
            ));
        }
        epoch += 1;
    }
    let materialized =
        materialize_admitted_eval(ctx, body, &admitted.slot, epoch, "controller").await?;
    verify_live_slot(clients, &admitted.slot).await?;
    let candidate = EvalClaimReservation {
        eval_uid: admitted.owner.clone(),
        spec_sha256: allocation_text(materialized.bootstrap.get("specSha256"))?,
        slot_sha256: admitted.digest.clone(),
        claim: admitted.claim_identity.clone(),
        resource_version: allocation_text(
            allocation_object(admitted.claim_body.get("metadata"))?.get("resourceVersion"),
        )?,
        writer_epoch: epoch,
    };
    let (reservation, granted) = admission
        .reserve_claim(&candidate, current_owner.is_none())
        .await?;
    if !reservation.matches_candidate(&candidate) {
        return Err(EvalError::CustodyConflict(
            "eval retained claim reservation differs".to_owned(),
        ));
    }
    if granted {
        if current_owner.is_some() {
            return Err(EvalError::CustodyConflict(
                "eval claim acquisition was not free".to_owned(),
            ));
        }
        let mut desired = claim.clone();
        desired.insert("ownerUid".to_owned(), Value::String(admitted.owner.clone()));
        desired.insert("writerEpoch".to_owned(), json!(epoch));
        cas_claim(
            clients,
            &admitted,
            &desired,
            Some(&reservation.resource_version),
        )
        .await?;
    } else if current_owner != Some(admitted.owner.as_str())
        || claim.get("writerEpoch").and_then(Value::as_u64) != Some(reservation.writer_epoch)
    {
        return Err(EvalError::ClaimUnresolved(
            "eval reserved claim acquisition remains unresolved".to_owned(),
        ));
    }
    Ok(EvalAllocation {
        claim: admitted.claim_identity.clone(),
        writer_epoch: epoch,
        materialized,
    })
}

/// `settle_unallocated_claim`: invalidate the one reserved old-RV CAS after
/// acknowledged admission closure.
async fn settle_unallocated_claim(
    ctx: &HandlerContext,
    clients: &Clients,
    body: &Value,
) -> Result<Value, EvalError> {
    let status = allocation_object(body.get("status"))?;
    let uid = allocation_text(allocation_object(body.get("metadata"))?.get("uid"))?;
    let (record, reservation) = claim_admission_record(&status, &uid)?;
    if !is_true(record.get("closed")) || status.contains_key("allocation") {
        return Err(EvalError::CustodyConflict(
            "eval claim admission is not closed and unallocated".to_owned(),
        ));
    }
    let Some(reservation) = reservation else {
        // Closure and the absent immutable reservation prove no acquisition
        // was authorized. Rejected or missing slot descriptors need no
        // cluster reads.
        return Ok(json!({"disposition": "never-reserved"}));
    };
    let admitted = admitted_claim(clients, body, &ctx.config().eval.slot_registry).await?;
    let claim = decode_claim(&admitted.claim_body, &admitted.digest)?;
    if reservation.claim != admitted.claim_identity || reservation.slot_sha256 != admitted.digest {
        return Err(EvalError::CustodyConflict(
            "eval reserved claim identity changed".to_owned(),
        ));
    }
    let version = allocation_text(
        allocation_object(admitted.claim_body.get("metadata"))?.get("resourceVersion"),
    )?;
    let claim_epoch = claim_writer_epoch(&claim)?;
    if claim_epoch < reservation.writer_epoch.saturating_sub(1) {
        return Err(EvalError::CustodyConflict(
            "eval reserved claim epoch regressed".to_owned(),
        ));
    }
    if version == reservation.resource_version {
        if claim.get("ownerUid").is_some_and(|owner| !owner.is_null())
            || claim_epoch != reservation.writer_epoch - 1
        {
            return Err(EvalError::CustodyConflict(
                "eval reserved claim old version differs".to_owned(),
            ));
        }
        // A no-op write is not a fence: consume the intended epoch so the
        // delayed acquisition under this old version cannot still succeed.
        let mut desired = claim.clone();
        desired.insert("writerEpoch".to_owned(), json!(reservation.writer_epoch));
        cas_claim(
            clients,
            &admitted,
            &desired,
            Some(&reservation.resource_version),
        )
        .await?;
        return Box::pin(settle_unallocated_claim(ctx, clients, body)).await;
    }
    let mut disposition = "invalidated";
    if claim.get("ownerUid").and_then(Value::as_str) == Some(admitted.owner.as_str()) {
        if claim_epoch != reservation.writer_epoch {
            return Err(EvalError::CustodyConflict(
                "eval reserved owned epoch differs".to_owned(),
            ));
        }
        disposition = "owned";
    }
    Ok(json!({
        "disposition": disposition,
        "resourceVersion": version,
        "writerEpoch": claim_epoch,
    }))
}

/// `release_unallocated_claim`: handoff only after the closed reservation's
/// no-execution seal was ACKed.
async fn release_unallocated_claim(
    ctx: &HandlerContext,
    clients: &Clients,
    body: &Value,
) -> Result<(), EvalError> {
    let status = allocation_object(body.get("status"))?;
    let uid = allocation_text(allocation_object(body.get("metadata"))?.get("uid"))?;
    let (record, reservation) = claim_admission_record(&status, &uid)?;
    let receipt = status.get("noExecutionReceipt").and_then(Value::as_object);
    let Some(receipt) = receipt else {
        return Err(EvalError::CustodyConflict(
            "eval reserved claim release lacks acknowledged seal".to_owned(),
        ));
    };
    let sealed = is_true(record.get("closed"))
        && !status.contains_key("allocation")
        && record.contains_key("settlement")
        && is_true(status.get("resourcesReleased"))
        && receipt.get("schema").and_then(Value::as_str) == Some(NO_EXECUTION_SCHEMA)
        && receipt.get("evalUid").and_then(Value::as_str)
            == record.get("evalUid").and_then(Value::as_str)
        && is_true(receipt.get("noExecution"))
        // Python `!= 0` / `!= epoch`: bool and integral floats coerce.
        && json_is_zero(receipt.get("unresolvedResources"))
        && !json_ne_int(
            receipt.get("writerEpoch"),
            reservation
                .as_ref()
                .map_or(0, |reservation| reservation.writer_epoch),
        )
        && reservation.as_ref().is_none_or(|reservation| {
            receipt.get("specSha256").and_then(Value::as_str)
                == Some(reservation.spec_sha256.as_str())
        });
    if !sealed {
        return Err(EvalError::CustodyConflict(
            "eval reserved claim release lacks acknowledged seal".to_owned(),
        ));
    }
    let Some(reservation) = reservation else {
        return Ok(());
    };
    let admitted = admitted_claim(clients, body, &ctx.config().eval.slot_registry).await?;
    if admitted.claim_identity != reservation.claim || admitted.digest != reservation.slot_sha256 {
        return Err(EvalError::CustodyConflict(
            "eval reserved claim identity changed before release".to_owned(),
        ));
    }
    let claim = decode_claim(&admitted.claim_body, &admitted.digest)?;
    let claim_epoch = claim_writer_epoch(&claim)?;
    if claim_epoch < reservation.writer_epoch.saturating_sub(1) {
        return Err(EvalError::CustodyConflict(
            "eval reserved claim epoch regressed before release".to_owned(),
        ));
    }
    if claim.get("ownerUid").and_then(Value::as_str) != Some(admitted.owner.as_str()) {
        // Old CAS is settled; a later free/competing owner remains untouched.
        return Ok(());
    }
    let settlement_disposition = record
        .get("settlement")
        .and_then(Value::as_object)
        .and_then(|settlement| settlement.get("disposition"))
        .and_then(Value::as_str);
    if claim_epoch != reservation.writer_epoch || settlement_disposition != Some("owned") {
        return Err(EvalError::CustodyConflict(
            "eval reserved claim handoff binding differs".to_owned(),
        ));
    }
    let mut desired = claim.clone();
    desired.insert("ownerUid".to_owned(), Value::Null);
    cas_claim(clients, &admitted, &desired, None).await
}

/// `_bound_claim`: the admitted slot plus the live claim, bound to the
/// acknowledged allocation lineage.
async fn bound_claim(
    ctx: &HandlerContext,
    clients: &Clients,
    body: &Value,
) -> Result<(AdmittedClaim, Map<String, Value>, u64), EvalError> {
    let status = allocation_object(body.get("status"))?;
    let allocation = allocation_object(status.get("allocation"))?;
    let epoch = allocation.get("writerEpoch").and_then(Value::as_u64);
    let admitted = admitted_claim(clients, body, &ctx.config().eval.slot_registry).await?;
    let retained = allocation_object(allocation.get("claim"))?;
    let expected_claim = json!({
        "name": admitted.claim_identity.name,
        "namespace": admitted.claim_identity.namespace,
        "uid": admitted.claim_identity.uid,
    });
    let lineage_differs =
        || EvalError::CustodyConflict("eval terminal claim lineage differs".to_owned());
    let Some(epoch) = epoch.filter(|epoch| *epoch >= 1) else {
        return Err(lineage_differs());
    };
    if status.get("writerEpoch").and_then(Value::as_u64) != Some(epoch)
        || allocation.get("evalUid").and_then(Value::as_str) != Some(admitted.owner.as_str())
        || allocation.get("slotSha256").and_then(Value::as_str) != Some(admitted.digest.as_str())
        || Value::Object(retained) != expected_claim
    {
        return Err(lineage_differs());
    }
    let claim = decode_claim(&admitted.claim_body, &admitted.digest)?;
    Ok((admitted, claim, epoch))
}

/// `require_allocated_claim`: require the persistent claim owner; return its
/// admitted slot, not a Lease fence.
async fn require_allocated_claim(
    ctx: &HandlerContext,
    clients: &Clients,
    body: &Value,
) -> Result<Map<String, Value>, EvalError> {
    let (admitted, claim, epoch) = bound_claim(ctx, clients, body).await?;
    if claim.get("writerEpoch").and_then(Value::as_u64) != Some(epoch)
        || claim.get("ownerUid").and_then(Value::as_str) != Some(admitted.owner.as_str())
    {
        return Err(EvalError::CustodyConflict(
            "eval admission no longer owns its allocated claim".to_owned(),
        ));
    }
    let status = allocation_object(body.get("status"))?;
    let empty = Map::new();
    // Python `_object(status).get("controlCustody") or {}` — the oracle's
    // single falsy-tolerant custody
    // read: a present-but-falsy `controlCustody` is the empty object, while a
    // truthy non-object still fails the `_object` read below it. Every other
    // custody read keeps the strict `status_object_or_empty`.
    let custody = match status.get("controlCustody") {
        Some(Value::Object(found)) => found,
        Some(value) if value_is_truthy(value) => {
            return Err(EvalError::CustodyRejected(
                "eval allocation document requires an object".to_owned(),
            ));
        }
        _ => &empty,
    };
    // Python `lease is not None`: an explicit null skips the slot check.
    if let Some(lease) = custody.get("lease").filter(|lease| !lease.is_null()) {
        let valid = lease.as_object().is_some_and(|lease| {
            lease.get("namespace").and_then(Value::as_str) == Some(admitted.control.as_str())
                && lease.get("name").and_then(Value::as_str)
                    == admitted.slot.get("leaseName").and_then(Value::as_str)
        });
        if !valid {
            return Err(EvalError::CustodyConflict(
                "eval admission Lease differs from its allocated slot".to_owned(),
            ));
        }
    }
    Ok(admitted.slot)
}

/// `_terminal_claim`: the acknowledged-release claim lineage, plus whether a
/// later epoch proves historical handoff.
async fn terminal_claim(
    ctx: &HandlerContext,
    clients: &Clients,
    body: &Value,
) -> Result<(AdmittedClaim, Map<String, Value>, bool), EvalError> {
    let (admitted, claim, epoch) = bound_claim(ctx, clients, body).await?;
    let status = allocation_object(body.get("status"))?;
    if !is_true(status.get("resourcesReleased")) {
        return Err(EvalError::CustodyConflict(
            "eval terminal claim has no acknowledged release".to_owned(),
        ));
    }
    // Python `status.get("releaseReceipt") is not None`: an explicit null
    // selects the no-execution lineage, not the release reference.
    if let Some(release) = status.get("releaseReceipt").filter(|v| !v.is_null()) {
        if !has_reserved_auxiliary_creates(&status) {
            return Err(EvalError::CustodyConflict(
                "eval terminal auxiliary create provenance is incomplete".to_owned(),
            ));
        }
        let release = allocation_object(Some(release))?;
        if release.get("namespace").and_then(Value::as_str) != Some(admitted.control.as_str()) {
            return Err(EvalError::CustodyConflict(
                "eval terminal claim lineage differs".to_owned(),
            ));
        }
        allocation_text(release.get("name"))?;
        allocation_text(release.get("uid"))?;
    } else {
        let receipt = allocation_object(status.get("noExecutionReceipt"))?;
        let eval_uid = allocation_text(allocation_object(body.get("metadata"))?.get("uid"))?;
        let empty = Map::new();
        let custody = status_object_or_empty(&status, "controlCustody", &empty)?;
        let lineage_ok = receipt.get("schema").and_then(Value::as_str) == Some(NO_EXECUTION_SCHEMA)
            && receipt.get("evalUid").and_then(Value::as_str) == Some(eval_uid.as_str())
            && is_json_int(receipt.get("writerEpoch"))
            && receipt.get("writerEpoch").and_then(Value::as_u64) == Some(epoch)
            && receipt.get("specSha256")
                == allocation_object(status.get("allocation"))?.get("specSha256")
            && is_true(receipt.get("noExecution"))
            && is_json_int(receipt.get("unresolvedResources"))
            && receipt.get("unresolvedResources").and_then(Value::as_u64) == Some(0)
            && (has_resolved_predispatch_cut(&status, &eval_uid)?
                && (!custody.contains_key("lease")
                    || retained_admission_fence(&status, &eval_uid)?.is_some())
                || has_reserved_auxiliary_creates(&status)
                    && retained_admission_fence(&status, &eval_uid)?.is_some());
        if !lineage_ok {
            return Err(EvalError::CustodyConflict(
                "eval terminal no-execution lineage differs".to_owned(),
            ));
        }
    }
    let current_epoch = claim_writer_epoch(&claim)?;
    let owner = claim.get("ownerUid").and_then(Value::as_str);
    if current_epoch < epoch
        || current_epoch == epoch && !(owner.is_none() || owner == Some(admitted.owner.as_str()))
        || current_epoch > epoch && owner == Some(admitted.owner.as_str())
    {
        return Err(EvalError::CustodyConflict(
            "eval terminal claim epoch or owner differs".to_owned(),
        ));
    }
    // Only an unowned claim can advance. Within this exact persistent UID, a
    // later epoch proves historical handoff, not another run's cleanup.
    let handed_off = current_epoch > epoch || owner.is_none();
    Ok((admitted, claim, handed_off))
}

/// `retire_terminal_eval_anchors`: retire per-run finalized objects even
/// after the fixed slot changed owners.
async fn retire_terminal_eval_anchors(
    ctx: &HandlerContext,
    clients: &Clients,
    body: &Value,
) -> Result<(), EvalError> {
    let (admitted, _, _) = terminal_claim(ctx, clients, body).await?;
    let status = allocation_object(body.get("status"))?;
    if status.get("releaseReceipt").is_none_or(Value::is_null) {
        // The no-execution path retires these behind its admission cut.
        return Ok(());
    }
    let custody = allocation_object(status.get("controlCustody"))?;
    let workload = allocation_object(admitted.slot.get("workloadNamespace"))?;
    for (kind, namespace) in [
        ("workloadAnchor", allocation_text(workload.get("name"))?),
        ("intent", admitted.control.clone()),
    ] {
        let retained = allocation_object(custody.get(kind))?;
        let identity = ApiIdentity {
            name: allocation_text(retained.get("name"))?,
            namespace: allocation_text(retained.get("namespace"))?,
            uid: allocation_text(retained.get("uid"))?,
        };
        if identity.namespace != namespace {
            return Err(EvalError::CustodyConflict(
                "eval terminal per-run custody namespace differs".to_owned(),
            ));
        }
        retire_terminal_control_object(clients, &identity, kind).await?;
    }
    Ok(())
}

/// `release_terminal_eval_claim`: retire old Lease custody before
/// receipt-qualified, retryable slot handoff.
async fn release_terminal_eval_claim(
    ctx: &HandlerContext,
    clients: &Clients,
    body: &Value,
) -> Result<(), EvalError> {
    let (admitted, claim, handed_off) = terminal_claim(ctx, clients, body).await?;
    if handed_off {
        return Ok(());
    }
    let status = allocation_object(body.get("status"))?;
    let empty = Map::new();
    let custody = status_object_or_empty(&status, "controlCustody", &empty)?;
    let eval_uid = allocation_text(allocation_object(body.get("metadata"))?.get("uid"))?;
    let predispatch = has_resolved_predispatch_cut(&status, &eval_uid)?;
    let mut controls: Vec<(&str, ApiIdentity)> = Vec::new();
    for kind in ["lease", "progress"] {
        if !custody.contains_key(kind) && predispatch {
            // Its single POST was never authorized by the closed protocol.
            continue;
        }
        let retained = allocation_object(custody.get(kind))?;
        let identity = ApiIdentity {
            name: allocation_text(retained.get("name"))?,
            namespace: allocation_text(retained.get("namespace"))?,
            uid: allocation_text(retained.get("uid"))?,
        };
        let expected_name = admitted
            .slot
            .get(&format!("{kind}Name"))
            .and_then(Value::as_str);
        if identity.namespace != admitted.control || Some(identity.name.as_str()) != expected_name {
            return Err(EvalError::CustodyConflict(format!(
                "eval terminal {kind} custody differs from its slot"
            )));
        }
        controls.push((kind, identity));
    }
    // Another observer can finish handoff while this one holds an old Lease
    // or claim version; reclassify before touching any replacement writer.
    let attempt = async {
        for (kind, identity) in &controls {
            retire_terminal_control_object(clients, identity, kind).await?;
        }
        let mut desired = claim.clone();
        desired.insert("ownerUid".to_owned(), Value::Null);
        cas_claim(clients, &admitted, &desired, None).await
    }
    .await;
    match attempt {
        Ok(()) => Ok(()),
        Err(error @ EvalError::CustodyRejected(_)) => Err(error),
        Err(error) => {
            let (_, _, handed_off) = terminal_claim(ctx, clients, body).await?;
            if handed_off { Ok(()) } else { Err(error) }
        }
    }
}

// ---------------------------------------------------------------------------
// Native materializer and receipt validator bridges
// ---------------------------------------------------------------------------

/// `eval_materializer._MAX_BYTES`.
const MAX_MATERIALIZATION_BYTES: usize = 4 * 1024 * 1024;
/// `eval_receipts._MAX_RECEIPT_BYTES`.
const MAX_RECEIPT_BYTES: usize = 256 * 1024;
/// `eval_receipts._MAX_RESPONSE_BYTES`.
const MAX_RESPONSE_BYTES: usize = 1024 * 1024;
/// The role-materialization response schema.
const MATERIALIZATION_SCHEMA: &str = "aiperf.eval.role-materialization/1";
/// The admission-digest response schema.
const ADMISSION_SCHEMA: &str = "aiperf.eval.admission-digest/1";
/// The receipt-discovery identity label (`eval_receipts.IDENTITY_LABEL`).
const IDENTITY_LABEL: &str = "aiperf.nvidia.com/eval-identity";
/// The receipt-discovery kind label (`eval_receipts.RECEIPT_KIND_LABEL`).
const RECEIPT_KIND_LABEL: &str = "aiperf.nvidia.com/eval-receipt";
/// `RECEIPT_KINDS`.
const RECEIPT_KINDS: [&str; 2] = ["result", "release"];

/// `NativeEvalMaterialization`: native-owned semantic bootstrap and exact
/// initial-controller manifests.
#[derive(Clone, Debug)]
struct NativeEvalMaterialization {
    bootstrap: Value,
    bootstrap_config_map: Value,
    role_pod: Value,
    lease: Value,
    workload_anchor: Value,
    /// Verified against the bootstrap bytes at parse time; the custody layer
    /// never re-reads it (Python's dataclass carries it the same way).
    #[allow(dead_code)]
    bootstrap_sha256: String,
    role_intent_sha256: String,
}

/// A 64-lowercase-hex digest from a native response (the materializer's
/// `_digest`).
fn materialization_digest(value: Option<&Value>) -> Result<String, EvalError> {
    match value {
        Some(Value::String(text))
            if text.len() == 64
                && text
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()) =>
        {
            Ok(text.clone())
        }
        _ => Err(EvalError::MaterializationProtocol(
            "native eval response digest is invalid".to_owned(),
        )),
    }
}

/// The materializer's `_object`.
fn materialization_object(value: Option<&Value>) -> Result<Map<String, Value>, EvalError> {
    match value {
        Some(Value::Object(object)) => Ok(object.clone()),
        _ => Err(EvalError::MaterializationProtocol(
            "native eval response requires objects".to_owned(),
        )),
    }
}

/// The receipt validator's `_object`.
fn receipt_object(value: Option<&Value>) -> Result<Map<String, Value>, EvalError> {
    match value {
        Some(Value::Object(object)) => Ok(object.clone()),
        _ => Err(EvalError::ReceiptProtocol(
            "native receipt response requires objects".to_owned(),
        )),
    }
}

/// The receipt validator's `_digest`.
fn receipt_digest(value: Option<&Value>) -> Result<String, EvalError> {
    match value {
        Some(Value::String(text))
            if text.len() == 64
                && text
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()) =>
        {
            Ok(text.clone())
        }
        _ => Err(EvalError::ReceiptProtocol(
            "native receipt response digest is invalid".to_owned(),
        )),
    }
}

/// `parse_materialization`: validate process binding and byte identities
/// without interpreting eval policy.
fn parse_materialization(
    payload: &Value,
    request: &[u8],
) -> Result<NativeEvalMaterialization, EvalError> {
    let outer = materialization_object(Some(payload))?;
    if outer.keys().map(String::as_str).collect::<BTreeSet<_>>()
        != ["sourceSha256", "materialized"].into_iter().collect()
        || outer.get("sourceSha256").and_then(Value::as_str)
            != Some(hex(&Sha256::digest(request)).as_str())
    {
        return Err(EvalError::MaterializationProtocol(
            "native eval response request binding differs".to_owned(),
        ));
    }
    let result = materialization_object(outer.get("materialized"))?;
    let required: BTreeSet<&str> = [
        "schema",
        "bootstrap",
        "bootstrapConfigMap",
        "rolePod",
        "lease",
        "workloadAnchor",
        "bootstrapSha256",
        "roleIntentSha256",
    ]
    .into_iter()
    .collect();
    if result.keys().map(String::as_str).collect::<BTreeSet<_>>() != required
        || result.get("schema").and_then(Value::as_str) != Some(MATERIALIZATION_SCHEMA)
    {
        return Err(EvalError::MaterializationProtocol(
            "native eval response schema differs".to_owned(),
        ));
    }
    let bootstrap = materialization_object(result.get("bootstrap"))?;
    let config_map = materialization_object(result.get("bootstrapConfigMap"))?;
    let role_pod = materialization_object(result.get("rolePod"))?;
    let bootstrap_digest = materialization_digest(result.get("bootstrapSha256"))?;
    let intent_digest = materialization_digest(result.get("roleIntentSha256"))?;
    let data = materialization_object(config_map.get("data"))?;
    let bootstrap_bytes = data.get("bootstrap.json").and_then(Value::as_str);
    let role_pod_bytes = serde_json::to_vec(&Value::Object(role_pod.clone()))
        .map_err(|error| EvalError::Unexpected(error.to_string()))?;
    let digest_differs =
        || EvalError::MaterializationProtocol("native eval manifest digest differs".to_owned());
    let Some(bootstrap_bytes) = bootstrap_bytes else {
        return Err(digest_differs());
    };
    if hex(&Sha256::digest(bootstrap_bytes.as_bytes())) != bootstrap_digest
        || hex(&Sha256::digest(&role_pod_bytes)) != intent_digest
    {
        return Err(digest_differs());
    }
    let decoded: Value = serde_json::from_str(bootstrap_bytes).map_err(|_| {
        EvalError::MaterializationProtocol("native eval binding JSON is invalid".to_owned())
    })?;
    let original: Value = serde_json::from_slice(request).map_err(|_| {
        EvalError::MaterializationProtocol("native eval binding JSON is invalid".to_owned())
    })?;
    let resource = materialization_object(original.get("resource"))?;
    let identity = materialization_object(resource.get("metadata"))?;
    if decoded != Value::Object(bootstrap.clone())
        || bootstrap.get("eval")
            != Some(&json!({
                "name": identity.get("name"),
                "uid": identity.get("uid"),
            }))
        || bootstrap.get("submissionNamespace") != identity.get("namespace")
        || bootstrap.get("writerEpoch") != original.get("writerEpoch")
        || bootstrap.get("role") != original.get("role")
    {
        return Err(EvalError::MaterializationProtocol(
            "native eval bootstrap identity differs".to_owned(),
        ));
    }
    Ok(NativeEvalMaterialization {
        bootstrap: Value::Object(bootstrap),
        bootstrap_config_map: Value::Object(config_map),
        role_pod: Value::Object(role_pod),
        lease: Value::Object(materialization_object(result.get("lease"))?),
        workload_anchor: Value::Object(materialization_object(result.get("workloadAnchor"))?),
        bootstrap_sha256: bootstrap_digest,
        role_intent_sha256: intent_digest,
    })
}

/// `_run_native_materializer`: run the bounded materializer process and
/// return its validated stdout.
async fn run_native_materializer(
    ctx: &HandlerContext,
    request: &[u8],
) -> Result<Vec<u8>, EvalError> {
    let binary = ctx
        .native_binary()
        .map_err(|error| EvalError::MaterializationTransport(error.to_string()))?;
    let outcome = native_role::run_bounded_native_role(
        ctx.clock(),
        &binary,
        &["--kube-materialize-eval"],
        request,
        MAX_MATERIALIZATION_BYTES,
        64 * 1024,
        60.0,
        "native AIPerfEval materializer",
    )
    .await
    .map_err(|error| match error {
        native_role::NativeRoleError::ResponseTooLarge(_) => {
            EvalError::MaterializationProtocol("native eval output exceeded its limit".to_owned())
        }
        native_role::NativeRoleError::Transport(_) => {
            EvalError::MaterializationTransport("native eval helper transport failed".to_owned())
        }
    })?;
    if outcome.return_code == 2 {
        let parsed =
            native_role::parse_kube_config_rejection(&outcome.stdout, MAX_MATERIALIZATION_BYTES);
        let reason = match parsed {
            Some((diagnostics, truncated)) => {
                native_role::summarize_kube_config_rejection_diagnostics(&diagnostics, truncated)
            }
            None => "spec: invalid".to_owned(),
        };
        return Err(EvalError::MaterializationRejected(reason));
    }
    if native_role::is_capped_allocation_abort(outcome.return_code, &outcome.stderr) {
        return Err(EvalError::MaterializationRejected(
            "eval materialization exceeded its allocation limit".to_owned(),
        ));
    }
    if outcome.return_code != 0 {
        return Err(EvalError::MaterializationTransport(
            "native eval helper did not complete".to_owned(),
        ));
    }
    Ok(outcome.stdout)
}

/// `materialize_admitted_eval`: call only after administrator registry and
/// live descriptor UID admission.
async fn materialize_admitted_eval(
    ctx: &HandlerContext,
    body: &Value,
    slot: &Map<String, Value>,
    writer_epoch: u64,
    role: &str,
) -> Result<NativeEvalMaterialization, EvalError> {
    if writer_epoch == 0 || role != "controller" {
        return Err(EvalError::MaterializationRejected(
            "eval role or writer epoch is invalid".to_owned(),
        ));
    }
    let envelope = json!({
        "resource": native_role::identity_projected_request(body, "AIPerfEval")
            .map_err(EvalError::Unexpected)?,
        "slot": slot,
        "writerEpoch": writer_epoch,
        "role": role,
    });
    let request =
        serde_json::to_vec(&envelope).map_err(|error| EvalError::Unexpected(error.to_string()))?;
    if request.len() > MAX_MATERIALIZATION_BYTES {
        return Err(EvalError::MaterializationRejected(
            "eval materialization request is too large".to_owned(),
        ));
    }
    let stdout = run_native_materializer(ctx, &request).await?;
    let payload: Value = serde_json::from_slice(&stdout).map_err(|_| {
        EvalError::MaterializationProtocol("native eval output is not JSON".to_owned())
    })?;
    parse_materialization(&payload, &request)
}

/// `materialize_admission_digest`: compute no-execution admission identity
/// without constructing a role Pod. Only this mode is permitted on a
/// cancelled or deleting CR.
async fn materialize_admission_digest(
    ctx: &HandlerContext,
    body: &Value,
    slot: Option<&Map<String, Value>>,
) -> Result<Map<String, Value>, EvalError> {
    materialize_admission_digest_with_update(ctx, body, slot, None, None).await
}

/// Bind update validation to the exact native request/response, not an
/// operator-side copy of eval normalization or semantic hashing.
async fn materialize_admission_digest_with_update(
    ctx: &HandlerContext,
    body: &Value,
    slot: Option<&Map<String, Value>>,
    previous_spec: Option<&Value>,
    expected_spec_sha256: Option<&Value>,
) -> Result<Map<String, Value>, EvalError> {
    let mut envelope = json!({
        "resource": native_role::identity_projected_request(body, "AIPerfEval")
            .map_err(EvalError::Unexpected)?,
        "slot": slot,
        "writerEpoch": 0,
        "role": "controller",
        "admissionOnly": true,
    });
    if let Some(previous) = previous_spec {
        envelope["previousSpec"] = previous.clone();
    }
    if let Some(expected) = expected_spec_sha256 {
        envelope["expectedSpecSha256"] = expected.clone();
    }
    let request =
        serde_json::to_vec(&envelope).map_err(|error| EvalError::Unexpected(error.to_string()))?;
    if request.len() > MAX_MATERIALIZATION_BYTES {
        return Err(EvalError::MaterializationRejected(
            "eval admission request is too large".to_owned(),
        ));
    }
    let stdout = run_native_materializer(ctx, &request).await?;
    let payload: Value = serde_json::from_slice(&stdout).map_err(|_| {
        EvalError::MaterializationProtocol("native eval admission output is not JSON".to_owned())
    })?;
    let outer = materialization_object(Some(&payload))?;
    if outer.keys().map(String::as_str).collect::<BTreeSet<_>>()
        != ["sourceSha256", "admission"].into_iter().collect()
        || outer.get("sourceSha256").and_then(Value::as_str)
            != Some(hex(&Sha256::digest(&request)).as_str())
    {
        return Err(EvalError::MaterializationProtocol(
            "native eval admission response request binding differs".to_owned(),
        ));
    }
    let admission = materialization_object(outer.get("admission"))?;
    let allowed: BTreeSet<&str> = [
        "schema",
        "specSha256",
        "submittedSpecSha256",
        "inputManifestSha256",
        "slotSha256",
        "semanticallyValid",
    ]
    .into_iter()
    .collect();
    if !admission
        .keys()
        .map(String::as_str)
        .all(|key| allowed.contains(key))
        || admission.get("schema").and_then(Value::as_str) != Some(ADMISSION_SCHEMA)
    {
        return Err(EvalError::MaterializationProtocol(
            "native eval admission schema differs".to_owned(),
        ));
    }
    let semantic = admission.get("specSha256").filter(|value| !value.is_null());
    let submitted = admission
        .get("submittedSpecSha256")
        .filter(|value| !value.is_null());
    if semantic.is_some() == submitted.is_some()
        || admission.get("semanticallyValid") != Some(&Value::Bool(submitted.is_none()))
    {
        return Err(EvalError::MaterializationProtocol(
            "native eval admission binds exactly one spec identity".to_owned(),
        ));
    }
    materialization_digest(semantic.or(submitted))?;
    materialization_digest(admission.get("inputManifestSha256"))?;
    if slot.is_none() {
        if submitted.is_none()
            || admission.contains_key("specSha256")
            || admission.contains_key("slotSha256")
        {
            return Err(EvalError::MaterializationProtocol(
                "slot-free admission must bind only the submitted identity".to_owned(),
            ));
        }
    } else {
        materialization_digest(admission.get("slotSha256"))?;
    }
    Ok(admission)
}

/// `receipt_candidate`: pre-filter a discovered ConfigMap; never confers
/// receipt authority. Returns `(kind, identity, receipt_json)` for structural
/// candidates only.
fn receipt_candidate(body: &Value, identity_digest: &str) -> Option<(String, ApiIdentity, String)> {
    let metadata = body.get("metadata")?.as_object()?;
    let data = body.get("data")?.as_object()?;
    let labels = metadata.get("labels")?.as_object()?;
    if labels.get(IDENTITY_LABEL).and_then(Value::as_str) != Some(identity_digest) {
        return None;
    }
    let kind = labels.get(RECEIPT_KIND_LABEL).and_then(Value::as_str)?;
    if !RECEIPT_KINDS.contains(&kind) {
        return None;
    }
    let name = metadata.get("name")?.as_str()?;
    let namespace = metadata.get("namespace")?.as_str()?;
    let uid = metadata.get("uid")?.as_str()?;
    let receipt_json = data.get("receipt.json")?.as_str()?;
    if body.get("immutable") != Some(&Value::Bool(true))
        || !name.starts_with("ae-")
        || namespace.is_empty()
        || uid.is_empty()
        || deletion_timestamp_of(body).is_some()
        || receipt_json.len() > MAX_RECEIPT_BYTES
    {
        return None;
    }
    Some((
        kind.to_owned(),
        ApiIdentity {
            name: name.to_owned(),
            namespace: namespace.to_owned(),
            uid: uid.to_owned(),
        },
        receipt_json.to_owned(),
    ))
}

/// `validate_eval_receipt`: validate one receipt through the bounded native
/// role; no operator-side eval semantics.
///
/// The parameter list is the Python function's keyword surface — one per
/// request-envelope field — kept flat for the same reason
/// `native_role::run_bounded_native_role` keeps its bounds flat.
#[allow(clippy::too_many_arguments)]
async fn validate_eval_receipt(
    ctx: &HandlerContext,
    body: &Value,
    spec_sha256: &str,
    slot_sha256: &str,
    writer_epoch: u64,
    writer_pod_uid: &str,
    expected_kind: &str,
    receipt_object_identity: &ApiIdentity,
    receipt_json: &str,
) -> Result<Map<String, Value>, EvalError> {
    if !RECEIPT_KINDS.contains(&expected_kind) {
        return Err(EvalError::ReceiptRejected(
            "eval receipt kind is invalid".to_owned(),
        ));
    }
    let request = serde_json::to_vec(&json!({
        "resource": native_role::identity_projected_request(body, "AIPerfEval")
            .map_err(EvalError::Unexpected)?,
        "slotSha256": slot_sha256,
        "specSha256": spec_sha256,
        "writer": {"epoch": writer_epoch, "podUid": writer_pod_uid},
        "expectedKind": expected_kind,
        "receiptObject": {
            "name": receipt_object_identity.name,
            "namespace": receipt_object_identity.namespace,
            "uid": receipt_object_identity.uid,
        },
        "receiptJson": receipt_json,
    }))
    .map_err(|error| EvalError::Unexpected(error.to_string()))?;
    if request.len() > MAX_RESPONSE_BYTES {
        return Err(EvalError::ReceiptRejected(
            "eval receipt validation request is too large".to_owned(),
        ));
    }
    // Python resolves before its typed transport catch. Let resolution escape
    // project_receipts to default backoff; only child spawn/IO uses its retry.
    let binary = ctx.native_binary().map_err(|error| {
        EvalError::Unexpected(aiperf_core::model::exchange::redact::redact_diagnostic(
            error.to_string(),
        ))
    })?;
    let outcome = native_role::run_bounded_native_role(
        ctx.clock(),
        &binary,
        &["--kube-validate-eval-receipt"],
        &request,
        MAX_RESPONSE_BYTES,
        64 * 1024,
        60.0,
        "native AIPerfEval receipt validator",
    )
    .await
    .map_err(|error| match error {
        native_role::NativeRoleError::ResponseTooLarge(_) => EvalError::ReceiptProtocol(
            "native receipt validator output exceeded its limit".to_owned(),
        ),
        native_role::NativeRoleError::Transport(_) => {
            EvalError::ReceiptTransport("native receipt validator transport failed".to_owned())
        }
    })?;
    if outcome.return_code == 2 {
        let parsed = native_role::parse_kube_config_rejection(&outcome.stdout, MAX_RESPONSE_BYTES);
        let reason = match parsed {
            Some((diagnostics, truncated)) => {
                native_role::summarize_kube_config_rejection_diagnostics(&diagnostics, truncated)
            }
            None => "receipt: invalid".to_owned(),
        };
        return Err(EvalError::ReceiptRejected(reason));
    }
    if native_role::is_capped_allocation_abort(outcome.return_code, &outcome.stderr) {
        return Err(EvalError::ReceiptRejected(
            "eval receipt validation exceeded its limit".to_owned(),
        ));
    }
    if outcome.return_code != 0 {
        return Err(EvalError::ReceiptTransport(
            "native receipt validator did not complete".to_owned(),
        ));
    }
    parse_validation(&outcome.stdout, &request, expected_kind)
}

/// `parse_validation`: validate process binding and re-export the strict
/// receipt verbatim.
fn parse_validation(
    stdout: &[u8],
    request: &[u8],
    expected_kind: &str,
) -> Result<Map<String, Value>, EvalError> {
    let payload: Value = serde_json::from_slice(stdout).map_err(|_| {
        EvalError::ReceiptProtocol("native receipt validator output is not JSON".to_owned())
    })?;
    let outer = receipt_object(Some(&payload))?;
    if outer.keys().map(String::as_str).collect::<BTreeSet<_>>()
        != ["sourceSha256", "validated"].into_iter().collect()
        || outer.get("sourceSha256").and_then(Value::as_str)
            != Some(hex(&Sha256::digest(request)).as_str())
    {
        return Err(EvalError::ReceiptProtocol(
            "native receipt response request binding differs".to_owned(),
        ));
    }
    let validated = receipt_object(outer.get("validated"))?;
    if validated
        .keys()
        .map(String::as_str)
        .collect::<BTreeSet<_>>()
        != ["kind", "receipt"].into_iter().collect()
        || validated.get("kind").and_then(Value::as_str) != Some(expected_kind)
    {
        return Err(EvalError::ReceiptProtocol(
            "native receipt response kind differs".to_owned(),
        ));
    }
    let receipt = receipt_object(validated.get("receipt"))?;
    let binding = receipt_object(receipt.get("binding"))?;
    for key in ["sealingWriter", "publishingWriter"] {
        let writer = receipt_object(binding.get(key))?;
        if !is_json_int(writer.get("epoch"))
            || writer.get("podUid").and_then(Value::as_str).is_none()
        {
            return Err(EvalError::ReceiptProtocol(
                "native receipt writer identity is invalid".to_owned(),
            ));
        }
    }
    let original: Value = serde_json::from_slice(request).map_err(|_| {
        EvalError::ReceiptProtocol("native receipt binding differs from request".to_owned())
    })?;
    let original_spec = original.get("specSha256").and_then(Value::as_str);
    if binding.get("evalUid") != original.pointer("/resource/metadata/uid")
        || binding.get("specSha256") != original.get("specSha256")
        || binding.get("slotSha256") != original.get("slotSha256")
        || receipt_digest(binding.get("specSha256"))?.as_str() != original_spec.unwrap_or("")
        || binding.get("sealingWriter") != original.get("writer")
        || binding.get("publishingWriter") != original.get("writer")
    {
        return Err(EvalError::ReceiptProtocol(
            "native receipt binding differs from request".to_owned(),
        ));
    }
    Ok(receipt)
}

// ---------------------------------------------------------------------------
// Acknowledged status custody
// ---------------------------------------------------------------------------

/// `_TERMINAL_PHASES`.
const TERMINAL_PHASES: [&str; 3] = ["Completed", "Failed", "Cancelled"];
/// `_DISPOSITION_PHASES`.
fn disposition_phase(disposition: &str) -> Option<&'static str> {
    match disposition {
        "completed" => Some("Completed"),
        "failed" => Some("Failed"),
        "cancelled" => Some("Cancelled"),
        _ => None,
    }
}
/// `_CONDITION_TYPES`.
const CONDITION_TYPES: [&str; 2] = ["CleanupUncertain", "AdmissionBlocked"];
/// `_ADMISSION_CAUSES`.
const ADMISSION_CAUSES: [&str; 3] = ["cancelled", "deleted", "refused"];

/// `_read_cr`: read the live CR and bind its exact identity before any
/// status write.
async fn read_cr(
    clients: &Clients,
    name: &str,
    namespace: &str,
    uid: &str,
) -> Result<Value, EvalError> {
    let body = read_object(&clients.evals(namespace), name)
        .await
        .map_err(status_api_failure)?;
    let metadata = status_object(body.get("metadata"))?;
    if metadata.get("uid").and_then(Value::as_str) != Some(uid)
        || metadata.get("name").and_then(Value::as_str) != Some(name)
        || metadata.get("namespace").and_then(Value::as_str) != Some(namespace)
    {
        return Err(EvalError::CustodyConflict(
            "eval status CR identity changed".to_owned(),
        ));
    }
    status_text(metadata.get("resourceVersion"))?;
    Ok(body)
}

/// `_acknowledge_cr`: CAS status under the live UID/resourceVersion and
/// require exact read-back. A `Null` update value removes the key; read-back
/// then requires absence. A staged patch or a discarded write is never
/// acknowledgement.
async fn acknowledge_cr(
    clients: &Clients,
    name: &str,
    namespace: &str,
    uid: &str,
    body: &Value,
    update: Map<String, Value>,
) -> Result<(), EvalError> {
    let metadata = status_object(body.get("metadata"))?;
    let observed = clients
        .evals(namespace)
        .patch_status(
            name,
            &PatchParams::default(),
            &Patch::Merge(json!({
                "metadata": {
                    "uid": uid,
                    "resourceVersion": metadata.get("resourceVersion"),
                },
                "status": Value::Object(update.clone()),
            })),
        )
        .await
        .map_err(status_api_failure)?;
    let observed = crate::operator::engine::client::object_to_value(&observed);
    let confirmed_metadata = status_object(observed.get("metadata"))?;
    let status = status_object(observed.get("status"))?;
    if confirmed_metadata.get("uid").and_then(Value::as_str) != Some(uid)
        || confirmed_metadata.get("name").and_then(Value::as_str) != Some(name)
        || confirmed_metadata.get("namespace").and_then(Value::as_str) != Some(namespace)
        || update.iter().any(|(key, value)| {
            if value.is_null() {
                status.contains_key(key)
            } else {
                status.get(key) != Some(value)
            }
        })
    {
        return Err(EvalError::CustodyConflict(
            "eval status write was not acknowledged exactly".to_owned(),
        ));
    }
    Ok(())
}

/// `_result_projection`: the verbatim report/coverage/disposition plus the
/// derived phase, or a conflict when the binding differs.
fn result_projection(document: &Map<String, Value>) -> Result<Map<String, Value>, EvalError> {
    let report = status_object(document.get("report"))?;
    let coverage = status_object(document.get("coverage"))?;
    let disposition = document.get("disposition").and_then(Value::as_str);
    let binding_differs =
        || EvalError::CustodyConflict("eval result receipt binding differs".to_owned());
    if report.get("schema").and_then(Value::as_str) != Some("aiperf.eval.report-pointer/1") {
        return Err(binding_differs());
    }
    let Some((disposition, phase)) =
        disposition.and_then(|disposition| Some((disposition, disposition_phase(disposition)?)))
    else {
        return Err(binding_differs());
    };
    status_count(report.get("generation"))?;
    status_digest(report.get("manifest_sha256"))?;
    for key in [
        "requested",
        "inflight",
        "terminal",
        "scored",
        "excluded",
        "noTerminal",
    ] {
        status_count(coverage.get(key))?;
    }
    Ok(Map::from_iter([
        ("report".to_owned(), Value::Object(report)),
        ("coverage".to_owned(), Value::Object(coverage)),
        (
            "disposition".to_owned(),
            Value::String(disposition.to_owned()),
        ),
        ("phase".to_owned(), Value::String(phase.to_owned())),
    ]))
}

/// `has_complete_result_projection`: recognize complete acknowledged shape
/// without blocking independent handoff. A revalidation scheduling cut, not
/// independent receipt authority.
fn has_complete_result_projection(status: &Map<String, Value>) -> bool {
    if !is_true(status.get("resultsSealed")) {
        return false;
    }
    let reference_ok = status
        .get("resultReceipt")
        .and_then(Value::as_object)
        .is_some_and(|reference| {
            reference
                .keys()
                .map(String::as_str)
                .collect::<BTreeSet<_>>()
                == ["name", "namespace", "uid"].into_iter().collect()
                && reference
                    .values()
                    .all(|value| value.as_str().is_some_and(|text| !text.is_empty()))
        });
    if !reference_ok {
        return false;
    }
    match result_projection(status) {
        Ok(projected) => projected
            .iter()
            .all(|(key, value)| status.get(key) == Some(value)),
        Err(_) => false,
    }
}

/// `_phase_update`: the phase transition, or `None` when already there;
/// terminal phases are sealed by receipt.
fn phase_update(
    status: &Map<String, Value>,
    phase: &str,
) -> Result<Option<Map<String, Value>>, EvalError> {
    let current = status.get("phase");
    if current == Some(&Value::String(phase.to_owned())) {
        return Ok(None);
    }
    if matches!(current.and_then(Value::as_str), Some(current) if TERMINAL_PHASES.contains(&current))
    {
        return Err(EvalError::CustodyConflict(
            "eval status terminal phase is sealed by receipt".to_owned(),
        ));
    }
    Ok(Some(Map::from_iter([(
        "phase".to_owned(),
        Value::String(phase.to_owned()),
    )])))
}

/// `EvalStatusWriter`: CAS exact identities into CR status before a caller's
/// next resource effect. This writer cannot classify results, assert release,
/// advance an epoch, or remove finalizers.
struct EvalStatusWriter {
    client: kube::Client,
    name: String,
    namespace: String,
    uid: String,
    slot: Value,
    writer_epoch: u64,
    binding: Value,
    allocation: Option<EvalAllocation>,
}

impl EvalStatusWriter {
    fn clients(&self) -> Clients {
        Clients::new(&self.client)
    }

    /// `EvalStatusWriter(custom, allocation)`: bind the admitted allocation's
    /// identity from its native bootstrap.
    fn new(client: &kube::Client, allocation: EvalAllocation) -> Result<Self, EvalError> {
        let bootstrap = status_object(Some(&allocation.materialized.bootstrap))?;
        let eval = status_object(bootstrap.get("eval"))?;
        let name = status_text(eval.get("name"))?;
        let uid = status_text(eval.get("uid"))?;
        let namespace = status_text(bootstrap.get("submissionNamespace"))?;
        let slot = status_object(bootstrap.get("slot"))?;
        let slot_sha256 = status_text(
            status_object(
                status_object(status_object(bootstrap.get("spec"))?.get("runtime"))?.get("slot"),
            )?
            .get("sha256"),
        )?;
        let binding = json!({
            "schema": BINDING_SCHEMA,
            "evalUid": uid,
            "specSha256": status_text(bootstrap.get("specSha256"))?,
            "slotSha256": slot_sha256,
            "writerEpoch": allocation.writer_epoch,
            "claim": allocation.claim.status_value(),
            "controlNamespace": slot.get("controlNamespace").cloned().unwrap_or(Value::Null),
            "workloadNamespace": slot.get("workloadNamespace").cloned().unwrap_or(Value::Null),
            "pvc": slot.get("pvc").cloned().unwrap_or(Value::Null),
        });
        if bootstrap.get("writerEpoch").and_then(Value::as_u64) != Some(allocation.writer_epoch) {
            return Err(EvalError::CustodyConflict(
                "eval status writer epoch binding differs".to_owned(),
            ));
        }
        Ok(Self {
            client: client.clone(),
            name,
            namespace,
            uid,
            slot: Value::Object(slot),
            writer_epoch: allocation.writer_epoch,
            binding,
            allocation: Some(allocation),
        })
    }

    /// `from_acknowledged`: rebind to the durably acknowledged allocation
    /// without new manifests. Control-object custody helpers remain
    /// unavailable on this binding.
    fn from_acknowledged(client: &kube::Client, body: &Value) -> Result<Self, EvalError> {
        let metadata = status_object(body.get("metadata"))?;
        let status = status_object(body.get("status"))?;
        let binding = status.get("allocation");
        let epoch = status
            .get("writerEpoch")
            .and_then(Value::as_u64)
            .filter(|epoch| *epoch >= 1);
        let unusable = || {
            EvalError::CustodyConflict("eval status has no usable admitted allocation".to_owned())
        };
        let (Some(binding), Some(epoch)) = (binding.and_then(|binding| binding.as_object()), epoch)
        else {
            return Err(unusable());
        };
        if binding.get("schema").and_then(Value::as_str) != Some(BINDING_SCHEMA)
            || binding.get("writerEpoch").and_then(Value::as_u64) != Some(epoch)
            || binding.get("evalUid") != metadata.get("uid")
        {
            return Err(unusable());
        }
        Ok(Self {
            client: client.clone(),
            name: status_text(metadata.get("name"))?,
            uid: status_text(metadata.get("uid"))?,
            namespace: status_text(metadata.get("namespace"))?,
            slot: Value::Object(Map::new()),
            writer_epoch: epoch,
            binding: Value::Object(binding.clone()),
            allocation: None,
        })
    }

    async fn read(&self) -> Result<Value, EvalError> {
        read_cr(&self.clients(), &self.name, &self.namespace, &self.uid).await
    }

    async fn acknowledge(&self, body: &Value, update: Map<String, Value>) -> Result<(), EvalError> {
        acknowledge_cr(
            &self.clients(),
            &self.name,
            &self.namespace,
            &self.uid,
            body,
            update,
        )
        .await
    }

    /// `_check_binding`: the live status must carry this exact allocation.
    fn check_binding(&self, status: &Map<String, Value>) -> Result<(), EvalError> {
        if status.get("allocation") != Some(&self.binding)
            || status.get("writerEpoch").and_then(Value::as_u64) != Some(self.writer_epoch)
        {
            return Err(EvalError::CustodyConflict(
                "eval status has no matching admitted allocation".to_owned(),
            ));
        }
        Ok(())
    }

    /// The live status object, or the empty object when the key is absent
    /// (`_object(body.get("status", {}))`).
    fn live_status(body: &Value) -> Result<Map<String, Value>, EvalError> {
        let empty = Map::new();
        let object = status_object(Some(body))?;
        Ok(status_object_or_empty(&object, "status", &empty)?.clone())
    }

    /// `acknowledge_allocation`: persist allocation identity before
    /// bootstrap/anchor/Lease/intent creation.
    async fn acknowledge_allocation(&self) -> Result<(), EvalError> {
        let allocation = self.allocation.as_ref().ok_or_else(|| {
            EvalError::CustodyConflict("eval status binding has no materialized custody".to_owned())
        })?;
        let body = self.read().await?;
        let status = Self::live_status(&body)?;
        if status.contains_key("allocation") {
            self.check_binding(&status)?;
            return Ok(());
        }
        // `status.get("phase") not in {None, "Pending", "AdmissionBlocked"}`.
        let phase_open = matches!(status.get("phase"), None | Some(Value::Null))
            || matches!(
                status.get("phase").and_then(Value::as_str),
                Some("Pending" | "AdmissionBlocked")
            );
        if status.contains_key("writerEpoch")
            || status.contains_key("controlCustody")
            || status.contains_key("controlCreatesDispatched")
            || status.contains_key("controlCreatesClosed")
            || !phase_open
            || is_true(status.get("resultsSealed"))
            || is_true(status.get("resourcesReleased"))
        {
            return Err(EvalError::CustodyConflict(
                "eval status has unbound prior writer custody".to_owned(),
            ));
        }
        let (record, reservation) = claim_admission_record(&status, &self.uid)?;
        let reservation_ok = !is_true(record.get("closed"))
            && reservation.as_ref().is_some_and(|reservation| {
                reservation.claim == allocation.claim
                    && reservation.writer_epoch == allocation.writer_epoch
                    && Some(reservation.spec_sha256.as_str())
                        == self.binding.get("specSha256").and_then(Value::as_str)
                    && Some(reservation.slot_sha256.as_str())
                        == self.binding.get("slotSha256").and_then(Value::as_str)
            });
        if !reservation_ok {
            return Err(EvalError::CustodyConflict(
                "eval allocation acknowledgement lacks open claim reservation".to_owned(),
            ));
        }
        let mut update = Map::from_iter([
            ("allocation".to_owned(), self.binding.clone()),
            ("writerEpoch".to_owned(), json!(allocation.writer_epoch)),
            (
                "controlCreatesDispatched".to_owned(),
                Value::Object(Map::new()),
            ),
        ]);
        if matches!(status.get("phase"), None | Some(Value::Null))
            || matches!(
                status.get("phase").and_then(Value::as_str),
                Some("Pending" | "AdmissionBlocked")
            )
        {
            update.insert("phase".to_owned(), Value::String("Initializing".to_owned()));
        }
        let conditions = match status.get("conditions") {
            None => Vec::new(),
            Some(Value::Array(conditions)) => conditions.clone(),
            Some(_) => {
                return Err(EvalError::CustodyConflict(
                    "eval status conditions are malformed".to_owned(),
                ));
            }
        };
        update.insert(
            "conditions".to_owned(),
            Value::Array(
                conditions
                    .into_iter()
                    .filter(|entry| {
                        entry.as_object().and_then(|entry| entry.get("type"))
                            != Some(&Value::String("AdmissionBlocked".to_owned()))
                    })
                    .collect(),
            ),
        );
        self.acknowledge(&body, update).await
    }

    /// `retained_control_uid`: read acknowledged object custody before a
    /// create-or-observe operation.
    async fn retained_control_uid(&self, kind: &str) -> Result<Option<String>, EvalError> {
        let body = self.read().await?;
        let status = Self::live_status(&body)?;
        self.check_binding(&status)?;
        let empty = Map::new();
        let custody = status_object_or_empty(&status, "controlCustody", &empty)?;
        if !custody.contains_key(kind) {
            return Ok(None);
        }
        let identity = status_object(custody.get(kind))?;
        let (name, namespace) = self.control_identity(kind)?;
        if identity.get("name").and_then(Value::as_str) != Some(name.as_str())
            || identity.get("namespace").and_then(Value::as_str) != Some(namespace.as_str())
        {
            return Err(EvalError::CustodyConflict(
                "eval status retained control binding differs".to_owned(),
            ));
        }
        Ok(Some(status_text(identity.get("uid"))?))
    }

    /// `close_control_creates`: CAS-close the reservation protocol without
    /// inferring any object absence.
    async fn close_control_creates(&self) -> Result<Value, EvalError> {
        let body = self.read().await?;
        let status = self.bound_status(&body)?;
        if !matches!(
            status.get("controlCreatesDispatched"),
            Some(Value::Object(_))
        ) {
            return Err(EvalError::CustodyUnavailable(
                "eval control-create reservation history is unavailable".to_owned(),
            ));
        }
        let dispatched = status_object(status.get("controlCreatesDispatched"))?;
        if dispatched.iter().any(|(key, value)| {
            !AUXILIARY_CONTROL_OBJECTS.contains(&key.as_str()) || !is_true(Some(value))
        }) {
            return Err(EvalError::CustodyConflict(
                "eval auxiliary create reservation is malformed".to_owned(),
            ));
        }
        let closure = json!({"evalUid": self.uid, "writerEpoch": self.writer_epoch});
        match status.get("controlCreatesClosed") {
            Some(existing) if !existing.is_null() => {
                if existing != &closure {
                    return Err(EvalError::CustodyConflict(
                        "eval control-create closure binding differs".to_owned(),
                    ));
                }
            }
            _ => {
                self.acknowledge(
                    &body,
                    Map::from_iter([("controlCreatesClosed".to_owned(), closure.clone())]),
                )
                .await?;
            }
        }
        let fresh = self.read().await?;
        let current = self.bound_status(&fresh)?;
        if current.get("controlCreatesClosed") != Some(&closure) {
            return Err(EvalError::CustodyConflict(
                "eval control-create closure was not retained".to_owned(),
            ));
        }
        closed_predispatch_creates(&current, &self.uid)?;
        Ok(fresh)
    }

    /// `reserve_control_create`: permit this epoch's single auxiliary POST
    /// only to the acknowledged CAS winner.
    async fn reserve_control_create(&self, kind: &str) -> Result<bool, EvalError> {
        if !AUXILIARY_CONTROL_OBJECTS.contains(&kind) {
            return Err(EvalError::CustodyRejected(
                "eval auxiliary create kind is invalid".to_owned(),
            ));
        }
        self.control_identity(kind)?;
        let body = self.read().await?;
        let status = self.bound_status(&body)?;
        if status.get("admissionFence").is_some_and(|v| !v.is_null())
            || status
                .get("controlCreatesClosed")
                .is_some_and(|v| !v.is_null())
            || status
                .get("noExecutionReceipt")
                .is_some_and(|v| !v.is_null())
            || is_true(status.get("resultsSealed"))
            || is_true(status.get("resourcesReleased"))
        {
            return Err(EvalError::CustodyConflict(
                "eval initialization admission is closed".to_owned(),
            ));
        }
        let dispatched = status_object(status.get("controlCreatesDispatched"))?;
        if dispatched.iter().any(|(key, value)| {
            !AUXILIARY_CONTROL_OBJECTS.contains(&key.as_str()) || !is_true(Some(value))
        }) {
            return Err(EvalError::CustodyConflict(
                "eval auxiliary create reservation is malformed".to_owned(),
            ));
        }
        if dispatched.contains_key(kind) {
            return Ok(false);
        }
        let empty = Map::new();
        if status_object_or_empty(&status, "controlCustody", &empty)?.contains_key(kind) {
            return Err(EvalError::CustodyConflict(
                "eval auxiliary create has no single-POST provenance".to_owned(),
            ));
        }
        let mut merged = dispatched.clone();
        merged.insert(kind.to_owned(), Value::Bool(true));
        self.acknowledge(
            &body,
            Map::from_iter([("controlCreatesDispatched".to_owned(), Value::Object(merged))]),
        )
        .await?;
        Ok(true)
    }

    /// `_control_identity`: the expected name/namespace for a control object
    /// kind, from the materialized manifests or the slot descriptor.
    fn control_identity(&self, kind: &str) -> Result<(String, String), EvalError> {
        let allocation = self.allocation.as_ref().ok_or_else(|| {
            EvalError::CustodyConflict("eval status binding has no materialized custody".to_owned())
        })?;
        if kind == "progress" {
            // The operator-provisioned progress object is not a native
            // manifest; its identity comes from the admitted slot descriptor.
            let name = status_text(self.slot.get("progressName"))?;
            let namespace =
                status_text(status_object(self.slot.get("controlNamespace"))?.get("name"))?;
            return Ok((name, namespace));
        }
        let materialized = &allocation.materialized;
        let manifest = match kind {
            "bootstrap" => &materialized.bootstrap_config_map,
            "workloadAnchor" => &materialized.workload_anchor,
            "lease" => &materialized.lease,
            "intent" | "pod" => &materialized.role_pod,
            _ => {
                return Err(EvalError::CustodyRejected(
                    "eval status control object kind is invalid".to_owned(),
                ));
            }
        };
        let metadata = status_object(manifest.get("metadata"))?;
        let mut name = status_text(metadata.get("name"))?;
        if kind == "intent" {
            name = format!("{name}-intent");
        }
        Ok((name, status_text(metadata.get("namespace"))?))
    }

    /// `record_control_object`: retain an exact observed UID; never replace
    /// one or infer process state.
    async fn record_control_object(
        &self,
        kind: &str,
        identity: &ApiIdentity,
    ) -> Result<(), EvalError> {
        let (name, namespace) = self.control_identity(kind)?;
        if identity.name != name || identity.namespace != namespace || identity.uid.is_empty() {
            return Err(EvalError::CustodyConflict(
                "eval status control object binding differs".to_owned(),
            ));
        }
        let body = self.read().await?;
        let status = Self::live_status(&body)?;
        self.check_binding(&status)?;
        let empty = Map::new();
        let custody = status_object_or_empty(&status, "controlCustody", &empty)?.clone();
        let value = identity.status_value();
        if status
            .get("controlCreatesClosed")
            .is_some_and(|v| !v.is_null())
        {
            let reservations = status_object(status.get("controlCreatesDispatched"))?;
            let reserved_kind = if kind == "pod" { "intent" } else { kind };
            if !is_true(reservations.get(reserved_kind)) {
                return Err(EvalError::CustodyConflict(
                    "eval closed control create was never reserved".to_owned(),
                ));
            }
        }
        if let Some(existing) = custody.get(kind) {
            if existing != &value {
                return Err(EvalError::CustodyConflict(
                    "eval status retains a different control object UID".to_owned(),
                ));
            }
            return Ok(());
        }
        let mut merged = custody;
        merged.insert(kind.to_owned(), value);
        self.acknowledge(
            &body,
            Map::from_iter([("controlCustody".to_owned(), Value::Object(merged))]),
        )
        .await
    }

    /// `_bound_status`: live status with the allocation binding check.
    fn bound_status(&self, body: &Value) -> Result<Map<String, Value>, EvalError> {
        let status = Self::live_status(body)?;
        self.check_binding(&status)?;
        Ok(status)
    }

    // The phase-update guard logic is a free function below so it is testable
    // without a client.

    /// `record_writer`: publish the current writer identity used by egress
    /// TokenReview admission. The writer pointer tracks the live writer of
    /// the current epoch; per-epoch creation custody is never replaced.
    async fn record_writer(&self, role: &str, pod: &ApiIdentity) -> Result<(), EvalError> {
        if role != "controller" {
            return Err(EvalError::CustodyRejected(
                "eval status writer role is invalid".to_owned(),
            ));
        }
        if let Some(allocation) = &self.allocation {
            let expected = status_object(allocation.materialized.role_pod.get("metadata"))?;
            if expected.get("name").and_then(Value::as_str) != Some(pod.name.as_str())
                || expected.get("namespace").and_then(Value::as_str) != Some(pod.namespace.as_str())
            {
                return Err(EvalError::CustodyConflict(
                    "eval status writer pod binding differs".to_owned(),
                ));
            }
        }
        let writer = json!({
            "role": role,
            "epoch": self.writer_epoch,
            "podUid": pod.uid,
            "pod": pod.status_value(),
        });
        let body = self.read().await?;
        let status = self.bound_status(&body)?;
        if let Some(existing) = status.get("writer").filter(|existing| !existing.is_null()) {
            if existing == &writer {
                return Ok(());
            }
            let existing = status_object(Some(existing))?;
            if !json_ne_int(existing.get("epoch"), self.writer_epoch) {
                return Err(EvalError::CustodyConflict(
                    "eval status retains a different epoch writer".to_owned(),
                ));
            }
        }
        self.acknowledge(&body, Map::from_iter([("writer".to_owned(), writer)]))
            .await
    }

    /// `record_condition`: upsert a validated condition; never duplicates
    /// sealed/released state.
    async fn record_condition(&self, condition: Map<String, Value>) -> Result<(), EvalError> {
        let validated = validate_condition(condition)?;
        let body = self.read().await?;
        let status = self.bound_status(&body)?;
        let current = status
            .get("conditions")
            .cloned()
            .unwrap_or(Value::Array(Vec::new()));
        let conditions = upsert_condition(&current, &validated)?;
        if Value::Array(conditions.clone()) == current {
            return Ok(());
        }
        self.acknowledge(
            &body,
            Map::from_iter([("conditions".to_owned(), Value::Array(conditions))]),
        )
        .await
    }

    /// `record_admission_fence`: acknowledge positive admission closure
    /// before deleting its evidence. A retry retains the first witness,
    /// including its original API version.
    async fn record_admission_fence(&self, fence: &AdmissionFence) -> Result<(), EvalError> {
        let body = self.read().await?;
        let status = self.bound_status(&body)?;
        let custody = status_object(status.get("controlCustody"))?;
        let expected_holder = admission_fence_holder(&self.uid, self.writer_epoch, &fence.lease)?;
        if fence.epoch != self.writer_epoch
            || custody.get("lease") != Some(&fence.lease.status_value())
            || fence.holder_identity != expected_holder
        {
            return Err(EvalError::CustodyConflict(
                "eval admission fence binding differs".to_owned(),
            ));
        }
        status_text(Some(&Value::String(fence.resource_version.clone())))?;
        let value = fence.status_value();
        if let Some(existing) = status.get("admissionFence").filter(|v| !v.is_null()) {
            let retained = status_object(Some(existing))?;
            status_text(retained.get("resourceVersion"))?;
            status_count(retained.get("epoch"))?;
            if ["epoch", "lease", "holderIdentity"]
                .iter()
                .any(|key| retained.get(*key) != value.get(*key))
            {
                return Err(EvalError::CustodyConflict(
                    "eval status retains a different admission fence".to_owned(),
                ));
            }
            return Ok(());
        }
        if is_true(status.get("resultsSealed")) || is_true(status.get("resourcesReleased")) {
            return Err(EvalError::CustodyConflict(
                "eval terminal receipt cannot acquire an admission fence".to_owned(),
            ));
        }
        self.acknowledge(
            &body,
            Map::from_iter([("admissionFence".to_owned(), value)]),
        )
        .await
    }

    /// `mark_running`: project Initializing to Running from an observed
    /// running writer Pod.
    async fn mark_running(&self) -> Result<(), EvalError> {
        let body = self.read().await?;
        let status = self.bound_status(&body)?;
        if !matches!(
            status.get("phase").and_then(Value::as_str),
            Some("Initializing" | "Running")
        ) {
            return Err(EvalError::CustodyConflict(
                "eval status phase cannot become Running".to_owned(),
            ));
        }
        if let Some(update) = phase_update(&status, "Running")? {
            self.acknowledge(&body, update).await?;
        }
        Ok(())
    }

    /// `mark_draining`: record a live cancellation request; the native writer
    /// still seals.
    async fn mark_draining(&self) -> Result<(), EvalError> {
        let body = self.read().await?;
        let status = self.bound_status(&body)?;
        if !matches!(
            status.get("phase").and_then(Value::as_str),
            Some("Initializing" | "Running" | "Draining")
        ) {
            return Err(EvalError::CustodyConflict(
                "eval status phase cannot become Draining".to_owned(),
            ));
        }
        if let Some(update) = phase_update(&status, "Draining")? {
            self.acknowledge(&body, update).await?;
        }
        Ok(())
    }

    /// `mark_resume_required`: record a writer exit without a seal and
    /// without a cancel request.
    async fn mark_resume_required(&self) -> Result<(), EvalError> {
        let body = self.read().await?;
        let status = self.bound_status(&body)?;
        if matches!(
            status.get("phase").and_then(Value::as_str),
            Some(phase) if TERMINAL_PHASES.contains(&phase)
        ) || is_true(status.get("resultsSealed"))
        {
            return Err(EvalError::CustodyConflict(
                "eval status sealed runs never require resume".to_owned(),
            ));
        }
        if status.get("phase").and_then(Value::as_str) == Some("Draining") {
            return Err(EvalError::CustodyConflict(
                "eval status cancellation is finished by custody".to_owned(),
            ));
        }
        if let Some(update) = phase_update(&status, "ResumeRequired")? {
            self.acknowledge(&body, update).await?;
        }
        Ok(())
    }

    /// `record_writer_termination`: retain exact observed writer termination;
    /// Pod finalizer release follows. Absence or a Terminating Pod is not
    /// termination and never reaches this writer.
    async fn record_writer_termination(&self, record: Map<String, Value>) -> Result<(), EvalError> {
        let epoch = status_count(record.get("epoch"))?;
        let pod = status_object(record.get("pod"))?;
        let pod_identity = ApiIdentity {
            name: status_text(pod.get("name"))?,
            namespace: status_text(pod.get("namespace"))?,
            uid: status_text(pod.get("uid"))?,
        };
        let node_name = record.get("nodeName");
        if record.contains_key("neverStarted") {
            return Err(EvalError::CustodyConflict(
                "eval admission closure is not writer termination".to_owned(),
            ));
        }
        if !matches!(node_name, Some(Value::String(node)) if !node.is_empty()) {
            return Err(EvalError::CustodyConflict(
                "eval status termination lacks the pod node".to_owned(),
            ));
        }
        let incomplete = || {
            EvalError::CustodyConflict("eval status termination record is incomplete".to_owned())
        };
        let Some(containers) = record
            .get("containers")
            .and_then(Value::as_array)
            .filter(|containers| !containers.is_empty())
        else {
            return Err(incomplete());
        };
        if status_text(record.get("podUid"))? != pod_identity.uid
            || status_count(record.get("observedGeneration"))? < 1
        {
            return Err(incomplete());
        }
        for container in containers {
            let entry = status_object(Some(container))?;
            status_text(entry.get("name"))?;
            if entry.get("state").and_then(Value::as_str) != Some("terminated")
                || !is_json_int(entry.get("exitCode"))
            {
                return Err(EvalError::CustodyConflict(
                    "eval status termination lacks exit codes".to_owned(),
                ));
            }
        }
        let body = self.read().await?;
        let status = self.bound_status(&body)?;
        let writer = status_object(status.get("writer"))?;
        if writer.get("epoch").and_then(Value::as_u64) != Some(epoch)
            || writer.get("podUid").and_then(Value::as_str) != Some(pod_identity.uid.as_str())
            || writer.get("pod") != Some(&pod_identity.status_value())
        {
            return Err(EvalError::CustodyConflict(
                "eval status termination binds another writer".to_owned(),
            ));
        }
        if let Some(existing) = status.get("writerTermination").filter(|v| !v.is_null()) {
            if existing == &Value::Object(record) {
                return Ok(());
            }
            return Err(EvalError::CustodyConflict(
                "eval status retains a different termination".to_owned(),
            ));
        }
        self.acknowledge(
            &body,
            Map::from_iter([("writerTermination".to_owned(), Value::Object(record))]),
        )
        .await
    }

    /// `_bind_receipt_writer`: the receipt's sealing/publishing writer must be
    /// the current acknowledged writer of this epoch.
    fn bind_receipt_writer(
        &self,
        receipt: &Map<String, Value>,
        status: &Map<String, Value>,
    ) -> Result<(), EvalError> {
        let binding = status_object(receipt.get("binding"))?;
        let writer_identity = |value: Option<&Value>| -> Result<Map<String, Value>, EvalError> {
            let identity = status_object(value)?;
            if status_count(identity.get("epoch"))? < 1
                || identity
                    .get("podUid")
                    .and_then(Value::as_str)
                    .is_none_or(str::is_empty)
            {
                return Err(EvalError::CustodyConflict(
                    "eval status writer identity is invalid".to_owned(),
                ));
            }
            Ok(identity)
        };
        let sealing = writer_identity(binding.get("sealingWriter"))?;
        let publishing = writer_identity(binding.get("publishingWriter"))?;
        let current = writer_identity(status.get("writer"))?;
        if binding.get("evalUid").and_then(Value::as_str) != Some(self.uid.as_str())
            || binding.get("specSha256") != self.binding.get("specSha256")
            || binding.get("slotSha256") != self.binding.get("slotSha256")
            || sealing != publishing
            || publishing.get("epoch").and_then(Value::as_u64) != Some(self.writer_epoch)
            || current.get("epoch").and_then(Value::as_u64) != Some(self.writer_epoch)
            || publishing.get("podUid") != current.get("podUid")
        {
            return Err(EvalError::CustodyConflict(
                "eval receipt binding differs".to_owned(),
            ));
        }
        Ok(())
    }

    /// `record_result_receipt`: project a natively validated result receipt
    /// into terminal status.
    async fn record_result_receipt(
        &self,
        identity: &ApiIdentity,
        receipt: Map<String, Value>,
    ) -> Result<(), EvalError> {
        let projection = result_projection(&receipt)?;
        let body = self.read().await?;
        let status = self.bound_status(&body)?;
        self.bind_receipt_writer(&receipt, &status)?;
        let reference = identity.status_value();
        if status
            .get("noExecutionReceipt")
            .is_some_and(|v| !v.is_null())
        {
            return Err(EvalError::CustodyConflict(
                "eval status already holds a no-execution seal".to_owned(),
            ));
        }
        if is_true(status.get("resultsSealed")) && status.get("resultReceipt") != Some(&reference) {
            return Err(EvalError::CustodyConflict(
                "eval status retains a different result receipt".to_owned(),
            ));
        }
        let mut update = Map::from_iter([
            ("resultReceipt".to_owned(), reference),
            ("resultsSealed".to_owned(), Value::Bool(true)),
        ]);
        update.extend(projection);
        if update
            .iter()
            .all(|(key, value)| status.get(key) == Some(value))
        {
            return Ok(());
        }
        self.acknowledge(&body, update).await
    }

    /// `record_release_receipt`: project independent cleanup truth, never a
    /// result or disposition.
    async fn record_release_receipt(
        &self,
        identity: &ApiIdentity,
        receipt: Map<String, Value>,
    ) -> Result<(), EvalError> {
        let body = self.read().await?;
        let status = self.bound_status(&body)?;
        self.bind_receipt_writer(&receipt, &status)?;
        let reference = identity.status_value();
        if is_true(status.get("resourcesReleased")) {
            if status.get("releaseReceipt") == Some(&reference) {
                return Ok(());
            }
            return Err(EvalError::CustodyConflict(
                "eval status retains a different release receipt".to_owned(),
            ));
        }
        let conditions = match status.get("conditions") {
            None => Vec::new(),
            Some(Value::Array(conditions)) => conditions.clone(),
            Some(_) => {
                return Err(EvalError::CustodyConflict(
                    "eval status conditions are malformed".to_owned(),
                ));
            }
        };
        let mut filtered = Vec::new();
        for entry in conditions {
            if status_object(Some(&entry))?.get("type")
                != Some(&Value::String("CleanupUncertain".to_owned()))
            {
                filtered.push(entry);
            }
        }
        self.acknowledge(
            &body,
            Map::from_iter([
                ("releaseReceipt".to_owned(), reference),
                ("resourcesReleased".to_owned(), Value::Bool(true)),
                ("conditions".to_owned(), Value::Array(filtered)),
            ]),
        )
        .await
    }

    /// `record_no_execution`: project the operator's proven no-execution
    /// admission receipt (allocated writer variant).
    async fn record_no_execution(&self, receipt: Map<String, Value>) -> Result<(), EvalError> {
        let validated = validate_no_execution(receipt, &self.uid)?;
        if validated.get("writerEpoch").and_then(Value::as_u64) != Some(self.writer_epoch) {
            return Err(EvalError::CustodyConflict(
                "eval no-execution epoch differs from the writer".to_owned(),
            ));
        }
        let body = self.read().await?;
        let status = self.bound_status(&body)?;
        let empty = Map::new();
        let custody = status_object_or_empty(&status, "controlCustody", &empty)?;
        let fence = retained_admission_fence(&status, &self.uid)?;
        let cut_ok = has_resolved_predispatch_cut(&status, &self.uid)?
            && (!custody.contains_key("lease") || fence.is_some())
            || fence.is_some() && has_reserved_auxiliary_creates(&status);
        if validated.get("specSha256") != self.binding.get("specSha256") || !cut_ok {
            return Err(EvalError::CustodyConflict(
                "eval allocated no-execution receipt lacks its admission fence".to_owned(),
            ));
        }
        if let Some(existing) = status.get("noExecutionReceipt").filter(|v| !v.is_null()) {
            if existing == &validated {
                return Ok(());
            }
            return Err(EvalError::CustodyConflict(
                "eval status retains a different admission seal".to_owned(),
            ));
        }
        if is_true(status.get("resultsSealed")) || is_true(status.get("resourcesReleased")) {
            return Err(EvalError::CustodyConflict(
                "eval status already holds a terminal receipt".to_owned(),
            ));
        }
        let phase = if validated.get("cause").and_then(Value::as_str) == Some("refused") {
            "Failed"
        } else {
            "Cancelled"
        };
        let conditions = match status.get("conditions") {
            None => Vec::new(),
            Some(Value::Array(conditions)) => conditions.clone(),
            Some(_) => {
                return Err(EvalError::CustodyConflict(
                    "eval status conditions are malformed".to_owned(),
                ));
            }
        };
        let mut filtered = Vec::new();
        for entry in conditions {
            if status_object(Some(&entry))?.get("type")
                != Some(&Value::String("CleanupUncertain".to_owned()))
            {
                filtered.push(entry);
            }
        }
        self.acknowledge(
            &body,
            Map::from_iter([
                ("noExecutionReceipt".to_owned(), validated),
                ("phase".to_owned(), Value::String(phase.to_owned())),
                ("resourcesReleased".to_owned(), Value::Bool(true)),
                ("conditions".to_owned(), Value::Array(filtered)),
            ]),
        )
        .await
    }
}

/// `EvalAdmissionStatus`: reserve and close claim admission before an
/// allocation is acknowledged. This writer has no execution-writer binding.
struct EvalAdmissionStatus {
    client: kube::Client,
    name: String,
    namespace: String,
    uid: String,
}

impl EvalAdmissionStatus {
    fn new(client: &kube::Client, name: &str, namespace: &str, uid: &str) -> Self {
        Self {
            client: client.clone(),
            name: name.to_owned(),
            namespace: namespace.to_owned(),
            uid: uid.to_owned(),
        }
    }

    fn clients(&self) -> Clients {
        Clients::new(&self.client)
    }

    async fn read(&self) -> Result<Value, EvalError> {
        read_cr(&self.clients(), &self.name, &self.namespace, &self.uid).await
    }

    async fn acknowledge(&self, body: &Value, update: Map<String, Value>) -> Result<(), EvalError> {
        acknowledge_cr(
            &self.clients(),
            &self.name,
            &self.namespace,
            &self.uid,
            body,
            update,
        )
        .await
    }

    /// `reserve_claim`: grant exactly one claim CAS after its old version is
    /// durably retained. Returns the retained authority; only a newly
    /// acknowledged grant may send CAS.
    async fn reserve_claim(
        &self,
        candidate: &EvalClaimReservation,
        can_acquire: bool,
    ) -> Result<(EvalClaimReservation, bool), EvalError> {
        if candidate.eval_uid != self.uid {
            return Err(EvalError::CustodyConflict(
                "eval claim candidate owner differs".to_owned(),
            ));
        }
        let body = self.read().await?;
        let status = EvalStatusWriter::live_status(&body)?;
        let empty = Map::new();
        let status_map = status_object(Some(&body))?;
        let spec = status_object_or_empty(&status_map, "spec", &empty)?;
        if deletion_timestamp_of(&body).is_some() || is_true(spec.get("cancel")) {
            return Err(EvalError::CustodyConflict(
                "eval claim admission is cancelled or deleting".to_owned(),
            ));
        }
        if let Some(binding_value) = status.get("allocation") {
            let binding = status_object(Some(binding_value))?;
            if binding.get("evalUid").and_then(Value::as_str) != Some(self.uid.as_str())
                || binding.get("specSha256").and_then(Value::as_str)
                    != Some(candidate.spec_sha256.as_str())
                || binding.get("slotSha256").and_then(Value::as_str)
                    != Some(candidate.slot_sha256.as_str())
                || binding.get("claim") != Some(&candidate.claim.status_value())
                || binding.get("writerEpoch").and_then(Value::as_u64)
                    != Some(candidate.writer_epoch)
                || can_acquire
            {
                return Err(EvalError::CustodyConflict(
                    "eval acknowledged claim binding differs".to_owned(),
                ));
            }
            return Ok((candidate.clone(), false));
        }
        self.check_unallocated(&status)?;
        if status.contains_key("claimAdmission") {
            let (record, retained) = claim_admission_record(&status, &self.uid)?;
            let Some(retained) = retained else {
                return Err(EvalError::CustodyConflict(
                    "eval claim admission is closed or differs".to_owned(),
                ));
            };
            if is_true(record.get("closed")) || !retained.matches_candidate(candidate) {
                return Err(EvalError::CustodyConflict(
                    "eval claim admission is closed or differs".to_owned(),
                ));
            }
            return Ok((retained, false));
        }
        if !can_acquire {
            return Err(EvalError::CustodyConflict(
                "eval same-owner claim has no retained acquisition".to_owned(),
            ));
        }
        let record = json!({
            "schema": CLAIM_ADMISSION_SCHEMA,
            "evalUid": self.uid,
            "closed": false,
            "reservation": candidate.status_value(),
        });
        self.acknowledge(
            &body,
            Map::from_iter([("claimAdmission".to_owned(), record)]),
        )
        .await?;
        Ok((candidate.clone(), true))
    }

    /// `close_claim_admission`: race allocation ACK on the same CR version,
    /// never stale handler state.
    async fn close_claim_admission(&self) -> Result<Value, EvalError> {
        let body = self.read().await?;
        let status = EvalStatusWriter::live_status(&body)?;
        if status.contains_key("allocation") {
            return Ok(body);
        }
        if status.contains_key("writerEpoch")
            || status.contains_key("controlCustody")
            || status.contains_key("controlCreatesDispatched")
        {
            return Err(EvalError::CustodyConflict(
                "eval unallocated admission has writer custody".to_owned(),
            ));
        }
        let record = if status.contains_key("claimAdmission") {
            let (record, _) = claim_admission_record(&status, &self.uid)?;
            if is_true(record.get("closed")) {
                return Ok(body);
            }
            record
        } else {
            Map::from_iter([
                (
                    "schema".to_owned(),
                    Value::String(CLAIM_ADMISSION_SCHEMA.to_owned()),
                ),
                ("evalUid".to_owned(), Value::String(self.uid.clone())),
                ("closed".to_owned(), Value::Bool(false)),
            ])
        };
        let mut closed = record;
        closed.insert("closed".to_owned(), Value::Bool(true));
        self.acknowledge(
            &body,
            Map::from_iter([("claimAdmission".to_owned(), Value::Object(closed))]),
        )
        .await?;
        self.read().await
    }

    /// `record_claim_settlement`: retain the positive old-CAS invalidation
    /// cut before sealing no execution.
    async fn record_claim_settlement(
        &self,
        settlement: Map<String, Value>,
    ) -> Result<Value, EvalError> {
        let body = self.read().await?;
        let status = EvalStatusWriter::live_status(&body)?;
        let (record, reservation) = claim_admission_record(&status, &self.uid)?;
        if !is_true(record.get("closed")) || status.contains_key("allocation") {
            return Err(EvalError::CustodyConflict(
                "eval claim settlement lacks admission closure".to_owned(),
            ));
        }
        if record.contains_key("settlement") {
            // The retained invalidation remains true across later claim owners.
            return Ok(body);
        }
        let disposition = settlement.get("disposition").and_then(Value::as_str);
        match &reservation {
            None => {
                if Value::Object(settlement.clone()) != json!({"disposition": "never-reserved"}) {
                    return Err(EvalError::CustodyConflict(
                        "eval never-reserved settlement differs".to_owned(),
                    ));
                }
            }
            Some(reservation) => {
                let settlement_epoch = settlement.get("writerEpoch").and_then(Value::as_u64);
                if !matches!(disposition, Some("owned" | "invalidated"))
                    || settlement
                        .get("resourceVersion")
                        .and_then(Value::as_str)
                        .is_none_or(str::is_empty)
                    || !is_json_int(settlement.get("writerEpoch"))
                    || settlement_epoch
                        .is_some_and(|epoch| epoch < reservation.writer_epoch.saturating_sub(1))
                    || settlement_epoch.is_none()
                {
                    return Err(EvalError::CustodyConflict(
                        "eval reserved claim settlement differs".to_owned(),
                    ));
                }
            }
        }
        let mut updated = record;
        updated.insert("settlement".to_owned(), Value::Object(settlement));
        self.acknowledge(
            &body,
            Map::from_iter([("claimAdmission".to_owned(), Value::Object(updated))]),
        )
        .await?;
        self.read().await
    }

    /// `_check_unallocated`: admission status must carry no writer custody.
    fn check_unallocated(&self, status: &Map<String, Value>) -> Result<(), EvalError> {
        if status.contains_key("allocation")
            || status.contains_key("writerEpoch")
            || status.contains_key("controlCustody")
            || is_true(status.get("resultsSealed"))
            || is_true(status.get("resourcesReleased"))
        {
            return Err(EvalError::CustodyConflict(
                "eval admission status has writer custody".to_owned(),
            ));
        }
        Ok(())
    }

    /// `mark_admission_blocked`: record a permanent admission refusal with a
    /// content-free reason.
    async fn mark_admission_blocked(&self, reason: &str) -> Result<(), EvalError> {
        if reason.is_empty() || reason.chars().count() > 512 {
            return Err(EvalError::CustodyRejected(
                "eval admission refusal reason is invalid".to_owned(),
            ));
        }
        let body = self.read().await?;
        let status = EvalStatusWriter::live_status(&body)?;
        self.check_unallocated(&status)?;
        let phase_open = matches!(status.get("phase"), None | Some(Value::Null))
            || matches!(
                status.get("phase").and_then(Value::as_str),
                Some("Pending" | "AdmissionBlocked")
            );
        if !phase_open {
            return Err(EvalError::CustodyConflict(
                "eval admission cannot block a started run".to_owned(),
            ));
        }
        let metadata = status_object(body.get("metadata"))?;
        let condition = validate_condition(Map::from_iter([
            (
                "type".to_owned(),
                Value::String("AdmissionBlocked".to_owned()),
            ),
            ("status".to_owned(), Value::String("True".to_owned())),
            ("reason".to_owned(), Value::String(reason.to_owned())),
            (
                "observedGeneration".to_owned(),
                json!(status_count(metadata.get("generation"))?),
            ),
        ]))?;
        let conditions =
            upsert_condition(status.get("conditions").unwrap_or(&Value::Null), &condition)?;
        self.acknowledge(
            &body,
            Map::from_iter([
                (
                    "phase".to_owned(),
                    Value::String("AdmissionBlocked".to_owned()),
                ),
                ("conditions".to_owned(), Value::Array(conditions)),
            ]),
        )
        .await
    }

    /// `record_no_execution`: persist the proven no-effects admission seal
    /// and release truth (unallocated admission variant).
    async fn record_no_execution(&self, receipt: Map<String, Value>) -> Result<(), EvalError> {
        let validated = validate_no_execution(receipt, &self.uid)?;
        let body = self.read().await?;
        let status = EvalStatusWriter::live_status(&body)?;
        if let Some(existing) = status.get("noExecutionReceipt").filter(|v| !v.is_null()) {
            if existing == &validated {
                return Ok(());
            }
            return Err(EvalError::CustodyConflict(
                "eval status retains a different admission seal".to_owned(),
            ));
        }
        self.check_unallocated(&status)?;
        let (admission, reservation) = claim_admission_record(&status, &self.uid)?;
        if !is_true(admission.get("closed"))
            || !admission.contains_key("settlement")
            || validated.get("writerEpoch").and_then(Value::as_u64)
                != Some(
                    reservation
                        .as_ref()
                        .map_or(0, |reservation| reservation.writer_epoch),
                )
            || reservation.as_ref().is_some_and(|reservation| {
                validated.get("specSha256").and_then(Value::as_str)
                    != Some(reservation.spec_sha256.as_str())
            })
        {
            return Err(EvalError::CustodyConflict(
                "eval admission seal lacks closed and settled claim authority".to_owned(),
            ));
        }
        let phase = if validated.get("cause").and_then(Value::as_str) == Some("refused") {
            "Failed"
        } else {
            "Cancelled"
        };
        let conditions = match status.get("conditions") {
            None => Vec::new(),
            Some(Value::Array(conditions)) => conditions.clone(),
            Some(_) => {
                return Err(EvalError::CustodyConflict(
                    "eval status conditions are malformed".to_owned(),
                ));
            }
        };
        let filtered: Vec<Value> = conditions
            .into_iter()
            .filter(|entry| {
                entry.as_object().and_then(|entry| entry.get("type"))
                    != Some(&Value::String("AdmissionBlocked".to_owned()))
            })
            .collect();
        self.acknowledge(
            &body,
            Map::from_iter([
                ("noExecutionReceipt".to_owned(), validated),
                ("phase".to_owned(), Value::String(phase.to_owned())),
                ("resourcesReleased".to_owned(), Value::Bool(true)),
                ("conditions".to_owned(), Value::Array(filtered)),
            ]),
        )
        .await
    }
}

/// `validate_condition`: structurally validate an operator status condition
/// before persistence.
fn validate_condition(condition: Map<String, Value>) -> Result<Map<String, Value>, EvalError> {
    let kind = condition.get("type").and_then(Value::as_str);
    if !matches!(kind, Some(kind) if CONDITION_TYPES.contains(&kind))
        || !matches!(
            condition.get("status").and_then(Value::as_str),
            Some("True" | "False")
        )
    {
        return Err(EvalError::CustodyRejected(
            "eval status condition type is invalid".to_owned(),
        ));
    }
    if !is_json_int(condition.get("observedGeneration")) {
        return Err(EvalError::CustodyConflict(
            "eval status condition lacks observedGeneration".to_owned(),
        ));
    }
    if condition
        .get("reason")
        .and_then(Value::as_str)
        .is_none_or(|r| r.is_empty())
    {
        return Err(EvalError::CustodyConflict(
            "eval status condition requires a reason".to_owned(),
        ));
    }
    Ok(condition)
}

/// `_upsert_condition`: replace the matching condition type or append it.
/// Non-list input is treated as empty; non-object entries are the status
/// module's conflict. An exact match returns the original list unchanged.
fn upsert_condition(
    conditions: &Value,
    condition: &Map<String, Value>,
) -> Result<Vec<Value>, EvalError> {
    let entries = match conditions {
        Value::Array(entries) => entries.clone(),
        _ => Vec::new(),
    };
    let mut result = Vec::new();
    let mut replaced = false;
    for entry in &entries {
        let existing = status_object(Some(entry))?;
        if existing.get("type") == condition.get("type") {
            if existing == *condition {
                // Already persisted exactly.
                return Ok(entries);
            }
            result.push(Value::Object(condition.clone()));
            replaced = true;
        } else {
            result.push(entry.clone());
        }
    }
    if !replaced {
        result.push(Value::Object(condition.clone()));
    }
    Ok(result)
}

/// `_validate_no_execution`: shape-check the operator-authored no-execution
/// receipt; never mint results.
fn validate_no_execution(receipt: Map<String, Value>, uid: &str) -> Result<Value, EvalError> {
    let allowed: BTreeSet<&str> = [
        "schema",
        "evalUid",
        "specSha256",
        "submittedSpecSha256",
        "inputManifestSha256",
        "writerEpoch",
        "cause",
        "cleanupManifestSha256",
        "noExecution",
        "unresolvedResources",
    ]
    .into_iter()
    .collect();
    if !receipt
        .keys()
        .map(String::as_str)
        .all(|key| allowed.contains(key))
    {
        return Err(EvalError::CustodyConflict(
            "eval no-execution receipt has unknown fields".to_owned(),
        ));
    }
    let semantic = receipt.get("specSha256").filter(|value| !value.is_null());
    let submitted = receipt
        .get("submittedSpecSha256")
        .filter(|value| !value.is_null());
    if semantic.is_some() == submitted.is_some() {
        return Err(EvalError::CustodyConflict(
            "eval no-execution receipt binds exactly one spec identity".to_owned(),
        ));
    }
    if receipt.get("schema").and_then(Value::as_str) != Some(NO_EXECUTION_SCHEMA)
        || receipt.get("evalUid").and_then(Value::as_str) != Some(uid)
        || !matches!(
            receipt.get("cause").and_then(Value::as_str),
            Some(cause) if ADMISSION_CAUSES.contains(&cause)
        )
        || !is_true(receipt.get("noExecution"))
        || !json_is_zero(receipt.get("unresolvedResources"))
    {
        return Err(EvalError::CustodyConflict(
            "eval no-execution receipt binding differs".to_owned(),
        ));
    }
    status_digest(semantic.or(submitted))?;
    status_digest(receipt.get("inputManifestSha256"))?;
    status_digest(receipt.get("cleanupManifestSha256"))?;
    // `type(writerEpoch) is not int or writerEpoch < 0`.
    let epoch_valid = match receipt.get("writerEpoch") {
        Some(value) if value.is_i64() => value.as_i64().is_some_and(|epoch| epoch >= 0),
        Some(value) => value.is_u64(),
        None => false,
    };
    if !epoch_valid {
        return Err(EvalError::CustodyConflict(
            "eval no-execution writer epoch is invalid".to_owned(),
        ));
    }
    Ok(Value::Object(receipt))
}

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------

/// `eval_initialize._object`.
fn initialize_object(value: Option<&Value>) -> Result<Map<String, Value>, EvalError> {
    match value {
        Some(Value::Object(object)) => Ok(object.clone()),
        _ => Err(EvalError::CustodyRejected(
            "eval control manifest requires objects".to_owned(),
        )),
    }
}

/// `eval_initialize._text`.
fn initialize_text(value: Option<&Value>) -> Result<String, EvalError> {
    match value {
        Some(Value::String(text)) if !text.is_empty() => Ok(text.clone()),
        _ => Err(EvalError::CustodyRejected(
            "eval control manifest identity is incomplete".to_owned(),
        )),
    }
}

/// `_progress_body`: the operator-owned mutable progress object from admitted
/// identity, mirroring the workload anchor's epoch-independent metadata.
fn progress_body(allocation: &EvalAllocation) -> Result<Value, EvalError> {
    let materialized = &allocation.materialized;
    let slot = initialize_object(materialized.bootstrap.get("slot"))?;
    let anchor_metadata = initialize_object(materialized.workload_anchor.get("metadata"))?;
    Ok(json!({
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {
            "name": initialize_text(slot.get("progressName"))?,
            "namespace": initialize_text(initialize_object(slot.get("controlNamespace"))?.get("name"))?,
            "labels": initialize_object(anchor_metadata.get("labels"))?,
            "annotations": initialize_object(anchor_metadata.get("annotations"))?,
        },
        "data": {},
    }))
}

/// `initialize_eval_controller`: dispatch one admitted controller only after
/// every prerequisite UID is saved. A failed/ambiguous acknowledgement stops
/// the sequence; each auxiliary create has a durably reserved single POST and
/// retries only observe, never replay it.
async fn initialize_eval_controller(
    clients: &Clients,
    allocation: &EvalAllocation,
) -> Result<ApiIdentity, EvalError> {
    let status = EvalStatusWriter::new(&clients.client, allocation.clone())?;
    status.acknowledge_allocation().await?;
    let materialized = &allocation.materialized;
    let bootstrap = {
        let may_create = status.reserve_control_create("bootstrap").await?;
        let observed_uid = status.retained_control_uid("bootstrap").await?;
        immutable_config_map(
            clients,
            &materialized.bootstrap_config_map,
            may_create,
            observed_uid.as_deref(),
        )
        .await?
    };
    status
        .record_control_object("bootstrap", &bootstrap)
        .await?;
    let anchor = {
        let may_create = status.reserve_control_create("workloadAnchor").await?;
        let observed_uid = status.retained_control_uid("workloadAnchor").await?;
        immutable_config_map(
            clients,
            &materialized.workload_anchor,
            may_create,
            observed_uid.as_deref(),
        )
        .await?
    };
    status
        .record_control_object("workloadAnchor", &anchor)
        .await?;
    let lease = {
        let may_create = status.reserve_control_create("lease").await?;
        let observed_uid = status.retained_control_uid("lease").await?;
        persist_initial_lease(
            clients,
            &materialized.lease,
            may_create,
            observed_uid.as_deref(),
        )
        .await?
    };
    status.record_control_object("lease", &lease).await?;
    let progress = {
        // Python evaluates `_progress_body(allocation)` before
        // `reserve_control_create` (argument order): a malformed anchor
        // manifest fails BEFORE the single-POST reservation is recorded.
        let progress_body = progress_body(allocation)?;
        let may_create = status.reserve_control_create("progress").await?;
        let observed_uid = status.retained_control_uid("progress").await?;
        provision_mutable_config_map(clients, &progress_body, may_create, observed_uid.as_deref())
            .await?
    };
    status.record_control_object("progress", &progress).await?;
    let intent = {
        let may_create = status.reserve_control_create("intent").await?;
        let observed_uid = status.retained_control_uid("intent").await?;
        persist_role_intent(clients, materialized, may_create, observed_uid.as_deref()).await?
    };
    status.record_control_object("intent", &intent).await?;
    let pod = {
        let observed_uid = status.retained_control_uid("pod").await?;
        create_role_pod(clients, materialized, &intent, observed_uid.as_deref()).await?
    };
    status.record_control_object("pod", &pod).await?;
    Ok(pod)
}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

/// `_CLEANUP_MANIFEST_SCHEMA`.
const CLEANUP_MANIFEST_SCHEMA: &str = "aiperf.eval.operator-cleanup-manifest/1";

/// `_status(plain)`: the status object, or empty for absent/non-object.
fn lifecycle_status(plain: &Value) -> Map<String, Value> {
    plain
        .get("status")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default()
}

/// `_spec(plain)`.
fn lifecycle_spec(plain: &Value) -> Map<String, Value> {
    plain
        .get("spec")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default()
}

/// `_generation(plain)`: `metadata.generation` when an integer, else 1.
fn lifecycle_generation(plain: &Value) -> i64 {
    plain
        .get("metadata")
        .and_then(|metadata| metadata.get("generation"))
        .and_then(Value::as_i64)
        .unwrap_or(1)
}

/// The cycle's timestamp in the operator's RFC 3339 spelling,
/// from the injected clock.
fn lifecycle_timestamp(ctx: &HandlerContext) -> String {
    let nanos = ctx.clock().now_utc_ns();
    let seconds = nanos.div_euclid(1_000_000_000);
    let subsec = nanos.rem_euclid(1_000_000_000);
    chrono::DateTime::from_timestamp(seconds, u32::try_from(subsec).unwrap_or(0))
        .map(crate::operator::handlers::reconcile::timestamp::format_timestamp)
        .unwrap_or_default()
}

/// `_writer_terminated`: the recorded termination binds the current writer
/// epoch.
fn writer_terminated(status: &Map<String, Value>) -> bool {
    status
        .get("writerTermination")
        .and_then(Value::as_object)
        .is_some_and(|termination| {
            match (termination.get("epoch"), status.get("writerEpoch")) {
                // Python `dict.get(...) == dict.get(...)`: both absent (or
                // null) are equal; numbers coerce (`True == 1`).
                (a, b) if a.is_none_or(Value::is_null) && b.is_none_or(Value::is_null) => true,
                (Some(a), Some(b)) => python_scalar_eq(a, b),
                _ => false,
            }
        })
}

/// Retained semantic identity survives operator restarts and completed writers.
/// Missing identity on an allocated run is an error, never permission to rebind.
fn retained_spec_digest(body: &Value) -> Result<Option<&Value>, EvalError> {
    let binding = body
        .pointer("/status/allocation")
        .or_else(|| body.pointer("/status/claimAdmission/reservation"));
    let Some(binding) = binding else {
        return Ok(None);
    };
    let digest = binding.get("specSha256");
    status_digest(digest)?;
    Ok(digest)
}

/// Validate direct spec edits with the owning native contract, before allowing
/// reconcile to acknowledge them. This does not undo an API-persisted edit:
/// CEL cannot price unbounded task environment names. Cleanup remains available.
pub async fn on_spec_update(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let previous = args
        .old
        .as_ref()
        .as_ref()
        .filter(|previous| previous.is_object())
        .ok_or_else(|| HandlerError::permanent("eval spec update lacks its previous spec"))?;
    let expected = retained_spec_digest(&args.body)
        .map_err(|error| HandlerError::permanent(error.to_string()))?;
    match materialize_admission_digest_with_update(ctx, &args.body, None, Some(previous), expected)
        .await
    {
        Ok(_) => Ok(None),
        Err(EvalError::MaterializationRejected(reason)) => Err(HandlerError::permanent(reason)),
        Err(error) => flow_outcome(ctx, Err(error.into())),
    }
}

/// `reconcile` entry (`@kopf.on.create` + `@kopf.on.resume`): admit, then
/// dispatch the initial controller once.
pub async fn reconcile(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let body = (*args.body).clone();
    flow_outcome(ctx, reconcile_flow(ctx, &body).await)
}

async fn reconcile_flow(ctx: &HandlerContext, plain: &Value) -> FlowResult<()> {
    let status = lifecycle_status(plain);
    let spec = lifecycle_spec(plain);
    if is_true(status.get("resourcesReleased")) {
        return delete_flow(ctx, plain).await;
    }
    if plain
        .get("metadata")
        .and_then(|metadata| metadata.get("deletionTimestamp"))
        .is_some_and(|value| !value.is_null())
    {
        return delete_flow(ctx, plain).await;
    }
    if is_true(spec.get("cancel")) {
        return cancel_flow(ctx, plain).await;
    }
    if !status.contains_key("allocation") {
        return fresh_admission(ctx, plain).await;
    }
    // `requested = spec.get("resumeEpoch") or 0`; a truthy non-integer is not
    // a resume request (Python's `isinstance(requested, int) and requested >
    // 0`; `True` counts as 1).
    let requested = spec
        .get("resumeEpoch")
        .filter(|value| value_is_truthy(value))
        .cloned()
        .unwrap_or(Value::from(0));
    let is_resume = requested == Value::Bool(true)
        || requested.as_i64().is_some_and(|value| value > 0)
        || requested.as_u64().is_some_and(|value| value > 0);
    if is_resume {
        return resume_refusal(ctx, plain).await;
    }
    if let Some(expected) = retained_spec_digest(plain)? {
        materialize_admission_digest_with_update(ctx, plain, None, None, Some(expected)).await?;
    }
    ensure_initialized(ctx, plain).await
}

/// `on_cancel` entry (`@kopf.on.update(field="spec.cancel")`): truthful
/// cancellation — a durable request, never a Pod deletion first.
pub async fn on_cancel(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let body = (*args.body).clone();
    flow_outcome(
        ctx,
        async {
            if !is_true(lifecycle_spec(&body).get("cancel")) {
                return Ok(());
            }
            cancel_flow(ctx, &body).await
        }
        .await,
    )
}

/// `on_resume` entry (`@kopf.on.update(field="spec.resumeEpoch")`): refuse an
/// explicit resume request; the operator never redispatches a writer.
pub async fn on_resume(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let body = (*args.body).clone();
    flow_outcome(
        ctx,
        async {
            let status = lifecycle_status(&body);
            let spec = lifecycle_spec(&body);
            if is_true(spec.get("cancel")) || !status.contains_key("allocation") {
                return Ok(());
            }
            let requested = spec
                .get("resumeEpoch")
                .filter(|value| value_is_truthy(value))
                .cloned()
                .unwrap_or(Value::from(0));
            let is_resume = requested == Value::Bool(true)
                || requested.as_i64().is_some_and(|value| value > 0)
                || requested.as_u64().is_some_and(|value| value > 0);
            if !is_resume {
                return Ok(());
            }
            resume_refusal(ctx, &body).await
        }
        .await,
    )
}

/// `on_delete` entry (`@kopf.on.delete`): release the finalizer only behind
/// validated release/no-execution truth.
pub async fn on_delete(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let body = (*args.body).clone();
    flow_outcome(ctx, delete_flow(ctx, &body).await)
}

/// `observe` entry (`@kopf.timer`): project validated receipts and exact
/// writer termination into status. Absence of any object is never treated as
/// termination, sealing or release.
pub async fn observe(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let body = (*args.body).clone();
    flow_outcome(ctx, observe_flow(ctx, &body).await)
}

async fn observe_flow(ctx: &HandlerContext, plain: &Value) -> FlowResult<()> {
    let status = lifecycle_status(plain);
    if !status.contains_key("allocation") {
        let claim_admission = status.get("claimAdmission");
        if claim_admission
            .and_then(Value::as_object)
            .is_some_and(|record| is_true(record.get("closed")))
        {
            let deleting = plain
                .get("metadata")
                .and_then(|metadata| metadata.get("deletionTimestamp"))
                .is_some_and(|value| !value.is_null());
            let default = if deleting { "deleted" } else { "cancelled" };
            // `(status.get("noExecutionReceipt") or {}).get("cause", default)`:
            // a falsy receipt behaves as absent; a truthy non-object is the
            // Python AttributeError path, an uncaught failure.
            let cause = match status.get("noExecutionReceipt") {
                Some(Value::Object(receipt)) => receipt
                    .get("cause")
                    .cloned()
                    .unwrap_or(Value::String(default.to_owned())),
                Some(value) if value_is_truthy(value) => {
                    return Err(EvalError::Unexpected(
                        "'str' object has no attribute 'get'".to_owned(),
                    )
                    .into());
                }
                _ => Value::String(default.to_owned()),
            };
            return no_execution(ctx, plain, &cause).await;
        }
        return Ok(());
    }
    let clients = Clients::new(ctx.client());
    let writer = EvalStatusWriter::from_acknowledged(ctx.client(), plain)?;
    let fresh = writer.read().await?;
    let current = EvalStatusWriter::live_status(&fresh)?;
    if !is_true(current.get("resourcesReleased"))
        && retained_admission_fence(
            &current,
            fresh
                .get("metadata")
                .and_then(|metadata| metadata.get("uid"))
                .and_then(Value::as_str)
                .unwrap_or_default(),
        )?
        .is_some()
    {
        let deleting = fresh
            .get("metadata")
            .and_then(|metadata| metadata.get("deletionTimestamp"))
            .is_some_and(|value| !value.is_null());
        let cancelled = is_true(lifecycle_spec(&fresh).get("cancel"));
        let cause = if deleting {
            "deleted"
        } else if cancelled {
            "cancelled"
        } else {
            "refused"
        };
        return allocated_no_execution(ctx, &clients, &fresh, &json!(cause)).await;
    }
    observe_receipts(ctx, &clients, &fresh, &writer).await?;
    let refreshed = EvalStatusWriter::live_status(&writer.read().await?)?;
    observe_writer(ctx, &clients, plain, &writer, &refreshed).await
}

/// `_fresh_admission`: admit the slot, dispatch the controller, and publish
/// writer identity.
async fn fresh_admission(ctx: &HandlerContext, plain: &Value) -> FlowResult<()> {
    let clients = Clients::new(ctx.client());
    let metadata = plain.get("metadata").cloned().unwrap_or(Value::Null);
    let admission = EvalAdmissionStatus::new(
        ctx.client(),
        metadata
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default(),
        metadata
            .get("namespace")
            .and_then(Value::as_str)
            .unwrap_or_default(),
        metadata
            .get("uid")
            .and_then(Value::as_str)
            .unwrap_or_default(),
    );
    let allocation = match prepare_eval_allocation(ctx, &clients, plain, &admission).await {
        Ok(allocation) => allocation,
        Err(EvalError::ClaimUnresolved(_)) => {
            admission
                .mark_admission_blocked(
                    "claim acquisition outcome unresolved; cancel or delete to settle",
                )
                .await?;
            return Err(retry("eval claim acquisition outcome remains unresolved"));
        }
        Err(
            error @ (EvalError::SlotDenied(_)
            | EvalError::SlotOccupied(_)
            | EvalError::CustodyRejected(_)
            | EvalError::MaterializationRejected(_)),
        ) => {
            admission
                .mark_admission_blocked(&bounded_reason(&error.to_string()))
                .await?;
            return Ok(());
        }
        Err(error @ (EvalError::CustodyConflict(_) | EvalError::ControllerMayHaveStarted(_))) => {
            return Err(retry(format!(
                "eval admission custody retry: {}",
                bounded_reason(&error.to_string())
            )));
        }
        Err(error) => return Err(error.into()),
    };
    let pod = initialize_eval_controller(&clients, &allocation).await?;
    let writer = EvalStatusWriter::new(&clients.client, allocation)?;
    writer.record_writer("controller", &pod).await?;
    Ok(())
}

/// `_ensure_initialized`: idempotently complete initial dispatch after an
/// operator restart.
async fn ensure_initialized(ctx: &HandlerContext, plain: &Value) -> FlowResult<()> {
    let status = lifecycle_status(plain);
    if status.get("writer").is_some_and(Value::is_object) && writer_terminated(&status) {
        // The current writer is finished; custody continues elsewhere.
        return Ok(());
    }
    let clients = Clients::new(ctx.client());
    let metadata = status_object(plain.get("metadata")).map_err(|_| {
        // Python indexes `plain["metadata"]` directly: KeyError when absent.
        EvalError::Unexpected("'metadata'".to_owned())
    })?;
    let admission = EvalAdmissionStatus::new(
        ctx.client(),
        &status_text(metadata.get("name"))
            .map_err(|_| EvalError::Unexpected("'name'".to_owned()))?,
        &status_text(metadata.get("namespace"))
            .map_err(|_| EvalError::Unexpected("'namespace'".to_owned()))?,
        &status_text(metadata.get("uid")).map_err(|_| EvalError::Unexpected("'uid'".to_owned()))?,
    );
    let allocation = prepare_eval_allocation(ctx, &clients, plain, &admission).await?;
    let pod = initialize_eval_controller(&clients, &allocation).await?;
    let writer = EvalStatusWriter::new(&clients.client, allocation)?;
    writer.record_writer("controller", &pod).await?;
    Ok(())
}

/// `_cancel_flow`: drive a cancellation request without ever deleting role
/// Pods first.
async fn cancel_flow(ctx: &HandlerContext, plain: &Value) -> FlowResult<()> {
    let status = lifecycle_status(plain);
    if matches!(
        status.get("phase").and_then(Value::as_str),
        Some(phase) if TERMINAL_PHASES.contains(&phase)
    ) {
        return Ok(());
    }
    if !status.contains_key("allocation") {
        return no_execution(ctx, plain, &json!("cancelled")).await;
    }
    let clients = Clients::new(ctx.client());
    let writer = EvalStatusWriter::from_acknowledged(ctx.client(), plain)?;
    // Fresh fence/termination ordering.
    let plain = writer.read().await?;
    let status = EvalStatusWriter::live_status(&plain)?;
    let uid = plain
        .get("metadata")
        .and_then(|metadata| metadata.get("uid"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    if retained_admission_fence(&status, &uid)?.is_some() {
        return allocated_no_execution(ctx, &clients, &plain, &json!("cancelled")).await;
    }
    if is_true(status.get("resultsSealed")) {
        // Sealed; release custody continues through observation.
        return Ok(());
    }
    if writer_terminated(&status) {
        // No custodian runs: the unsealed run keeps its custody visible and
        // unresolved rather than fabricating a cancellation seal.
        return continue_after_termination(ctx, &clients, &plain, &status).await;
    }
    // Race native admission with a positive Lease fence. Pod phase alone
    // proves nothing; a native acquisition winner owns ordinary draining.
    match allocated_no_execution(ctx, &clients, &plain, &json!("cancelled")).await {
        Ok(()) => Ok(()),
        Err(FlowError::Eval(EvalError::ControllerMayHaveStarted(_))) => {
            // The native controller watches spec.cancel and seals truthfully;
            // the operator only records the drain and never deletes the
            // writer Pod.
            writer.mark_draining().await?;
            Ok(())
        }
        Err(other) => Err(other),
    }
}

/// `_delete_flow`: release the deletion finalizer only behind validated
/// release evidence.
async fn delete_flow(ctx: &HandlerContext, plain: &Value) -> FlowResult<()> {
    let status = lifecycle_status(plain);
    if is_true(status.get("resourcesReleased")) {
        if status.get("allocation").is_some_and(Value::is_object)
            && (status.get("releaseReceipt").is_some_and(|v| !v.is_null())
                || status
                    .get("noExecutionReceipt")
                    .is_some_and(|v| !v.is_null()))
        {
            let clients = Clients::new(ctx.client());
            retire_terminal_eval_anchors(ctx, &clients, plain).await?;
            release_terminal_eval_claim(ctx, &clients, plain).await?;
        } else if !status.contains_key("allocation") {
            no_execution(ctx, plain, &json!("deleted")).await?;
        }
        return Ok(());
    }
    if !status.contains_key("allocation") {
        return no_execution(ctx, plain, &json!("deleted")).await;
    }
    let clients = Clients::new(ctx.client());
    let writer = EvalStatusWriter::from_acknowledged(ctx.client(), plain)?;
    let plain = writer.read().await?;
    let status = EvalStatusWriter::live_status(&plain)?;
    let uid = plain
        .get("metadata")
        .and_then(|metadata| metadata.get("uid"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    if retained_admission_fence(&status, &uid)?.is_some() {
        return allocated_no_execution(ctx, &clients, &plain, &json!("deleted")).await;
    }
    if !is_true(status.get("resultsSealed")) {
        if writer_terminated(&status) {
            // Terminated unsealed writer: honest unresolved custody; the operator
            // starts no custodian, so deletion stays blocked and visible.
            continue_after_termination(ctx, &clients, &plain, &status).await?;
        } else {
            match allocated_no_execution(ctx, &clients, &plain, &json!("deleted")).await {
                Ok(()) => return Ok(()),
                Err(FlowError::Eval(EvalError::ControllerMayHaveStarted(_))) => {
                    writer.mark_draining().await?;
                }
                Err(other) => return Err(other),
            }
        }
    }
    Err(retry("eval deletion awaits a validated release receipt"))
}

/// `_resume_refusal`: refuse resume explicitly — visible status, no epoch, no
/// redispatch.
async fn resume_refusal(ctx: &HandlerContext, plain: &Value) -> FlowResult<()> {
    let status = lifecycle_status(plain);
    if matches!(
        status.get("phase").and_then(Value::as_str),
        Some(phase) if TERMINAL_PHASES.contains(&phase)
    ) || is_true(status.get("resultsSealed"))
    {
        // A sealed or terminal run has nothing to resume.
        return Ok(());
    }
    let writer = EvalStatusWriter::from_acknowledged(ctx.client(), plain)?;
    if writer_terminated(&status) && status.get("phase").and_then(Value::as_str) != Some("Draining")
    {
        writer.mark_resume_required().await?;
    }
    writer
        .record_condition(Map::from_iter([
            ("type".to_owned(), Value::String("CleanupUncertain".to_owned())),
            ("status".to_owned(), Value::String("True".to_owned())),
            (
                "reason".to_owned(),
                Value::String(
                    "ResumeUnsupported: fenced resume/recovery is not supported; delete and recreate the AIPerfEval".to_owned(),
                ),
            ),
            (
                "observedGeneration".to_owned(),
                json!(lifecycle_generation(plain)),
            ),
            (
                "lastTransitionTime".to_owned(),
                Value::String(lifecycle_timestamp(ctx)),
            ),
        ]))
        .await?;
    Ok(())
}

/// `_observe_receipts`: project result truth independently of retryable
/// terminal control handoff. The release handoff runs in Python's `finally`:
/// its failure replaces an in-flight projection failure.
async fn observe_receipts(
    ctx: &HandlerContext,
    clients: &Clients,
    plain: &Value,
    writer: &EvalStatusWriter,
) -> FlowResult<()> {
    let projection = project_receipts(ctx, clients, plain, writer).await;
    // finally: independently acknowledged release.
    let fresh = writer.read().await?;
    let status = EvalStatusWriter::live_status(&fresh)?;
    if is_true(status.get("resourcesReleased")) {
        release_terminal_eval_claim(ctx, clients, &fresh).await?;
    }
    projection
}

/// `_project_receipts`: validate native receipts and project their status;
/// never infer from absence.
async fn project_receipts(
    ctx: &HandlerContext,
    clients: &Clients,
    plain: &Value,
    writer: &EvalStatusWriter,
) -> FlowResult<()> {
    let mut status = lifecycle_status(plain);
    if is_true(status.get("resourcesReleased"))
        && (status
            .get("noExecutionReceipt")
            .is_some_and(|v| !v.is_null())
            || has_complete_result_projection(&status))
    {
        return Ok(());
    }
    let allocation = status.get("allocation").cloned().unwrap_or(Value::Null);
    let custody = status.get("controlCustody").cloned().unwrap_or(Value::Null);
    let bootstrap_ref = custody.get("bootstrap").and_then(Value::as_object).cloned();
    let Some(bootstrap_ref) = bootstrap_ref else {
        return Ok(());
    };
    let control_namespace = allocation
        .get("controlNamespace")
        .and_then(|control| control.get("name"))
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or(EvalError::CustodyConflict(
            "eval allocation lacks a control namespace".to_owned(),
        ))?
        .to_owned();
    let bootstrap_name = bootstrap_ref
        .get("name")
        .ok_or_else(|| EvalError::Unexpected("'name'".to_owned()))?
        .as_str()
        .unwrap_or_default()
        .to_owned();
    let bootstrap_namespace = bootstrap_ref
        .get("namespace")
        .ok_or_else(|| EvalError::Unexpected("'namespace'".to_owned()))?
        .as_str()
        .unwrap_or_default()
        .to_owned();
    let bootstrap =
        match read_object(&clients.config_maps(&bootstrap_namespace), &bootstrap_name).await {
            Ok(value) => value,
            Err(kube::Error::Api(error)) if error.code == 404 => {
                tracing::warn!(
                    "eval bootstrap evidence vanished for {bootstrap_name}; custody retained"
                );
                return Ok(());
            }
            Err(kube::Error::Api(_)) => {
                return Err(retry("eval receipt observation is unavailable"));
            }
            Err(error) => return Err(unexpected_transport(error).into()),
        };
    if bootstrap
        .get("metadata")
        .and_then(|metadata| metadata.get("uid"))
        != bootstrap_ref.get("uid")
    {
        return Err(retry("eval bootstrap custody diverged; retrying"));
    }
    let identity_digest = bootstrap
        .get("metadata")
        .and_then(|metadata| metadata.get("labels"))
        .and_then(|labels| labels.get(IDENTITY_LABEL))
        .and_then(Value::as_str)
        .filter(|digest| !digest.is_empty());
    let Some(identity_digest) = identity_digest else {
        return Err(retry("eval bootstrap identity label is unavailable"));
    };
    let listed = clients
        .config_maps(&control_namespace)
        .list(&ListParams::default().labels(&format!("{IDENTITY_LABEL}={identity_digest}")))
        .await;
    let listed = match listed {
        Ok(listed) => listed,
        Err(kube::Error::Api(_)) => return Err(retry("eval receipt listing is unavailable")),
        Err(error) => return Err(unexpected_transport(error).into()),
    };
    let mut candidates: Vec<(String, ApiIdentity, String)> = listed
        .items
        .iter()
        .map(crate::operator::engine::client::object_to_value)
        .filter_map(|body| receipt_candidate(&body, identity_digest))
        .collect();
    // `(kind != "result", name)`: results first, then by name.
    candidates.sort_by(|left, right| {
        (left.0 != "result", &left.1.name).cmp(&(right.0 != "result", &right.1.name))
    });
    for (kind, identity, receipt_json) in candidates {
        if kind == "result" && has_complete_result_projection(&status) {
            continue;
        }
        if kind == "release" && is_true(status.get("resourcesReleased")) {
            continue;
        }
        let current_writer = status.get("writer").and_then(Value::as_object);
        let writer_epoch = status.get("writerEpoch").and_then(Value::as_u64);
        let pod_uid = current_writer
            .and_then(|writer| writer.get("podUid"))
            .and_then(Value::as_str)
            .filter(|uid| !uid.is_empty());
        let (Some(current_writer), Some(writer_epoch), Some(pod_uid)) =
            (current_writer, writer_epoch, pod_uid)
        else {
            return Err(EvalError::CustodyConflict(
                "eval receipt lacks the acknowledged writer".to_owned(),
            )
            .into());
        };
        if current_writer.get("epoch") != status.get("writerEpoch") {
            return Err(EvalError::CustodyConflict(
                "eval receipt lacks the acknowledged writer".to_owned(),
            )
            .into());
        }
        let receipt = validate_eval_receipt(
            ctx,
            plain,
            allocation
                .get("specSha256")
                .and_then(Value::as_str)
                .ok_or(EvalError::Unexpected("'specSha256'".to_owned()))?,
            allocation
                .get("slotSha256")
                .and_then(Value::as_str)
                .ok_or(EvalError::Unexpected("'slotSha256'".to_owned()))?,
            writer_epoch,
            pod_uid,
            &kind,
            &identity,
            &receipt_json,
        )
        .await;
        let receipt = match receipt {
            Ok(receipt) => receipt,
            Err(EvalError::ReceiptRejected(error)) => {
                tracing::warn!(
                    kind = %kind,
                    name = %identity.name,
                    error = %error,
                    "eval receipt rejected"
                );
                continue;
            }
            Err(error @ (EvalError::ReceiptTransport(_) | EvalError::ReceiptProtocol(_))) => {
                return Err(retry(format!(
                    "eval {kind} receipt validation failed: {error}"
                )));
            }
            Err(other) => return Err(other.into()),
        };
        if kind == "result" {
            writer.record_result_receipt(&identity, receipt).await?;
        } else {
            writer.record_release_receipt(&identity, receipt).await?;
        }
        status = EvalStatusWriter::live_status(&writer.read().await?)?;
    }
    Ok(())
}

/// `_observe_writer`: record exact writer termination and drive custody
/// transitions.
async fn observe_writer(
    ctx: &HandlerContext,
    clients: &Clients,
    plain: &Value,
    writer: &EvalStatusWriter,
    status: &Map<String, Value>,
) -> FlowResult<()> {
    let Some(current) = status.get("writer").and_then(Value::as_object) else {
        return Ok(());
    };
    let Some(pod_ref) = current.get("pod").and_then(Value::as_object) else {
        return Err(EvalError::CustodyConflict(
            "eval writer custody lacks its Pod identity".to_owned(),
        )
        .into());
    };
    let identity = ApiIdentity {
        name: pod_ref
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        namespace: pod_ref
            .get("namespace")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        uid: pod_ref
            .get("uid")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
    };
    let pod = match read_object(&clients.pods(&identity.namespace), &identity.name).await {
        Ok(pod) => pod,
        Err(kube::Error::Api(error)) if error.code == 404 => {
            // Absence is never termination evidence; custody is retained.
            return Ok(());
        }
        Err(kube::Error::Api(_)) => {
            return Err(retry("eval writer Pod observation is unavailable"));
        }
        Err(error) => return Err(unexpected_transport(error).into()),
    };
    let metadata = pod.get("metadata").cloned().unwrap_or(Value::Null);
    if metadata.get("uid").and_then(Value::as_str) != Some(identity.uid.as_str()) {
        return Err(retry("eval writer Pod identity diverged; retrying"));
    }
    let pod_status = pod.get("status").cloned().unwrap_or(Value::Null);
    let phase = pod_status.get("phase").and_then(Value::as_str);
    if phase == Some("Running")
        && status.get("phase").and_then(Value::as_str) == Some("Initializing")
    {
        writer.mark_running().await?;
        return Ok(());
    }
    if !matches!(phase, Some("Succeeded" | "Failed")) {
        return Ok(());
    }
    let container_statuses = pod_status
        .get("containerStatuses")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut containers = Vec::new();
    for entry in &container_statuses {
        let Some(entry) = entry.as_object() else {
            return Err(
                EvalError::Unexpected("'str' object has no attribute 'get'".to_owned()).into(),
            );
        };
        // `(entry.get("state") or {}).get("terminated")`: a falsy state, a
        // state without `terminated`, AND an explicit `terminated: null` all
        // mean "not termination" (Python's `is None`).
        let state = entry
            .get("state")
            .filter(|state| value_is_truthy(state))
            .and_then(|state| state.get("terminated"))
            .filter(|state| !state.is_null())
            .cloned();
        let Some(state) = state else {
            // A container still running/waiting is not termination.
            return Ok(());
        };
        let text_or_empty = |key: &str| {
            state
                .get(key)
                .filter(|value| value_is_truthy(value))
                .cloned()
                .unwrap_or(Value::String(String::new()))
        };
        containers.push(json!({
            "name": entry.get("name"),
            "state": "terminated",
            "exitCode": state.get("exitCode"),
            "reason": text_or_empty("reason"),
            "startedAt": text_or_empty("startedAt"),
            "finishedAt": text_or_empty("finishedAt"),
        }));
    }
    if writer_terminated(status) {
        // Termination is already recorded; a prior attempt may have failed
        // before the finalizer release, so reconcile that before moving on.
        let finalizers = metadata
            .get("finalizers")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if finalizers
            .iter()
            .any(|value| value.as_str() == Some(ROLE_POD_FINALIZER))
        {
            release_role_pod_finalizer(clients, &identity).await?;
        }
        return continue_after_termination(ctx, clients, plain, status).await;
    }
    let epoch = current
        .get("epoch")
        .cloned()
        .ok_or(EvalError::Unexpected("'epoch'".to_owned()))?;
    let node_name = pod
        .get("spec")
        .filter(|spec| value_is_truthy(spec))
        .and_then(|spec| spec.get("nodeName"))
        .filter(|value| value_is_truthy(value))
        .cloned()
        .unwrap_or(Value::String(String::new()));
    let record = Map::from_iter([
        ("epoch".to_owned(), epoch),
        ("podUid".to_owned(), Value::String(identity.uid.clone())),
        ("pod".to_owned(), identity.status_value()),
        ("nodeName".to_owned(), node_name),
        ("containers".to_owned(), Value::Array(containers)),
        (
            "observedGeneration".to_owned(),
            json!(lifecycle_generation(plain)),
        ),
        (
            "recordedAt".to_owned(),
            Value::String(lifecycle_timestamp(ctx)),
        ),
    ]);
    writer.record_writer_termination(record).await?;
    release_role_pod_finalizer(clients, &identity).await?;
    let refreshed = EvalStatusWriter::live_status(&writer.read().await?)?;
    continue_after_termination(ctx, clients, plain, &refreshed).await
}

/// `_continue_after_termination`: record honest post-termination custody;
/// it starts no successor writer.
async fn continue_after_termination(
    ctx: &HandlerContext,
    clients: &Clients,
    plain: &Value,
    status: &Map<String, Value>,
) -> FlowResult<()> {
    let spec = lifecycle_spec(plain);
    let deleting = plain
        .get("metadata")
        .and_then(|metadata| metadata.get("deletionTimestamp"))
        .is_some_and(|value| !value.is_null());
    let writer = EvalStatusWriter::from_acknowledged(&clients.client, plain)?;
    if is_true(status.get("resourcesReleased")) {
        return Ok(());
    }
    if !is_true(status.get("resultsSealed"))
        && status.get("noExecutionReceipt").is_none_or(Value::is_null)
    {
        if !deleting && !is_true(spec.get("cancel")) {
            writer.mark_resume_required().await?;
        }
        writer
            .record_condition(Map::from_iter([
                ("type".to_owned(), Value::String("CleanupUncertain".to_owned())),
                ("status".to_owned(), Value::String("True".to_owned())),
                (
                    "reason".to_owned(),
                    Value::String(
                        "WriterTerminatedUnsealed: the controller exited before sealing; custody is retained and recovery is unsupported".to_owned(),
                    ),
                ),
                (
                    "observedGeneration".to_owned(),
                    json!(lifecycle_generation(plain)),
                ),
                (
                    "lastTransitionTime".to_owned(),
                    Value::String(lifecycle_timestamp(ctx)),
                ),
            ]))
            .await?;
        return Ok(());
    }
    if status.get("releaseReceipt").is_none_or(Value::is_null) {
        writer
            .record_condition(Map::from_iter([
                ("type".to_owned(), Value::String("CleanupUncertain".to_owned())),
                ("status".to_owned(), Value::String("True".to_owned())),
                (
                    "reason".to_owned(),
                    Value::String(
                        "ReleasePending: the writer exited before publishing a release receipt; custody is retained".to_owned(),
                    ),
                ),
                (
                    "observedGeneration".to_owned(),
                    json!(lifecycle_generation(plain)),
                ),
                (
                    "lastTransitionTime".to_owned(),
                    Value::String(lifecycle_timestamp(ctx)),
                ),
            ]))
            .await?;
    }
    Ok(())
}

/// `_cleanup_manifest`.
fn cleanup_manifest(uid: &str, writer_epoch: u64, intents: Vec<Value>) -> Value {
    json!({
        "schema": CLEANUP_MANIFEST_SCHEMA,
        "evalUid": uid,
        "writerEpoch": writer_epoch,
        "intents": intents,
    })
}

/// `_no_execution_receipt`: the operator-authored proven-no-effects seal.
fn no_execution_receipt(
    uid: &str,
    digest: &Map<String, Value>,
    cause: &Value,
    writer_epoch: u64,
    intents: Vec<Value>,
) -> Map<String, Value> {
    let manifest = cleanup_manifest(uid, writer_epoch, intents);
    let cleanup_digest = hex(&Sha256::digest(manifest.to_string()));
    let mut receipt = Map::from_iter([
        (
            "schema".to_owned(),
            Value::String(NO_EXECUTION_SCHEMA.to_owned()),
        ),
        ("evalUid".to_owned(), Value::String(uid.to_owned())),
        (
            "inputManifestSha256".to_owned(),
            digest
                .get("inputManifestSha256")
                .cloned()
                .unwrap_or(Value::Null),
        ),
        ("writerEpoch".to_owned(), json!(writer_epoch)),
        ("cause".to_owned(), cause.clone()),
        (
            "cleanupManifestSha256".to_owned(),
            Value::String(cleanup_digest),
        ),
        ("noExecution".to_owned(), Value::Bool(true)),
        ("unresolvedResources".to_owned(), json!(0)),
    ]);
    // The spec identity key is appended last, matching the Python dict order.
    if let Some(spec) = digest.get("specSha256").filter(|value| !value.is_null()) {
        receipt.insert("specSha256".to_owned(), spec.clone());
    } else {
        receipt.insert(
            "submittedSpecSha256".to_owned(),
            digest
                .get("submittedSpecSha256")
                .cloned()
                .unwrap_or(Value::Null),
        );
    }
    receipt
}

/// `_slot_descriptor`: read the immutable slot descriptor referenced by the
/// admitted spec.
async fn slot_descriptor(clients: &Clients, plain: &Value) -> FlowResult<Map<String, Value>> {
    // `(spec.get("runtime") or {}).get("slot") or {}`: falsy intermediates
    // behave as empty objects.
    let falsy_empty = |value: Option<&Value>| match value {
        Some(value) if value_is_truthy(value) => value.as_object().cloned(),
        _ => None,
    };
    let spec = lifecycle_spec(plain);
    let reference = falsy_empty(spec.get("runtime"))
        .and_then(|runtime| falsy_empty(runtime.get("slot")))
        .unwrap_or_default();
    let descriptor = reference
        .get("object")
        .filter(|value| value_is_truthy(value))
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let namespace = reference.get("namespace").and_then(Value::as_str);
    let name = descriptor.get("name").and_then(Value::as_str);
    let (Some(namespace), Some(name)) = (namespace, name) else {
        return Err(
            EvalError::CustodyRejected("eval slot reference is incomplete".to_owned()).into(),
        );
    };
    let live = match read_object(&clients.config_maps(namespace), name).await {
        Ok(live) => live,
        Err(kube::Error::Api(_)) => return Err(retry("eval slot descriptor is unavailable")),
        Err(error) => return Err(unexpected_transport(error).into()),
    };
    let data = live
        .get("data")
        .filter(|value| value_is_truthy(value))
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let raw = data.get("slot.json").and_then(Value::as_str);
    let Some(raw) = raw else {
        return Err(EvalError::CustodyRejected(
            "eval slot descriptor document is missing".to_owned(),
        )
        .into());
    };
    // Python lets `orjson.loads` raise (an uncaught ValueError) here.
    let document: Value =
        serde_json::from_str(raw).map_err(|error| EvalError::Unexpected(format!("{error}")))?;
    match document {
        Value::Object(document) => Ok(document),
        _ => Err(
            EvalError::CustodyRejected("eval slot descriptor document is invalid".to_owned())
                .into(),
        ),
    }
}

/// `_no_execution`: proven no-effects admission seal — the finalizer's only
/// shortcut.
async fn no_execution(ctx: &HandlerContext, plain: &Value, cause: &Value) -> FlowResult<()> {
    let metadata = plain.get("metadata").cloned().unwrap_or(Value::Null);
    let status = lifecycle_status(plain);
    let clients = Clients::new(ctx.client());
    if status.contains_key("allocation") {
        return allocated_no_execution(ctx, &clients, plain, cause).await;
    }
    let admission = EvalAdmissionStatus::new(
        ctx.client(),
        metadata
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default(),
        metadata
            .get("namespace")
            .and_then(Value::as_str)
            .unwrap_or_default(),
        metadata
            .get("uid")
            .and_then(Value::as_str)
            .unwrap_or_default(),
    );
    let mut fresh = admission.close_claim_admission().await?;
    let mut status = EvalStatusWriter::live_status(&fresh)?;
    if status.contains_key("allocation") {
        return allocated_no_execution(ctx, &clients, &fresh, cause).await;
    }
    let uid = metadata
        .get("uid")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let (mut record, mut reservation) = claim_admission_record(&status, &uid)?;
    if !record.contains_key("settlement") {
        let settlement = settle_unallocated_claim(ctx, &clients, &fresh).await?;
        let Some(settlement) = settlement.as_object() else {
            return Err(EvalError::Unexpected("settlement is not an object".to_owned()).into());
        };
        fresh = admission
            .record_claim_settlement(settlement.clone())
            .await?;
        status = EvalStatusWriter::live_status(&fresh)?;
        let decoded = claim_admission_record(&status, &uid)?;
        record = decoded.0;
        reservation = decoded.1;
    }
    if status.get("noExecutionReceipt").is_none_or(Value::is_null) {
        let slot = match &reservation {
            Some(_) => Some(slot_descriptor(&clients, &fresh).await?),
            None => None,
        };
        let digest = materialize_admission_digest(ctx, &fresh, slot.as_ref()).await?;
        let mut intents_record = Map::from_iter([(
            "kind".to_owned(),
            Value::String("claimAdmission".to_owned()),
        )]);
        intents_record.extend(record.clone());
        let receipt = no_execution_receipt(
            &uid,
            &digest,
            cause,
            reservation
                .as_ref()
                .map_or(0, |reservation| reservation.writer_epoch),
            vec![Value::Object(intents_record)],
        );
        admission.record_no_execution(receipt).await?;
        // Receipt ACK precedes claim handoff.
        fresh = admission.read().await?;
    }
    release_unallocated_claim(ctx, &clients, &fresh).await?;
    Ok(())
}

/// `_predispatch_no_execution`: seal only positive no-role dispatch closure
/// with all reserved UIDs resolved.
async fn predispatch_no_execution(
    ctx: &HandlerContext,
    clients: &Clients,
    writer: &EvalStatusWriter,
    fresh: &Value,
    slot: &Map<String, Value>,
    cause: &Value,
) -> FlowResult<()> {
    let mut status = EvalStatusWriter::live_status(fresh)?;
    let uid = fresh
        .get("metadata")
        .and_then(|metadata| metadata.get("uid"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    if !has_resolved_predispatch_cut(&status, &uid)? {
        return Err(EvalError::CustodyUnavailable(
            "eval closed predispatch create remains unresolved".to_owned(),
        )
        .into());
    }
    let custody = status
        .get("controlCustody")
        .filter(|value| value_is_truthy(value))
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mut fence = retained_admission_fence(&status, &uid)?;
    let mut fresh = fresh.clone();
    if custody.contains_key("lease") && fence.is_none() {
        let lease = custody
            .get("lease")
            .and_then(Value::as_object)
            .ok_or_else(|| EvalError::Unexpected("'lease'".to_owned()))?;
        let identity = ApiIdentity {
            name: lease
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            namespace: lease
                .get("namespace")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            uid: lease
                .get("uid")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        };
        let epoch = status
            .get("writerEpoch")
            .and_then(Value::as_u64)
            .ok_or(EvalError::Unexpected("'writerEpoch'".to_owned()))?;
        let new_fence = fence_initial_lease(clients, &identity, &uid, epoch).await?;
        writer.record_admission_fence(&new_fence).await?;
        fence = Some(new_fence);
        // Require acknowledged fence before cleanup.
        fresh = writer.read().await?;
        status = EvalStatusWriter::live_status(&fresh)?;
        if retained_admission_fence(&status, &uid)?.is_none() {
            return Err(EvalError::CustodyConflict(
                "eval predispatch Lease fence was not retained".to_owned(),
            )
            .into());
        }
    }
    let Some(reservations) = closed_predispatch_creates(&status, &uid)? else {
        return Err(EvalError::CustodyConflict(
            "eval predispatch create closure differs".to_owned(),
        )
        .into());
    };
    let digest = materialize_admission_digest(ctx, &fresh, Some(slot)).await?;
    let mut closure_intent = Map::from_iter([(
        "kind".to_owned(),
        Value::String("controlCreateClosure".to_owned()),
    )]);
    closure_intent.extend(
        status
            .get("controlCreatesClosed")
            .and_then(Value::as_object)
            .cloned()
            .ok_or(EvalError::Unexpected("'controlCreatesClosed'".to_owned()))?,
    );
    closure_intent.insert(
        "reservations".to_owned(),
        Value::Object(reservations.clone()),
    );
    closure_intent.insert(
        "disposition".to_owned(),
        Value::String("acknowledged-before-role-intent".to_owned()),
    );
    let mut intents = vec![Value::Object(closure_intent)];
    if let Some(fence) = &fence {
        let mut fence_intent = Map::from_iter([(
            "kind".to_owned(),
            Value::String("admissionFence".to_owned()),
        )]);
        if let Value::Object(value) = fence.status_value() {
            fence_intent.extend(value);
        }
        fence_intent.insert(
            "disposition".to_owned(),
            Value::String("acknowledged".to_owned()),
        );
        intents.push(Value::Object(fence_intent));
    }
    for kind in ["bootstrap", "workloadAnchor", "progress", "lease"] {
        if !reservations.contains_key(kind) {
            intents.push(json!({
                "kind": kind,
                "disposition": "never-dispatched-under-control-create-closure",
            }));
            continue;
        }
        let reference = custody
            .get(kind)
            .and_then(Value::as_object)
            .ok_or_else(|| EvalError::Unexpected(format!("'{kind}'")))?;
        let identity = ApiIdentity {
            name: reference
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            namespace: reference
                .get("namespace")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            uid: reference
                .get("uid")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        };
        retire_predispatch_control_object(clients, &identity, &status, &uid, kind).await?;
        let mut intent = reference.clone();
        intent.insert("kind".to_owned(), Value::String(kind.to_owned()));
        intent.insert(
            "disposition".to_owned(),
            Value::String("api-absent-under-control-create-closure".to_owned()),
        );
        intents.push(Value::Object(intent));
    }
    for kind in ["intent", "pod"] {
        intents.push(json!({
            "kind": kind,
            "disposition": "never-dispatched-under-control-create-closure",
        }));
    }
    let epoch = status
        .get("writerEpoch")
        .and_then(Value::as_u64)
        .ok_or(EvalError::Unexpected("'writerEpoch'".to_owned()))?;
    let receipt = no_execution_receipt(&uid, &digest, cause, epoch, intents);
    writer.record_no_execution(receipt).await?;
    // Receipt acknowledgement precedes handoff.
    let released = writer.read().await?;
    release_terminal_eval_claim(ctx, clients, &released).await?;
    Ok(())
}

/// `_allocated_no_execution`: close native admission before exact cleanup;
/// never infer process death.
async fn allocated_no_execution(
    ctx: &HandlerContext,
    clients: &Clients,
    plain: &Value,
    cause: &Value,
) -> FlowResult<()> {
    let writer = EvalStatusWriter::from_acknowledged(ctx.client(), plain)?;
    let mut fresh = writer.read().await?;
    let mut status = EvalStatusWriter::live_status(&fresh)?;
    if is_true(status.get("resourcesReleased")) {
        release_terminal_eval_claim(ctx, clients, &fresh).await?;
        return Ok(());
    }
    let slot = require_allocated_claim(ctx, clients, &fresh).await?;
    fresh = writer.close_control_creates().await?;
    status = EvalStatusWriter::live_status(&fresh)?;
    let uid = fresh
        .get("metadata")
        .and_then(|metadata| metadata.get("uid"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    if closed_predispatch_creates(&status, &uid)?.is_some() {
        return predispatch_no_execution(ctx, clients, &writer, &fresh, &slot, cause).await;
    }
    let custody = status
        .get("controlCustody")
        .filter(|value| value_is_truthy(value))
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let fence = match retained_admission_fence(&status, &uid)? {
        Some(fence) => fence,
        None => {
            let lease = custody
                .get("lease")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    EvalError::CustodyUnavailable(
                        "eval admission Lease creation remains unacknowledged".to_owned(),
                    )
                })?;
            let identity = ApiIdentity {
                name: lease
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                namespace: lease
                    .get("namespace")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                uid: lease
                    .get("uid")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
            };
            let epoch = status
                .get("writerEpoch")
                .and_then(Value::as_u64)
                .ok_or(EvalError::Unexpected("'writerEpoch'".to_owned()))?;
            let fence = fence_initial_lease(clients, &identity, &uid, epoch).await?;
            writer.record_admission_fence(&fence).await?;
            // Require durable positive witness.
            fresh = writer.read().await?;
            status = EvalStatusWriter::live_status(&fresh)?;
            match retained_admission_fence(&status, &uid)? {
                Some(fence) => fence,
                None => {
                    return Err(EvalError::CustodyConflict(
                        "eval admission fence was not retained".to_owned(),
                    )
                    .into());
                }
            }
        }
    };
    // Each reservation permits one POST. A known UID therefore proves that
    // POST has reached the API; no separate delayed retry can recreate it. A
    // reservation without a UID remains ambiguous despite admission closure.
    let kinds = [
        "pod",
        "intent",
        "bootstrap",
        "workloadAnchor",
        "progress",
        "lease",
    ];
    if !has_reserved_auxiliary_creates(&status)
        || kinds
            .iter()
            .any(|kind| !custody.get(*kind).is_some_and(Value::is_object))
    {
        writer
            .record_condition(Map::from_iter([
                ("type".to_owned(), Value::String("CleanupUncertain".to_owned())),
                ("status".to_owned(), Value::String("True".to_owned())),
                (
                    "reason".to_owned(),
                    Value::String(
                        "ControlCreateUnresolved: admission is fenced but create provenance or acknowledged UID remains incomplete".to_owned(),
                    ),
                ),
                (
                    "observedGeneration".to_owned(),
                    json!(lifecycle_generation(&fresh)),
                ),
                (
                    "lastTransitionTime".to_owned(),
                    Value::String(lifecycle_timestamp(ctx)),
                ),
            ]))
            .await?;
        return Err(EvalError::CustodyUnavailable(
            "eval fenced create intent remains unresolved".to_owned(),
        )
        .into());
    }
    let slot = slot_descriptor(clients, &fresh).await?;
    let digest = materialize_admission_digest(ctx, &fresh, Some(&slot)).await?;
    let mut fence_intent = Map::from_iter([(
        "kind".to_owned(),
        Value::String("admissionFence".to_owned()),
    )]);
    if let Value::Object(value) = fence.status_value() {
        fence_intent.extend(value);
    }
    fence_intent.insert(
        "disposition".to_owned(),
        Value::String("acknowledged".to_owned()),
    );
    let mut intents = vec![Value::Object(fence_intent)];
    for kind in kinds {
        let reference = custody
            .get(kind)
            .and_then(Value::as_object)
            .ok_or_else(|| EvalError::Unexpected(format!("'{kind}'")))?;
        let identity = ApiIdentity {
            name: reference
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            namespace: reference
                .get("namespace")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            uid: reference
                .get("uid")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        };
        retire_fenced_control_object(clients, &identity, &fence, FencedKind::parse(kind)?).await?;
        let mut intent = reference.clone();
        intent.insert("kind".to_owned(), Value::String(kind.to_owned()));
        intent.insert(
            "disposition".to_owned(),
            Value::String("api-absent-under-admission-fence".to_owned()),
        );
        intents.push(Value::Object(intent));
    }
    let epoch = status
        .get("writerEpoch")
        .and_then(Value::as_u64)
        .ok_or(EvalError::Unexpected("'writerEpoch'".to_owned()))?;
    let receipt = no_execution_receipt(&uid, &digest, cause, epoch, intents);
    writer.record_no_execution(receipt).await?;
    // Receipt acknowledgement precedes claim handoff.
    let released = writer.read().await?;
    release_terminal_eval_claim(ctx, clients, &released).await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests — the pure decision functions, with Python-oracle vectors where a
// serialization is byte-visible.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn resolution_test_in_child(test: &str) -> bool {
        let root = tempfile::tempdir().unwrap();
        let missing = root.path().join("missing-aiperf");
        crate::operator::handlers::isolation::ran_in_child(
            test,
            &[("AIPERF_EXEC_BIN", Some(missing.to_str().unwrap()))],
        )
    }

    #[allow(clippy::arc_with_non_send_sync)] // HandlerContext is LocalSet-bound.
    fn native_failure_context(
        client: kube::Client,
        root: &std::path::Path,
        binary: Option<std::path::PathBuf>,
    ) -> HandlerContext {
        use std::{collections::BTreeMap, rc::Rc, sync::Arc};
        HandlerContext::new(
            client,
            crate::operator::engine::clock::EngineClock::real().unwrap(),
            Arc::new(crate::operator::config::OperatorConfig::from_map(&BTreeMap::new()).unwrap()),
            Arc::new(crate::operator::objects::environment::ManifestEnvironment::default()),
            root.to_owned(),
            Arc::new(crate::runs_index::RunsIndex::open(&root.join("index.sqlite")).unwrap()),
            Rc::new(crate::operator::engine::cancellation::CancellationRegistry::new(200)),
            binary,
        )
    }

    #[allow(clippy::arc_with_non_send_sync)] // HandlerContext is LocalSet-bound.
    fn eval_slot_context(client: kube::Client, root: &std::path::Path) -> HandlerContext {
        use std::{collections::BTreeMap, rc::Rc, sync::Arc};
        let env = BTreeMap::from([(
            "AIPERF_OPERATOR_EVAL_SLOT_REGISTRY".to_owned(),
            json!([{"name": "slot", "controlNamespace": "control", "submissionNamespaces": ["submission"]}])
                .to_string(),
        )]);
        HandlerContext::new(
            client,
            crate::operator::engine::clock::EngineClock::real().unwrap(),
            Arc::new(crate::operator::config::OperatorConfig::from_map(&env).unwrap()),
            Arc::new(crate::operator::objects::environment::ManifestEnvironment::default()),
            root.to_owned(),
            Arc::new(crate::runs_index::RunsIndex::open(&root.join("index.sqlite")).unwrap()),
            Rc::new(crate::operator::engine::cancellation::CancellationRegistry::new(200)),
            None,
        )
    }

    #[test]
    fn retained_spec_identity_cannot_silently_disable_update_validation() {
        assert!(retained_spec_digest(&json!({})).unwrap().is_none());
        for binding in [
            json!(null),
            json!({}),
            json!({"specSha256":null}),
            json!({"specSha256":"bad"}),
        ] {
            for status in [
                json!({"allocation":binding}),
                json!({"claimAdmission":{"reservation":binding}}),
            ] {
                assert!(retained_spec_digest(&json!({"status":status})).is_err());
            }
        }
        let body = json!({"status":{
            "allocation":{"specSha256":"a".repeat(64)},
            "claimAdmission":{"reservation":{"specSha256":"b".repeat(64)}}
        }});
        assert_eq!(
            retained_spec_digest(&body).unwrap(),
            body.pointer("/status/allocation/specSha256")
        );
    }

    fn assert_default_backoff(ctx: &HandlerContext, outcome: HandlerOutcome) {
        assert!(
            matches!(&outcome, Err(HandlerError::Unexpected { message }) if message.contains("native aiperf execution binary")),
            "{outcome:?}"
        );
        let now = ctx.clock().now_utc_ns();
        let outcome = crate::operator::engine::progress::outcome_of(
            outcome,
            &crate::operator::engine::progress::HandlerState::from_scratch(now, None),
            None,
            None,
            crate::operator::engine::error::DEFAULT_HANDLER_BACKOFF,
            crate::operator::engine::registry::ErrorsMode::Temporary,
            now,
        );
        assert_eq!(outcome.delay, Some(Duration::from_secs(60)));
        assert!(!outcome.final_);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn receipt_binary_resolution_failure_uses_default_backoff() {
        if resolution_test_in_child(concat!(
            module_path!(),
            "::",
            stringify!(receipt_binary_resolution_failure_uses_default_backoff)
        )) {
            return;
        }
        for resolution_failure in [true, false] {
            let bootstrap = json!({"metadata": {"uid": "bootstrap-uid", "labels": {IDENTITY_LABEL: "identity"}}});
            let receipt = json!({"immutable": true,
                "metadata": {"name": "ae-result", "namespace": "control", "uid": "receipt-uid",
                    "labels": {IDENTITY_LABEL: "identity", RECEIPT_KIND_LABEL: "result"}},
                "data": {"receipt.json": "{}"}});
            let (client, server) = crate::operator::handlers::fake_kube::scripted_transport(vec![
                (200, bootstrap),
                (200, json!({"apiVersion": "v1", "kind": "ConfigMapList", "metadata": {}, "items": [receipt]})),
            ]).await;
            let root = tempfile::tempdir().unwrap();
            // None exercises resolution; a supplied nonexistent path bypasses
            // resolution and exercises a genuine child-spawn transport failure.
            let binary = (!resolution_failure).then(|| root.path().join("missing-child"));
            let ctx = native_failure_context(client.clone(), root.path(), binary);
            let clients = Clients::new(&client);
            let writer = EvalStatusWriter {
                client,
                name: "eval".into(),
                namespace: "submission".into(),
                uid: "eval-uid".into(),
                slot: Value::Null,
                writer_epoch: 1,
                binding: Value::Null,
                allocation: None,
            };
            let plain = json!({"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfEval",
                "metadata": {"name": "eval", "namespace": "submission", "uid": "eval-uid", "generation": 1,
                    "creationTimestamp": "2026-10-19T00:00:00Z"}, "spec": {},
                "status": {"allocation": {"controlNamespace": {"name": "control"}, "specSha256": "a".repeat(64), "slotSha256": "b".repeat(64)},
                    "controlCustody": {"bootstrap": {"name": "bootstrap", "namespace": "control", "uid": "bootstrap-uid"}},
                    "writerEpoch": 1, "writer": {"epoch": 1, "podUid": "writer-uid"}}});
            let result = project_receipts(&ctx, &clients, &plain, &writer).await;
            assert_eq!(server.await.unwrap().len(), 2);
            let outcome = flow_outcome(&ctx, result);
            if resolution_failure {
                assert_default_backoff(&ctx, outcome);
            } else {
                assert!(
                    matches!(outcome, Err(HandlerError::Temporary { delay: Some(delay), .. }) if delay == Duration::from_secs(30)),
                    "{outcome:?}"
                );
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn materializer_binary_resolution_failure_already_uses_default_backoff() {
        if resolution_test_in_child(concat!(
            module_path!(),
            "::",
            stringify!(materializer_binary_resolution_failure_already_uses_default_backoff)
        )) {
            return;
        }
        let (client, server) =
            crate::operator::handlers::fake_kube::scripted_transport(vec![]).await;
        server.await.unwrap();
        let root = tempfile::tempdir().unwrap();
        let ctx = native_failure_context(client, root.path(), None);
        let plain = json!({"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfEval",
            "metadata": {"name": "eval", "namespace": "submission", "uid": "eval-uid", "generation": 1,
                    "creationTimestamp": "2026-10-19T00:00:00Z"}, "spec": {}});
        let slot = Map::new();
        let controller = materialize_admitted_eval(&ctx, &plain, &slot, 1, "controller").await;
        assert_default_backoff(
            &ctx,
            flow_outcome(&ctx, controller.map(|_| ()).map_err(Into::into)),
        );
        for slot in [Some(&slot), None] {
            let admission = materialize_admission_digest(&ctx, &plain, slot).await;
            assert_default_backoff(
                &ctx,
                flow_outcome(&ctx, admission.map(|_| ()).map_err(Into::into)),
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    #[allow(clippy::arc_with_non_send_sync)] // HandlerContext is LocalSet-bound.
    async fn lifecycle_reads_distinguish_transport_api_and_absence() {
        use crate::operator::engine::{cancellation::CancellationRegistry, clock::EngineClock};
        use crate::operator::handlers::fake_kube::scripted_transport;
        use std::{collections::BTreeMap, rc::Rc, sync::Arc};

        // Each script ends by dropping its listener: no final reply means a
        // real connection failure, not an apiserver Status response.
        for path in 0..4 {
            for code in [None, Some(503), Some(404)] {
                let bootstrap = json!({"metadata": {"name": "bootstrap", "uid": "bootstrap-uid",
                    "labels": {"aiperf.nvidia.com/eval-identity": "identity"}}});
                let mut replies = if path == 1 {
                    vec![(200, bootstrap)]
                } else {
                    vec![]
                };
                if let Some(code) = code {
                    replies.push((code, json!({"kind": "Status", "apiVersion": "v1",
                        "status": "Failure", "reason": "Unavailable", "message": "unavailable", "code": code})));
                }
                let (client, server) = scripted_transport(replies).await;
                let root = tempfile::tempdir().unwrap();
                let ctx = HandlerContext::new(
                    client.clone(),
                    EngineClock::real().unwrap(),
                    Arc::new(
                        crate::operator::config::OperatorConfig::from_map(&BTreeMap::new())
                            .unwrap(),
                    ),
                    Arc::new(crate::operator::objects::environment::ManifestEnvironment::default()),
                    root.path().to_owned(),
                    Arc::new(
                        crate::runs_index::RunsIndex::open(&root.path().join("index.sqlite"))
                            .unwrap(),
                    ),
                    Rc::new(CancellationRegistry::new(200)),
                    None,
                );
                let clients = Clients::new(&client);
                // These reads must return before using the writer for effects.
                let writer = EvalStatusWriter {
                    client,
                    name: "eval".into(),
                    namespace: "submission".into(),
                    uid: "eval-uid".into(),
                    slot: Value::Null,
                    writer_epoch: 1,
                    binding: Value::Null,
                    allocation: None,
                };
                let plain = json!({"spec": {"runtime": {"slot": {"namespace": "control", "object": {"name": "slot"}}}},
                    "status": {"allocation": {"controlNamespace": {"name": "control"}},
                        "controlCustody": {"bootstrap": {"name": "bootstrap", "namespace": "control", "uid": "bootstrap-uid"}},
                        "writer": {"pod": {"name": "writer", "namespace": "control", "uid": "writer-uid"}}}});
                let result = match path {
                    0 | 1 => project_receipts(&ctx, &clients, &plain, &writer).await,
                    2 => {
                        observe_writer(
                            &ctx,
                            &clients,
                            &plain,
                            &writer,
                            plain["status"].as_object().unwrap(),
                        )
                        .await
                    }
                    _ => slot_descriptor(&clients, &plain).await.map(|_| ()),
                };
                server.await.unwrap();
                let outcome = flow_outcome(&ctx, result);
                match code {
                    None => assert!(
                        matches!(outcome, Err(HandlerError::Unexpected { .. })),
                        "path {path}: {outcome:?}"
                    ),
                    Some(404) if path == 0 || path == 2 => {
                        assert!(outcome.is_ok(), "path {path}: {outcome:?}")
                    }
                    Some(_) => assert!(
                        matches!(outcome, Err(HandlerError::Temporary { delay: Some(delay), .. }) if delay == Duration::from_secs(30)),
                        "path {path}: {outcome:?}"
                    ),
                }
            }
        }
    }

    fn claim_body(claim: Value) -> Value {
        json!({"data": {"claim.json": serde_json::to_string(&claim).unwrap()}})
    }

    fn reservation() -> EvalClaimReservation {
        EvalClaimReservation {
            eval_uid: "eval-uid".to_owned(),
            spec_sha256: "a".repeat(64),
            slot_sha256: "b".repeat(64),
            claim: ApiIdentity {
                name: "claim".to_owned(),
                namespace: "control".to_owned(),
                uid: "claim-uid".to_owned(),
            },
            resource_version: "1".to_owned(),
            writer_epoch: 1,
        }
    }

    // -- quantity comparison (oracle: the Python AIPerf `parse_quantity_exact`)

    #[test]
    fn quantities_compare_by_exact_value_not_spelling() {
        for (left, right) in [
            ("0.5", "500m"),
            ("1Gi", "1073741824"),
            ("1e18", "1E"),
            ("1K", "1000"),
            ("0.10", "0.1"),
            ("1e128", "1e128"),
            ("+0.5", ".5"),
            ("1e-9", "1n"),
            ("1Mi", "1048576"),
            ("1m", "0.001"),
            ("1Ei", "1152921504606846976"),
            ("1.5e128", "15e127"),
            ("0.0001e132", "1e128"),
            ("0", "-0"),
            ("5", "5.0"),
        ] {
            assert!(quantity_equal(left, right), "{left} == {right}");
        }
        for (left, right) in [
            ("9223372036854775807", "9223372036854775808"),
            ("0.1", "0.10000000000000000000000000000000001"),
            ("10", "0.1E"),
            ("1e129", "1e129"), // out of bounds on both sides still refuses
            ("0e129", "0"),     // a zero with an out-of-bounds exponent refuses
            ("1", "1Gi"),
            ("abc", "abc"),
            ("1", ""),
        ] {
            assert!(!quantity_equal(left, right), "{left} != {right}");
        }
    }

    // -- contains (eval_custody._contains)

    #[test]
    fn contains_permits_api_defaults_but_not_authored_changes() {
        let expected = json!({"metadata": {"name": "x"}, "spec": {"containers": [
            {"name": "c", "resources": {"requests": {"cpu": "0.5"}}}
        ]}});
        let observed = json!({"metadata": {"name": "x", "resourceVersion": "7"}, "spec": {
            "containers": [{"name": "c", "image": "img", "resources": {"requests": {"cpu": "500m"}}}],
            "nodeName": "node-a",
        }});
        assert!(contains(&expected, &observed, &mut Vec::new()));
        let changed = json!({"metadata": {"name": "x"}, "spec": {"containers": [
            {"name": "c", "resources": {"requests": {"cpu": "0.50000000000000001"}}}
        ]}});
        assert!(!contains(&changed, &observed, &mut Vec::new()));
        // The quantity rule applies only at resources.{requests,limits} depth.
        let not_resources = json!({"spec": {"container": {"quantity": "0.5"}}});
        let observed_other = json!({"spec": {"container": {"quantity": "500m"}}});
        assert!(!contains(&not_resources, &observed_other, &mut Vec::new()));
        // Lists are element-wise with equal length.
        assert!(!contains(
            &json!({"spec": {"containers": []}}),
            &observed,
            &mut Vec::new()
        ));
    }

    // -- admission fence holder (oracle: hashlib.sha256(orjson.dumps(...)))

    #[test]
    fn fence_holder_matches_the_python_digest_and_rejects_epoch_zero() {
        let lease = ApiIdentity {
            name: "lease".to_owned(),
            namespace: "control".to_owned(),
            uid: "lease-uid".to_owned(),
        };
        // Computed with Python: 'ae-no-admission-' + sha256(orjson.dumps(
        // ["eval-uid", 1, {"name": "lease", "namespace": "control",
        //  "uid": "lease-uid"}])).hexdigest()
        assert_eq!(
            admission_fence_holder("eval-uid", 1, &lease).unwrap(),
            "ae-no-admission-bc2286b41911f322184657b9c0196c616bdb89587cec8d2347477a6a24b56504"
        );
        assert_eq!(
            admission_fence_holder("eval-uid", 0, &lease).unwrap_err(),
            EvalError::CustodyConflict("eval admission fence epoch is invalid".to_owned())
        );
    }

    // -- no-execution receipt (oracle: sha256(orjson.dumps(manifest)))

    #[test]
    fn cleanup_manifest_digest_matches_python_orjson() {
        // Computed with Python over {"schema": "aiperf.eval.operator-cleanup-manifest/1",
        // "evalUid": "eval-uid", "writerEpoch": 1, "intents": [{"kind": "claimAdmission",
        // "schema": "aiperf.eval.claim-admission/1", "evalUid": "eval-uid", "closed": true}]}
        let digest = hex(&Sha256::digest(
            serde_json::to_vec(&cleanup_manifest(
                "eval-uid",
                1,
                vec![json!({
                    "kind": "claimAdmission",
                    "schema": "aiperf.eval.claim-admission/1",
                    "evalUid": "eval-uid",
                    "closed": true,
                })],
            ))
            .unwrap(),
        ));
        assert_eq!(
            digest,
            "f40bf8f2f3a0a18c77800cec92071c6a8ff86f619d5779e52935bfe76ea759cc"
        );
    }

    #[test]
    fn no_execution_receipt_binds_exactly_one_spec_identity() {
        let digest = |submitted: bool| {
            if submitted {
                json!({
                    "submittedSpecSha256": "2".repeat(64),
                    "inputManifestSha256": "9".repeat(64),
                })
            } else {
                json!({
                    "specSha256": "a".repeat(64),
                    "inputManifestSha256": "9".repeat(64),
                })
            }
            .as_object()
            .unwrap()
            .clone()
        };
        let semantic = validate_no_execution(
            no_execution_receipt("eval-uid", &digest(false), &json!("cancelled"), 0, vec![]),
            "eval-uid",
        )
        .expect("semantic identity validates");
        assert_eq!(semantic["specSha256"], json!("a".repeat(64)));
        let submitted = validate_no_execution(
            no_execution_receipt("eval-uid", &digest(true), &json!("deleted"), 0, vec![]),
            "eval-uid",
        )
        .expect("submitted identity validates");
        assert_eq!(submitted["submittedSpecSha256"], json!("2".repeat(64)));

        // Neither identity, or both, is a conflict. Both receipts are built
        // directly: `_no_execution_receipt` prefers `specSha256` when the
        // digest carries one, so the conflicting shapes come from the receipt
        // itself (as in the Python tests).
        let mut neither =
            no_execution_receipt("eval-uid", &digest(false), &json!("cancelled"), 0, vec![]);
        neither.remove("specSha256");
        assert_eq!(
            validate_no_execution(neither, "eval-uid").unwrap_err(),
            EvalError::CustodyConflict(
                "eval no-execution receipt binds exactly one spec identity".to_owned()
            )
        );
        let mut both =
            no_execution_receipt("eval-uid", &digest(false), &json!("cancelled"), 0, vec![]);
        both.insert("submittedSpecSha256".to_owned(), json!("2".repeat(64)));
        assert_eq!(
            validate_no_execution(both, "eval-uid").unwrap_err(),
            EvalError::CustodyConflict(
                "eval no-execution receipt binds exactly one spec identity".to_owned()
            )
        );
    }

    #[test]
    fn no_execution_receipt_rejects_unproven_or_result_bearing() {
        let digest = json!({
            "specSha256": "a".repeat(64),
            "inputManifestSha256": "9".repeat(64),
        })
        .as_object()
        .unwrap()
        .clone();
        let base = || no_execution_receipt("eval-uid", &digest, &json!("cancelled"), 0, vec![]);
        for (mut receipt, message) in [
            (
                {
                    let mut r = base();
                    r.insert("noExecution".to_owned(), json!(false));
                    r
                },
                "eval no-execution receipt binding differs",
            ),
            (
                {
                    let mut r = base();
                    r.insert("unresolvedResources".to_owned(), json!(1));
                    r
                },
                "eval no-execution receipt binding differs",
            ),
            (
                {
                    let mut r = base();
                    r.insert("evalUid".to_owned(), json!("other"));
                    r
                },
                "eval no-execution receipt binding differs",
            ),
            (
                {
                    let mut r = base();
                    r.insert("extra".to_owned(), json!(1));
                    r
                },
                "eval no-execution receipt has unknown fields",
            ),
            (
                {
                    let mut r = base();
                    r.insert("writerEpoch".to_owned(), json!(-1));
                    r
                },
                "eval no-execution writer epoch is invalid",
            ),
            (
                {
                    let mut r = base();
                    r.insert("cause".to_owned(), json!("completed"));
                    r
                },
                "eval no-execution receipt binding differs",
            ),
        ] {
            assert_eq!(
                validate_no_execution(std::mem::take(&mut receipt), "eval-uid").unwrap_err(),
                EvalError::CustodyConflict(message.to_owned())
            );
        }
    }

    // -- claim decoding (eval_allocation._claim)

    #[test]
    fn claim_decode_enforces_the_exact_binding() {
        let digest = "c".repeat(64);
        let claim = || {
            json!({
                "schema": "aiperf.eval.allocation-claim/1",
                "slotSha256": digest,
                "ownerUid": null,
                "writerEpoch": 0,
            })
        };
        assert!(decode_claim(&claim_body(claim()), &digest).is_ok());
        // Immutable claims are never adopted.
        let mut body = claim_body(claim());
        body["immutable"] = json!(true);
        assert_eq!(
            decode_claim(&body, &digest).unwrap_err(),
            EvalError::CustodyConflict("eval allocation claim is immutable".to_owned())
        );
        for tamper in [
            json!({"schema": "other/1"}),
            json!({"slotSha256": "d".repeat(64)}),
            json!({"ownerUid": ""}),
            json!({"ownerUid": "owner", "writerEpoch": 0}),
            json!({"writerEpoch": -1}),
            json!({"writerEpoch": true}),
        ] {
            let mut mutated = claim();
            for (key, value) in tamper.as_object().unwrap() {
                mutated[key] = value.clone();
            }
            assert_eq!(
                decode_claim(&claim_body(mutated), &digest).unwrap_err(),
                EvalError::CustodyConflict("eval allocation claim binding differs".to_owned()),
                "tamper {tamper}"
            );
        }
        let mut extra = claim();
        extra["surprise"] = json!(1);
        assert!(decode_claim(&claim_body(extra), &digest).is_err());
        let mut missing = claim();
        missing.as_object_mut().unwrap().remove("ownerUid");
        assert!(decode_claim(&claim_body(missing), &digest).is_err());
    }

    // -- claim reservation decoding (EvalClaimReservation.from_status)

    #[test]
    fn reservation_decode_is_exact_and_matches_only_identity() {
        let reservation = reservation();
        let decoded =
            EvalClaimReservation::from_status(&reservation.status_value()).expect("decodes");
        assert_eq!(decoded, reservation);
        // A later GET may change only the observed version.
        let mut changed = reservation.clone();
        changed.resource_version = "2".to_owned();
        assert!(decoded.matches_candidate(&changed));
        let mut different = reservation.clone();
        different.writer_epoch = 2;
        assert!(!decoded.matches_candidate(&different));

        for (key, value) in [
            ("writerEpoch", json!(0)),
            ("writerEpoch", json!("1")),
            ("specSha256", json!("A".repeat(64))),
            ("slotSha256", json!("short")),
        ] {
            let mut value_map = reservation.status_value();
            value_map[key] = value;
            assert!(
                EvalClaimReservation::from_status(&value_map).is_err(),
                "{key}"
            );
        }
        let mut extra = reservation.status_value();
        extra["surprise"] = json!(1);
        assert_eq!(
            EvalClaimReservation::from_status(&extra).unwrap_err(),
            EvalError::CustodyConflict("eval claim reservation shape differs".to_owned())
        );
        // Non-object input is the allocation module's rejection class.
        assert_eq!(
            EvalClaimReservation::from_status(&json!(5)).unwrap_err(),
            EvalError::CustodyRejected("eval allocation document requires an object".to_owned())
        );
    }

    // -- claim admission record (claim_admission_record)

    #[test]
    fn claim_admission_record_decodes_closed_and_reservation() {
        let record = json!({
            "schema": "aiperf.eval.claim-admission/1",
            "evalUid": "eval-uid",
            "closed": false,
            "reservation": reservation().status_value(),
        });
        let status = json!({"claimAdmission": record});
        let (decoded, reservation) =
            claim_admission_record(status.as_object().unwrap(), "eval-uid").expect("decodes");
        assert!(!is_true(decoded.get("closed")));
        assert!(reservation.is_some());
        for tamper in [
            json!({"schema": "other/1"}),
            json!({"evalUid": "other"}),
            json!({"closed": "false"}),
        ] {
            let mut bad = record.clone();
            for (key, value) in tamper.as_object().unwrap() {
                bad[key] = value.clone();
            }
            let status = json!({"claimAdmission": bad});
            assert_eq!(
                claim_admission_record(status.as_object().unwrap(), "eval-uid").unwrap_err(),
                EvalError::CustodyConflict("eval claim admission binding differs".to_owned())
            );
        }
        let status = json!({"claimAdmission": 5});
        assert_eq!(
            claim_admission_record(status.as_object().unwrap(), "eval-uid").unwrap_err(),
            EvalError::CustodyRejected("eval allocation document requires an object".to_owned())
        );
    }

    // -- result projection (eval_status._result_projection /
    //    has_complete_result_projection)

    fn result_receipt() -> Value {
        json!({
            "schema": "aiperf.eval.result-receipt/1",
            "binding": {
                "evalUid": "eval-uid",
                "specSha256": "a".repeat(64),
                "slotSha256": "b".repeat(64),
                "sealingWriter": {"epoch": 1, "podUid": "pod-uid"},
                "publishingWriter": {"epoch": 1, "podUid": "pod-uid"},
            },
            "sealSha256": "d".repeat(64),
            "report": {
                "schema": "aiperf.eval.report-pointer/1",
                "generation": 3,
                "manifest_sha256": "e".repeat(64),
            },
            "coverage": {
                "requested": 5, "inflight": 0, "terminal": 4,
                "scored": 4, "excluded": 1, "noTerminal": 0,
            },
            "disposition": "cancelled",
        })
    }

    #[test]
    fn result_projection_copies_verbatim_and_derives_phase() {
        let receipt = result_receipt();
        let projected = result_projection(receipt.as_object().unwrap()).expect("projects");
        assert_eq!(projected.get("phase"), Some(&json!("Cancelled")));
        assert_eq!(projected.get("report"), receipt.get("report"));
        // The wire spelling is snake_case `manifest_sha256`; camelCase never
        // substitutes (test_result_receipt_rejects_non_wire_report_digest_spelling).
        let mut bad = receipt.clone();
        let report = bad["report"].as_object_mut().unwrap();
        let digest = report.remove("manifest_sha256").unwrap();
        report.insert("manifestSha256".to_owned(), digest);
        assert_eq!(
            result_projection(bad.as_object().unwrap()).unwrap_err(),
            EvalError::CustodyConflict("eval status digest binding is invalid".to_owned())
        );
        let mut wrong = receipt.clone();
        wrong["disposition"] = json!("exploded");
        assert_eq!(
            result_projection(wrong.as_object().unwrap()).unwrap_err(),
            EvalError::CustodyConflict("eval result receipt binding differs".to_owned())
        );
    }

    #[test]
    fn complete_projection_requires_seal_reference_and_projection_equality() {
        let receipt = result_receipt();
        let projected = result_projection(receipt.as_object().unwrap()).unwrap();
        let mut status = Map::from_iter([
            ("resultsSealed".to_owned(), json!(true)),
            (
                "resultReceipt".to_owned(),
                json!({"name": "ae-result", "namespace": "control", "uid": "r-uid"}),
            ),
        ]);
        status.extend(projected);
        assert!(has_complete_result_projection(&status));
        // A pruned field requires revalidation.
        status.insert("coverage".to_owned(), json!({}));
        assert!(!has_complete_result_projection(&status));
        status.insert("coverage".to_owned(), receipt["coverage"].clone());
        status.insert("resultsSealed".to_owned(), json!(false));
        assert!(!has_complete_result_projection(&status));
        status.insert("resultsSealed".to_owned(), json!(true));
        status.insert("resultReceipt".to_owned(), json!({"name": "ae-result"}));
        assert!(!has_complete_result_projection(&status));
    }

    // -- conditions (validate_condition / _upsert_condition)

    #[test]
    fn conditions_validate_and_upsert_without_duplicates() {
        let condition = Map::from_iter([
            ("type".to_owned(), json!("CleanupUncertain")),
            ("status".to_owned(), json!("True")),
            ("reason".to_owned(), json!("ReleasePending: pending")),
            ("observedGeneration".to_owned(), json!(2)),
        ]);
        let validated = validate_condition(condition.clone()).expect("valid");
        let conditions = upsert_condition(&Value::Array(Vec::new()), &validated).unwrap();
        assert_eq!(conditions.len(), 1);
        // An exact repeat returns the original list.
        let again = upsert_condition(&Value::Array(conditions.clone()), &validated).unwrap();
        assert_eq!(again, conditions);
        // A changed condition replaces its type in place.
        let mut changed = condition.clone();
        changed.insert(
            "reason".to_owned(),
            json!("WriterTerminatedUnsealed: other"),
        );
        let updated = upsert_condition(
            &Value::Array(conditions.clone()),
            &validate_condition(changed).unwrap(),
        )
        .unwrap();
        assert_eq!(updated.len(), 1);
        assert_eq!(
            updated[0]["reason"],
            json!("WriterTerminatedUnsealed: other")
        );
        // Invalid types are rejected, missing observedGeneration conflicts.
        let bad = Map::from_iter([
            ("type".to_owned(), json!("ResultsSealed")),
            ("status".to_owned(), json!("True")),
            ("observedGeneration".to_owned(), json!(1)),
        ]);
        assert_eq!(
            validate_condition(bad).unwrap_err(),
            EvalError::CustodyRejected("eval status condition type is invalid".to_owned())
        );
        let no_generation = Map::from_iter([
            ("type".to_owned(), json!("CleanupUncertain")),
            ("status".to_owned(), json!("True")),
            ("reason".to_owned(), json!("x")),
        ]);
        assert_eq!(
            validate_condition(no_generation).unwrap_err(),
            EvalError::CustodyConflict("eval status condition lacks observedGeneration".to_owned())
        );
    }

    // -- predispatch closure (eval_custody.closed_predispatch_creates)

    fn dispatched() -> Value {
        json!(
            ["bootstrap", "workloadAnchor", "lease", "progress", "intent"]
                .into_iter()
                .map(|kind| (kind.to_owned(), Value::Bool(true)))
                .collect::<Map<String, Value>>()
        )
    }

    #[test]
    fn predispatch_closure_requires_the_full_no_role_cut() {
        let uid = "eval-uid";
        let base_status = || {
            json!({
                "writerEpoch": 1,
                "controlCreatesClosed": {"evalUid": uid, "writerEpoch": 1},
                "controlCreatesDispatched": {
                    "bootstrap": true, "workloadAnchor": true, "lease": true, "progress": true,
                },
                "controlCustody": {
                    "bootstrap": {"name": "b", "namespace": "control", "uid": "b-uid"},
                    "workloadAnchor": {"name": "a", "namespace": "workload", "uid": "a-uid"},
                    "lease": {"name": "l", "namespace": "control", "uid": "l-uid"},
                    "progress": {"name": "p", "namespace": "control", "uid": "p-uid"},
                },
            })
        };
        let status = base_status();
        let reservations = closed_predispatch_creates(status.as_object().unwrap(), uid)
            .expect("closed")
            .expect("a predispatch cut");
        assert_eq!(reservations.len(), 4);
        assert!(has_resolved_predispatch_cut(status.as_object().unwrap(), uid).unwrap());

        // A reserved intent means the role-intent CAS still needs the fence.
        let mut with_intent = base_status();
        with_intent["controlCreatesDispatched"] = dispatched();
        assert!(
            closed_predispatch_creates(with_intent.as_object().unwrap(), uid)
                .unwrap()
                .is_none()
        );
        // Role custody contradicts a predispatch closure.
        let mut with_pod = base_status();
        with_pod["controlCustody"]["pod"] = json!({"name": "p", "namespace": "c", "uid": "u"});
        assert_eq!(
            closed_predispatch_creates(with_pod.as_object().unwrap(), uid).unwrap_err(),
            EvalError::CustodyConflict(
                "eval predispatch closure contradicts role custody".to_owned()
            )
        );
        // A missing historical reservation map is never an acknowledged empty map.
        let mut no_map = base_status();
        no_map
            .as_object_mut()
            .unwrap()
            .remove("controlCreatesDispatched");
        assert!(closed_predispatch_creates(no_map.as_object().unwrap(), uid).is_err());
        // Custody without a reservation is malformed.
        let mut extra_custody = base_status();
        extra_custody["controlCustody"]["pod"] = json!({"name": "p", "namespace": "c", "uid": "u"});
        assert!(closed_predispatch_creates(extra_custody.as_object().unwrap(), uid).is_err());
        // A reserved create without a retained UID stays unresolved.
        let mut missing_uid = base_status();
        missing_uid["controlCustody"]["lease"] = json!({"name": "l", "namespace": "control"});
        assert!(!has_resolved_predispatch_cut(missing_uid.as_object().unwrap(), uid).unwrap());
        // A closure for another epoch or eval conflicts.
        let mut wrong_epoch = base_status();
        wrong_epoch["controlCreatesClosed"]["writerEpoch"] = json!(2);
        assert_eq!(
            closed_predispatch_creates(wrong_epoch.as_object().unwrap(), uid).unwrap_err(),
            EvalError::CustodyConflict("eval control-create closure binding differs".to_owned())
        );
        // An explicit null closure is no closure at all (Python `is None`).
        let mut null_closure = base_status();
        null_closure["controlCreatesClosed"] = Value::Null;
        assert!(
            closed_predispatch_creates(null_closure.as_object().unwrap(), uid)
                .unwrap()
                .is_none()
        );
    }

    /// Python's `dict.get(key) is None` is true for an absent key AND a
    /// present null; the null-as-absent sites are regression-tested here.
    #[test]
    fn explicit_nulls_are_absent_for_terminal_authority() {
        let uid = "eval-uid";
        // `retained_admission_fence`: null admissionFence is unfenced.
        let status = json!({"writerEpoch": 1, "admissionFence": null});
        assert!(
            retained_admission_fence(status.as_object().unwrap(), uid)
                .unwrap()
                .is_none()
        );
        // `_phase_update` is unaffected by a null phase (not terminal, not
        // equal): the transition is offered.
        let null_phase = json!({"phase": null});
        assert!(
            phase_update(null_phase.as_object().unwrap(), "Running")
                .unwrap()
                .is_some()
        );
    }

    // -- require_allocated_claim custody read

    /// Python `_object(status).get("controlCustody") or {}` is the oracle's
    /// single falsy-tolerant custody read: a present-but-falsy
    /// `controlCustody` is the empty object, so the cancel path seals
    /// no-execution instead of erroring on every retry.
    #[tokio::test(flavor = "current_thread")]
    async fn allocated_claim_tolerates_falsy_control_custody() {
        let digest = "b".repeat(64);
        let claim_name = format!("ae-{}-claim", &digest[..32]);
        let slot_map = json!({
            "metadata": {"name": "slot", "namespace": "control", "uid": "slot-uid"},
            "immutable": true,
            "data": {"slot.json": json!({"leaseName": "lease"}).to_string()},
        });
        let claim_map = json!({
            "metadata": {"name": claim_name, "namespace": "control", "uid": "claim-uid"},
            "data": {"claim.json": json!({
                "schema": CLAIM_SCHEMA,
                "slotSha256": digest,
                "ownerUid": "eval-uid",
                "writerEpoch": 1,
            }).to_string()},
        });
        let body = |custody: &Value| {
            json!({
                "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfEval",
                "metadata": {"name": "eval", "namespace": "submission", "uid": "eval-uid"},
                "spec": {"runtime": {"slot": {
                    "object": {"name": "slot", "uid": "slot-uid"},
                    "namespace": "control",
                    "sha256": digest,
                }}},
                "status": {
                    "allocation": {
                        "writerEpoch": 1,
                        "evalUid": "eval-uid",
                        "slotSha256": digest,
                        "claim": {"name": claim_name, "namespace": "control", "uid": "claim-uid"},
                    },
                    "writerEpoch": 1,
                    "controlCustody": custody,
                },
            })
        };
        // Every Python-falsy value reads as `{}` and returns the slot.
        for custody in [Value::Null, json!([]), json!(""), json!(0), json!(false)] {
            let (client, server) = crate::operator::handlers::fake_kube::scripted_transport(vec![
                (200, slot_map.clone()),
                (200, claim_map.clone()),
            ])
            .await;
            let root = tempfile::tempdir().unwrap();
            let ctx = eval_slot_context(client.clone(), root.path());
            let clients = Clients::new(&client);
            let slot = require_allocated_claim(&ctx, &clients, &body(&custody))
                .await
                .unwrap_or_else(|error| panic!("custody {custody}: {error}"));
            assert_eq!(slot.get("leaseName").and_then(Value::as_str), Some("lease"));
            assert_eq!(server.await.unwrap().len(), 2);
        }
        // A truthy non-object still fails Python's `_object(custody)` read.
        let (client, server) = crate::operator::handlers::fake_kube::scripted_transport(vec![
            (200, slot_map.clone()),
            (200, claim_map.clone()),
        ])
        .await;
        let root = tempfile::tempdir().unwrap();
        let ctx = eval_slot_context(client.clone(), root.path());
        let clients = Clients::new(&client);
        assert_eq!(
            require_allocated_claim(&ctx, &clients, &body(&json!("bogus")))
                .await
                .unwrap_err(),
            EvalError::CustodyRejected("eval allocation document requires an object".to_owned())
        );
        assert_eq!(server.await.unwrap().len(), 2);
    }

    // -- retained admission fence

    #[test]
    fn retained_fence_rebinds_against_current_lease_and_epoch() {
        let uid = "eval-uid";
        let lease = ApiIdentity {
            name: "lease".to_owned(),
            namespace: "control".to_owned(),
            uid: "lease-uid".to_owned(),
        };
        let holder = admission_fence_holder(uid, 1, &lease).unwrap();
        let fence = AdmissionFence {
            epoch: 1,
            lease: lease.clone(),
            holder_identity: holder,
            resource_version: "7".to_owned(),
        };
        let status = json!({
            "writerEpoch": 1,
            "controlCustody": {"lease": lease.status_value()},
            "admissionFence": fence.status_value(),
        });
        let decoded = retained_admission_fence(status.as_object().unwrap(), uid)
            .expect("decodes")
            .expect("present");
        assert_eq!(decoded, fence);
        // A retained fence from another lease incarnation conflicts.
        let mut changed = status.clone();
        changed["admissionFence"]["lease"]["uid"] = json!("other-lease-uid");
        assert_eq!(
            retained_admission_fence(changed.as_object().unwrap(), uid).unwrap_err(),
            EvalError::CustodyConflict("eval retained admission fence binding differs".to_owned())
        );
        // Absent is absent.
        let empty = json!({"writerEpoch": 1});
        assert!(
            retained_admission_fence(empty.as_object().unwrap(), uid)
                .unwrap()
                .is_none()
        );
    }

    // -- receipt candidate prefilter (eval_receipts.receipt_candidate)

    #[test]
    fn receipt_candidate_is_a_structural_prefilter_only() {
        let digest = "f".repeat(64);
        let candidate = || {
            json!({
                "metadata": {
                    "name": "ae-result", "namespace": "control", "uid": "r-uid",
                    "labels": {
                        "aiperf.nvidia.com/eval-identity": digest,
                        "aiperf.nvidia.com/eval-receipt": "result",
                    },
                },
                "immutable": true,
                "data": {"receipt.json": "{}"},
            })
        };
        let (kind, identity, _) = receipt_candidate(&candidate(), &digest).expect("candidate");
        assert_eq!(kind, "result");
        assert_eq!(identity.uid, "r-uid");
        for tamper in [
            json!({"metadata": {"labels": {"aiperf.nvidia.com/eval-identity": "0".repeat(64)}}}),
            json!({"metadata": {"labels": {"aiperf.nvidia.com/eval-identity": digest, "aiperf.nvidia.com/eval-receipt": "pause"}}}),
            json!({"immutable": false}),
            json!({"metadata": {"name": "other", "labels": {"aiperf.nvidia.com/eval-identity": digest, "aiperf.nvidia.com/eval-receipt": "result"}}}),
            json!({"metadata": {"deletionTimestamp": "2026-10-19T00:00:00Z"}}),
            json!({"data": {"receipt.json": "x".repeat(MAX_RECEIPT_BYTES + 1)}}),
            json!({"data": {"receipt.json": 5}}),
        ] {
            let mut body = candidate();
            merge(&mut body, &tamper);
            assert!(
                receipt_candidate(&body, &digest).is_none(),
                "tamper {tamper}"
            );
        }
    }

    fn merge(target: &mut Value, patch: &Value) {
        if let (Some(target), Some(patch)) = (target.as_object_mut(), patch.as_object()) {
            for (key, value) in patch {
                match target.get_mut(key) {
                    Some(existing) if existing.is_object() && value.is_object() => {
                        merge(existing, value)
                    }
                    _ => {
                        target.insert(key.clone(), value.clone());
                    }
                }
            }
        }
    }

    // -- Python scalar coercion (the sweep's second class)

    #[test]
    fn scalar_equality_coerces_the_numeric_tower() {
        // Python: False == 0, True == 1, 1 == 1.0; distinct otherwise.
        assert!(contains(&json!(1), &json!(true), &mut Vec::new()));
        assert!(contains(&json!(1), &json!(1.0), &mut Vec::new()));
        assert!(!contains(&json!(1), &json!(2.0), &mut Vec::new()));
        assert!(!contains(&json!(1), &json!("1"), &mut Vec::new()));
        assert!(!contains(&json!(0.5), &json!(false), &mut Vec::new()));
        assert!(contains(&json!("x"), &json!("x"), &mut Vec::new()));
        assert!(!contains(&json!("x"), &json!(1), &mut Vec::new()));
        // `_writer_terminated`: an epoch of `true` equals writerEpoch 1.
        let status = json!({"writerEpoch": 1, "writerTermination": {"epoch": true}});
        assert!(writer_terminated(status.as_object().unwrap()));
        let absent = json!({"writerTermination": {"epoch": null}});
        assert!(writer_terminated(absent.as_object().unwrap()));
        let different = json!({"writerEpoch": 2, "writerTermination": {"epoch": true}});
        assert!(!writer_terminated(different.as_object().unwrap()));
    }

    #[test]
    fn no_execution_validation_accepts_python_zero_spellings() {
        let digest = json!({
            "specSha256": "a".repeat(64),
            "inputManifestSha256": "9".repeat(64),
        })
        .as_object()
        .unwrap()
        .clone();
        for zero in [json!(0), json!(0.0), json!(false)] {
            let mut receipt =
                no_execution_receipt("eval-uid", &digest, &json!("cancelled"), 0, vec![]);
            receipt.insert("unresolvedResources".to_owned(), zero);
            assert!(validate_no_execution(receipt, "eval-uid").is_ok());
        }
        let mut receipt = no_execution_receipt("eval-uid", &digest, &json!("cancelled"), 0, vec![]);
        receipt.insert("unresolvedResources".to_owned(), json!(true));
        assert_eq!(
            validate_no_execution(receipt, "eval-uid").unwrap_err(),
            EvalError::CustodyConflict("eval no-execution receipt binding differs".to_owned())
        );
    }

    // -- phase guards (_phase_update)

    #[test]
    fn terminal_phases_are_sealed_by_receipt() {
        let running = json!({"phase": "Running"});
        let status = running.as_object().unwrap();
        assert!(phase_update(status, "Running").unwrap().is_none());
        assert!(phase_update(status, "Draining").unwrap().is_some());
        let terminal = json!({"phase": "Completed"});
        assert_eq!(
            phase_update(terminal.as_object().unwrap(), "Failed").unwrap_err(),
            EvalError::CustodyConflict(
                "eval status terminal phase is sealed by receipt".to_owned()
            )
        );
    }

    // -- native response parsing (eval_materializer / eval_receipts)

    fn request_envelope() -> Vec<u8> {
        serde_json::to_vec(&json!({
            "resource": {
                "apiVersion": "aiperf.nvidia.com/v1alpha1",
                "kind": "AIPerfEval",
                "metadata": {
                    "name": "eval", "namespace": "submission", "uid": "eval-uid",
                    "generation": 1, "creationTimestamp": "2026-10-19T00:00:00Z",
                },
                "spec": {"runtime": {"slot": {"sha256": "b".repeat(64)}}},
            },
            "slot": {"controlNamespace": {"name": "control", "uid": "control-uid"}},
            "writerEpoch": 1,
            "role": "controller",
        }))
        .unwrap()
    }

    fn materialization_response(request: &[u8]) -> Value {
        let original: Value = serde_json::from_slice(request).unwrap();
        let bootstrap = json!({
            "eval": {"name": "eval", "uid": "eval-uid"},
            "submissionNamespace": "submission",
            "writerEpoch": original["writerEpoch"],
            "role": original["role"],
            "specSha256": "a".repeat(64),
            "spec": original["resource"]["spec"],
            "slot": original["slot"],
        });
        let bootstrap_bytes = serde_json::to_string(&bootstrap).unwrap();
        let role_pod = json!({"metadata": {"name": "ae-role", "namespace": "control"}});
        json!({
            "sourceSha256": hex(&Sha256::digest(request)),
            "materialized": {
                "schema": "aiperf.eval.role-materialization/1",
                "bootstrap": bootstrap,
                "bootstrapConfigMap": {"data": {"bootstrap.json": bootstrap_bytes}},
                "rolePod": role_pod,
                "lease": {"metadata": {"name": "lease", "namespace": "control"}},
                "workloadAnchor": {"metadata": {"name": "anchor", "namespace": "workload"}},
                "bootstrapSha256": hex(&Sha256::digest(bootstrap_bytes.as_bytes())),
                "roleIntentSha256": hex(&Sha256::digest(serde_json::to_vec(&role_pod).unwrap())),
            },
        })
    }

    #[test]
    fn materialization_response_verifies_byte_identity_and_exact_source_request() {
        let request = request_envelope();
        let response = materialization_response(&request);
        let parsed = parse_materialization(&response, &request).expect("parses");
        assert_eq!(parsed.bootstrap["writerEpoch"], json!(1));
        assert_eq!(parsed.role_pod["metadata"]["name"], json!("ae-role"));
        // A response to a different request refuses.
        let mut other = request.clone();
        other[10] ^= 1;
        assert_eq!(
            parse_materialization(&response, &other).unwrap_err(),
            EvalError::MaterializationProtocol(
                "native eval response request binding differs".to_owned()
            )
        );
        // A tampered digest refuses.
        let mut bad = response.clone();
        bad["materialized"]["roleIntentSha256"] = json!("0".repeat(64));
        assert_eq!(
            parse_materialization(&bad, &request).unwrap_err(),
            EvalError::MaterializationProtocol("native eval manifest digest differs".to_owned())
        );
        // A bootstrap identity from another eval refuses.
        let mut wrong = materialization_response(&request);
        wrong["materialized"]["bootstrap"]["eval"]["uid"] = json!("other-uid");
        // Keep the embedded bytes honest so only the binding differs.
        let embedded = serde_json::to_string(&wrong["materialized"]["bootstrap"]).unwrap();
        wrong["materialized"]["bootstrapConfigMap"]["data"]["bootstrap.json"] =
            json!(embedded.clone());
        wrong["materialized"]["bootstrapSha256"] = json!(hex(&Sha256::digest(embedded.as_bytes())));
        assert_eq!(
            parse_materialization(&wrong, &request).unwrap_err(),
            EvalError::MaterializationProtocol("native eval bootstrap identity differs".to_owned())
        );
    }

    #[test]
    fn validation_response_rebinds_the_exact_request() {
        let request = serde_json::to_vec(&json!({
            "resource": {
                "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfEval",
                "metadata": {"name": "eval", "namespace": "submission", "uid": "eval-uid",
                             "generation": 1, "creationTimestamp": "2026-10-19T00:00:00Z"},
                "spec": {},
            },
            "slotSha256": "b".repeat(64),
            "specSha256": "a".repeat(64),
            "writer": {"epoch": 1, "podUid": "pod-uid"},
            "expectedKind": "result",
            "receiptObject": {"name": "ae-result", "namespace": "control", "uid": "r-uid"},
            "receiptJson": "{}",
        }))
        .unwrap();
        let response = |receipt: Value| {
            json!({
                "sourceSha256": hex(&Sha256::digest(&request)),
                "validated": {"kind": "result", "receipt": receipt},
            })
        };
        let receipt = result_receipt();
        let parsed = parse_validation(
            &serde_json::to_vec(&response(receipt.clone())).unwrap(),
            &request,
            "result",
        )
        .expect("parses");
        assert_eq!(
            parsed.get("schema").and_then(Value::as_str),
            Some("aiperf.eval.result-receipt/1")
        );
        // A self-consistent receipt from another writer is rejected.
        let mut forged = receipt.clone();
        forged["binding"]["sealingWriter"]["podUid"] = json!("replacement-writer-uid");
        forged["binding"]["publishingWriter"]["podUid"] = json!("replacement-writer-uid");
        assert_eq!(
            parse_validation(
                &serde_json::to_vec(&response(forged)).unwrap(),
                &request,
                "result"
            )
            .unwrap_err(),
            EvalError::ReceiptProtocol("native receipt binding differs from request".to_owned())
        );
        // Kind divergence refuses.
        let mut wrong_kind = response(receipt.clone());
        wrong_kind["validated"]["kind"] = json!("release");
        assert_eq!(
            parse_validation(
                &serde_json::to_vec(&wrong_kind).unwrap(),
                &request,
                "result"
            )
            .unwrap_err(),
            EvalError::ReceiptProtocol("native receipt response kind differs".to_owned())
        );
    }
}
