// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Bounded Config-v2 Jinja context and variable dependency expansion.
//!
//! Authoring templates come from untrusted configuration, so evaluation is
//! bounded in three layers: MiniJinja's native limits (instruction fuel,
//! 100 MB string repetition, 100 000-element `range`, recursion depth), item
//! and byte guards on the materializing filters, and a wall-clock deadline that
//! MiniJinja's native iteration observes (see [`run_template_within_deadline`]).
//! Valid Jinja statements are not refused; the environment has no template
//! loader, so `include`/`import`/`extends` cannot read files.
//! Errors are scrubbed by the caller's [`SecretScope`] so credential values never reach
//! diagnostics.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Write};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Rest, Serde, StringInput, ValueOrKwargs};
use minijinja::{Environment, Error as TemplateError, ErrorKind, State, UndefinedBehavior};
use serde_json::{Map, Number, Value};

use crate::resolve::options::config::yaml_value::ConfigYamlValue;

const MAX_EXPANDED_BYTES: usize = aiperf_core::protocol::execute::MAX_EXECUTE_REQUEST_BYTES;
const MAX_TEMPLATE_NODES: usize = 1_000_000;
const MAX_TEMPLATE_FUEL: u64 = 5_000_000;
const MAX_TEMPLATE_DEPTH: usize = 128;
/// Elements a materializing filter may consume.
const MAX_TEMPLATE_ITEMS: usize = 100_000;
/// Bytes a size-predictable string filter (`replace`, `indent`) may produce.
const MAX_TEMPLATE_VALUE_BYTES: usize = 16 * 1024 * 1024;
/// Wall-clock bound on one expansion. MiniJinja fuel also meters the native
/// iteration of filters, operators and comparisons, so a render stops on its
/// own within one fuel budget and the deadline bounds the whole document.
pub const MAX_TEMPLATE_DURATION: Duration = Duration::from_secs(10);
const TEMPLATE_WORKER_STACK_BYTES: usize = 16 * 1024 * 1024;
/// How long a timed-out render is given to observe the cancellation flag before
/// its worker is detached. Bounds the caller's return, since fuel alone does not
/// interrupt every native MiniJinja operation.
const TEMPLATE_WORKER_JOIN_GRACE: Duration = Duration::from_millis(500);
/// Final name segments that mark a configuration key or environment variable
/// as a credential (`hf_token`, `client_secret`, `apiKey`, `Authorization`).
const CREDENTIAL_FINAL_SEGMENTS: &[&str] = &[
    "token",
    "secret",
    "password",
    "passwd",
    "passphrase",
    "credential",
    "credentials",
    "cookie",
    "authorization",
    "apikey",
];
/// Segments that make a trailing `key` a credential (`api_key`,
/// `x-api-key`, `ocp-apim-subscription-key`, `secret_access_key`) while
/// ordinary keys such as `match_key` stay visible.
const CREDENTIAL_KEY_QUALIFIERS: &[&str] = &[
    "api",
    "access",
    "auth",
    "functions",
    "private",
    "sas",
    "secret",
    "signing",
    "subscription",
];
/// Shorter values are too generic to scrub without destroying diagnostics.
const MIN_SCRUBBED_SECRET_CHARS: usize = 4;

thread_local! {
    /// Credential values recorded while this thread's [`SecretScope`] is open.
    static SECRET_SCOPE: RefCell<Option<BTreeSet<String>>> = const { RefCell::new(None) };
    /// Cancellation for the bounded template worker currently on this thread.
    static TEMPLATE_WORKER_CANCEL: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// Splits a name into lowercase segments at separators and camelCase humps.
fn name_segments(name: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut current = String::new();
    let mut previous_lower = false;
    for character in name.chars() {
        if !character.is_ascii_alphanumeric() {
            if !current.is_empty() {
                segments.push(std::mem::take(&mut current));
            }
            previous_lower = false;
            continue;
        }
        if character.is_ascii_uppercase() && previous_lower && !current.is_empty() {
            segments.push(std::mem::take(&mut current));
        }
        previous_lower = character.is_ascii_lowercase() || character.is_ascii_digit();
        current.push(character.to_ascii_lowercase());
    }
    if !current.is_empty() {
        segments.push(current);
    }
    segments
}

/// Normalized fragments that mark an environment variable name as a
/// credential (`OPENAI_API_KEY`, `HF_TOKEN_2`, `DB_PASSWORD`, `PRIVATEKEY`).
const CREDENTIAL_ENV_MARKERS: &[&str] = &[
    "apikey",
    "token",
    "secret",
    "password",
    "passwd",
    "passphrase",
    "authorization",
    "credential",
    "cookie",
    "privatekey",
];

/// Returns true when a document key names a credential. Whole name segments
/// are matched, so `tokenizer`, `max_tokens` and `use_server_token_count` are
/// not credentials.
pub fn is_sensitive_key(name: &str) -> bool {
    let segments = name_segments(name);
    match segments.as_slice() {
        [.., last] if CREDENTIAL_FINAL_SEGMENTS.contains(&last.as_str()) => true,
        [.., qualifier, last] if last == "key" => {
            CREDENTIAL_KEY_QUALIFIERS.contains(&qualifier.as_str())
        }
        _ => false,
    }
}

/// Returns true when an environment variable name names a credential. Env
/// names are matched aggressively (any marker, or a trailing `key`/`token`
/// before optional digits) because a missed credential leaks while a spurious
/// match only redacts a diagnostic.
pub fn is_sensitive_env_name(name: &str) -> bool {
    // Token-count and tokenizer segments (`MAX_TOKENS`, `TOKENIZER_PATH`) are
    // configuration, not credentials.
    let normalized = name_segments(name)
        .into_iter()
        .filter(|segment| segment != "tokens" && !segment.starts_with("tokeniz"))
        .collect::<String>();
    let stem = normalized.trim_end_matches(|character: char| character.is_ascii_digit());
    stem.ends_with("key")
        || stem.ends_with("token")
        || CREDENTIAL_ENV_MARKERS
            .iter()
            .any(|marker| normalized.contains(marker))
}

/// A thread-local credential scope for one Config-v2 load entry point.
///
/// Every value recorded on this thread while the scope is open (environment
/// substitution, credential-keyed document leaves, URL userinfo) is redacted
/// by [`SecretScope::scrub`], whichever later step produced the error. Only
/// the outermost scope owns the record; a nested scope defers to it. Dropping
/// the owning scope, including on unwind, discards the record.
pub struct SecretScope {
    is_outermost: bool,
}

impl SecretScope {
    /// Opens a scope, or joins the scope already open on this thread.
    pub fn enter() -> Self {
        let is_outermost = SECRET_SCOPE.with(|scope| {
            let mut scope = scope.borrow_mut();
            let is_outermost = scope.is_none();
            if is_outermost {
                *scope = Some(BTreeSet::new());
            }
            is_outermost
        });
        Self { is_outermost }
    }

    /// Scrubs recorded credentials from `error`. A nested scope returns the
    /// error unchanged because its outermost scope scrubs it on the way out.
    pub fn scrub(&self, error: anyhow::Error) -> anyhow::Error {
        if !self.is_outermost {
            return error;
        }
        SECRET_SCOPE.with(|scope| match scope.borrow().as_ref() {
            Some(values) => scrub_error_with(values, error),
            None => error,
        })
    }
}

impl Drop for SecretScope {
    fn drop(&mut self) {
        if self.is_outermost {
            SECRET_SCOPE.with(|scope| {
                scope.borrow_mut().take();
            });
        }
    }
}

/// Runs `body` inside a [`SecretScope`] and scrubs the error it returns.
pub fn with_secret_scrubbing<T>(body: impl FnOnce() -> Result<T>) -> Result<T> {
    let scope = SecretScope::enter();
    body().map_err(|error| scope.scrub(error))
}

/// A point-in-time copy of the credentials recorded in the calling thread's
/// open [`SecretScope`].
///
/// The scope is thread-local, but `aiperf profile` reports native execution
/// child diagnostics from reader threads the scope does not reach; a snapshot
/// captured before those threads spawn lets them redact child-reported
/// failure messages before printing or storing them. Recording is
/// complete once config load, overlays, and run preparation have run, which
/// all precede the child spawn on the scope-owning thread.
#[derive(Clone, Default)]
pub struct SecretSnapshot(BTreeSet<String>);

/// Counts the recorded credentials and never prints them: a snapshot is
/// carried in structures that derive `Debug` (for example the compiled
/// profile), and a derived `Debug` here would put every recorded secret into
/// any diagnostic that formats them.
impl std::fmt::Debug for SecretSnapshot {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SecretSnapshot")
            .field("recorded", &self.0.len())
            .finish()
    }
}

impl SecretSnapshot {
    /// Copies the credentials recorded so far on this thread. Without an open
    /// scope the snapshot is empty and [`SecretSnapshot::scrub`] is a pass-through.
    pub fn capture() -> Self {
        Self(SECRET_SCOPE.with(|scope| scope.borrow().clone().unwrap_or_default()))
    }

    /// Carry recorded provenance into native credential projection without exposing values.
    pub fn inventory(&self) -> aiperf_core::model::exchange::redact::SecretValues {
        aiperf_core::model::exchange::redact::SecretValues::new(self.0.iter().cloned())
    }

    /// Encode only for the private inherited execution descriptor, never protocol v2.
    #[cfg(unix)]
    pub fn encode_execution_inventory_private(&self) -> anyhow::Result<Vec<u8>> {
        serde_json::to_vec(&self.0)
            .map_err(|_| anyhow::anyhow!("cannot encode private execution inventory"))
    }

    /// Redacts every captured credential from `text`.
    pub fn scrub(&self, text: &str) -> String {
        scrub_text(&self.0, text)
    }

    /// Scrub a complete stderr line without changing non-secret bytes, including
    /// invalid UTF-8. A recorded multiline secret cannot be matched per-line:
    /// suppress these lines fail-closed rather than exposing its fragments.
    pub fn scrub_stderr_line(&self, line: &[u8]) -> Vec<u8> {
        let marker = aiperf_core::model::exchange::redact::REDACTED_VALUE.as_bytes();
        if self.0.iter().any(|secret| secret.contains('\n')) {
            let mut redacted = marker.to_vec();
            if line.ends_with(b"\n") {
                redacted.push(b'\n');
            }
            return redacted;
        }
        let mut values: Vec<_> = self.0.iter().collect();
        values.sort_by_key(|value| std::cmp::Reverse(value.len()));
        let mut bytes = line.to_vec();
        for value in values {
            let needle = value.as_bytes();
            let mut redacted = Vec::with_capacity(bytes.len());
            let mut remaining = bytes.as_slice();
            while let Some(at) = remaining
                .windows(needle.len())
                .position(|part| part == needle)
            {
                redacted.extend_from_slice(&remaining[..at]);
                redacted.extend_from_slice(marker);
                remaining = &remaining[at + needle.len()..];
            }
            redacted.extend_from_slice(remaining);
            bytes = redacted;
            // EOF/stop may cut INSIDE a credential. Suppress the longest
            // suffix that could be its prefix rather than publishing a tail
            // whose continuation we could not read. Completed lines have a
            // proven LF boundary and need only the full-value scrub above.
            if !line.ends_with(b"\n")
                && !bytes.ends_with(marker)
                && let Some(length) = (1..needle.len().min(bytes.len() + 1))
                    .rev()
                    .find(|length| bytes.ends_with(&needle[..*length]))
            {
                bytes.truncate(bytes.len() - length);
                bytes.extend_from_slice(marker);
            }
        }
        bytes
    }
}

/// Records one credential value in the open [`SecretScope`], ignoring values
/// too short to scrub. Without an open scope nothing is recorded.
pub fn record_secret(value: &str) {
    if value.chars().count() >= MIN_SCRUBBED_SECRET_CHARS {
        SECRET_SCOPE.with(|scope| {
            if let Some(values) = scope.borrow_mut().as_mut() {
                values.insert(value.to_owned());
            }
        });
    }
}

/// Reserved canonical-option keywords are policy values, never credentials:
/// an `auto` entry is rejected where the option's auto policy forbids it and
/// replaced by detection where the policy allows it, so it is never
/// dispatched as a secret. Recording one would substring-poison ordinary
/// diagnostic prose ("automatic" → "<redacted>matic").
const RESERVED_OPTION_KEYWORDS: &[&str] = &["auto"];

/// Records a credential-keyed document or `extra` leaf, excluding reserved
/// option keywords (see [`RESERVED_OPTION_KEYWORDS`]).
fn record_credential_leaf(text: &str) {
    if !RESERVED_OPTION_KEYWORDS.contains(&text) {
        record_secret(text);
    }
}

/// Records string and number leaves under credential keys, plus URL userinfo
/// anywhere, in the open [`SecretScope`].
pub fn record_document_secrets(value: &ConfigYamlValue) {
    record_value_secrets(value, false, 0);
}

/// Learn resolved endpoint credentials on the preparation caller's scope thread.
///
/// Headers use the union of the existing artifact-redaction header classifier
/// and the document credential-key classifier, not every supplied value:
/// operational Content-Type/User-Agent/request IDs must remain readable.
/// `<scheme> <credentials>` values (RFC 9110, e.g. `Authorization: Bearer …`)
/// record the bare credentials part as well as the whole value, because a
/// provider echo may carry either form. `extra` values record under
/// credential-NAMED keys: the segment-based document rule plus the exact
/// query-parameter names. The substring extra-input classifier is artifact
/// redaction's key-scoped over-redaction; using it for literal
/// recording would blank generation parameters (`max_tokens`, `min_tokens`,
/// `session_id`, `author`) from every diagnostic. URL recording retains the
/// existing literal userinfo/password semantics.
/// Nothing is serialized, logged, or changed in the endpoint used for dispatch.
pub(crate) fn record_endpoint_secrets(endpoint: &aiperf_core::config::model::endpoint::Endpoint) {
    if let Some(key) = endpoint.api_key.as_deref() {
        record_secret(key);
    }
    for (name, value) in &endpoint.headers {
        // Match the union already applied to config-authored headers so flag
        // credentials such as X-Subscription-Key/X-Signing-Key do not differ.
        if aiperf_core::model::exchange::redact::is_sensitive_header_name(name)
            || is_sensitive_key(name)
        {
            record_secret(value);
            // RFC 9110 credentials commonly arrive as <scheme> <credentials>;
            // providers echo the bare credentials, not necessarily the scheme.
            if let Some((_, credentials)) = value.trim().split_once(char::is_whitespace) {
                record_secret(credentials.trim());
            }
        }
    }
    for url in &endpoint.urls {
        record_url_userinfo(url);
    }
    for (name, value) in &endpoint.extra {
        record_extra_input_secrets(value, is_sensitive_extra_key(name), 0);
    }
}

/// Whether an `extra` key names a credential for recording: the segment-based
/// document credential-key rule (the same rule the document walker applies to
/// config-authored `extra` at load) union the exact sensitive query-parameter
/// names. Deliberately NOT the substring extra-input classifier, whose
/// artifact-oriented over-redaction would turn operational parameters into
/// global literal scrubs.
fn is_sensitive_extra_key(name: &str) -> bool {
    is_sensitive_key(name)
        || aiperf_core::model::exchange::redact::is_sensitive_query_parameter_name(name)
}

fn record_extra_input_secrets(value: &Value, sensitive: bool, depth: usize) {
    if depth > MAX_TEMPLATE_DEPTH {
        return;
    }
    match value {
        Value::String(text) if sensitive => record_credential_leaf(text),
        Value::Number(number) if sensitive => record_secret(&number.to_string()),
        Value::Array(items) => {
            for item in items {
                record_extra_input_secrets(item, sensitive, depth + 1);
            }
        }
        Value::Object(items) => {
            for (name, item) in items {
                record_extra_input_secrets(
                    item,
                    sensitive || is_sensitive_extra_key(name),
                    depth + 1,
                );
            }
        }
        _ => {}
    }
}

fn record_value_secrets(value: &ConfigYamlValue, sensitive: bool, depth: usize) {
    if depth > MAX_TEMPLATE_DEPTH {
        return;
    }
    match value {
        ConfigYamlValue::Json(Value::String(text)) => {
            if sensitive {
                record_credential_leaf(text);
            }
            record_url_userinfo(text);
        }
        ConfigYamlValue::Json(Value::Number(number)) if sensitive => {
            record_secret(&number.to_string())
        }
        // A wide recorded identifier under a credential-named key records its
        // exact lexeme, matching the `Number` arm.
        ConfigYamlValue::WideInteger(lexeme) if sensitive => record_secret(lexeme),
        ConfigYamlValue::Sequence(items) => {
            for item in items {
                record_value_secrets(item, sensitive, depth + 1);
            }
        }
        ConfigYamlValue::Mapping(items) => {
            for (key, item) in items {
                record_value_secrets(item, sensitive || is_sensitive_key(key), depth + 1);
            }
        }
        _ => {}
    }
}

fn record_url_userinfo(text: &str) {
    let mut remainder = text;
    while let Some(scheme) = remainder.find("://") {
        let rest = &remainder[scheme + 3..];
        // RFC 3986 authority cannot contain literal whitespace/control bytes.
        // Free text after a path-less URL (including later email addresses)
        // must not become a multiline credential that suppresses every log line.
        let authority = &rest[..rest
            .find(|ch: char| matches!(ch, '/' | '?' | '#') || ch.is_whitespace() || ch.is_control())
            .unwrap_or(rest.len())];
        if let Some(at) = authority.rfind('@') {
            let userinfo = &authority[..at];
            record_secret(userinfo);
            if let Some((_, password)) = userinfo.split_once(':') {
                record_secret(password);
            }
        }
        remainder = rest;
    }
}

/// Replaces every value of `values` in `text`, longest value first.
fn scrub_text(values: &BTreeSet<String>, text: &str) -> String {
    let mut ordered = values.iter().collect::<Vec<_>>();
    ordered.sort_by_key(|value| std::cmp::Reverse(value.len()));
    ordered.into_iter().fold(text.to_owned(), |text, value| {
        text.replace(
            value.as_str(),
            aiperf_core::model::exchange::redact::REDACTED_VALUE,
        )
    })
}

/// True when at least one of `values` literally appears in `text`, i.e.
/// [`scrub_text`] would actually change it.
fn message_needs_scrubbing(values: &BTreeSet<String>, text: &str) -> bool {
    values.iter().any(|value| text.contains(value.as_str()))
}

/// Whether `cause` needs scrubbing, checked against both its `Display` and
/// its `Debug`. Checking `Display` alone would miss a typed cause whose
/// `Debug` impl (derived or otherwise) exposes a recorded value that never
/// appears in its own message text; `anyhow::Error`'s alternate `{:#?}`
/// formatting delegates straight to the root cause's `Debug`, bypassing
/// every `Display`-based check entirely (this is why
/// `ConfigV2DocumentDecodeError`, the one typed cause this crate actually
/// expects to survive a skipped rebuild, ships its own value-free `Debug`
/// instead of relying on this check alone — see its doc comment).
fn cause_needs_scrubbing(
    values: &BTreeSet<String>,
    cause: &(dyn std::error::Error + 'static),
) -> bool {
    message_needs_scrubbing(values, &cause.to_string())
        || message_needs_scrubbing(values, &format!("{cause:?}"))
}

/// Rebuilds the error chain with every message scrubbed; the original error
/// (and any unscrubbed typed source) is dropped. With no recorded
/// credentials, or when none of them actually appears in any layer's
/// `Display`/`Debug` text ([`cause_needs_scrubbing`]), the error is returned
/// unchanged -- preserving a typed cause (for example a caller that
/// recovers a specific error type via `downcast_ref` further up the stack)
/// whenever there is nothing in it to hide. This never weakens the scrub
/// itself: any layer that does need scrubbing still forces the full
/// scrubbed-message rebuild below. Only the safe UsageError classification is
/// reconstructed; original typed sources are never retained when they expose secrets.
fn scrub_error_with(values: &BTreeSet<String>, error: anyhow::Error) -> anyhow::Error {
    if values.is_empty() {
        return error;
    }
    if !error
        .chain()
        .any(|cause| cause_needs_scrubbing(values, cause))
    {
        return error;
    }
    let is_usage = aiperf_core::terminal::output::is_usage_error(&error);
    let mut messages = error
        .chain()
        .map(|cause| scrub_text(values, &cause.to_string()))
        .collect::<Vec<_>>();
    let root = messages.pop().unwrap_or_default();
    // Drop the original typed sources (they may expose secrets through Debug),
    // but retain the safe usage classification so redaction cannot change exit 2.
    let mut rebuilt = if let Some(dataset) =
        error.downcast_ref::<crate::resolve::options::canonical_options::dataset::DatasetAuthoringError>()
    {
        // Preserve only the closed dataset cause, not its original sources or
        // local authored text. Public diagnostic accessors remain value-free.
        anyhow::Error::new(dataset.scrub_local_detail(|text| scrub_text(values, text)))
    } else if let Some(timing) =
        error.downcast_ref::<aiperf_core::config::validate::DatasetTimingValidationError>()
    {
        anyhow::Error::new(timing.scrub_phase_name(|text| scrub_text(values, text)))
    } else if is_usage {
        aiperf_core::terminal::output::usage_error(root)
    } else {
        anyhow::anyhow!(root)
    };
    while let Some(message) = messages.pop() {
        rebuilt = rebuilt.context(message);
    }
    rebuilt
}

struct ExpansionBudget {
    nodes: usize,
    bytes: usize,
    fuel: u64,
}

impl Default for ExpansionBudget {
    fn default() -> Self {
        Self {
            nodes: MAX_TEMPLATE_NODES,
            bytes: MAX_EXPANDED_BYTES,
            fuel: MAX_TEMPLATE_FUEL,
        }
    }
}

struct BoundedOutput {
    bytes: Vec<u8>,
    limit: usize,
}

impl Write for BoundedOutput {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self
            .bytes
            .len()
            .checked_add(bytes.len())
            .is_none_or(|length| length > self.limit)
        {
            return Err(io::Error::other(
                "Config-v2 template output exceeds byte limit",
            ));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn template_limit_error(detail: &'static str) -> TemplateError {
    TemplateError::new(ErrorKind::InvalidOperation, detail)
}

/// Refuses a materializing filter over more than [`MAX_TEMPLATE_ITEMS`]
/// elements; lazily repeated sequences report their full repeated length.
fn ensure_bounded_template_items(value: &minijinja::Value) -> Result<(), TemplateError> {
    if value.as_str().is_none()
        && value
            .len()
            .is_some_and(|length| length > MAX_TEMPLATE_ITEMS)
    {
        return Err(template_limit_error(
            "Config-v2 template sequence exceeds the 100000-item limit",
        ));
    }
    Ok(())
}

fn bounded_list(state: &State, value: minijinja::Value) -> Result<minijinja::Value, TemplateError> {
    ensure_bounded_template_items(&value)?;
    minijinja::filters::list(state, value)
}

fn bounded_join(
    state: &mut State,
    value: &minijinja::Value,
    joiner: Option<StringInput<'_>>,
    attribute: Option<&str>,
    kwargs: Kwargs,
) -> Result<minijinja::Value, TemplateError> {
    ensure_bounded_template_items(value)?;
    minijinja::filters::join(state, value, joiner, attribute, kwargs)
}

fn bounded_sort(
    state: &State,
    value: minijinja::Value,
    kwargs: Kwargs,
) -> Result<minijinja::Value, TemplateError> {
    ensure_bounded_template_items(&value)?;
    minijinja::filters::sort(state, value, kwargs)
}

fn bounded_unique(
    state: &State,
    value: minijinja::Value,
    kwargs: Kwargs,
) -> Result<minijinja::Value, TemplateError> {
    ensure_bounded_template_items(&value)?;
    minijinja::filters::unique(state, value, kwargs)
}

fn bounded_reverse(value: &minijinja::Value) -> Result<minijinja::Value, TemplateError> {
    ensure_bounded_template_items(value)?;
    minijinja::filters::reverse(value)
}

fn bounded_sum(
    state: &State,
    value: minijinja::Value,
    attribute: Option<&str>,
    start: Option<minijinja::Value>,
    kwargs: Kwargs,
) -> Result<minijinja::Value, TemplateError> {
    ensure_bounded_template_items(&value)?;
    minijinja::filters::sum(state, value, attribute, start, kwargs)
}

fn bounded_min(
    state: &State,
    value: minijinja::Value,
    kwargs: Kwargs,
) -> Result<minijinja::Value, TemplateError> {
    ensure_bounded_template_items(&value)?;
    minijinja::filters::min(state, value, kwargs)
}

fn bounded_max(
    state: &State,
    value: minijinja::Value,
    kwargs: Kwargs,
) -> Result<minijinja::Value, TemplateError> {
    ensure_bounded_template_items(&value)?;
    minijinja::filters::max(state, value, kwargs)
}

fn bounded_last(value: minijinja::Value) -> Result<minijinja::Value, TemplateError> {
    ensure_bounded_template_items(&value)?;
    minijinja::filters::last(value)
}

fn bounded_string(
    state: &State,
    value: &minijinja::Value,
) -> Result<minijinja::Value, TemplateError> {
    ensure_bounded_template_items(value)?;
    minijinja::filters::string(state, value)
}

fn bounded_tojson(
    value: &minijinja::Value,
    indent: Option<minijinja::Value>,
    kwargs: Kwargs,
) -> Result<minijinja::Value, TemplateError> {
    ensure_bounded_template_items(value)?;
    minijinja::filters::tojson(value, indent, kwargs)
}

fn bounded_map(
    state: &mut State,
    value: minijinja::Value,
    args: Rest<ValueOrKwargs>,
) -> Result<Vec<minijinja::Value>, TemplateError> {
    ensure_bounded_template_items(&value)?;
    minijinja::filters::map(state, value, args)
}

fn bounded_select(
    state: &mut State,
    value: minijinja::Value,
    test_name: Option<Cow<'_, str>>,
    args: Rest<ValueOrKwargs>,
) -> Result<Vec<minijinja::Value>, TemplateError> {
    ensure_bounded_template_items(&value)?;
    minijinja::filters::select(state, value, test_name, args)
}

fn bounded_reject(
    state: &mut State,
    value: minijinja::Value,
    test_name: Option<Cow<'_, str>>,
    args: Rest<ValueOrKwargs>,
) -> Result<Vec<minijinja::Value>, TemplateError> {
    ensure_bounded_template_items(&value)?;
    minijinja::filters::reject(state, value, test_name, args)
}

fn bounded_selectattr(
    state: &mut State,
    value: minijinja::Value,
    attr: Cow<'_, str>,
    test_name: Option<Cow<'_, str>>,
    args: Rest<ValueOrKwargs>,
) -> Result<Vec<minijinja::Value>, TemplateError> {
    ensure_bounded_template_items(&value)?;
    minijinja::filters::selectattr(state, value, attr, test_name, args)
}

fn bounded_rejectattr(
    state: &mut State,
    value: minijinja::Value,
    attr: Cow<'_, str>,
    test_name: Option<Cow<'_, str>>,
    args: Rest<ValueOrKwargs>,
) -> Result<Vec<minijinja::Value>, TemplateError> {
    ensure_bounded_template_items(&value)?;
    minijinja::filters::rejectattr(state, value, attr, test_name, args)
}

/// Refuses a `batch`/`slice` count above [`MAX_TEMPLATE_ITEMS`]. MiniJinja
/// reserves `count` slots up front and pads or loops `count` times natively,
/// so the count is an amplifier independent of the input's length.
fn ensure_bounded_template_count(filter: &str, count: usize) -> Result<(), TemplateError> {
    if count > MAX_TEMPLATE_ITEMS {
        return Err(TemplateError::new(
            ErrorKind::InvalidOperation,
            format!("Config-v2 template `{filter}` count exceeds the 100000-item limit"),
        ));
    }
    Ok(())
}

fn bounded_batch(
    state: &State,
    value: minijinja::Value,
    count: usize,
    fill_with: Option<minijinja::Value>,
) -> Result<minijinja::Value, TemplateError> {
    ensure_bounded_template_items(&value)?;
    ensure_bounded_template_count("batch", count)?;
    minijinja::filters::batch(state, value, count, fill_with)
}

fn bounded_slice(
    state: &State,
    value: minijinja::Value,
    count: usize,
    fill_with: Option<minijinja::Value>,
) -> Result<minijinja::Value, TemplateError> {
    ensure_bounded_template_items(&value)?;
    ensure_bounded_template_count("slice", count)?;
    minijinja::filters::slice(state, value, count, fill_with)
}

fn bounded_groupby(
    value: minijinja::Value,
    attribute: Option<&str>,
    kwargs: Kwargs,
) -> Result<minijinja::Value, TemplateError> {
    ensure_bounded_template_items(&value)?;
    minijinja::filters::groupby(value, attribute, kwargs)
}

/// Predicts `replace` output size before allocating it.
fn bounded_replace(
    state: &mut State,
    value: StringInput<'_>,
    from: StringInput<'_>,
    to: StringInput<'_>,
) -> Result<minijinja::Value, TemplateError> {
    let source = value.as_str();
    let occurrences = if from.as_str().is_empty() {
        source.chars().count().saturating_add(1)
    } else {
        source.matches(from.as_str()).count()
    };
    let predicted = source
        .len()
        .saturating_add(occurrences.saturating_mul(to.as_str().len()));
    if predicted > MAX_TEMPLATE_VALUE_BYTES {
        return Err(template_limit_error(
            "Config-v2 template `replace` output exceeds the 16 MiB limit",
        ));
    }
    minijinja::filters::replace(state, value, from, to)
}

/// Predicts `indent` output size before allocating it.
fn bounded_indent(
    value: StringInput<'_>,
    width: Option<usize>,
    indent_first_line: Option<bool>,
    indent_blank_lines: Option<bool>,
    kwargs: Kwargs,
) -> Result<minijinja::Value, TemplateError> {
    let effective_width = match width {
        Some(width) => width,
        None => kwargs.get::<Option<usize>>("width")?.unwrap_or(4),
    };
    let lines = value.as_str().matches('\n').count().saturating_add(1);
    let predicted = value
        .as_str()
        .len()
        .saturating_add(lines.saturating_mul(effective_width));
    if predicted > MAX_TEMPLATE_VALUE_BYTES {
        return Err(template_limit_error(
            "Config-v2 template `indent` output exceeds the 16 MiB limit",
        ));
    }
    minijinja::filters::indent(value, width, indent_first_line, indent_blank_lines, kwargs)
}

/// Refuses to print a sequence or map longer than [`MAX_TEMPLATE_ITEMS`],
/// the bound `|string` and the other materializing filters apply.
///
/// MiniJinja formats a known-length sequence with a loop that keeps pulling
/// items after the output has failed, and charges printed bytes only after
/// the write, so neither fuel nor the output bound stops
/// `{{ range(100000) * 1000 }}` from walking all 10^8 elements. The length is
/// known before the walk starts, so it is checked here instead.
fn bounded_formatter(
    out: &mut minijinja::Output,
    state: &mut State,
    value: &minijinja::Value,
) -> Result<(), TemplateError> {
    ensure_bounded_template_items(value)?;
    minijinja::escape_formatter(out, state, value)
}

/// Strict-undefined environment whose materializing filters and printing are
/// guarded.
fn bounded_environment() -> Environment<'static> {
    let mut environment = Environment::new();
    environment.set_undefined_behavior(UndefinedBehavior::Strict);
    // Jinja2 keeps the final newline of a rendered value here; 3.0 moved the
    // setting into `SyntaxConfig`. A whitespace-only builder cannot fail.
    if let Ok(syntax) = SyntaxConfig::builder().keep_trailing_newline(true).build() {
        environment.set_syntax(syntax);
    }
    environment.set_recursion_limit(MAX_TEMPLATE_DEPTH);
    environment.set_formatter(bounded_formatter);
    environment.add_filter("list", bounded_list);
    environment.add_filter("join", bounded_join);
    environment.add_filter("sort", bounded_sort);
    environment.add_filter("unique", bounded_unique);
    environment.add_filter("reverse", bounded_reverse);
    environment.add_filter("sum", bounded_sum);
    environment.add_filter("min", bounded_min);
    environment.add_filter("max", bounded_max);
    environment.add_filter("last", bounded_last);
    environment.add_filter("string", bounded_string);
    environment.add_filter("tojson", bounded_tojson);
    environment.add_filter("map", bounded_map);
    environment.add_filter("select", bounded_select);
    environment.add_filter("reject", bounded_reject);
    environment.add_filter("selectattr", bounded_selectattr);
    environment.add_filter("rejectattr", bounded_rejectattr);
    environment.add_filter("batch", bounded_batch);
    environment.add_filter("slice", bounded_slice);
    environment.add_filter("groupby", bounded_groupby);
    environment.add_filter("replace", bounded_replace);
    environment.add_filter("indent", bounded_indent);
    environment
}

/// Bounded environment for the `artifacts.user_files` renders (local plan
/// path, Kubernetes roles, sweep children). The envelope render spreads one
/// fuel budget across a whole document under a wall-clock deadline; each
/// user_files entry is one small template rendered synchronously in a
/// short-lived role, so a fresh per-render budget of the same size bounds it
/// — with the guarded filters and MiniJinja's native range/repetition caps,
/// loop instructions and native-code amplification are both metered.
pub fn bounded_user_files_environment() -> Environment<'static> {
    let mut environment = bounded_environment();
    environment.set_fuel(Some(MAX_TEMPLATE_FUEL));
    environment
}

/// Compile and render one template string against a JSON object context.
///
/// MiniJinja 3 converts render contexts only through `Into<Value>`, so a
/// `serde_json` map goes through `Serde`. Crates that render
/// `artifacts.user_files` through [`bounded_user_files_environment`] call this
/// instead of depending on MiniJinja themselves.
pub fn render_template_with_json_context(
    environment: &Environment<'_>,
    source: &str,
    context: &Map<String, Value>,
) -> Result<String, TemplateError> {
    render_within_output_bound(&environment.template_from_str(source)?, Serde(context))
}

/// Render `template` into memory, failing once the output passes
/// `MAX_EXPANDED_BYTES` (the bound a whole Config-v2 document render uses).
///
/// MiniJinja charges fuel for printed bytes only after a value is written, so
/// `{{ range(100000) * 1000 }}` would format all 10^8 elements before fuel
/// could stop it. A failing write ends the formatter, and with it the native
/// walk, at the bound instead.
pub(crate) fn render_within_output_bound(
    template: &minijinja::Template<'_, '_>,
    context: impl Into<minijinja::Value>,
) -> Result<String, TemplateError> {
    let mut output = BoundedOutput {
        bytes: Vec::new(),
        limit: MAX_EXPANDED_BYTES,
    };
    template.render_captured_to(context, &mut output)?;
    String::from_utf8(output.bytes).map_err(|_| {
        TemplateError::new(
            ErrorKind::BadSerialization,
            "Config-v2 template output is not UTF-8",
        )
    })
}

fn named_list_alias(value: &Value) -> Value {
    let Value::Array(entries) = value else {
        return value.clone();
    };
    let named = entries
        .iter()
        .filter_map(|entry| {
            let name = entry.get("name")?.as_str()?;
            Some((name.to_owned(), entry.clone()))
        })
        .collect::<Map<_, _>>();
    if named.is_empty() {
        value.clone()
    } else {
        Value::Object(named)
    }
}

/// Template-context copy of a document node. Template resolution (minijinja)
/// cannot represent an integer outside the 64-bit JSON domain, so a
/// `WideInteger` becomes its decimal string *in this read-only context view*
/// — a template may read recorded digits as text, while the document itself
/// is never sourced from the context, so records content stays exact.
fn to_context_value(value: &ConfigYamlValue) -> Value {
    match value {
        ConfigYamlValue::Json(value) => value.clone(),
        ConfigYamlValue::Sequence(values) => {
            Value::Array(values.iter().map(to_context_value).collect())
        }
        ConfigYamlValue::Mapping(values) => Value::Object(
            values
                .iter()
                .map(|(key, value)| (key.clone(), to_context_value(value)))
                .collect(),
        ),
        ConfigYamlValue::WideInteger(lexeme) => Value::String(lexeme.clone()),
    }
}

fn template_context(document: &ConfigYamlValue) -> Result<Map<String, Value>> {
    let ConfigYamlValue::Mapping(entries) = document else {
        anyhow::bail!("Config-v2 template envelope must be a mapping");
    };
    let mut context: Map<String, Value> = entries
        .iter()
        .map(|(key, value)| (key.clone(), to_context_value(value)))
        .collect();
    if let Some(benchmark) = document
        .get("benchmark")
        .and_then(ConfigYamlValue::as_mapping)
    {
        for (key, value) in benchmark {
            context.insert(key.clone(), named_list_alias(&to_context_value(value)));
        }
    }
    Ok(context)
}

/// Fields whose string values are carried verbatim rather than rendered at this
/// phase. Dependency discovery must skip them for the same reason rendering
/// does: a statement-only self-reference inside a deferred `body` is never
/// evaluated here, so treating it as a dependency invents a cycle the renderer
/// would never hit.
fn is_deferred_template_field(path: &str) -> bool {
    matches!(
        path.rsplit('.').next(),
        Some("template" | "body" | "payload_template")
    )
}

fn variable_refs(
    value: &ConfigYamlValue,
    path: &str,
    names: &BTreeSet<String>,
    environment: &Environment<'_>,
    budget: &mut ExpansionBudget,
    depth: usize,
) -> Result<BTreeSet<String>> {
    template_worker_checkpoint()?;
    ensure!(
        depth <= MAX_TEMPLATE_DEPTH,
        "Config-v2 template nesting exceeds limit"
    );
    budget.nodes = budget
        .nodes
        .checked_sub(1)
        .context("Config-v2 template node limit exceeded")?;
    match value {
        ConfigYamlValue::Json(Value::String(source))
            if (source.contains("{{") || source.contains("{%"))
                && !is_deferred_template_field(path) =>
        {
            // A malformed template contributes no dependencies; rendering it
            // raises the path-qualified syntax error, as in Python.
            let Ok(template) = environment.template_from_str(source) else {
                return Ok(BTreeSet::new());
            };
            Ok(template
                .undeclared_variables(false)
                .into_iter()
                .filter(|name| names.contains(name))
                .collect())
        }
        ConfigYamlValue::Sequence(items) => {
            let mut refs = BTreeSet::new();
            for (index, item) in items.iter().enumerate() {
                refs.extend(variable_refs(
                    item,
                    &format!("{path}.{index}"),
                    names,
                    environment,
                    budget,
                    depth + 1,
                )?);
            }
            Ok(refs)
        }
        ConfigYamlValue::Mapping(items) => {
            let mut refs = BTreeSet::new();
            for (key, value) in items {
                refs.extend(variable_refs(
                    value,
                    &format!("{path}.{key}"),
                    names,
                    environment,
                    budget,
                    depth + 1,
                )?);
            }
            Ok(refs)
        }
        _ => Ok(BTreeSet::new()),
    }
}

/// `_coerce_rendered` parity: case-insensitive booleans, then Python
/// `int()`/`float()` semantics (surrounding whitespace, single-underscore
/// digit separators, u64 range); non-finite floats refuse.
pub fn coerce_rendered(rendered: String) -> Result<Value> {
    if rendered.eq_ignore_ascii_case("true") {
        return Ok(Value::Bool(true));
    }
    if rendered.eq_ignore_ascii_case("false") {
        return Ok(Value::Bool(false));
    }
    let trimmed = rendered.trim();
    // Python's `int()`/`float()` accept single underscores between digits
    // (`1_000`, `1_0.5`, `1e3_0`).
    let bytes = trimmed.as_bytes();
    let has_valid_underscores = trimmed.contains('_')
        && bytes.iter().enumerate().all(|(index, byte)| {
            *byte != b'_'
                || (index > 0
                    && bytes[index - 1].is_ascii_digit()
                    && bytes.get(index + 1).is_some_and(u8::is_ascii_digit))
        });
    let without_underscores;
    let number = if has_valid_underscores {
        without_underscores = trimmed.replace('_', "");
        without_underscores.as_str()
    } else {
        trimmed
    };
    if let Ok(value) = number.parse::<i64>() {
        return Ok(value.into());
    }
    if let Ok(value) = number.parse::<u64>() {
        return Ok(value.into());
    }
    // An integer-looking render outside the 64-bit domain would silently
    // round through f64 — refuse it instead (template-produced wide recorded
    // identifiers are unsupported; the tree keeps authored lexemes exact, but
    // a rendered one has no exact source text to keep). The grammar matches
    // Python's `int()`: an optional sign, then all digits (leading zeros are
    // significant only by magnitude). The rendered VALUE is never included in
    // the diagnostic: this path also serves credential fields (api_key,
    // headers), so the payload must not leak into an error.
    let unsigned = number.strip_prefix(['-', '+']).unwrap_or(number);
    let integer_lexeme = !unsigned.is_empty() && unsigned.bytes().all(|byte| byte.is_ascii_digit());
    if integer_lexeme {
        anyhow::bail!(
            "Config-v2 template produced an integer outside the 64-bit JSON domain; wide recorded \
             identifiers are not supported in templates"
        );
    }
    if let Ok(value) = number.parse::<f64>() {
        let finite =
            Number::from_f64(value).context("Config-v2 template produced non-finite number")?;
        return Ok(Value::Number(finite));
    }
    Ok(Value::String(rendered))
}

/// Python's type label for a JSON value in Jinja's undefined-attribute text.
fn python_type_label(value: &Value) -> &'static str {
    match value {
        Value::Object(_) => "dict object",
        Value::Array(_) => "list object",
        Value::String(_) => "str object",
        Value::Bool(_) => "bool object",
        Value::Number(number) if number.is_f64() => "float object",
        Value::Number(_) => "int object",
        Value::Null => "None",
    }
}

/// Names the first unresolvable reference the way Jinja2 does
/// (`'x' is undefined`, `'dict object' has no attribute 'nope'`).
fn describe_undefined(
    template: &minijinja::Template<'_, '_>,
    context: &Map<String, Value>,
) -> Option<String> {
    template
        .undeclared_variables(true)
        .into_iter()
        .filter_map(|reference| {
            let mut segments = reference.split('.');
            let root = segments.next()?;
            let Some(mut current) = context.get(root) else {
                return Some(format!("'{root}' is undefined"));
            };
            for segment in segments {
                let next = match current {
                    Value::Object(items) => items.get(segment),
                    Value::Array(items) => segment
                        .parse::<usize>()
                        .ok()
                        .and_then(|index| items.get(index)),
                    _ => None,
                };
                match next {
                    Some(value) => current = value,
                    None => {
                        return Some(format!(
                            "'{}' has no attribute '{segment}'",
                            python_type_label(current)
                        ));
                    }
                }
            }
            None
        })
        .min()
}

fn render_string(
    source: String,
    path: &str,
    context: &Map<String, Value>,
    environment: &mut Environment<'_>,
    budget: &mut ExpansionBudget,
) -> Result<Value> {
    template_worker_checkpoint()?;
    if !source.contains("{{") && !source.contains("{%") {
        return Ok(Value::String(source));
    }
    ensure!(budget.fuel > 0, "Config-v2 template fuel exhausted");
    environment.set_fuel(Some(budget.fuel));
    let template = environment
        .template_from_str(&source)
        .with_context(|| format!("Config-v2 Jinja template error at {path}"))?;
    let mut output = BoundedOutput {
        bytes: Vec::new(),
        limit: budget.bytes,
    };
    let captured = template
        .render_captured_to(Serde(context), &mut output)
        .map_err(|error| {
            let undefined = (error.kind() == ErrorKind::UndefinedError)
                .then(|| describe_undefined(&template, context))
                .flatten();
            match undefined {
                Some(undefined) => {
                    anyhow::anyhow!(
                        "Config-v2 Jinja template error at {path}: {undefined}: {error}"
                    )
                }
                None => anyhow::anyhow!("Config-v2 Jinja template error at {path}: {error}"),
            }
        })?;
    budget.fuel = captured
        .state()
        .fuel_levels()
        .context("Config-v2 template fuel tracking unavailable")?
        .1;
    budget.bytes -= output.bytes.len();
    let rendered =
        String::from_utf8(output.bytes).context("Config-v2 template rendered invalid UTF-8")?;
    coerce_rendered(rendered)
}

fn render_value(
    value: ConfigYamlValue,
    path: &str,
    context: &Map<String, Value>,
    environment: &mut Environment<'_>,
    budget: &mut ExpansionBudget,
    depth: usize,
) -> Result<ConfigYamlValue> {
    template_worker_checkpoint()?;
    ensure!(
        depth <= MAX_TEMPLATE_DEPTH,
        "Config-v2 template nesting exceeds limit"
    );
    budget.nodes = budget
        .nodes
        .checked_sub(1)
        .context("Config-v2 template node limit exceeded")?;
    if matches!(
        path,
        "artifacts.user_files"
            | "benchmark.artifacts.user_files"
            | "artifacts.userFiles"
            | "benchmark.artifacts.userFiles"
    ) || [
        "artifacts.user_files.",
        "benchmark.artifacts.user_files.",
        "artifacts.userFiles.",
        "benchmark.artifacts.userFiles.",
    ]
    .iter()
    .any(|prefix| path.starts_with(prefix))
    {
        return Ok(value);
    }
    match value {
        ConfigYamlValue::Json(Value::String(source)) if !is_deferred_template_field(path) => {
            // `coerce_rendered` output is always in the 64-bit JSON domain,
            // so rendering can never introduce a wide integer.
            render_string(source, path, context, environment, budget).map(ConfigYamlValue::Json)
        }
        ConfigYamlValue::Sequence(items) => items
            .into_iter()
            .enumerate()
            .map(|(index, item)| {
                render_value(
                    item,
                    &format!("{path}.{index}"),
                    context,
                    environment,
                    budget,
                    depth + 1,
                )
            })
            .collect::<Result<Vec<_>>>()
            .map(ConfigYamlValue::Sequence),
        ConfigYamlValue::Mapping(items) => items
            .into_iter()
            .map(|(key, item)| {
                let child = if path.is_empty() {
                    key.clone()
                } else {
                    format!("{path}.{key}")
                };
                render_value(item, &child, context, environment, budget, depth + 1)
                    .map(|item| (key, item))
            })
            .collect::<Result<Vec<_>>>()
            .map(ConfigYamlValue::Mapping),
        value => Ok(value),
    }
}

/// Expands authoring templates within [`MAX_TEMPLATE_DURATION`]. The
/// document's credentials join the caller's open [`SecretScope`], which
/// scrubs any error this returns.
pub fn expand_config_templates(document: ConfigYamlValue) -> Result<ConfigYamlValue> {
    expand_config_templates_within(document, MAX_TEMPLATE_DURATION)
}

/// Render a detached source using a records-enriched, read-only context copy.
/// Effective records are available to sibling expressions, but are absent from
/// the render traversal and never interpreted as templates themselves. The
/// caller restores those exact execution bytes only after this render.
pub fn expand_config_templates_with_records_context(
    document: ConfigYamlValue,
    context_document: ConfigYamlValue,
) -> Result<ConfigYamlValue> {
    record_document_secrets(&context_document);
    run_template_within_deadline("Config-v2", MAX_TEMPLATE_DURATION, move || {
        expand_config_templates_unbounded_time(document, Some(context_document))
    })
}

/// Check whether the current template worker has been asked to stop.
///
/// Work passed to [`run_template_within_deadline`] must call this at bounded
/// intervals. The worker's own fuel, node, item and byte limits provide the
/// finite backstop between checks. Outside a template worker this always
/// succeeds.
pub fn template_worker_checkpoint() -> Result<()> {
    let cancelled = TEMPLATE_WORKER_CANCEL.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|cancel| cancel.load(Ordering::Relaxed))
    });
    ensure!(!cancelled, "template worker cancelled");
    Ok(())
}

/// Run one template workload on a bounded-stack worker, failing after
/// `deadline`. The worker is joined when it completes or observes cancellation
/// within the grace period. A native operation that ignores cancellation is
/// detached after that bounded wait, so the caller returns on time but the
/// worker can retain CPU and intermediate allocations after the return.
///
/// On timeout the cancel flag is set and the worker is given a short grace to
/// observe it before the caller returns. Between renders the work must call
/// [`template_worker_checkpoint`]. Inside one render fuel usually stops the
/// work promptly: MiniJinja charges fuel for every VM instruction and for the
/// items operators and filters iterate natively (`in`, sequence `==`,
/// printing, `~`), and it refuses a repeated sequence above 10^8 items.
/// Fuel is not a hard real-time bound, though: a native operation MiniJinja
/// implements lazily (a repeated sequence scanned by `in` iterates without
/// charging per item) can outlive it. The join is therefore bounded — the
/// caller returns after at most [`TEMPLATE_WORKER_JOIN_GRACE`] and the worker
/// is detached rather than allowed to hold the caller past the deadline.
pub fn run_template_within_deadline<T: Send + 'static>(
    what: &str,
    deadline: Duration,
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    let (sender, receiver) = mpsc::sync_channel(1);
    let cancel = Arc::new(AtomicBool::new(false));
    let worker_cancel = Arc::clone(&cancel);
    let worker = std::thread::Builder::new()
        .name("aiperf-config-template".to_owned())
        .stack_size(TEMPLATE_WORKER_STACK_BYTES)
        .spawn(move || {
            TEMPLATE_WORKER_CANCEL.with(|slot| *slot.borrow_mut() = Some(worker_cancel));
            let result = work();
            TEMPLATE_WORKER_CANCEL.with(|slot| *slot.borrow_mut() = None);
            let _ = sender.send(result);
        })
        .with_context(|| format!("spawn {what} template worker"))?;
    match receiver.recv_timeout(deadline) {
        Ok(result) => {
            worker
                .join()
                .map_err(|_| anyhow::anyhow!("{what} template worker terminated unexpectedly"))?;
            result
        }
        Err(RecvTimeoutError::Timeout) => {
            cancel.store(true, Ordering::Relaxed);
            // Bounded return: a native operation that charges no fuel and never
            // reaches a cancellation checkpoint must not hold the caller past
            // the deadline. Wait a short grace for the worker to observe the
            // flag, then detach it; it keeps running and retains its captured
            // input and intermediate allocations until the native operation returns.
            if receiver.recv_timeout(TEMPLATE_WORKER_JOIN_GRACE).is_ok() {
                let _ = worker.join();
            }
            Err(anyhow::anyhow!(
                "{what} template expansion exceeded the {} ms time limit",
                deadline.as_millis()
            ))
        }
        Err(RecvTimeoutError::Disconnected) => {
            let _ = worker.join();
            Err(anyhow::anyhow!(
                "{what} template worker terminated unexpectedly"
            ))
        }
    }
}

pub fn expand_config_templates_within(
    document: ConfigYamlValue,
    deadline: Duration,
) -> Result<ConfigYamlValue> {
    record_document_secrets(&document);
    run_template_within_deadline("Config-v2", deadline, move || {
        expand_config_templates_unbounded_time(document, None)
    })
}

fn expand_config_templates_unbounded_time(
    document: ConfigYamlValue,
    context_document: Option<ConfigYamlValue>,
) -> Result<ConfigYamlValue> {
    let mut context = template_context(context_document.as_ref().unwrap_or(&document))?;
    let variables: Vec<(String, ConfigYamlValue)> = document
        .get("variables")
        .and_then(ConfigYamlValue::as_mapping)
        .map(<[_]>::to_vec)
        .unwrap_or_default();
    let names = variables
        .iter()
        .map(|(name, _)| name.clone())
        .collect::<BTreeSet<_>>();
    let mut environment = bounded_environment();
    let mut budget = ExpansionBudget::default();
    let mut pending = BTreeMap::new();
    // Python resolves the block without the `variables.*` namespace.
    let variables_namespace = context.remove("variables");
    for (name, value) in &variables {
        context.remove(name);
        pending.insert(
            name.clone(),
            variable_refs(
                value,
                &format!("variables.{name}"),
                &names,
                &environment,
                &mut budget,
                0,
            )?,
        );
    }
    while !pending.is_empty() {
        template_worker_checkpoint()?;
        let ready = pending
            .iter()
            .filter(|(_, deps)| deps.is_empty())
            .map(|(name, _)| name.clone())
            .collect::<Vec<_>>();
        if ready.is_empty() {
            bail!(
                "Circular reference among variables: {}",
                pending.keys().cloned().collect::<Vec<_>>().join(", ")
            );
        }
        for name in ready {
            let value = variables
                .iter()
                .find(|(variable, _)| *variable == name)
                .context("missing pending Config-v2 variable")?
                .1
                .clone();
            let rendered = render_value(
                value,
                &format!("variables.{name}"),
                &context,
                &mut environment,
                &mut budget,
                0,
            )?;
            // The rendered variable is 64-bit-domain by construction; the
            // context view conversion is total.
            context.insert(name.clone(), to_context_value(&rendered));
            pending.remove(&name);
            for deps in pending.values_mut() {
                deps.remove(&name);
            }
        }
    }
    if let Some(namespace) = variables_namespace {
        context.insert("variables".to_owned(), namespace);
    }
    render_value(document, "", &context, &mut environment, &mut budget, 0)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// Test adapter: the production expansion walks the lossless authoring
    /// tree; these fixtures stay in the 64-bit JSON domain on both sides.
    fn expand_scoped(document: Value) -> Result<Value> {
        with_secret_scrubbing(|| {
            expand_config_templates(ConfigYamlValue::from_plain_value(document)).map(|expanded| {
                expanded
                    .to_plain_value()
                    .expect("test fixtures stay in the 64-bit JSON domain")
            })
        })
    }

    fn expand_model(template: &str) -> Result<Value> {
        let document = json!({"benchmark": {"model": template}});
        expand_scoped(document)
    }

    #[test]
    fn timed_out_template_worker_is_cancelled_and_joined() {
        let observed = Arc::new(AtomicBool::new(false));
        let finished = Arc::new(AtomicBool::new(false));
        let worker_observed = Arc::clone(&observed);
        let worker_finished = Arc::clone(&finished);
        let error = run_template_within_deadline("test", Duration::ZERO, move || {
            // The iteration cap makes a broken cancellation signal fail rather
            // than hang the test. The deadline is already expired on entry.
            for _ in 0..10_000_000 {
                if template_worker_checkpoint().is_err() {
                    worker_observed.store(true, Ordering::Relaxed);
                    break;
                }
                std::thread::yield_now();
            }
            worker_finished.store(true, Ordering::Relaxed);
            Ok(())
        })
        .expect_err("the zero deadline expires");
        assert!(error.to_string().contains("exceeded the 0 ms time limit"));
        assert!(observed.load(Ordering::Relaxed));
        assert!(finished.load(Ordering::Relaxed));
    }

    /// Element reads after which [`CountingSeq`] fails the test instead of
    /// letting an unmetered walk iterate all 10^8 elements.
    const COUNTING_SEQ_READ_CAP: usize = 20_000_000;

    /// A sequence that counts every element MiniJinja reads natively.
    #[derive(Debug)]
    struct CountingSeq {
        len: usize,
        reads: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl minijinja::value::Object for CountingSeq {
        fn repr(self: &Arc<Self>) -> minijinja::value::ObjectRepr {
            minijinja::value::ObjectRepr::Seq
        }

        fn get_value(self: &Arc<Self>, key: &minijinja::Value) -> Option<minijinja::Value> {
            let index = key.as_usize().filter(|index| *index < self.len)?;
            // Past the cap the sequence ends early, so an unbounded walk
            // finishes and the test can name the template that escaped.
            let reads = self.reads.fetch_add(1, Ordering::Relaxed) + 1;
            (reads <= COUNTING_SEQ_READ_CAP).then(|| minijinja::Value::from(index))
        }

        fn enumerate(self: &Arc<Self>) -> minijinja::value::Enumerator {
            minijinja::value::Enumerator::Seq(self.len)
        }
    }

    /// Native MiniJinja iteration inside one instruction over the largest
    /// repetition MiniJinja allows (10^8 elements) stops long before the walk
    /// finishes: fuel stops `in`, sequence `==` and a backward slice, and the
    /// item bound refuses to print the sequence, which MiniJinja would
    /// otherwise walk to the end even after the output fails.
    #[test]
    fn fuel_bounds_native_iteration_over_a_large_lazy_sequence() {
        let mut escaped = Vec::new();
        for template in [
            "{{ -1 in (seq * 100000) }}",
            "{{ (seq * 100000) == (seq * 100000) }}",
            "{{ seq * 100000 }}",
            "{{ (seq * 100000)[::-1] }}",
        ] {
            let reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let seq = minijinja::Value::from_object(CountingSeq {
                len: 1_000,
                reads: Arc::clone(&reads),
            });
            let environment = bounded_user_files_environment();
            let compiled = environment
                .template_from_str(template)
                .expect("the template compiles");
            let outcome = render_within_output_bound(&compiled, minijinja::context! { seq => seq });
            let reads = reads.load(Ordering::Relaxed);
            // Fuel stops the walks it charges per item; printing is refused by
            // the item bound before the walk, and the output bound backs both.
            let stopped = matches!(
                outcome.as_ref().map_err(minijinja::Error::kind),
                Err(minijinja::ErrorKind::OutOfFuel
                    | minijinja::ErrorKind::InvalidOperation
                    | minijinja::ErrorKind::WriteFailure)
            );
            if !stopped || reads >= COUNTING_SEQ_READ_CAP {
                let outcome = outcome.map(|text| text.len());
                escaped.push(format!("{template}: {reads} element reads, {outcome:?}"));
            }
        }
        assert!(
            escaped.is_empty(),
            "unbounded native walks:\n{}",
            escaped.join("\n")
        );
    }

    /// A repetition beyond MiniJinja's 10^8-item cap, such as
    /// `range(100000) * 10**12`, is refused before any element is produced.
    #[test]
    fn repetition_beyond_the_minijinja_cap_is_refused_up_front() {
        for template in [
            "{{ -1 in (range(100000) * 1000000000000) }}",
            "{{ (range(100000) * 1000000000000) | length }}",
        ] {
            let error = expand_model(template).expect_err("an oversized repetition is refused");
            assert!(
                format!("{error:#}").contains("too large"),
                "{template}: {error:#}"
            );
        }
    }

    #[test]
    fn groupby_is_bounded_like_the_other_materializing_filters() {
        let error = expand_model("{{ ([{'k': 1}] * 1000000) | groupby('k') | list }}")
            .expect_err("a lazily repeated groupby input is refused");
        assert!(
            format!("{error:#}").contains("exceeds the 100000-item limit"),
            "{error:#}"
        );
        let expanded = expand_model(
            "{% for g in [{'k': 1}, {'k': 2}, {'k': 1}] | groupby('k') %}{{ g.grouper }}={{ g.list | length }};{% endfor %}",
        )
        .expect("a small groupby renders");
        assert_eq!(expanded["benchmark"]["model"], "1=2;2=1;");
    }

    /// `batch` and `slice` reserve and loop `count` times natively, whatever
    /// the input length, so their count is bounded like an item count.
    #[test]
    fn batch_and_slice_counts_are_bounded() {
        for template in [
            "{{ [1] | batch(1000000000000) | list }}",
            "{{ [1] | slice(1000000000000) | list }}",
        ] {
            let error = expand_model(template).expect_err("an amplifying count is refused");
            assert!(
                format!("{error:#}").contains("count exceeds the 100000-item limit"),
                "{template}: {error:#}"
            );
        }
        let expanded = expand_model("{{ [1, 2, 3] | slice(2) | list }}").expect("small count");
        assert_eq!(expanded["benchmark"]["model"], "[[1, 2], [3]]");
    }

    /// A template-rendered integer outside the 64-bit domain refuses
    /// fail-closed (never silently f64-rounds), and the diagnostic never
    /// carries the rendered value (this path also serves credential fields).
    #[test]
    fn coerce_rendered_refuses_out_of_domain_integer_without_leaking_it() {
        for wide in [
            "18446744073709551616",
            "+18446744073709551617",
            "018446744073709551617",
        ] {
            let error = coerce_rendered(wide.to_owned()).expect_err("wide integer must refuse");
            let message = error.to_string();
            assert!(
                message.contains("outside the 64-bit JSON domain"),
                "{message}"
            );
            assert!(
                !message.contains("1844674407370955161"),
                "the rendered value must not leak into the diagnostic: {message}"
            );
        }
    }

    #[test]
    fn many_operators_and_set_render_like_python() {
        // Python's `expand_config_dict` renders 'Mock-Model-V2-extra-8'.
        let document = json!({
            "variables": {"a": "Mock", "b": "Model", "c": "V2", "d": "  EXTRA  ", "n": 3},
            "benchmark": {"model": "{% set sep = '-' %}{{ a ~ sep ~ b ~ sep ~ c ~ sep ~ d | lower | trim ~ sep ~ (n + 1) * 2 }}"},
        });
        let expanded = expand_scoped(document).expect("valid Jinja renders");
        assert_eq!(expanded["benchmark"]["model"], "Mock-Model-V2-extra-8");
    }

    #[test]
    fn ordinary_arithmetic_and_filters_still_render() {
        let expanded = expand_model("{{ (2 + 3) * 4 ~ '-' ~ ['a', 'b'] | join('/') | upper }}")
            .expect("ordinary template renders");
        assert_eq!(expanded["benchmark"]["model"], "20-A/B");
    }

    #[test]
    fn template_errors_scrub_document_credentials() {
        // MiniJinja echoes both operands on integer overflow; a numeric
        // credential must still not reach the diagnostic.
        let secret = "9223372036854775807";
        let document = json!({"benchmark": {
            "endpoint": {"api_key": 9_223_372_036_854_775_807_u64},
            "model": "{{ endpoint.api_key * 100000000000000000000 }}",
        }});
        let error = expand_scoped(document).expect_err("integer overflow fails");
        let message = format!("{error:#} {error:?}");
        assert!(!message.contains(secret), "{message}");
        assert!(message.contains("unable to calculate"), "{message}");
        assert!(
            message.contains(aiperf_core::model::exchange::redact::REDACTED_VALUE),
            "{message}"
        );

        let error = with_secret_scrubbing(|| -> Result<()> {
            record_document_secrets(&ConfigYamlValue::from_plain_value(
                json!({"url": "http://user:pw-url-secret@host:8000"}),
            ));
            bail!("failed http://user:pw-url-secret@host")
        })
        .expect_err("fails");
        assert_eq!(format!("{error:#}"), "failed http://<redacted>@host");
    }

    #[test]
    fn recorded_environment_secrets_are_scrubbed() {
        let error = with_secret_scrubbing(|| -> Result<()> {
            record_secret("env-secret-value-42");
            bail!("unknown sweep type \"env-secret-value-42\"")
        })
        .expect_err("fails");
        assert_eq!(format!("{error:#}"), "unknown sweep type \"<redacted>\"");
        record_secret("recorded-without-a-scope");
        SECRET_SCOPE.with(|scope| assert!(scope.borrow().is_none()));
        assert!(is_sensitive_env_name("OPENAI_API_KEY"));
        assert!(is_sensitive_env_name("HF_TOKEN"));
        assert!(!is_sensitive_env_name("ISL"));
    }

    #[derive(Debug)]
    struct MarkerError;

    impl std::fmt::Display for MarkerError {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("marker failure with nothing to hide")
        }
    }

    impl std::error::Error for MarkerError {}

    #[test]
    fn a_typed_error_survives_scrubbing_when_nothing_in_it_needs_redaction() {
        // A recorded credential elsewhere in the same SecretScope must not
        // erase a typed cause whose own message never echoes it -- otherwise
        // a caller that recovers structured information via downcast_ref
        // loses it for the mere coincidence of an unrelated secret being
        // open in the same scope (Config-v2 templating and a credential
        // field routinely coexist in one authored document).
        let error = with_secret_scrubbing(|| -> Result<()> {
            record_secret("unrelated-recorded-secret");
            Err(MarkerError.into())
        })
        .expect_err("fails");
        assert!(error.downcast_ref::<MarkerError>().is_some(), "{error:#}");
        assert_eq!(format!("{error}"), "marker failure with nothing to hide");
    }

    struct MarkerErrorWithSecretOnlyInDebug(&'static str);

    impl std::fmt::Display for MarkerErrorWithSecretOnlyInDebug {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("marker failure (safe display)")
        }
    }

    impl std::fmt::Debug for MarkerErrorWithSecretOnlyInDebug {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(formatter, "MarkerErrorWithSecretOnlyInDebug({})", self.0)
        }
    }

    impl std::error::Error for MarkerErrorWithSecretOnlyInDebug {}

    #[test]
    fn a_recorded_secret_that_only_appears_in_debug_still_forces_the_rebuild() {
        // The "nothing needs scrubbing" fast path must check Debug as well
        // as Display: a typed cause could embed a recorded value in its
        // Debug impl without ever putting it in Display (anyhow's alternate
        // `{:#?}` bypasses Display-based checks entirely by delegating to
        // the root cause's own Debug, so checking only Display here would
        // leave that path unguarded for any future typed cause besides
        // ConfigV2DocumentDecodeError, which is safe by construction
        // instead of by relying on this check alone).
        let error = with_secret_scrubbing(|| -> Result<()> {
            record_secret("debug-only-secret-value");
            Err(MarkerErrorWithSecretOnlyInDebug("debug-only-secret-value").into())
        })
        .expect_err("fails");
        assert!(
            error
                .downcast_ref::<MarkerErrorWithSecretOnlyInDebug>()
                .is_none()
        );
        assert!(!format!("{error:?}").contains("debug-only-secret-value"));
    }

    #[test]
    fn a_typed_error_is_still_erased_when_it_actually_needs_scrubbing() {
        // The prior test's preservation must not weaken the scrub itself:
        // when the recorded secret really does appear in the message, the
        // existing destructive rebuild must still run.
        let secret = "credential-that-leaks-into-the-message";
        let error = with_secret_scrubbing(|| -> Result<()> {
            record_secret(secret);
            bail!("failed on {secret}")
        })
        .expect_err("fails");
        assert!(!format!("{error:#}").contains(secret));
        assert_eq!(format!("{error:#}"), "failed on <redacted>");
    }

    #[test]
    fn scrubbed_dataset_cause_keeps_only_its_closed_diagnostic() {
        use crate::resolve::options::canonical_options::dataset::DatasetAuthoringError;
        let secret = "credential-in-catalog-selector";
        let error = with_secret_scrubbing(|| -> Result<()> {
            record_secret(secret);
            Err(DatasetAuthoringError::from_lowering(
                anyhow::anyhow!("unknown public dataset {secret}"),
                0,
                false,
            )
            .into())
        })
        .unwrap_err();
        let cause = error
            .downcast_ref::<DatasetAuthoringError>()
            .expect("closed cause survives scrubbing");
        assert_eq!(cause.path(), "benchmark.dataset.dataset");
        assert!(
            cause
                .message()
                .contains("semianalysis_cc_traces_weka_062126")
        );
        assert!(!format!("{error:#}").contains(secret));
        assert!(!format!("{error:#?}").contains(secret));
        assert!(!cause.message().contains(secret));
    }

    #[test]
    fn trailing_newline_is_kept_like_python() {
        let expanded = expand_model("hello {{ 1 + 1 }}\n").expect("renders");
        assert_eq!(expanded["benchmark"]["model"], "hello 2\n");
    }

    #[test]
    fn variables_namespace_is_undefined_inside_the_variables_block() {
        let document = json!({
            "variables": {"x": 1, "y": "{{ variables.x }}"},
            "benchmark": {"model": "{{ variables.x }}"},
        });
        let error =
            expand_scoped(document).expect_err("Python rejects variables.* inside the block");
        assert!(
            format!("{error:#}").contains("at variables.y: 'variables' is undefined"),
            "{error:#}"
        );
        let document = json!({"variables": {"x": 1}, "benchmark": {"model": "{{ variables.x }}"}});
        let expanded = expand_scoped(document).expect("body may read the variables namespace");
        assert_eq!(expanded["benchmark"]["model"], 1);
    }

    #[test]
    fn statement_only_variable_references_resolve_before_their_consumers() {
        // The consumer sorts first; dependency discovery, not its name, must
        // arrange for z_source to be rendered before the statement reads it.
        let document = json!({
            "variables": {
                "a_consumer": "{% if z_source == 2 %}ready{% else %}wrong{% endif %}",
                "z_source": "{{ 1 + 1 }}",
            },
            "benchmark": {"model": "{{ a_consumer }}"},
        });
        let expanded = expand_scoped(document).expect("statement dependency resolves");
        assert_eq!(expanded["benchmark"]["model"], "ready");
    }

    /// Dependency discovery must honour the same deferred-field exclusion the
    /// renderer does: a statement-only self-reference inside a deferred `body`
    /// is never evaluated at this phase, so counting it as a dependency would
    /// invent a cycle that rendering would never reach.
    #[test]
    fn deferred_field_statement_reference_creates_no_dependency() {
        let document = json!({
            "variables": {
                "payload": {"body": "{% if payload %}yes{% endif %}"},
            },
            "benchmark": {"model": "m"},
        });
        let expanded = expand_scoped(document).expect("deferred body is not a dependency");
        assert_eq!(
            expanded["variables"]["payload"]["body"], "{% if payload %}yes{% endif %}",
            "a deferred body must stay literal"
        );
    }

    /// The deferred-field exclusion is decided by the *final* path segment, so
    /// sequence traversal must extend the path with the index exactly as the
    /// renderer does. Otherwise a template inside a deferred-named array is
    /// classified as deferred by discovery but evaluated by rendering, and the
    /// consumer can be rendered before its source exists.
    #[test]
    fn deferred_named_array_element_still_orders_its_dependency() {
        let document = json!({
            "variables": {
                "a": {"body": ["{% if z %}yes{% endif %}"]},
                "z": true,
            },
            "benchmark": {"model": "m"},
        });
        let expanded = expand_scoped(document).expect("array element orders its dependency");
        assert_eq!(expanded["variables"]["a"]["body"][0], "yes");
    }

    #[test]
    fn malformed_variable_template_reports_its_path() {
        let document = json!({
            "variables": {"y": "{{ bad syntax ((( }}"},
            "benchmark": {"model": "m"},
        });
        let error = expand_scoped(document).expect_err("syntax error");
        assert!(
            format!("{error:#}").contains("Jinja template error at variables.y"),
            "{error:#}"
        );
    }

    #[test]
    fn rendered_integers_with_underscores_coerce_like_python() {
        assert_eq!(coerce_rendered("1_000".to_owned()).unwrap(), json!(1000));
        assert_eq!(coerce_rendered(" -2_5 ".to_owned()).unwrap(), json!(-25));
        assert_eq!(coerce_rendered("1__0".to_owned()).unwrap(), json!("1__0"));
        assert_eq!(coerce_rendered("_1".to_owned()).unwrap(), json!("_1"));
    }

    #[test]
    fn credential_document_keys_match_whole_segments() {
        for name in [
            "OPENAI_API_KEY",
            "HF_TOKEN",
            "apiKey",
            "x-api-key",
            "Authorization",
            "client_secret",
            "DB_PASSWORD",
            "ocp-apim-subscription-key",
            "AWS_SECRET_ACCESS_KEY",
        ] {
            assert!(is_sensitive_key(name), "{name}");
        }
        for name in [
            "ISL",
            "tokenizer",
            "max_tokens",
            "output_tokens",
            "use_server_token_count",
            "match_key",
            "key",
        ] {
            assert!(!is_sensitive_key(name), "{name}");
        }
    }

    #[test]
    fn non_credential_keys_stay_visible_in_errors() {
        let document = json!({"benchmark": {
            "tokenizer": {"name": "model"},
            "max_tokens": 12345,
            "model": "{{ model_nme }}",
        }});
        let error = expand_scoped(document).expect_err("undefined name");
        let message = format!("{error:#}");
        assert!(message.contains("'model_nme' is undefined"), "{message}");
        assert!(!message.contains("<redacted>"), "{message}");
    }

    #[test]
    fn secret_scope_scrubs_errors_from_later_steps() {
        let error = with_secret_scrubbing(|| -> Result<()> {
            record_secret("scope-secret-value");
            bail!("decode failed on \"scope-secret-value\"")
        })
        .expect_err("body fails");
        assert_eq!(format!("{error:#}"), "decode failed on \"<redacted>\"");
        SECRET_SCOPE.with(|scope| assert!(scope.borrow().is_none()));
    }

    #[test]
    fn credential_env_names_match_aggressively() {
        for name in [
            "OPENAI_KEY",
            "HF_KEY",
            "NGC_KEY",
            "PRIVATEKEY",
            "OpenAIKey",
            "HF_TOKEN_2",
            "MY_API_TOKEN",
            "DB_PASSWORD",
        ] {
            assert!(is_sensitive_env_name(name), "{name}");
        }
        for name in [
            "ISL",
            "MODEL_NAME",
            "AIPERF_URL",
            "MAX_TOKENS",
            "TOKENIZER_PATH",
            "AIPERF_TOKENIZER",
        ] {
            assert!(!is_sensitive_env_name(name), "{name}");
        }
    }

    #[test]
    fn rendered_underscore_floats_coerce_like_python() {
        assert_eq!(coerce_rendered("1_0.5".to_owned()).unwrap(), json!(10.5));
        assert_eq!(coerce_rendered("1e3_0".to_owned()).unwrap(), json!(1e30));
        assert_eq!(coerce_rendered("1_.5".to_owned()).unwrap(), json!("1_.5"));
    }

    #[test]
    fn snapshot_inventory_retains_recorded_provenance_only_inside_scope() {
        assert!(SecretSnapshot::capture().inventory().is_empty());
        with_secret_scrubbing(|| {
            record_secret("benign-header-private-value");
            let snapshot = SecretSnapshot::capture();
            assert!(
                snapshot
                    .inventory()
                    .contains_text("X-Tenant: benign-header-private-value")
            );
            assert!(!format!("{:?}", snapshot.inventory()).contains("benign-header-private-value"));
            Ok(())
        })
        .unwrap();
        assert!(SecretSnapshot::capture().inventory().is_empty());
    }

    #[test]
    fn nested_scope_defers_to_the_outermost_and_panics_unwind_it() {
        let error = with_secret_scrubbing(|| -> Result<()> {
            let inner = with_secret_scrubbing(|| -> Result<()> {
                record_secret("nested-secret-value");
                bail!("inner saw nested-secret-value")
            });
            SECRET_SCOPE.with(|scope| assert!(scope.borrow().is_some()));
            inner.context("outer wraps nested-secret-value")
        })
        .expect_err("inner error propagates");
        assert_eq!(
            format!("{error:#}"),
            "outer wraps <redacted>: inner saw <redacted>"
        );
        let panicked = std::panic::catch_unwind(|| {
            let _ = with_secret_scrubbing(|| -> Result<()> { panic!("boom") });
        });
        assert!(panicked.is_err());
        SECRET_SCOPE.with(|scope| assert!(scope.borrow().is_none()));
    }

    /// A path-less URL in free text followed by a later `@` (a multi-line
    /// `system_prompt` naming docs and a support address) must NOT become a
    /// recorded multiline "userinfo": RFC 3986 authority cannot contain
    /// whitespace or control bytes, so the scan stops there and nothing is
    /// recorded. The fail-closed rule suppresses EVERY forwarded line once
    /// any recorded value contains a newline, so this false positive would
    /// black out the run's whole diagnostic log with no security benefit.
    #[test]
    fn free_text_urls_never_record_multiline_userinfo() {
        let _scope = SecretScope::enter();
        record_document_secrets(&ConfigYamlValue::from_plain_value(json!({"system_prompt":
                "Product docs live at https://docs.example.com\nIf something breaks, write to support@example.com"})));
        let snapshot = SecretSnapshot::capture();
        for line in [
            "Product docs live at https://docs.example.com",
            "If something breaks, write to support@example.com",
        ] {
            assert_eq!(snapshot.scrub(line), line, "scrub changed {line:?}");
            assert_eq!(
                snapshot.scrub_stderr_line(line.as_bytes()),
                line.as_bytes(),
                "forwarded line suppressed: {line:?}"
            );
        }
    }

    /// The accepted counterpart: a genuine credential-keyed multiline
    /// leaf still records whole, so every forwarded line stays fail-closed.
    #[test]
    fn genuine_multiline_credential_leaves_stay_fail_closed() {
        let _scope = SecretScope::enter();
        let secret = "PLANTED-MULTILINE-CLIENT-SECRET\nsecond-line\nthird-line";
        record_document_secrets(&ConfigYamlValue::from_plain_value(
            json!({"extra": {"client_secret": secret}}),
        ));
        let snapshot = SecretSnapshot::capture();
        assert_eq!(
            snapshot.scrub_stderr_line(b"unrelated INFO line\n"),
            b"<redacted>\n",
            "a recorded multiline value suppresses every forwarded line"
        );
        assert_eq!(
            snapshot.scrub(&format!("saw {secret} done")),
            "saw <redacted> done"
        );
    }

    /// A scrubbed error chain keeps its usage classification: redaction must
    /// never turn the documented usage exit code 2 into the runtime-failure
    /// code 1, while the recorded value is still removed.
    #[test]
    fn scrubbing_a_usage_error_preserves_its_exit_classification() {
        let error = with_secret_scrubbing(|| -> Result<()> {
            record_secret("PLANTED-USAGE-KEY");
            Err(aiperf_core::terminal::output::usage_error(
                "--header requires NAME:VALUE or a JSON object, got \"Authorization Bearer PLANTED-USAGE-KEY\"",
            ))
        })
        .expect_err("body fails");
        assert!(
            aiperf_core::terminal::output::is_usage_error(&error),
            "usage classification lost: {error:#}"
        );
        let message = format!("{error:#}");
        assert!(message.contains("<redacted>"), "{message}");
        assert!(!message.contains("PLANTED-USAGE-KEY"), "{message}");
    }

    /// Reserved canonical-option keywords are policy values, never credentials:
    /// recording `auto` would turn the policy rejection's "automatic" into
    /// "<redacted>matic" (and substring-poison every other diagnostic).
    /// Real credential leaves on either side of it still record.
    #[test]
    fn reserved_option_keywords_are_never_recorded() {
        let _scope = SecretScope::enter();
        record_document_secrets(&ConfigYamlValue::from_plain_value(
            json!({"benchmark": {"endpoint": {
                "apiKey": "auto",
                "headers": {"Authorization": "Bearer PLANTED-BESIDE-KEYWORD"},
            }}}),
        ));
        let snapshot = SecretSnapshot::capture();
        assert_eq!(
            snapshot.scrub("apiKey does not support automatic detection"),
            "apiKey does not support automatic detection",
            "the reserved keyword must stay out of the literal store"
        );
        assert_eq!(
            snapshot.scrub("Authorization: Bearer PLANTED-BESIDE-KEYWORD"),
            "Authorization: <redacted>",
            "a real credential beside the keyword still records"
        );
    }

    /// The `extra` recording rule is the segment-based document classifier
    /// plus the exact query-parameter names: credential-named keys record;
    /// generation parameters (which the substring artifact classifier would
    /// over-match) stay readable. This is the DG-1 boundary.
    #[test]
    fn extra_recording_keeps_credential_keys_and_retains_generation_parameters() {
        let _scope = SecretScope::enter();
        for key in [
            "api_key",
            "access_key",
            "auth_token",
            "client_secret",
            "private_key",
            "password",
            "x_acme_token",
            "bearer_token",
            "signature",
            "sig",
            "key",
        ] {
            assert!(is_sensitive_extra_key(key), "{key}");
        }
        for key in [
            "max_tokens",
            "min_tokens",
            "max_completion_tokens",
            "max_new_tokens",
            "stop_token_ids",
            "truncate_prompt_tokens",
            "session_id",
            "author",
            "temperature",
            "acme_auth",
            "keep",
        ] {
            assert!(!is_sensitive_extra_key(key), "{key}");
        }
    }
}
