// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Credential redaction for the config echoed into export artifacts.
//!
//! `profile_export_aiperf.json` embeds the authored `BenchmarkConfig` as
//! `input_config`. Only this exported copy is redacted; the runtime config keeps
//! the credentials needed for dispatch. URL redaction is owned by
//! `crate::model::exchange::redact` (the oracle's `redact_url` port), which also covers
//! sensitive query parameters.
//!
//! Redacted sections for the default endpoint and every named profile:
//! `api_key`, sensitive headers, `urls`, endpoint/readiness/reset/profiler
//! control paths (including exact endpoint credentials), `proxy`, profiler
//! start bodies and target URLs, credential-named `extra` keys recursively at any depth with
//! benign-key string leaves URL-redacted, and JSON template
//! bodies under the same recursive policy (opaque bodies are redacted), the
//! `server_metrics.urls` / `gpu_telemetry.urls` scrape URL lists, and the
//! `export.otel.endpoint` / `export.mlflow.tracking_uri` /
//! `export.wandb.sync_url` sink URLs. The oracle redacts none of
//! the extra-input or scrape/sink-URL values (it leaks them into the same
//! artifacts); redacting them here is a deliberate, recorded divergence.
//! `inputs.json` is intentionally NOT redacted anywhere: it persists the
//! request payloads actually sent to the endpoint, matching the oracle — see
//! `aiperf_results::records::writers` for that policy and its upload disclosure.

use serde_json::{Map, Value};

use crate::model::exchange::redact::REDACTED_VALUE;
use crate::model::exchange::redact::SENSITIVE_HEADER_NAMES;
use crate::model::exchange::redact::SecretValues;
use crate::model::exchange::redact::endpoint_secret_values;
use crate::model::exchange::redact::is_sensitive_extra_input_key;
use crate::model::exchange::redact::is_sensitive_header_name;
use crate::model::exchange::redact::json_has_duplicate_keys;
use crate::model::exchange::redact::redact_endpoint_path_field;
use crate::model::exchange::redact::redact_extra_json_value;
use crate::model::exchange::redact::redact_url;

/// Redact credentials in the serialized `input_config` copy, in place.
///
/// Redacts API keys, sensitive headers, URLs, origin-relative endpoint control
/// paths, extra inputs, and request templates for both the default endpoint and
/// every named endpoint profile. Proxy and profiler values follow that same
/// shared policy.
/// Unexpected shapes are left untouched.
pub fn redact_input_config(value: &mut Value) {
    if let Some(endpoint) = value.get_mut("endpoint").and_then(Value::as_object_mut) {
        redact_endpoint(endpoint);
    }

    for profile_field in ["endpoint_profiles", "endpointProfiles"] {
        if let Some(profiles) = value.get_mut(profile_field).and_then(Value::as_object_mut) {
            for endpoint in profiles.values_mut().filter_map(Value::as_object_mut) {
                redact_endpoint(endpoint);
            }
        }
    }

    // Scrape URL lists carry the same query/userinfo credential risk as the
    // endpoint URLs; the collectors fetch the raw URL but only the redacted
    // copy may persist.
    for section in ["server_metrics", "gpu_telemetry"] {
        if let Some(urls) = value
            .get_mut(section)
            .and_then(|section| section.get_mut("urls"))
            .and_then(Value::as_array_mut)
        {
            redact_url_list(urls);
        }
    }

    // Sink URLs in the export block persist the same way.
    if let Some(export) = value.get_mut("export").and_then(Value::as_object_mut) {
        for (section, field) in [
            ("otel", "endpoint"),
            ("mlflow", "tracking_uri"),
            ("wandb", "sync_url"),
        ] {
            let Some(slot) = export
                .get_mut(section)
                .and_then(|section| section.get_mut(field))
            else {
                continue;
            };
            if let Some(url) = slot.as_str() {
                let redacted = redact_url(url);
                *slot = Value::String(redacted);
            }
        }
    }
    // Dataset paths are not endpoint URLs: scheme-less userinfo heuristics
    // would corrupt legal local paths containing a colon before an @.
    if let Some(datasets) = value.get_mut("datasets").and_then(Value::as_array_mut) {
        for dataset in datasets.iter_mut() {
            let Some(path) = dataset.get_mut("path") else {
                continue;
            };
            if let Some(text) = path.as_str() {
                *path = Value::String(redact_dataset_path(text));
            }
        }
    }
}

/// Redact one serialized endpoint profile in place.
///
/// Default and named endpoint profiles share the same exported-copy policy;
/// only their authoring paths differ. Unexpected shapes are left untouched.
fn redact_endpoint(endpoint: &mut Map<String, Value>) {
    let secrets = endpoint_secret_values(endpoint);
    for field in ["path", "readiness_path", "readinessPath"] {
        redact_endpoint_path_field(endpoint, field, &secrets);
    }
    for reset_field in ["reset_kv_cache", "resetKvCache"] {
        if let Some(reset) = endpoint.get_mut(reset_field).and_then(Value::as_object_mut) {
            redact_endpoint_path_field(reset, "path", &secrets);
        }
    }

    for api_key_field in ["api_key", "apiKey"] {
        if let Some(api_key) = endpoint.get_mut(api_key_field)
            && !api_key.is_null()
        {
            *api_key = Value::String(REDACTED_VALUE.to_string());
        }
    }

    if let Some(headers) = endpoint.get_mut("headers").and_then(Value::as_object_mut) {
        for (name, header_value) in headers.iter_mut() {
            if is_sensitive_header_name(&name.to_lowercase()) {
                *header_value = Value::String(REDACTED_VALUE.to_string());
            }
        }
    }

    if let Some(urls) = endpoint.get_mut("urls").and_then(Value::as_array_mut) {
        redact_url_list(urls);
    }

    redact_endpoint_proxy(endpoint);
    redact_server_profiler(endpoint, &secrets);

    // Vendor request-body extras are an open bag: a credential-named key
    // (`--extra-inputs api_key:sk-...`) redacts its whole value whatever
    // the value's JSON type, at any depth. A benign key may
    // still carry a credentialed URL (a presigned image_url), so string
    // leaves pass through redact_url too — it rewrites only credential
    // parts, leaving benign content byte-stable.
    if let Some(extra) = endpoint.get_mut("extra") {
        redact_extra_json_value(extra);
    }
    if let Some(template) = endpoint
        .get_mut("extra")
        .and_then(Value::as_object_mut)
        .and_then(|extra| extra.get_mut("payload_template"))
    {
        redact_payload_template(template);
    }
    if let Some(template) = endpoint.get_mut("template") {
        redact_template(template);
    }
}

/// Redact opaque profiler start bodies, target URLs, and control paths.
///
/// Named profiles accept the Config-v2 camelCase spellings as well as the
/// serialized snake_case form. Explicit null bodies and unexpected shapes stay
/// untouched so redaction never invents configuration.
fn redact_server_profiler(endpoint: &mut Map<String, Value>, secrets: &SecretValues) {
    for profiler_field in ["server_profiler", "serverProfiler"] {
        if let Some(profiler) = endpoint
            .get_mut(profiler_field)
            .and_then(Value::as_object_mut)
        {
            if let Some(urls) = profiler.get_mut("urls").and_then(Value::as_array_mut) {
                redact_url_list(urls);
            }
            for path_field in ["start_path", "startPath", "stop_path", "stopPath"] {
                redact_endpoint_path_field(profiler, path_field, secrets);
            }
            for body_field in ["start_body", "startBody"] {
                if let Some(body) = profiler.get_mut(body_field)
                    && !body.is_null()
                {
                    *body = Value::String(REDACTED_VALUE.to_string());
                }
            }
        }
    }
}

/// Redact credentials in a serialized endpoint's optional proxy URL, in place.
///
/// This is the shared default/named-profile policy for exported artifacts and
/// Kubernetes authoring. Unexpected proxy shapes are left untouched.
pub fn redact_endpoint_proxy(endpoint: &mut Map<String, Value>) {
    if let Some(proxy) = endpoint.get_mut("proxy")
        && let Some(url) = proxy.as_str()
    {
        *proxy = Value::String(redact_url(url));
    }
}

/// Redact URL credentials in any scheme-qualified remote dataset path.
///
/// The gate is "does this value start with a URI scheme", not "is this one of
/// the schemes the dataset fetcher accepts": a credential is a credential
/// whatever the scheme, and a path the run cannot fetch (`gs://`, `az://`, a
/// typo'd `htps://`) must still not persist its userinfo or query signature on
/// the CR or in the exported `input_config`. The run fails closed later, at
/// reference parsing, without ever having carried the secret. Local paths have
/// no `scheme://` prefix and stay byte-stable rather than being rewritten by
/// the scheme-less userinfo heuristic (`C:/corpus/user@corp.jsonl`,
/// `data:v2/user@corp.jsonl`). Scheme parsing is case-insensitive, unlike
/// filesystem path syntax.
///
/// A `${VAR}` reference is never proof about the *whole* value. A remote path
/// that mixes an authored reference with a cleartext credential — a presigned
/// signature next to a `${TAG:public}` default, say — still carries a bearer
/// credential, so the credential spans of a scheme-qualified path are redacted
/// whether or not a reference also appears in it. A reference in a
/// non-credential position keeps its bytes; one that occupies a credential
/// position (userinfo or a sensitive query value) becomes [`REDACTED_VALUE`],
/// which is an unresolved marker and therefore fails closed instead of
/// executing as a literal reference. The same holds for a reference that wraps
/// the whole value: `${DATASET_URL:https://user:pass@host/x.jsonl}` keeps its
/// reference bytes and loses the userinfo, which makes it a fail-closed marker
/// that the Secret-backed `AIPERF_INJECTED_DATASET_URLS` transport must fill.
pub fn redact_dataset_path(path: &str) -> String {
    // Query redaction owns the value span through the end of the URL. Keep a
    // whole-value environment reference's closing brace outside that span.
    if let Some(reference) = path
        .strip_prefix("${")
        .and_then(|path| path.strip_suffix('}'))
        && let Some((name, default)) = reference.split_once(':')
        && is_scheme_qualified(default)
    {
        return format!("${{{name}:{}}}", redact_url(default));
    }
    if is_scheme_qualified(path) {
        redact_url(path)
    } else {
        path.to_owned()
    }
}

/// Whether `value` carries a URI scheme followed by `://` (RFC 3986
/// `scheme = ALPHA *( ALPHA / DIGIT / "+" / "-" / "." )`). Any scheme counts:
/// [`redact_url`] redacts userinfo and sensitive query parameters for every
/// scheme, so restricting the gate to a known set would leak the credentials of
/// every other one.
///
/// The scheme token need not start the value. A whole-value `${VAR:default}`
/// reference is sanctioned authoring (the operator-bound refusal recommends it,
/// and the reference is resolved at materialization), and its credential lives
/// inside the default: `${DATASET_URL:https://user:pass@host/x.jsonl}` would
/// otherwise pass the gate byte-stable and ride the CR and the preview. The
/// token immediately before `://` is the scheme, so the reference prefix is
/// tolerated without a reference grammar and a local path (which has no `://`
/// at all) stays byte-stable.
fn is_scheme_qualified(value: &str) -> bool {
    let Some(separator) = value.find("://") else {
        return false;
    };
    let is_scheme_character =
        |character: char| character.is_ascii_alphanumeric() || matches!(character, '+' | '-' | '.');
    let scheme = value[..separator]
        .rsplit(|character: char| !is_scheme_character(character))
        .next()
        .unwrap_or_default();
    let mut characters = scheme.chars();
    characters
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic())
        && characters.all(is_scheme_character)
}

/// Redact an `extra.payload_template` without hiding a named template or
/// file path. Structured JSON/Jinja bodies fail closed in the public copy;
/// runtime projection handles their exact Secret restoration separately.
fn redact_payload_template(template: &mut Value) {
    let Some(text) = template.as_str() else {
        redact_template(template);
        return;
    };
    if serde_json::from_str::<Value>(text).is_ok() {
        redact_template(template);
        return;
    }
    let trimmed = text.trim_start();
    if trimmed.starts_with('{')
        || trimmed.starts_with('[')
        || text.contains("{{")
        || text.contains("{%")
        || redact_url(text) != text
    {
        *template = Value::String(REDACTED_VALUE.to_owned());
    }
}

/// Redact one authored endpoint template, in place.
///
/// JSON templates use the extra-input credential policy; opaque templates fail
/// closed because substitutions can prevent safe inspection of the body. This
/// is the owning rule for both the exported `input_config` copy and any other
/// boundary that renders an authored template, so callers must route through
/// it rather than reimplementing the policy.
pub fn redact_template(template: &mut Value) {
    if template.is_null() {
        return;
    }
    if let Some(text) = template.as_str() {
        let Ok(mut body) = serde_json::from_str::<Value>(text) else {
            *template = Value::String(REDACTED_VALUE.to_owned());
            return;
        };
        redact_extra_json_value(&mut body);
        // Always serialize the decoded value: duplicate keys in the original
        // text may contain credentials even when the final key is benign.
        *template = Value::String(body.to_string());
    } else {
        redact_extra_json_value(template);
    }
}

fn credential_key(key: &str, bag: bool) -> bool {
    let normalized = key.to_ascii_lowercase().replace(['-', '_', ' '], "");
    matches!(
        normalized.as_str(),
        "apikey"
            | "password"
            | "passwd"
            | "clientsecret"
            | "accesstoken"
            | "refreshtoken"
            | "authtoken"
            | "bearertoken"
            | "runtoken"
            | "privatekey"
            | "secret"
            | "aiperfruntoken"
            | "awssecretaccesskey"
            | "awsaccesskeyid"
            | "awssessiontoken"
            | "hftoken"
            | "credential"
            | "credentials"
    ) || (bag && is_sensitive_extra_input_key(key))
}

fn is_benign_noncredential_value(value: &Value) -> bool {
    value.is_number()
        || value.is_boolean()
        || value
            .as_array()
            .is_some_and(|items| items.iter().all(Value::is_number))
}

pub(crate) fn is_benign_template_generation_key(key: &str) -> bool {
    let normalized = key.to_ascii_lowercase().replace(['-', '_'], "");
    matches!(
        normalized.as_str(),
        "sessionid"
            | "skipspecialtokens"
            | "returntokenids"
            | "tokencount"
            | "stoptokenids"
            | "allowedtokenids"
            | "truncateprompttokens"
            | "spacesbetweenspecialtokens"
            | "tokenizer"
            | "author"
            | "mintokens"
            | "maxtokens"
            | "maxnewtokens"
            | "maxcompletiontokens"
            | "maxoutputtokens"
            | "addspecialtokens"
            | "topntokens"
            | "minnewtokens"
            | "maxtokenstosample"
            | "returntokensastokenids"
            | "budgettokens"
    )
}

fn opaque_credential_key(key: &str, value: &str) -> bool {
    if credential_key(key, false) || template_exact_open_credential_key(key) {
        return true;
    }
    if !template_open_credential_key(key) {
        return false;
    }
    serde_json::from_str::<Value>(value)
        .map_or(true, |parsed| !is_benign_noncredential_value(&parsed))
}

/// Whether a field carries a credential, excluding numeric generation limits.
pub fn credential_field(key: &str, value: &Value, bag: bool) -> bool {
    if value.is_number()
        && matches!(
            key,
            "min_tokens"
                | "max_tokens"
                | "max_new_tokens"
                | "max_completion_tokens"
                | "max_output_tokens"
        )
    {
        return false;
    }
    if !value.is_string() && bag && is_benign_noncredential_value(value) {
        return credential_key(key, false);
    }
    credential_key(key, bag)
}

/// Whether a JSON object is an open vendor/extension bag.
pub fn is_bag(key: &str) -> bool {
    matches!(
        key,
        "extra" | "variables" | "env" | "environment_variables" | "config" | "values"
    )
}

fn open_credential_key(key: &str) -> bool {
    SENSITIVE_HEADER_NAMES
        .iter()
        .any(|name| key.eq_ignore_ascii_case(name))
        || matches!(
            key.to_ascii_lowercase()
                .replace(['-', '_', ' '], "")
                .as_str(),
            "token" | "accesskey"
        )
}

fn template_exact_open_credential_key(key: &str) -> bool {
    let normalized = key.replace('_', "-");
    open_credential_key(key)
        || SENSITIVE_HEADER_NAMES
            .iter()
            .any(|name| normalized.eq_ignore_ascii_case(name))
}

fn template_open_credential_key(key: &str) -> bool {
    !is_benign_template_generation_key(key)
        && (template_exact_open_credential_key(key)
            || is_sensitive_header_name(&key.replace('_', "-")))
}

/// Whether an open JSON value contains credential strings under the Secret-slot
/// policy. Numeric generation limits remain ordinary configuration.
pub fn contains_credential_value(value: &Value, bag: bool) -> bool {
    match value {
        Value::Object(map) => map.iter().any(|(key, child)| {
            !child.is_null()
                && ((credential_field(key, child, bag)
                    && !matches!(
                        key.as_str(),
                        "session_id" | "skip_special_tokens" | "return_token_ids" | "token_count"
                    ))
                    || (bag && open_credential_key(key))
                    || contains_credential_value(child, bag || is_bag(key)))
        }),
        Value::Array(items) => items
            .iter()
            .any(|child| contains_credential_value(child, bag)),
        Value::String(text) => bag && redact_url(text) != *text,
        _ => false,
    }
}

fn contains_template_credential_value(value: &Value, bag: bool, literal_statement: bool) -> bool {
    match value {
        Value::Object(map) => map.iter().any(|(key, child)| {
            if child.is_null() {
                return false;
            }
            let exact_credential = credential_field(key, child, false)
                || (bag && template_exact_open_credential_key(key));
            let substring_credential = bag
                && !exact_credential
                && template_open_credential_key(key)
                && !is_benign_noncredential_value(child);
            if exact_credential || substring_credential {
                return match child {
                    Value::String(text) => {
                        literal_statement
                            || template_value_has_literal_credential(text, false, false)
                    }
                    Value::Array(_) | Value::Object(_) => {
                        template_container_has_literal_credential(child, literal_statement)
                    }
                    _ => true,
                };
            }
            contains_template_credential_value(child, bag || is_bag(key), literal_statement)
        }),
        Value::Array(items) => items
            .iter()
            .any(|child| contains_template_credential_value(child, bag, literal_statement)),
        Value::String(text) => bag && redact_url(text) != *text,
        _ => false,
    }
}

fn template_container_has_literal_credential(value: &Value, literal_statement: bool) -> bool {
    match value {
        Value::String(text) => {
            literal_statement || template_value_has_literal_credential(text, false, false)
        }
        Value::Array(items) => items
            .iter()
            .any(|child| template_container_has_literal_credential(child, literal_statement)),
        Value::Object(map) => map
            .values()
            .any(|child| template_container_has_literal_credential(child, literal_statement)),
        _ => true,
    }
}

fn template_value_has_literal_credential(
    text: &str,
    opaque: bool,
    stripped_outer_quotes: bool,
) -> bool {
    let mut remainder = text;
    let mut has_substitution = false;
    while let Some(start) = remainder.find("{{") {
        let prefix = &remainder[..start];
        if !prefix.trim().is_empty()
            && !is_safe_auth_scheme_prefix(prefix)
            && !prefix
                .trim()
                .chars()
                .all(|character| matches!(character, '{' | '[' | '}' | ']' | ','))
        {
            return true;
        }
        let Some(end) = remainder[start + 2..].find("}}") else {
            return true;
        };
        let expression = &remainder[start + 2..start + 2 + end];
        if jinja_expression_has_literal(expression) {
            return true;
        }
        has_substitution = true;
        remainder = &remainder[start + 2 + end + 2..];
    }
    if !has_substitution {
        return true;
    }
    if opaque {
        let trimmed = remainder.trim_start();
        let mut remainder = trimmed;
        while remainder.starts_with('}') || remainder.starts_with(']') {
            remainder = &remainder[1..];
        }
        if let Some(after) = remainder.strip_prefix(',') {
            let after = after.trim_start();
            return stripped_outer_quotes || !after.starts_with(['"', '\'']);
        }
        !remainder.is_empty()
    } else {
        !remainder.trim().is_empty()
    }
}

fn jinja_expression_has_literal(expression: &str) -> bool {
    if expression.contains('"') || expression.contains('\'') {
        return true;
    }
    let mut token = String::new();
    let mut numeric_index = false;
    for (index, character) in expression.char_indices() {
        if numeric_index {
            if character == ']' {
                numeric_index = false;
            }
            continue;
        }
        if character.is_ascii_digit() {
            let before = expression[..index].trim_end();
            let before = before
                .strip_suffix('-')
                .or_else(|| before.strip_suffix('+'))
                .unwrap_or(before);
            if let Some(before_bracket) = before.strip_suffix('[') {
                let before_bracket = before_bracket.trim_end();
                if before_bracket.chars().last().is_some_and(|character| {
                    character.is_alphanumeric() || matches!(character, '_' | ']' | ')' | '\'' | '"')
                }) {
                    numeric_index = true;
                    continue;
                }
            }
        }
        if character.is_alphanumeric() || character == '_' {
            token.push(character);
        } else {
            if jinja_token_is_literal(&token) {
                return true;
            }
            token.clear();
        }
    }
    jinja_token_is_literal(&token)
}

fn jinja_token_is_literal(token: &str) -> bool {
    token
        .chars()
        .next()
        .is_some_and(|character| character.is_ascii_digit())
        || matches!(token, "true" | "false" | "null" | "none")
}

fn jinja_body_has_static_text(body: &str) -> bool {
    let mut remainder = body;
    loop {
        let Some((start, close)) = [("{{", "}}"), ("{%", "%}"), ("{#", "#}")]
            .into_iter()
            .filter_map(|(open, close)| remainder.find(open).map(|start| (start, close)))
            .min_by_key(|(start, _)| *start)
        else {
            return !remainder.trim().is_empty();
        };
        if !remainder[..start].trim().is_empty() {
            return true;
        }
        let Some(end) = remainder[start + 2..].find(close) else {
            return true;
        };
        if close == "}}" && jinja_expression_has_literal(&remainder[start + 2..start + 2 + end]) {
            return true;
        }
        remainder = &remainder[start + 2 + end + 2..];
    }
}

fn jinja_statement_has_literal_credential(text: &str) -> bool {
    const MAX_BLOCKS: usize = 128;
    let mut remainder = text;
    let mut stack = Vec::new();
    let mut blocks = 0usize;
    while let Some(start) = remainder.find("{%") {
        if let Some(kind) = stack.last().copied() {
            let body = &remainder[..start];
            let has_literal_body = match kind {
                "for" | "if" => opaque_assignment_contains_credentials(body, '"', false),
                _ => false,
            } || (stack.iter().any(|kind| matches!(*kind, "set" | "macro"))
                && jinja_body_has_static_text(body));
            if has_literal_body {
                return true;
            }
        }
        let Some(end) = remainder[start + 2..].find("%}") else {
            return true;
        };
        let statement = remainder[start + 2..start + 2 + end]
            .trim_start_matches('-')
            .trim_start();
        let kind = statement
            .split(|character: char| character.is_whitespace() || character == '(')
            .next()
            .unwrap_or("");
        if matches!(kind, "set" | "with" | "for" | "macro" | "call")
            && jinja_expression_has_literal(statement)
        {
            return true;
        }
        match kind {
            "set" | "macro" | "for" | "if" => {
                if kind != "set" || !statement.contains('=') {
                    stack.push(kind);
                    blocks += 1;
                    if blocks > MAX_BLOCKS {
                        return true;
                    }
                }
            }
            "endset" | "endmacro" | "endfor" | "endif" => {
                // `end<kind>` closes `<kind>`.
                let expected = kind.strip_prefix("end").unwrap_or(kind);
                if stack.pop() != Some(expected) {
                    return true;
                }
            }
            _ => {}
        }
        remainder = &remainder[start + 2 + end + 2..];
    }
    !stack.is_empty()
}

fn is_safe_auth_scheme_prefix(prefix: &str) -> bool {
    matches!(prefix.trim(), "Bearer" | "Basic" | "Token")
        && prefix.chars().last().is_some_and(char::is_whitespace)
}

/// Inspect endpoint template text without normalizing its authored bytes.
/// Valid JSON uses the structured credential policy. Opaque Jinja still gets a
/// lexical key/value scan so substitutions cannot hide a literal credential;
/// named templates, file paths, and benign Jinja remain executable.
pub fn endpoint_template_text_contains_credentials(text: &str) -> bool {
    match serde_json::from_str::<Value>(text) {
        Ok(body) => {
            json_has_duplicate_keys(text)
                || contains_template_credential_value(
                    &body,
                    true,
                    jinja_statement_has_literal_credential(text),
                )
        }
        Err(_) => opaque_template_contains_credentials(text),
    }
}

/// Inspect an endpoint request template or Config-v2 `{body, responseField}`.
pub fn endpoint_template_contains_credentials(template: &Value) -> bool {
    match template {
        Value::String(text) => endpoint_template_text_contains_credentials(text),
        Value::Object(map) if map.contains_key("body") => map
            .get("body")
            .is_some_and(endpoint_template_contains_credentials),
        value => contains_credential_value(value, true),
    }
}

fn value_after_colon(text: &str) -> Result<Option<&str>, ()> {
    let mut remainder = text.trim_start();
    if !remainder.starts_with("{#") && !remainder.starts_with("{%") && !remainder.starts_with(':') {
        return Ok(None);
    }
    while remainder.starts_with("{#") {
        let Some(end) = remainder[2..].find("#}") else {
            return Err(());
        };
        remainder = remainder[end + 4..].trim_start();
    }
    while remainder.starts_with("{%") {
        let Some(end) = remainder[2..].find("%}") else {
            return Err(());
        };
        remainder = remainder[end + 4..].trim_start();
    }
    let Some(value) = remainder.strip_prefix(':') else {
        return Ok(None);
    };
    Ok(Some(template_value_span(value.trim_start())))
}

fn template_value_span(text: &str) -> &str {
    let bytes = text.as_bytes();
    let mut index = 0;
    let mut depth = 0usize;
    let mut quote = None;
    while index < bytes.len() {
        let byte = bytes[index];
        if let Some(active) = quote {
            if byte == b'\\' {
                index = (index + 2).min(bytes.len());
                continue;
            }
            if byte == active {
                quote = None;
            }
            index += 1;
            continue;
        }
        if matches!(byte, b'\'' | b'"') {
            quote = Some(byte);
            index += 1;
            continue;
        }
        if byte == b'{' && index + 1 < bytes.len() {
            let (open, close) = match bytes[index + 1] {
                b'{' => ("{{", "}}"),
                b'%' => ("{%", "%}"),
                b'#' => ("{#", "#}"),
                _ => ("", ""),
            };
            if !open.is_empty() {
                let Some(end) = text[index + 2..].find(close) else {
                    return text;
                };
                index += 2 + end + 2;
                continue;
            }
        }
        match byte {
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                if depth == 0 {
                    return &text[..index];
                }
                depth -= 1;
            }
            b',' if depth == 0 => return &text[..index],
            _ => {}
        }
        index += 1;
    }
    text
}

fn opaque_template_contains_credentials(text: &str) -> bool {
    let statement_literal = jinja_statement_has_literal_credential(text);
    (text.contains("://") && redact_url(text) != text)
        || opaque_assignment_contains_credentials(text, '"', statement_literal)
        || opaque_assignment_contains_credentials(text, '\'', statement_literal)
}

fn strip_template_quotes(value: &str) -> &str {
    let bytes = value.as_bytes();
    if bytes.len() >= 2 && matches!(bytes[0], b'\'' | b'"') && bytes[bytes.len() - 1] == bytes[0] {
        &value[1..value.len() - 1]
    } else {
        value
    }
}

fn opaque_container_has_literal_credential(text: &str) -> bool {
    let inner = match (text.as_bytes().first(), text.as_bytes().last()) {
        (Some(b'['), Some(b']')) | (Some(b'{'), Some(b'}')) => &text[1..text.len() - 1],
        _ => text,
    };
    let bytes = inner.as_bytes();
    let mut members = Vec::new();
    let mut start = 0;
    let mut index = 0;
    let mut depth = 0usize;
    let mut quote = None;
    while index < bytes.len() {
        let byte = bytes[index];
        if let Some(active) = quote {
            if byte == b'\\' {
                index = (index + 2).min(bytes.len());
                continue;
            }
            if byte == active {
                quote = None;
            }
            index += 1;
            continue;
        }
        if matches!(byte, b'\'' | b'"') {
            quote = Some(byte);
            index += 1;
            continue;
        }
        if byte == b'{' && index + 1 < bytes.len() {
            let close = match bytes[index + 1] {
                b'{' => "}}",
                b'%' => "%}",
                b'#' => "#}",
                _ => "",
            };
            if !close.is_empty() {
                let Some(end) = inner[index + 2..].find(close) else {
                    break;
                };
                index += 2 + end + 2;
                continue;
            }
        }
        match byte {
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                members.push(&inner[start..index]);
                start = index + 1;
            }
            _ => {}
        }
        index += 1;
    }
    members.push(&inner[start..]);
    members.into_iter().any(|member| {
        let member = member.trim();
        let stripped = strip_template_quotes(member);
        !stripped.is_empty()
            && template_value_has_literal_credential(stripped, true, stripped.len() != member.len())
    })
}

fn opaque_assignment_contains_credentials(
    text: &str,
    quote: char,
    statement_literal: bool,
) -> bool {
    let mut cursor = 0;
    // Bound repeated suffix scans while allowing the projection's 96-level depth.
    const MAX_TEMPLATE_DEPTH: usize = 96;
    let budget_per_byte = 4 * MAX_TEMPLATE_DEPTH + 8;
    let mut remaining_work = text.len().saturating_mul(budget_per_byte).max(128);
    while let Some(relative) = text[cursor..].find(quote) {
        let start = cursor + relative;
        let mut escaped = false;
        let mut end = None;
        for (offset, character) in text[start + 1..].char_indices() {
            if remaining_work == 0 {
                return true;
            }
            remaining_work -= 1;
            if escaped {
                escaped = false;
                continue;
            }
            match character {
                '\\' => escaped = true,
                character if character == quote => {
                    end = Some(start + 1 + offset + 1);
                    break;
                }
                _ => {}
            }
        }
        let Some(end) = end else {
            cursor = start + 1;
            continue;
        };
        cursor = end;
        let key = if quote == '"' {
            let Ok(key) = serde_json::from_str::<String>(&text[start..end]) else {
                continue;
            };
            key
        } else {
            text[start + 1..end - 1]
                .replace("\\'", "'")
                .replace("\\\\", "\\")
        };
        let value = match value_after_colon(&text[end..]) {
            Ok(Some(value)) => value,
            Ok(None) => continue,
            Err(()) => return true,
        };
        let assignment_work = value.len().saturating_mul(4);
        let Some(remaining) = remaining_work.checked_sub(assignment_work) else {
            return true;
        };
        remaining_work = remaining;
        let raw_value = value.trim();
        let value = strip_template_quotes(raw_value);
        let stripped_outer_quotes = value.len() != raw_value.len();
        let credential_keyed = opaque_credential_key(&key, raw_value);
        if credential_keyed
            && !value.starts_with("{{")
            && matches!(value.as_bytes().first(), Some(b'[' | b'{'))
        {
            let closed_container = matches!(
                (value.as_bytes().first(), value.as_bytes().last()),
                (Some(b'['), Some(b']')) | (Some(b'{'), Some(b'}'))
            );
            if !closed_container || opaque_container_has_literal_credential(value) {
                return true;
            }
            continue;
        }
        let skip_substitution = value == "null"
            || (value.contains("{{")
                && !statement_literal
                && !template_value_has_literal_credential(value, true, stripped_outer_quotes));
        if skip_substitution {
            continue;
        }
        if credential_keyed || redact_url(value) != value {
            return true;
        }
    }
    false
}

/// Redact every string URL in a serialized list, in place.
fn redact_url_list(urls: &mut [Value]) {
    for url in urls.iter_mut() {
        if let Some(text) = url.as_str() {
            let redacted = redact_url(text);
            *url = Value::String(redacted);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn opaque_quote_scan_fails_closed_at_its_work_bound() {
        let adversarial = format!("\"text\": {}", "\\\"".repeat(4096));
        assert!(opaque_assignment_contains_credentials(
            &adversarial,
            '"',
            false
        ));
    }

    #[test]
    fn opaque_value_spans_share_the_quote_work_bound() {
        let adversarial = "\"k\":[".repeat(4096);
        assert!(opaque_assignment_contains_credentials(
            &adversarial,
            '"',
            false
        ));
    }

    #[test]
    fn opaque_nested_chat_template_stays_within_the_work_bound() {
        let prompt = "ordinary system prompt ".repeat(256);
        let prompt = format!("{prompt:?}");
        let template = [
            "{\"model\":\"m\",\"messages\":[{\"role\":\"system\",\"content\":",
            &prompt,
            "},{\"role\":\"user\",\"content\":{{ text|tojson }}}]}",
        ]
        .concat();
        assert!(!opaque_assignment_contains_credentials(
            &template, '"', false
        ));
    }

    #[test]
    fn header_redaction_uses_shared_name_and_substring_policy() {
        for name in crate::model::exchange::redact::SENSITIVE_HEADER_NAMES
            .iter()
            .copied()
            .chain([
                "X-Custom-Auth",
                "X-Custom-Token",
                "X-Custom-Secret",
                "X-Custom-Password",
                "X-Custom-Passwd",
                "X-Custom-Credential",
                "X-Custom-Cookie",
                "X-Custom-Apikey",
                "X-Custom-Api-Key",
                "X-Custom-Api_Key",
                "X-Custom-Session",
                "X-Custom-Signature",
                "X-Custom-Sas-Key",
                "X-Custom-Access-Key",
                "X-Custom-Private-Key",
            ])
        {
            for name in [name.to_owned(), name.to_uppercase()] {
                for secret in [
                    json!("REDACTION-UNIT-CANARY"),
                    json!(["REDACTION-UNIT-CANARY"]),
                    Value::Null,
                ] {
                    let mut cfg = json!({"endpoint": {"headers": {
                        name.clone(): secret, "X-Custom-Tracking": "trace-safe"
                    }}});
                    let authored = cfg.clone();
                    redact_input_config(&mut cfg);
                    assert!(
                        cfg["endpoint"]["headers"][&name] == REDACTED_VALUE,
                        "header {name} not redacted"
                    );
                    assert_eq!(
                        cfg["endpoint"]["headers"]["X-Custom-Tracking"],
                        "trace-safe"
                    );
                    assert!(authored != cfg, "only the persistence copy changes");
                    let once = cfg.clone();
                    redact_input_config(&mut cfg);
                    assert_eq!(cfg, once);
                }
            }
        }
    }

    #[test]
    fn redacts_api_key_headers_and_url_userinfo() {
        let mut cfg = json!({
            "endpoint": {
                "urls": ["http://user:secret@host:8000", "http://127.0.0.1:8000"],
                "api_key": "sk-integration-secret-REDACT-12345",
                "headers": {
                    "Authorization": "Bearer sk-integration-secret-REDACT-12345",
                    "X-Api-Key": "sk-integration-secret-REDACT-12345",
                    "X-Custom-Tracking": "trace-abc-123"
                }
            }
        });

        redact_input_config(&mut cfg);
        let serialized = serde_json::to_string(&cfg).unwrap();

        assert!(
            !serialized.contains("sk-integration-secret-REDACT-12345"),
            "api key leaked: {serialized}"
        );
        assert!(
            !serialized.contains("user:secret"),
            "userinfo leaked: {serialized}"
        );
        let endpoint = &cfg["endpoint"];
        assert_eq!(endpoint["api_key"], REDACTED_VALUE);
        assert_eq!(endpoint["headers"]["Authorization"], REDACTED_VALUE);
        assert_eq!(endpoint["headers"]["X-Api-Key"], REDACTED_VALUE);
        assert_eq!(endpoint["headers"]["X-Custom-Tracking"], "trace-abc-123");
        assert_eq!(endpoint["urls"][1], "http://127.0.0.1:8000");
        assert_eq!(endpoint["urls"][0], "http://<redacted>@host:8000");
    }

    #[test]
    fn profiler_start_body_and_urls_are_redacted() {
        let mut cfg = json!({
            "endpoint": {
                "server_profiler": {
                    "urls": ["http://user:url-secret@profiler.test:9000?token=query-secret"],
                    "start_body": {"num_steps": 2, "token": "body-secret"}
                }
            }
        });
        let authored = cfg.clone();

        redact_input_config(&mut cfg);
        let serialized = serde_json::to_string(&cfg).unwrap();
        for secret in ["body-secret", "url-secret", "query-secret"] {
            assert!(
                !serialized.contains(secret),
                "profiler secret leaked: {serialized}"
            );
        }
        assert_eq!(
            cfg["endpoint"]["server_profiler"]["start_body"],
            REDACTED_VALUE
        );
        assert_eq!(
            cfg["endpoint"]["server_profiler"]["urls"][0],
            "http://<redacted>@profiler.test:9000?token=<redacted>"
        );
        assert!(authored != cfg, "only the persistence copy changes");
        let once = cfg.clone();
        redact_input_config(&mut cfg);
        assert_eq!(cfg, once);

        let mut null_body = json!({
            "endpoint": {"server_profiler": {"start_body": null}}
        });
        redact_input_config(&mut null_body);
        assert!(null_body["endpoint"]["server_profiler"]["start_body"].is_null());

        let mut empty_profiler = json!({"endpoint": {"server_profiler": {}}});
        redact_input_config(&mut empty_profiler);
        assert!(
            empty_profiler["endpoint"]["server_profiler"]
                .get("start_body")
                .is_none()
        );

        let mut empty = json!({"endpoint": {}});
        redact_input_config(&mut empty);
        assert!(empty["endpoint"].get("server_profiler").is_none());
    }

    #[test]
    fn named_profile_profiler_secrets_are_redacted_in_both_spellings() {
        let mut cfg = json!({
            "endpoint_profiles": {
                "snake": {
                    "server_profiler": {
                        "urls": ["http://user:snake-url-secret@profiler.test:9000?token=snake-query-secret"],
                        "start_body": {"token": "snake-body-secret"}
                    }
                },
                "camel": {
                    "serverProfiler": {
                        "urls": ["http://user:camel-url-secret@profiler.test:9001?token=camel-query-secret"],
                        "startBody": {"token": "camel-body-secret"}
                    }
                }
            }
        });

        redact_input_config(&mut cfg);
        let serialized = serde_json::to_string(&cfg).unwrap();
        for secret in [
            "snake-body-secret",
            "snake-url-secret",
            "snake-query-secret",
            "camel-body-secret",
            "camel-url-secret",
            "camel-query-secret",
        ] {
            assert!(
                !serialized.contains(secret),
                "named-profile profiler secret leaked: {serialized}"
            );
        }
        assert_eq!(
            cfg["endpoint_profiles"]["snake"]["server_profiler"]["start_body"],
            REDACTED_VALUE
        );
        assert_eq!(
            cfg["endpoint_profiles"]["camel"]["serverProfiler"]["startBody"],
            REDACTED_VALUE
        );
        let once = cfg.clone();
        redact_input_config(&mut cfg);
        assert_eq!(cfg, once);
    }

    #[test]
    fn named_profile_endpoint_credentials_are_redacted() {
        let mut cfg = json!({
            "endpoint_profiles": {
                "named": {
                    "api_key": "named-api-key-secret",
                    "headers": {
                        "Authorization": "Bearer named-header-secret",
                        "X-Custom-Tracking": "trace-safe"
                    },
                    "urls": [
                        "http://named-user:named-url-secret@endpoint.test:8000/v1?token=named-query-secret&keep=1"
                    ],
                    "extra": {
                        "client_secret": "named-extra-secret",
                        "payload_template": "{\"api_key\":\"extra-template-secret\"}",
                        "keep": 1
                    },
                    "template": "{\"api_key\":\"named-template-secret\",\"safe\":1}"
                },
                "file": {
                    "extra": {"payload_template": "/tmp/template.json"}
                },
                "jinja": {
                    "extra": {"payload_template": "{{ {'api_key': 'jinja-template-secret'} | tojson }}"}
                }
            }
        });

        redact_input_config(&mut cfg);
        let serialized = serde_json::to_string(&cfg).unwrap();
        for secret in [
            "named-api-key-secret",
            "named-header-secret",
            "named-url-secret",
            "named-query-secret",
            "named-extra-secret",
            "named-template-secret",
            "extra-template-secret",
            "jinja-template-secret",
        ] {
            assert!(
                !serialized.contains(secret),
                "named-profile credential leaked: {serialized}"
            );
        }
        let named = &cfg["endpoint_profiles"]["named"];
        assert_eq!(named["api_key"], REDACTED_VALUE);
        assert_eq!(named["headers"]["Authorization"], REDACTED_VALUE);
        assert_eq!(named["headers"]["X-Custom-Tracking"], "trace-safe");
        assert_eq!(named["extra"]["client_secret"], REDACTED_VALUE);
        assert_eq!(
            named["extra"]["payload_template"],
            "{\"api_key\":\"<redacted>\"}"
        );
        assert_eq!(named["extra"]["keep"], 1);
        assert_eq!(
            cfg["endpoint_profiles"]["file"]["extra"]["payload_template"],
            "/tmp/template.json"
        );
        assert_eq!(
            cfg["endpoint_profiles"]["jinja"]["extra"]["payload_template"],
            REDACTED_VALUE
        );
        let once = cfg.clone();
        redact_input_config(&mut cfg);
        assert_eq!(cfg, once);
    }

    #[test]
    fn proxy_credentials_and_sensitive_query_parameters_are_redacted() {
        let mut cfg = json!({
            "endpoint": {
                "proxy": "http://planted-proxy-user:planted-proxy-secret@proxy.test:3128?api_key=planted-proxy-query&keep=1"
            }
        });
        let authored = cfg.clone();

        redact_input_config(&mut cfg);
        let serialized = serde_json::to_string(&cfg).unwrap();

        for secret in [
            "planted-proxy-user",
            "planted-proxy-secret",
            "planted-proxy-query",
        ] {
            assert!(
                !serialized.contains(secret),
                "proxy credential leaked: {serialized}"
            );
        }
        assert_eq!(
            cfg["endpoint"]["proxy"],
            "http://<redacted>@proxy.test:3128?api_key=<redacted>&keep=1"
        );
        assert!(authored != cfg, "only the persistence copy changes");
        let once = cfg.clone();
        redact_input_config(&mut cfg);
        assert_eq!(cfg, once);
    }

    #[test]
    fn named_endpoint_proxy_credentials_are_redacted() {
        let mut cfg = json!({
            "endpoint_profiles": {
                "named": {
                    "proxy": "http://named-user:named-proxy-secret@proxy.test:3128?token=named-proxy-query&keep=1"
                },
                "benign": {"proxy": "http://proxy.test:3129"}
            }
        });

        redact_input_config(&mut cfg);
        let serialized = serde_json::to_string(&cfg).unwrap();
        for secret in ["named-user", "named-proxy-secret", "named-proxy-query"] {
            assert!(
                !serialized.contains(secret),
                "named proxy credential leaked: {serialized}"
            );
        }
        assert_eq!(
            cfg["endpoint_profiles"]["named"]["proxy"],
            "http://<redacted>@proxy.test:3128?token=<redacted>&keep=1"
        );
        assert_eq!(
            cfg["endpoint_profiles"]["benign"]["proxy"],
            "http://proxy.test:3129"
        );
        let once = cfg.clone();
        redact_input_config(&mut cfg);
        assert_eq!(cfg, once);
    }

    #[test]
    fn template_credentials_are_redacted_without_changing_dispatch_config() {
        for text in [
            r#"{"api_key":"template-secret","safe":1}"#,
            r#"{"api_key":"template-secret","api_key":null,"safe":1}"#,
            r#"{"nested":{"api_key":"template-secret"},"safe":1}"#,
            r#"{"api_key":"template-secret","prompt":{{ prompt }}}"#,
        ] {
            let mut cfg = json!({"endpoint": {"template": text}});
            redact_input_config(&mut cfg);
            let output = cfg["endpoint"]["template"].as_str().unwrap();
            assert!(!output.contains("template-secret"), "{output}");
            if let Ok(body) = serde_json::from_str::<Value>(output) {
                assert_eq!(body["safe"], 1);
            } else {
                assert_eq!(output, REDACTED_VALUE);
            }
        }
        let mut cfg = json!({"endpoint": {"template": "{\"CamelKey\":null}"}});
        redact_input_config(&mut cfg);
        assert_eq!(cfg["endpoint"]["template"], "{\"CamelKey\":null}");
    }

    #[test]
    fn null_api_key_and_absent_endpoint_are_safe() {
        let mut null_key = json!({"endpoint": {"api_key": null}});
        redact_input_config(&mut null_key);
        assert!(null_key["endpoint"]["api_key"].is_null());

        let mut no_endpoint = json!({"models": {"strategy": "round_robin", "items": []}});
        redact_input_config(&mut no_endpoint);
        assert_eq!(
            no_endpoint,
            json!({"models": {"strategy": "round_robin", "items": []}})
        );
    }

    #[test]
    fn is_idempotent() {
        let mut cfg = json!({"endpoint": {"api_key": "s3cr3t", "urls": [], "headers": {}}});
        redact_input_config(&mut cfg);
        let once = cfg.clone();
        redact_input_config(&mut cfg);
        assert_eq!(cfg, once);
    }

    #[test]
    fn exported_urls_redact_sensitive_query_parameters() {
        // The shared exchange-vocabulary redactor covers sensitive query
        // parameters (the oracle redacts exported endpoint URLs
        // with the full redact_url), not userinfo alone.
        let mut cfg = json!({
            "endpoint": {
                "urls": ["http://host:8000/metrics?api_key=k&rows=10"]
            }
        });
        redact_input_config(&mut cfg);
        assert_eq!(
            cfg["endpoint"]["urls"][0],
            "http://host:8000/metrics?api_key=<redacted>&rows=10"
        );
    }

    #[test]
    fn extra_inputs_with_credential_named_keys_are_redacted() {
        // `--extra-inputs api_key:sk-...` authors an open request-body
        // extra that must not persist in any exported input_config copy.
        let mut cfg = json!({
            "endpoint": {
                "extra": {
                    "api_key": "sk-planted-extra-secret",
                    "auth_token": "planted-token-secret",
                    "client_secret": 12345,
                    "ignore_eos": true,
                    "payload_template": "/tmp/template.json",
                    "stop": ["</s>", "done"]
                }
            }
        });

        redact_input_config(&mut cfg);
        let serialized = serde_json::to_string(&cfg).unwrap();

        for secret in ["sk-planted-extra-secret", "planted-token-secret"] {
            assert!(
                !serialized.contains(secret),
                "extra secret leaked: {serialized}"
            );
        }
        let extra = &cfg["endpoint"]["extra"];
        assert_eq!(extra["api_key"], REDACTED_VALUE);
        assert_eq!(extra["auth_token"], REDACTED_VALUE);
        // Non-string credential values are replaced whole.
        assert_eq!(extra["client_secret"], REDACTED_VALUE);
        // Benign keys keep their authored values and types.
        assert_eq!(extra["ignore_eos"], true);
        assert_eq!(extra["payload_template"], "/tmp/template.json");
        assert_eq!(extra["stop"], json!(["</s>", "done"]));
    }

    #[test]
    fn scrape_url_lists_redact_query_and_userinfo_credentials() {
        // server-metrics and GPU-telemetry scrape URLs persist in the
        // exported input_config; query and userinfo credentials redact there.
        let mut cfg = json!({
            "endpoint": {"urls": []},
            "server_metrics": {
                "enabled": true,
                "urls": [
                    "http://host:9400/metrics?token=planted-sm-secret",
                    "http://user:planted-sm-userinfo@host:9401/metrics"
                ]
            },
            "gpu_telemetry": {
                "enabled": true,
                "urls": ["http://host:9402/dcgm1/metrics?api_key=planted-gpu-secret"]
            }
        });

        redact_input_config(&mut cfg);
        let serialized = serde_json::to_string(&cfg).unwrap();

        for secret in [
            "planted-sm-secret",
            "planted-sm-userinfo",
            "planted-gpu-secret",
        ] {
            assert!(
                !serialized.contains(secret),
                "scrape secret leaked: {serialized}"
            );
        }
        assert_eq!(
            cfg["server_metrics"]["urls"][0],
            "http://host:9400/metrics?token=<redacted>"
        );
        assert_eq!(
            cfg["server_metrics"]["urls"][1],
            "http://<redacted>@host:9401/metrics"
        );
        assert_eq!(
            cfg["gpu_telemetry"]["urls"][0],
            "http://host:9402/dcgm1/metrics?api_key=<redacted>"
        );
        // Redaction is idempotent.
        let once = cfg.clone();
        redact_input_config(&mut cfg);
        assert_eq!(cfg, once);
    }

    #[test]
    fn export_sink_urls_redact_query_and_userinfo_credentials() {
        // The OTLP/MLflow/W&B sink URLs persist inside the exported
        // input_config's export block; credentials redact there too.
        let mut cfg = json!({
            "endpoint": {"urls": []},
            "export": {
                "otel": {"endpoint": "http://collector:4318/v1/metrics?token=planted-otel-secret"},
                "mlflow": {"tracking_uri": "http://user:planted-mlflow-secret@mlflow:5000/mlflow"},
                "wandb": {"sync_url": "http://wandb:8080/api/wandb/runs?api_key=planted-wandb-secret"}
            }
        });

        redact_input_config(&mut cfg);
        let serialized = serde_json::to_string(&cfg).unwrap();

        for secret in [
            "planted-otel-secret",
            "planted-mlflow-secret",
            "planted-wandb-secret",
        ] {
            assert!(
                !serialized.contains(secret),
                "sink secret leaked: {serialized}"
            );
        }
        assert_eq!(
            cfg["export"]["otel"]["endpoint"],
            "http://collector:4318/v1/metrics?token=<redacted>"
        );
        assert_eq!(
            cfg["export"]["mlflow"]["tracking_uri"],
            "http://<redacted>@mlflow:5000/mlflow"
        );
        assert_eq!(
            cfg["export"]["wandb"]["sync_url"],
            "http://wandb:8080/api/wandb/runs?api_key=<redacted>"
        );
    }

    #[test]
    fn benign_extra_keys_with_credentialed_url_values_are_redacted() {
        // A benign-named extra key may carry a credentialed URL
        // (a presigned image_url); the exported copy redacts the credential
        // parts while the benign key and the rest of the value pass through.
        let mut cfg = json!({
            "endpoint": {
                "extra": {
                    "image_url": "https://bucket.test/x?X-Amz-Signature=planted-sig&keep=1",
                    "reference": "user:planted-userinfo@host.test/x",
                    "note": "no credentials here",
                    "count": 7
                }
            }
        });

        redact_input_config(&mut cfg);
        let serialized = serde_json::to_string(&cfg).unwrap();

        for secret in ["planted-sig", "planted-userinfo"] {
            assert!(
                !serialized.contains(secret),
                "extra URL secret leaked: {serialized}"
            );
        }
        let extra = &cfg["endpoint"]["extra"];
        assert_eq!(
            extra["image_url"],
            "https://bucket.test/x?X-Amz-Signature=<redacted>&keep=1"
        );
        assert_eq!(extra["reference"], "<redacted>@host.test/x");
        assert_eq!(extra["note"], "no credentials here");
        assert_eq!(extra["count"], 7);
        // Idempotent over the redacted copy.
        let once = cfg.clone();
        redact_input_config(&mut cfg);
        assert_eq!(cfg, once);
    }

    /// A presigned remote dataset reference must not persist its signature,
    /// while a local path and a credential-free reference stay byte-stable.
    #[test]
    fn dataset_paths_redact_remote_credentials() {
        let mut cfg = json!({
            "datasets": [
                {"path": "https://bucket.test/trace.jsonl?X-Amz-Signature=planted-sig&keep=1"},
                {"path": "https://user:pass@bucket.test/other.jsonl"},
                {"path": "./local/data.jsonl"},
                {"path": "hf://org/repo/traces.jsonl"},
                {"records": []}
            ]
        });
        redact_input_config(&mut cfg);
        let serialized = cfg.to_string();
        for secret in ["planted-sig", "user:pass"] {
            assert!(
                !serialized.contains(secret),
                "dataset path secret leaked: {serialized}"
            );
        }
        assert_eq!(
            cfg["datasets"][0]["path"],
            "https://bucket.test/trace.jsonl?X-Amz-Signature=<redacted>&keep=1"
        );
        assert_eq!(cfg["datasets"][2]["path"], "./local/data.jsonl");
        assert_eq!(cfg["datasets"][3]["path"], "hf://org/repo/traces.jsonl");
        assert!(cfg["datasets"][4].get("path").is_none());
        // Idempotent over the redacted copy.
        let once = cfg.clone();
        redact_input_config(&mut cfg);
        assert_eq!(cfg, once);
    }

    /// The redaction gate is "has a URI scheme", not "is one of the schemes the
    /// dataset fetcher accepts". A path the run cannot fetch must still not
    /// persist its credential on the CR or in the exported `input_config`; the
    /// run fails later, at reference parsing, without ever carrying the secret.
    #[test]
    fn dataset_paths_redact_credentials_for_every_uri_scheme() {
        let mut cfg = json!({
            "datasets": [
                {"path": "gs://user:planted-gs-userinfo@bucket/x.jsonl"},
                {"path": "az://bucket/x.jsonl?sig=planted-az-sig&keep=1"},
                {"path": "htps://user:planted-typo-userinfo@bucket/x.jsonl"},
                {"path": "postgresql://user:planted-pg-userinfo@db:5432/traces"},
                {"path": "C:/corpus/user@corp.jsonl"},
                {"path": "data:v2/user@corp.jsonl"}
            ]
        });
        redact_input_config(&mut cfg);
        let serialized = cfg.to_string();
        for secret in [
            "planted-gs-userinfo",
            "planted-az-sig",
            "planted-typo-userinfo",
            "planted-pg-userinfo",
        ] {
            assert!(
                !serialized.contains(secret),
                "dataset path secret leaked: {serialized}"
            );
        }
        assert_eq!(cfg["datasets"][0]["path"], "gs://<redacted>@bucket/x.jsonl");
        assert_eq!(
            cfg["datasets"][1]["path"],
            "az://bucket/x.jsonl?sig=<redacted>&keep=1"
        );
        // A local path has no `scheme://` prefix and stays byte-stable.
        assert_eq!(cfg["datasets"][4]["path"], "C:/corpus/user@corp.jsonl");
        assert_eq!(cfg["datasets"][5]["path"], "data:v2/user@corp.jsonl");
        // Idempotent over the redacted copy.
        let once = cfg.clone();
        redact_input_config(&mut cfg);
        assert_eq!(cfg, once);
    }

    /// A `${VAR}` reference is not proof about the whole value: a remote path
    /// that mixes a reference with a cleartext signature must still lose the
    /// signature, while the reference itself keeps its bytes.
    #[test]
    fn dataset_paths_redact_a_signature_next_to_an_environment_reference() {
        let mut cfg = json!({
            "datasets": [
                {"path": "https://bucket.test/d.jsonl?X-Amz-Signature=planted-sig&x=${TAG:public}"},
                {"path": "https://bucket.test/plain.jsonl?x=${TAG}"},
                {"path": "s3://${BUCKET}/traces.jsonl"},
                {"path": "https://bucket.test/u.jsonl?X-Amz-Signature=${SIG}"}
            ]
        });
        redact_input_config(&mut cfg);
        let serialized = cfg.to_string();
        assert!(
            !serialized.contains("planted-sig"),
            "mixed reference leaked its cleartext signature: {serialized}"
        );
        assert_eq!(
            cfg["datasets"][0]["path"],
            "https://bucket.test/d.jsonl?X-Amz-Signature=<redacted>&x=${TAG:public}"
        );
        // A reference in a non-credential position is byte-stable.
        assert_eq!(
            cfg["datasets"][1]["path"],
            "https://bucket.test/plain.jsonl?x=${TAG}"
        );
        assert_eq!(cfg["datasets"][2]["path"], "s3://${BUCKET}/traces.jsonl");
        // A reference occupying the credential position becomes the marker, so
        // execution fails closed instead of fetching a literal reference.
        assert_eq!(
            cfg["datasets"][3]["path"],
            "https://bucket.test/u.jsonl?X-Amz-Signature=<redacted>"
        );
    }

    /// A `${VAR:default}` reference wrapping the whole value is sanctioned
    /// authoring, and its credential lives inside the default. The reference
    /// bytes survive; the credential does not, so the path becomes a
    /// fail-closed marker the Secret-backed transport must fill.
    #[test]
    fn dataset_paths_redact_a_credential_inside_a_whole_value_reference_default() {
        let mut cfg = json!({
            "datasets": [
                {"path": "${DATASET_URL:https://user:planted-userinfo@host/x.jsonl}"},
                {"path": "${DATASET_URL:https://host/x.jsonl?X-Amz-Signature=planted-sig}"},
                {"path": "${LOCAL_PATH:/tmp/local.jsonl}"},
                {"path": "${TAG}"}
            ]
        });
        redact_input_config(&mut cfg);
        let serialized = cfg.to_string();
        for secret in ["planted-userinfo", "planted-sig"] {
            assert!(
                !serialized.contains(secret),
                "a reference default leaked its credential: {serialized}"
            );
        }
        assert_eq!(
            cfg["datasets"][0]["path"],
            "${DATASET_URL:https://<redacted>@host/x.jsonl}"
        );
        assert_eq!(
            cfg["datasets"][1]["path"],
            "${DATASET_URL:https://host/x.jsonl?X-Amz-Signature=<redacted>}"
        );
        // A default that is not a URL has no credential and stays byte-stable.
        assert_eq!(cfg["datasets"][2]["path"], "${LOCAL_PATH:/tmp/local.jsonl}");
        assert_eq!(cfg["datasets"][3]["path"], "${TAG}");
        // Idempotent over the redacted copy.
        let once = cfg.clone();
        redact_input_config(&mut cfg);
        assert_eq!(cfg, once);
    }

    /// Origin-relative endpoint controls carry both structural query secrets
    /// and exact endpoint credentials in path segments. Neither may survive in
    /// the exported default endpoint or a named Config-v2 profile.
    #[test]
    fn endpoint_control_paths_redact_query_and_known_credentials() {
        let mut cfg = json!({
            "endpoint": {
                "api_key": "planted-path-secret",
                "headers": {
                    "X-Auth-Token": "planted-header-secret",
                    "X-API-\u{212A}EY": "planted-unicode-secret",
                    "Authorization": "Bearer  planted-bearer-secret"
                },
                "path": "/v1/planted-path-secret?api_key=planted-direct-query&keep=1",
                "readiness_path": "/ready/planted-header-secret?token=planted-ready-query",
                "reset_kv_cache": {
                    "path": "/reset/planted-path-secret/planted-bearer-secret?api_key=planted-reset-query"
                },
                "server_profiler": {
                    "start_path": "/start/planted-path-secret?token=planted-start-query",
                    "stop_path": "/stop/planted-header-secret/planted-unicode-secret?token=planted-stop-query"
                }
            },
            "endpoint_profiles": {
                "named": {
                    "apiKey": "planted-named-secret",
                    "path": "/v1/planted-named-secret",
                    "readinessPath": "/ready?token=planted-named-ready",
                    "resetKvCache": {"path": "/reset?api_key=planted-named-reset"},
                    "serverProfiler": {
                        "startPath": "/start/planted-named-secret",
                        "stopPath": "/stop?token=planted-named-stop"
                    }
                }
            },
            "endpointProfiles": {
                "camel": {
                    "headers": {"X-API-\u{212A}EY": "planted-camel-secret"},
                    "path": "/v1/planted-camel-secret"
                }
            }
        });

        redact_input_config(&mut cfg);
        let serialized = cfg.to_string();
        for secret in [
            "planted-path-secret",
            "planted-header-secret",
            "planted-unicode-secret",
            "planted-bearer-secret",
            "planted-direct-query",
            "planted-ready-query",
            "planted-reset-query",
            "planted-start-query",
            "planted-stop-query",
            "planted-named-secret",
            "planted-named-ready",
            "planted-named-reset",
            "planted-named-stop",
            "planted-camel-secret",
        ] {
            assert!(
                !serialized.contains(secret),
                "control-path secret leaked: {serialized}"
            );
        }

        let endpoint = &cfg["endpoint"];
        assert_eq!(endpoint["path"], "/v1/<redacted>?api_key=<redacted>&keep=1");
        assert_eq!(
            endpoint["readiness_path"],
            "/ready/<redacted>?token=<redacted>"
        );
        assert_eq!(
            endpoint["reset_kv_cache"]["path"],
            "/reset/<redacted>/<redacted>?api_key=<redacted>"
        );
        assert_eq!(
            endpoint["server_profiler"]["start_path"],
            "/start/<redacted>?token=<redacted>"
        );
        assert_eq!(
            endpoint["server_profiler"]["stop_path"],
            "/stop/<redacted>/<redacted>?token=<redacted>"
        );
        let named = &cfg["endpoint_profiles"]["named"];
        assert_eq!(named["path"], "/v1/<redacted>");
        assert_eq!(named["readinessPath"], "/ready?token=<redacted>");
        assert_eq!(named["resetKvCache"]["path"], "/reset?api_key=<redacted>");
        assert_eq!(named["serverProfiler"]["startPath"], "/start/<redacted>");
        assert_eq!(
            named["serverProfiler"]["stopPath"],
            "/stop?token=<redacted>"
        );
        let camel = &cfg["endpointProfiles"]["camel"];
        assert_eq!(camel["headers"]["X-API-\u{212A}EY"], "<redacted>");
        assert_eq!(camel["path"], "/v1/<redacted>");

        let once = cfg.clone();
        redact_input_config(&mut cfg);
        assert_eq!(cfg, once);
    }

    /// Origin-relative punctuation is not an authority, and a credential that
    /// is a substring of `<redacted>` cannot corrupt that marker on either pass.
    #[test]
    fn control_paths_preserve_benign_punctuation_and_marker_substrings() {
        let mut cfg = json!({
            "endpoint": {
                "api_key": "red",
                "path": "/v1/models/a:b/c@d?token=abc",
                "readiness_path": "/ready?token=abc",
                "reset_kv_cache": {"path": "/proxy?to=https://u:p@h/x"},
                "server_profiler": {"start_path": "//u:p@h/x"}
            },
            "endpoint_profiles": {
                "benign": {
                    "api_key": "not-in-path",
                    "path": "/v1/chat/completions"
                },
                "marker": {
                    "api_key": "redacted",
                    "path": "/v1/redacted?token=x"
                },
                "colon": {
                    "api_key": "secret",
                    "path": "/v1/secret/@public"
                },
                "scheme": {
                    "api_key": "https",
                    "path": "/proxy?to=https://u:p@h/x"
                },
                "prefix": {
                    "api_key": "/v1",
                    "path": "/v1/a:b/c@d"
                },
                "prefixed": {
                    "api_key": "<redacted>suffix",
                    "path": "/v1/<redacted>suffix"
                },
                "short": {
                    "api_key": "<r",
                    "readiness_path": "/ready?token=x"
                },
                "single": {
                    "api_key": "<",
                    "readiness_path": "/ready?token=x"
                },
                "encoded": {
                    "api_key": "acted>CANARY",
                    "path": "/v1/%3Credacted%3ECANARY"
                }
            }
        });
        redact_input_config(&mut cfg);
        assert_eq!(
            cfg["endpoint"]["path"],
            "/v1/models/a:b/c@d?token=<redacted>"
        );
        assert_eq!(cfg["endpoint"]["readiness_path"], "/ready?token=<redacted>");
        assert_eq!(
            cfg["endpoint"]["reset_kv_cache"]["path"],
            "/proxy?to=https://<redacted>@h/x"
        );
        assert_eq!(
            cfg["endpoint"]["server_profiler"]["start_path"],
            "//<redacted>@h/x"
        );
        assert_eq!(
            cfg["endpoint_profiles"]["benign"]["path"],
            "/v1/chat/completions"
        );
        assert_eq!(
            cfg["endpoint_profiles"]["marker"]["path"],
            "/v1/<redacted>?token=<redacted>"
        );
        assert_eq!(
            cfg["endpoint_profiles"]["colon"]["path"],
            "/v1/<redacted>/@public"
        );
        let scheme = cfg["endpoint_profiles"]["scheme"]["path"].as_str().unwrap();
        assert!(!scheme.contains("u:p"), "scheme userinfo leaked: {scheme}");
        assert_eq!(
            cfg["endpoint_profiles"]["prefix"]["path"],
            "<redacted>/a:b/c@d"
        );
        assert_eq!(
            cfg["endpoint_profiles"]["prefixed"]["path"],
            "/v1/<redacted>"
        );
        assert_eq!(
            cfg["endpoint_profiles"]["short"]["readiness_path"],
            "/ready?token=<redacted>"
        );
        assert_eq!(
            cfg["endpoint_profiles"]["single"]["readiness_path"],
            "/ready?token=<redacted>"
        );
        assert_eq!(
            cfg["endpoint_profiles"]["encoded"]["path"],
            "/v1/<redacted>"
        );

        let once = cfg.clone();
        redact_input_config(&mut cfg);
        assert_eq!(cfg, once);
    }
}
