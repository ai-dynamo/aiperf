// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Closed, value-free field rejection diagnostics shared by Config-v2,
//! protocol-v2 and Kubernetes envelope decoders.

use serde::{Deserialize, Serialize};
use serde_path_to_error::{Path, Segment};

use super::redact::{REDACTED_VALUE, redact_diagnostic};

/// Hard cap, in `char`s, on [`RejectionDiagnostic::path`].
pub const MAX_PATH_LEN: usize = 256;

/// Closed, stable error-kind vocabulary. Adding a variant is a contract
/// change shared with the Config-v2, protocol-v2 and Kubernetes decoders;
/// do not repurpose an existing one for a new meaning.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticCode {
    /// An authored key does not match any field in the closed schema.
    UnknownField,
    /// A required field was not authored.
    MissingField,
    /// An authored value has the wrong JSON type for its field.
    InvalidType,
    /// An authored value fails a closed-set or domain check.
    InvalidValue,
    /// An authored numeric value is outside its permitted range.
    OutOfRange,
    /// Two authored fields cannot both be set the way they were.
    Conflict,
    /// The field or combination is not supported in this context.
    Unsupported,
    /// An authored value exceeds a size limit.
    TooLarge,
    /// Any other rejection with no more specific closed-set code.
    Invalid,
}

/// One field-level rejection finding. `message`, when present, contains only
/// fixed, non-interpolated elaboration selected by `code` and, for a sensitive
/// unknown field, the shared redactor's fixed marker; it never contains
/// authored content.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RejectionDiagnostic {
    /// Dot/`[i]`-indexed field location, e.g. `benchmark.endpoint.timeout`.
    /// A path segment that names a user-authored map key (a header name, a
    /// template variable, ...) is replaced by `*`. Empty when no location is
    /// known.
    pub path: String,
    /// Stable error-kind code from the closed [`DiagnosticCode`] set.
    pub code: DiagnosticCode,
    /// Optional static, non-interpolated elaboration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

impl RejectionDiagnostic {
    /// Build a diagnostic with no message.
    #[must_use]
    pub fn new(path: impl Into<String>, code: DiagnosticCode) -> Self {
        Self {
            path: truncate_path(path.into()),
            code,
            message: None,
        }
    }

    /// Build a diagnostic carrying a fixed, static message. `message` must be
    /// a string literal chosen for `code`, never formatted from authored
    /// input; the `&'static str` parameter type makes that the only thing
    /// callers in this workspace can pass.
    #[must_use]
    pub fn with_static_message(
        path: impl Into<String>,
        code: DiagnosticCode,
        message: &'static str,
    ) -> Self {
        Self {
            path: truncate_path(path.into()),
            code,
            message: Some(message.to_owned()),
        }
    }
}

fn truncate_path(path: String) -> String {
    if path.chars().count() <= MAX_PATH_LEN {
        path
    } else {
        path.chars().take(MAX_PATH_LEN).collect()
    }
}

/// Build the closed diagnostic for a located failure.
///
/// The `path` is always preserved — an unclassifiable message must not cost
/// the location the tracker already resolved. The unclassified
/// [`DiagnosticCode::Invalid`] class additionally carries the fixed
/// [`UNCLASSIFIED_MESSAGE`], since its code alone cannot say why the field was
/// rejected; every other code is self-describing and stays message-free.
fn located_diagnostic(path: String, code: DiagnosticCode) -> RejectionDiagnostic {
    if code == DiagnosticCode::Invalid {
        RejectionDiagnostic::with_static_message(path, code, UNCLASSIFIED_MESSAGE)
    } else {
        RejectionDiagnostic::new(path, code)
    }
}

/// Static, value-free elaboration for the [`DiagnosticCode::Invalid`]
/// fallback class.
///
/// [`classify_message`] returns [`DiagnosticCode::Invalid`] for any message
/// that matches no known `serde` prefix: an untagged-enum failure
/// (`data did not match any variant of untagged enum ConfigModels`), a
/// hand-written `Deserialize` impl, or a `serde(deserialize_with = ...)` hook
/// that may format authored data however it likes. The code alone then says
/// nothing about *why* the field was rejected, so
/// [`diagnostic_from_path_error`] and [`diagnostic_from_section_path_error`]
/// attach this fixed string rather than leaving `message` empty — the field is
/// still located by `path`, and the message names the class of failure.
///
/// The string is a literal, never built from the message text, so it cannot
/// reflect authored content even when the underlying message does.
pub const UNCLASSIFIED_MESSAGE: &str = "value does not satisfy this field's constraints";

/// Classify a `serde`-generated message by its fixed, well-known prefix.
///
/// This never inspects anything past the prefix: `serde`'s default
/// `invalid_type`/`invalid_value` messages embed the offending value
/// (`invalid type: string "sk-live-...", expected a number`), so the code
/// must stop reading before that point. Any message that does not match a
/// known prefix — including every message from a hand-written `Deserialize`
/// impl or `serde(deserialize_with = ...)`, which may format authored data
/// however it likes — classifies as [`DiagnosticCode::Invalid`], which is the
/// safe default; the caller pairs it with [`UNCLASSIFIED_MESSAGE`] so the
/// located diagnostic still explains the class of rejection.
#[must_use]
pub fn classify_message(message: &str) -> DiagnosticCode {
    if message.starts_with("missing field ") {
        DiagnosticCode::MissingField
    } else if message.starts_with("unknown field ") {
        DiagnosticCode::UnknownField
    } else if message.starts_with("unknown variant ") {
        DiagnosticCode::InvalidValue
    } else if message.starts_with("invalid type: ") {
        DiagnosticCode::InvalidType
    } else if message.starts_with("invalid value: ") {
        DiagnosticCode::InvalidValue
    } else {
        DiagnosticCode::Invalid
    }
}

/// `serde`'s missing-field message names the field
/// (`` missing field `timeout` ``); the name always comes from the struct's
/// own static field list, never from authored input, so it is safe to fold
/// into the path even though extracting it means matching on message text.
fn append_missing_field_name(path: String, message: &str) -> String {
    let Some(rest) = message.strip_prefix("missing field `") else {
        return path;
    };
    let Some(field) = rest.split('`').next() else {
        return path;
    };
    if path.is_empty() {
        field.to_owned()
    } else {
        format!("{path}.{field}")
    }
}

/// Render `path`'s segments as a dot/`[i]` string behind the already-rendered
/// `seed` prefix (empty when the tracked decode ran from the document root),
/// redacting any segment that is authored, never-schema text.
///
/// The seed participates in the accumulation from the start: a two-stage
/// decode that restarted the tracker at a section boundary passes the
/// section's document path (schema vocabulary, never authored text), and
/// `is_open_map_field` still sees the full prefixed path — including the seed
/// itself, so a section rooted inside an open map redacts everything below
/// it.
fn render_redacted_segments(
    seed: &str,
    path: &Path,
    is_open_map_field: impl Fn(&str) -> bool,
    redact_final_segment: bool,
) -> String {
    let segments: Vec<&Segment> = path.iter().collect();
    let mut out = seed.to_owned();
    let mut redacting = !seed.is_empty() && is_open_map_field(seed);
    for (index, segment) in segments.iter().enumerate() {
        let is_last = index + 1 == segments.len();
        let is_seq = matches!(segment, Segment::Seq { .. });
        if !out.is_empty() && !is_seq {
            out.push('.');
        }
        match segment {
            Segment::Seq { index } => {
                out.push('[');
                out.push_str(&index.to_string());
                out.push(']');
            }
            _ if redacting || (redact_final_segment && is_last) => out.push('*'),
            Segment::Map { key } | Segment::Enum { variant: key } => out.push_str(key),
            Segment::Unknown => out.push('?'),
        }
        if !redacting && is_open_map_field(&out) {
            redacting = true;
        }
    }
    out
}

/// Render `path`'s segments as a dot/`[i]` string, redacting any segment that
/// is authored, never-schema text.
///
/// `serde_path_to_error` cannot itself tell a struct field name (schema
/// vocabulary, always safe) apart from an open map's key (authored,
/// sometimes a secret) — both surface as [`Segment::Map`]. Two rules cover
/// every case actually observed from `serde`/`serde_json`:
///
/// - Once the accumulated path matches `is_open_map_field`, every following
///   segment is inside a field this schema declared as an open bag (a header
///   map, template variables, ...), so it and everything nested below it is
///   redacted.
/// - An `unknown_field` rejection's final segment is, by construction, text
///   the tenant typed that matched no schema field — redact it regardless of
///   which struct it was rejected from.
#[must_use]
pub fn redacted_path_string(
    path: &Path,
    is_open_map_field: impl Fn(&str) -> bool,
    redact_final_segment: bool,
) -> String {
    render_redacted_segments("", path, is_open_map_field, redact_final_segment)
}

/// Build the closed diagnostic for one `serde_path_to_error` failure.
///
/// `is_open_map_field` receives the accumulated dotted path *up to and
/// including* the segment just appended and returns whether that field's
/// children are entirely tenant-authored (see [`redacted_path_string`]).
#[must_use]
pub fn diagnostic_from_path_error<E: std::fmt::Display>(
    error: &serde_path_to_error::Error<E>,
    is_open_map_field: impl Fn(&str) -> bool,
) -> RejectionDiagnostic {
    diagnostic_from_path_error_with(error, is_open_map_field, None)
}

/// [`diagnostic_from_path_error`] plus a hand-written decoder's value-free
/// field recovery.
///
/// A custom `Deserialize` impl that buffers its input into
/// `serde_json::Value` cannot let the tracker record the failing member, so
/// the closed diagnostic would name only the struct boundary. The decoder
/// instead encodes the schema field name and the expected type in a
/// structured, value-free message
/// (`crate::config::decode_diagnostics::invalid_type_for_field`); the caller
/// decodes that message with
/// `crate::config::decode_diagnostics::custom_field_diagnostic` and passes
/// the result as `custom` — `(field, message)`. The field is appended to the
/// redacted path and the message replaces the code's default elaboration.
/// Neither value comes from authored input.
#[must_use]
pub fn diagnostic_from_path_error_with<E: std::fmt::Display>(
    error: &serde_path_to_error::Error<E>,
    is_open_map_field: impl Fn(&str) -> bool,
    custom: Option<(Option<String>, String)>,
) -> RejectionDiagnostic {
    let inner_message = error.inner().to_string();
    let code = classify_message(&inner_message);
    let mut path = redacted_path_string(
        error.path(),
        is_open_map_field,
        code == DiagnosticCode::UnknownField,
    );
    if code == DiagnosticCode::MissingField {
        path = append_missing_field_name(path, &inner_message);
    }
    let mut diagnostic = located_diagnostic(path, code);
    apply_custom_field_diagnostic(&mut diagnostic, custom);
    apply_authored_redaction_marker(&mut diagnostic, code, error.path());
    diagnostic
}

/// Append a custom decoder's recovered field to `diagnostic.path` and install
/// its value-free elaboration.
fn apply_custom_field_diagnostic(
    diagnostic: &mut RejectionDiagnostic,
    custom: Option<(Option<String>, String)>,
) {
    let Some((field, message)) = custom else {
        return;
    };
    if let Some(field) = field {
        if diagnostic.path.is_empty() {
            diagnostic.path = field;
        } else {
            diagnostic.path.push('.');
            diagnostic.path.push_str(&field);
        }
        diagnostic.path = truncate_path(std::mem::take(&mut diagnostic.path));
    }
    diagnostic.message = Some(message);
}

/// Preserve evidence that the real diagnostic redactor removed a sensitive
/// unknown-field key. Read the structured final path segment before the typed
/// path is truncated; never recover authored text by parsing serde's message.
fn apply_authored_redaction_marker(
    diagnostic: &mut RejectionDiagnostic,
    code: DiagnosticCode,
    path: &Path,
) {
    if code != DiagnosticCode::UnknownField {
        return;
    }
    let Some(Segment::Map { key } | Segment::Enum { variant: key }) = path.iter().next_back()
    else {
        return;
    };
    let redacted = redact_diagnostic(key);
    if redacted == *key || !redacted.contains(REDACTED_VALUE) {
        return;
    }
    let marker = format!("authored key/value omitted: {REDACTED_VALUE}");
    diagnostic.message = Some(match diagnostic.message.take() {
        Some(message) => format!("{message}; {marker}"),
        None => marker,
    });
}

/// Build the closed diagnostic for one `serde_path_to_error` failure whose
/// tracked path is relative to a nested document section, prefixing every
/// path with `section` (for example `benchmark.endpoint`).
///
/// A two-stage decode restarts the tracker at the section boundary: the
/// section is captured raw at document decode and decoded on its own later,
/// so the failure's path begins at the section's keys. `section` is schema
/// vocabulary chosen by the caller, never authored text. The redaction rules
/// are identical to [`diagnostic_from_path_error`]: `is_open_map_field`
/// still sees the full prefixed accumulation, and an `unknown field`
/// rejection with no tracked segments (the rejecting struct is the section
/// root) collapses to `<section>.*` — the offending key is authored and must
/// still be redacted.
#[must_use]
pub fn diagnostic_from_section_path_error<E: std::fmt::Display>(
    section: &str,
    error: &serde_path_to_error::Error<E>,
    is_open_map_field: impl Fn(&str) -> bool,
) -> RejectionDiagnostic {
    diagnostic_from_section_path_error_with(section, error, is_open_map_field, None)
}

/// [`diagnostic_from_section_path_error`] plus a hand-written decoder's
/// value-free field recovery; see [`diagnostic_from_path_error_with`].
#[must_use]
pub fn diagnostic_from_section_path_error_with<E: std::fmt::Display>(
    section: &str,
    error: &serde_path_to_error::Error<E>,
    is_open_map_field: impl Fn(&str) -> bool,
    custom: Option<(Option<String>, String)>,
) -> RejectionDiagnostic {
    let inner_message = error.inner().to_string();
    let code = classify_message(&inner_message);
    let mut path = render_redacted_segments(
        section,
        error.path(),
        &is_open_map_field,
        code == DiagnosticCode::UnknownField,
    );
    if code == DiagnosticCode::UnknownField && error.path().iter().next().is_none() {
        // Every `deny_unknown_fields` rejection observed from serde records
        // the offending key as the final segment; if a future serde version
        // reports it at the struct root instead, the authored key must still
        // never surface.
        path = if section.is_empty() {
            "*".to_owned()
        } else {
            format!("{section}.*")
        };
    }
    if code == DiagnosticCode::MissingField {
        path = append_missing_field_name(path, &inner_message);
    }
    let mut diagnostic = located_diagnostic(path, code);
    apply_custom_field_diagnostic(&mut diagnostic, custom);
    apply_authored_redaction_marker(&mut diagnostic, code, error.path());
    diagnostic
}

#[cfg(test)]
mod tests {
    use super::*;

    fn no_open_maps(_: &str) -> bool {
        false
    }

    #[test]
    fn classify_message_matches_known_serde_prefixes() {
        assert_eq!(
            classify_message("missing field `timeout`"),
            DiagnosticCode::MissingField
        );
        assert_eq!(
            classify_message("unknown field `bogus`, expected one of `a`, `b`"),
            DiagnosticCode::UnknownField
        );
        assert_eq!(
            classify_message("unknown variant `sk-SECRET123`, expected `a` or `b`"),
            DiagnosticCode::InvalidValue
        );
        assert_eq!(
            classify_message("invalid type: integer `42`, expected a string"),
            DiagnosticCode::InvalidType
        );
        assert_eq!(
            classify_message("invalid value: string \"x\", expected y"),
            DiagnosticCode::InvalidValue
        );
    }

    #[test]
    fn classify_message_defaults_unknown_shapes_to_invalid_with_no_leak() {
        assert_eq!(
            classify_message("data did not match any variant of untagged enum Models"),
            DiagnosticCode::Invalid
        );
        assert_eq!(
            classify_message("api key sk-SECRET123 is not a valid AWS region"),
            DiagnosticCode::Invalid
        );
    }

    #[test]
    fn unclassified_section_message_keeps_its_path_and_names_the_class() {
        // An untagged-enum failure matches no serde prefix. The section path
        // the tracker resolved must survive, and the diagnostic must still say
        // *why* rather than carrying an empty message.
        #[derive(Debug)]
        struct RefusesAtRoot;
        impl<'de> serde::Deserialize<'de> for RefusesAtRoot {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let _ = serde_json::Value::deserialize(deserializer)?;
                Err(serde::de::Error::custom(
                    "data did not match any variant of untagged enum ConfigModels",
                ))
            }
        }
        let error = serde_path_to_error::deserialize::<_, RefusesAtRoot>(serde_json::json!({}))
            .unwrap_err();
        let diagnostic =
            diagnostic_from_section_path_error("benchmark.models", &error, no_open_maps);
        assert_eq!(diagnostic.path, "benchmark.models");
        assert_eq!(diagnostic.code, DiagnosticCode::Invalid);
        assert_eq!(diagnostic.message.as_deref(), Some(UNCLASSIFIED_MESSAGE));
    }

    #[test]
    fn unclassified_document_message_keeps_the_class_message_without_leaking() {
        #[derive(Debug)]
        struct RefusesAtRoot;
        impl<'de> serde::Deserialize<'de> for RefusesAtRoot {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let _ = serde_json::Value::deserialize(deserializer)?;
                Err(serde::de::Error::custom(
                    "api key sk-SECRET123 is not valid",
                ))
            }
        }
        let error = serde_path_to_error::deserialize::<_, RefusesAtRoot>(serde_json::json!({}))
            .unwrap_err();
        let diagnostic = diagnostic_from_path_error(&error, no_open_maps);
        assert_eq!(diagnostic.path, "");
        assert_eq!(diagnostic.code, DiagnosticCode::Invalid);
        assert_eq!(diagnostic.message.as_deref(), Some(UNCLASSIFIED_MESSAGE));
        let encoded = serde_json::to_string(&diagnostic).unwrap();
        assert!(!encoded.contains("sk-SECRET123"));
    }

    #[test]
    fn custom_field_diagnostic_appends_the_field_and_value_free_elaboration() {
        #[derive(Debug)]
        struct BufferedPhase;
        impl<'de> serde::Deserialize<'de> for BufferedPhase {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let _ = serde_json::Value::deserialize(deserializer)?;
                Err(serde::de::Error::custom(
                    "invalid type: expected a string [field=type]",
                ))
            }
        }
        #[derive(serde::Deserialize, Debug)]
        #[serde(deny_unknown_fields)]
        #[allow(dead_code)]
        struct Phases {
            phases: Vec<BufferedPhase>,
        }

        let error = serde_path_to_error::deserialize::<_, Phases>(
            serde_json::json!({"phases": [{"type": 42}]}),
        )
        .unwrap_err();
        let diagnostic = diagnostic_from_path_error_with(
            &error,
            no_open_maps,
            Some((Some("type".to_owned()), "expected a string".to_owned())),
        );
        assert_eq!(diagnostic.path, "phases[0].type");
        assert_eq!(diagnostic.code, DiagnosticCode::InvalidType);
        assert_eq!(diagnostic.message.as_deref(), Some("expected a string"));
        let encoded = serde_json::to_string(&diagnostic).unwrap();
        assert!(!encoded.contains("42"));
    }

    #[derive(serde::Deserialize, Debug)]
    #[serde(deny_unknown_fields)]
    #[allow(dead_code)]
    struct Endpoint {
        url: Option<String>,
        #[serde(default)]
        extra: std::collections::BTreeMap<String, String>,
        timeout: f64,
    }

    #[derive(serde::Deserialize, Debug)]
    #[serde(deny_unknown_fields)]
    #[allow(dead_code)]
    struct Doc {
        endpoint: Endpoint,
    }

    fn decode_err(json: &str) -> serde_path_to_error::Error<serde_json::Error> {
        let value: serde_json::Value = serde_json::from_str(json).unwrap();
        serde_path_to_error::deserialize::<_, Doc>(value).unwrap_err()
    }

    fn is_extra(path: &str) -> bool {
        path.ends_with(".extra") || path == "extra"
    }

    #[test]
    fn missing_field_path_is_enriched_from_the_static_field_name() {
        let error = decode_err(r#"{"endpoint":{"url":"http://x","extra":{}}}"#);
        let diagnostic = diagnostic_from_path_error(&error, no_open_maps);
        assert_eq!(diagnostic.path, "endpoint.timeout");
        assert_eq!(diagnostic.code, DiagnosticCode::MissingField);
    }

    #[test]
    fn unknown_field_key_is_always_redacted_even_without_a_registry_match() {
        let error =
            decode_err(r#"{"endpoint":{"url":"http://x","timeout":1,"sk-SECRET123":"leak"}}"#);
        let diagnostic = diagnostic_from_path_error(&error, no_open_maps);
        assert_eq!(diagnostic.path, "endpoint.*");
        assert_eq!(diagnostic.code, DiagnosticCode::UnknownField);
        assert!(!diagnostic.path.contains("sk-SECRET123"));
        assert_eq!(diagnostic.message, None);
    }

    #[test]
    fn sensitive_unknown_fields_use_actual_redactor_before_path_truncation() {
        for (authored_field, secrets) in [
            ("api_key=FAKE-CANARY-SECRET", &["FAKE-CANARY-SECRET"][..]),
            (
                "https://fake-user:FAKE-CANARY-PASSWORD@host.test/private",
                &["fake-user", "FAKE-CANARY-PASSWORD"][..],
            ),
        ] {
            assert_ne!(redact_diagnostic(authored_field), authored_field);
            let error = decode_err(&format!(
                r#"{{"endpoint":{{"url":"http://x","timeout":1,"{authored_field}":true}}}}"#
            ));
            let diagnostic = diagnostic_from_path_error(&error, no_open_maps);
            assert_eq!(diagnostic.code, DiagnosticCode::UnknownField);
            assert_eq!(diagnostic.path, "endpoint.*");
            assert!(
                diagnostic
                    .message
                    .as_deref()
                    .is_some_and(|message| message.contains(REDACTED_VALUE)),
                "real redaction did not produce a marker: {diagnostic:?}"
            );
            let encoded = serde_json::to_string(&diagnostic).unwrap();
            for &secret in secrets {
                assert!(!encoded.contains(secret), "{encoded}");
            }
        }

        let long_field = format!("{}api_key=FAKE-CANARY-LONG", "x".repeat(MAX_PATH_LEN + 1));
        let long_section = format!("benchmark.{}", "nested.".repeat(MAX_PATH_LEN));
        let error = section_err(&format!(r#"{{"{long_field}":1}}"#));
        let diagnostic = diagnostic_from_section_path_error(&long_section, &error, no_open_maps);
        assert_eq!(diagnostic.path.chars().count(), MAX_PATH_LEN);
        assert!(
            diagnostic
                .message
                .as_deref()
                .is_some_and(|message| message.contains(REDACTED_VALUE)),
            "path truncation discarded the redaction fact: {diagnostic:?}"
        );
        assert!(
            !serde_json::to_string(&diagnostic)
                .unwrap()
                .contains("FAKE-CANARY-LONG")
        );
    }

    #[test]
    fn open_map_key_is_redacted_when_the_registry_says_so() {
        let error = decode_err(
            r#"{"endpoint":{"url":"http://x","timeout":1,"extra":{"sk-SECRET123":42}}}"#,
        );
        let diagnostic = diagnostic_from_path_error(&error, is_extra);
        assert_eq!(diagnostic.path, "endpoint.extra.*");
        assert!(!diagnostic.path.contains("sk-SECRET123"));
    }

    #[test]
    fn ordinary_schema_field_path_is_left_intact() {
        let error = decode_err(r#"{"endpoint":{"url":42,"timeout":1}}"#);
        let diagnostic = diagnostic_from_path_error(&error, is_extra);
        assert_eq!(diagnostic.path, "endpoint.url");
        assert_eq!(diagnostic.code, DiagnosticCode::InvalidType);
    }

    #[test]
    fn invalid_type_message_never_leaks_the_authored_value() {
        // `serde_json`'s invalid-type message embeds the offending value
        // verbatim (asserted below); the diagnostic must never surface it.
        let error = decode_err(r#"{"endpoint":{"url":"http://x","timeout":"sk-SECRET123"}}"#);
        assert!(error.inner().to_string().contains("sk-SECRET123"));
        let diagnostic = diagnostic_from_path_error(&error, is_extra);
        let encoded = serde_json::to_string(&diagnostic).unwrap();
        assert!(!encoded.contains("sk-SECRET123"));
    }

    #[derive(serde::Deserialize, Debug)]
    #[serde(deny_unknown_fields)]
    #[allow(dead_code)]
    struct Section {
        #[serde(default)]
        timeout: Option<f64>,
        #[serde(default)]
        extra: std::collections::BTreeMap<String, String>,
    }

    fn section_err(json: &str) -> serde_path_to_error::Error<serde_json::Error> {
        let value: serde_json::Value = serde_json::from_str(json).unwrap();
        serde_path_to_error::deserialize::<_, Section>(value).unwrap_err()
    }

    #[test]
    fn section_diagnostic_prefixes_the_tracked_path() {
        let error = section_err(r#"{"timeout":"soon"}"#);
        let diagnostic =
            diagnostic_from_section_path_error("benchmark.endpoint", &error, no_open_maps);
        assert_eq!(diagnostic.path, "benchmark.endpoint.timeout");
        assert_eq!(diagnostic.code, DiagnosticCode::InvalidType);
    }

    #[test]
    fn section_diagnostic_redacts_an_unknown_key() {
        let error = section_err(r#"{"sk-SECRET123":1}"#);
        let diagnostic =
            diagnostic_from_section_path_error("benchmark.endpoint", &error, no_open_maps);
        assert_eq!(diagnostic.path, "benchmark.endpoint.*");
        assert_eq!(diagnostic.code, DiagnosticCode::UnknownField);
        let encoded = serde_json::to_string(&diagnostic).unwrap();
        assert!(!encoded.contains("sk-SECRET123"));
    }

    #[test]
    fn section_sensitive_unknown_fields_share_actual_redactor_controls() {
        for (authored_field, secrets, should_have_marker) in [
            (
                "api_key=FAKE-CANARY-SECRET",
                &["FAKE-CANARY-SECRET"][..],
                true,
            ),
            (
                "https://fake-user:FAKE-CANARY-PASSWORD@host.test/private",
                &["fake-user", "FAKE-CANARY-PASSWORD"][..],
                true,
            ),
            ("bogus", &[][..], false),
        ] {
            assert_eq!(
                redact_diagnostic(authored_field) != authored_field,
                should_have_marker,
                "the real redactor became an identity function for {authored_field}"
            );
            let error = section_err(&format!(r#"{{"{authored_field}":1}}"#));
            let diagnostic =
                diagnostic_from_section_path_error("benchmark.endpoint", &error, no_open_maps);
            assert_eq!(diagnostic.path, "benchmark.endpoint.*");
            assert_eq!(diagnostic.code, DiagnosticCode::UnknownField);
            assert_eq!(
                diagnostic
                    .message
                    .as_deref()
                    .is_some_and(|message| message.contains(REDACTED_VALUE)),
                should_have_marker
            );
            let encoded = serde_json::to_string(&diagnostic).unwrap();
            for &secret in secrets {
                assert!(!encoded.contains(secret), "{encoded}");
            }
        }
    }

    #[test]
    fn section_diagnostic_open_map_detection_sees_the_prefixed_path() {
        let error = section_err(r#"{"extra":{"sk-SECRET123":42}}"#);
        // A predicate that only fires on the full prefixed path proves the
        // section seed participates in the accumulation.
        let prefixed_only = |path: &str| path == "benchmark.endpoint.extra";
        let diagnostic =
            diagnostic_from_section_path_error("benchmark.endpoint", &error, prefixed_only);
        assert_eq!(diagnostic.path, "benchmark.endpoint.extra.*");
        let encoded = serde_json::to_string(&diagnostic).unwrap();
        assert!(!encoded.contains("sk-SECRET123"));
    }

    #[test]
    fn section_diagnostic_appends_a_missing_field_name() {
        #[derive(serde::Deserialize, Debug)]
        #[serde(deny_unknown_fields)]
        #[allow(dead_code)]
        struct SectionWithRequired {
            timeout: f64,
        }
        let error =
            serde_path_to_error::deserialize::<_, SectionWithRequired>(serde_json::json!({}))
                .unwrap_err();
        let diagnostic =
            diagnostic_from_section_path_error("benchmark.endpoint", &error, no_open_maps);
        assert_eq!(diagnostic.path, "benchmark.endpoint.timeout");
        assert_eq!(diagnostic.code, DiagnosticCode::MissingField);
    }

    #[test]
    fn section_diagnostic_redacts_an_unknown_field_reported_without_segments() {
        // No `deny_unknown_fields` rejection observed from serde actually
        // reports at the struct root, but the composition must still redact
        // if one ever does; a hand-written `Deserialize` failing at the root
        // with serde's unknown-field prefix exercises exactly that shape.
        #[derive(Debug)]
        struct RootUnknown;
        impl<'de> serde::Deserialize<'de> for RootUnknown {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let _ = serde_json::Value::deserialize(deserializer)?;
                Err(serde::de::Error::custom(
                    "unknown field `sk-SECRET123`, expected no fields",
                ))
            }
        }
        let error =
            serde_path_to_error::deserialize::<_, RootUnknown>(serde_json::json!({})).unwrap_err();
        assert!(error.path().iter().next().is_none());
        let diagnostic =
            diagnostic_from_section_path_error("benchmark.endpoint", &error, no_open_maps);
        assert_eq!(diagnostic.path, "benchmark.endpoint.*");
        assert_eq!(diagnostic.code, DiagnosticCode::UnknownField);
        let encoded = serde_json::to_string(&diagnostic).unwrap();
        assert!(!encoded.contains("sk-SECRET123"));
    }
}
