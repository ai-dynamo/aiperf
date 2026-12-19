// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config-v2 decode diagnostics: the field-tracked document and section
//! decode errors, the retired-key refusal, and the open-map field policy
//! their redacted, value-free Kubernetes diagnostics apply.

use aiperf_core::config::decode_diagnostics::custom_field_diagnostic;
use aiperf_core::config::decode_diagnostics::is_config_v2_open_map_field;
use aiperf_core::model::exchange::diagnostics;
use aiperf_core::model::exchange::diagnostics::RejectionDiagnostic;

fn with_dataset_guidance(mut diagnostic: RejectionDiagnostic) -> RejectionDiagnostic {
    if diagnostic.path == "benchmark.dataset"
        || diagnostic.path == "benchmark.datasets"
        || diagnostic.path.starts_with("benchmark.dataset.")
        || diagnostic.path.starts_with("benchmark.datasets[")
    {
        let guidance =
            crate::resolve::options::canonical_options::dataset::dataset_authoring_guidance(
                &diagnostic.path,
            );
        // The existing message is already value-free. Guidance supplements a
        // classified cause; it must not replace the reason for rejection.
        diagnostic.message = Some(match diagnostic.message.take() {
            Some(cause) if !cause.is_empty() => format!("{cause}; {guidance}"),
            _ => guidance,
        });
    }
    diagnostic
}

/// Config-v2 authoring decode failure with a field-tracked location.
///
/// `Display` renders the same rich, path-annotated message a local command
/// (`aiperf profile`, `aiperf config validate`) shows about the operator's
/// own file; that never crosses a trust boundary, so it may include the
/// offending value. The Kubernetes job materializer never calls
/// `Display`/`to_string` on this error — only [`Self::diagnostic`], which
/// never reflects authored content (see
/// `aiperf_core::model::exchange::diagnostics`).
///
/// `Debug` and [`std::error::Error::source`] are deliberately **not**
/// derived/delegated the way `Display` is. `serde_path_to_error::Error` and
/// `Path` both derive plain `Debug` (dumping every path segment — including
/// an authored map key — and the wrapped `serde_json::Error`'s own `Debug`,
/// which embeds the offending value just like its `Display` does), and
/// `anyhow::Error`'s alternate `{:#?}` formatting delegates straight to the
/// *root* cause's own `Debug` impl, bypassing every `Display`-based safety
/// check (including `crate::resolve::options::config::template::scrub_error_with`'s). Since this type
/// stores its inner error in a module-private field, a safe `Debug` and a
/// severed `source()` (so the raw inner error can never surface as a
/// separate, independently-`Debug`-able link when something walks
/// `anyhow::Error::chain()`) closes that off entirely, regardless of what
/// scrubbing does or does not catch upstream.
pub struct ConfigV2DocumentDecodeError(serde_path_to_error::Error<serde_json::Error>);

impl std::fmt::Display for ConfigV2DocumentDecodeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "decode Config-v2 authoring at `{}`: {}",
            self.0.path(),
            self.0.inner()
        )
    }
}

impl std::fmt::Debug for ConfigV2DocumentDecodeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ConfigV2DocumentDecodeError")
            .finish_non_exhaustive()
    }
}

impl std::error::Error for ConfigV2DocumentDecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        None
    }
}

impl From<serde_path_to_error::Error<serde_json::Error>> for ConfigV2DocumentDecodeError {
    fn from(error: serde_path_to_error::Error<serde_json::Error>) -> Self {
        Self(error)
    }
}

impl ConfigV2DocumentDecodeError {
    /// The closed, value-free diagnostic for this failure.
    pub fn diagnostic(&self) -> RejectionDiagnostic {
        with_dataset_guidance(diagnostics::diagnostic_from_path_error_with(
            &self.0,
            is_config_v2_open_map_field,
            custom_field_diagnostic(&self.0.inner().to_string()),
        ))
    }
}

/// Config-v2 authoring decode failure from the second, section-local decode
/// stage of a captured section.
///
/// [`ConfigV2DocumentDecodeError`]'s sibling for sections whose authoring is
/// captured raw at document decode (a lone `#[serde(flatten)]` map that
/// cannot fail) and decoded later, at the section boundary, under a fresh
/// `serde_path_to_error` tracker (see [`decode_config_v2_section`]).
///
/// Why the second stage exists (the canonical statement of the
/// flatten/tracker rationale — reference it from elsewhere instead of
/// repeating it): serde's `flatten` support re-decodes a flattened struct
/// from an internal buffered map the document-level tracker never wraps, so
/// a single-stage `#[serde(flatten)]` fragment field reports errors inside
/// the section with the leaf path segments missing (`benchmark.endpoint`
/// for a bad value, `benchmark.*` for an unknown key). The two-stage split
/// restores leaf-precise paths for the canonical options and the regular
/// fields alike.
///
/// The safety contract is identical to [`ConfigV2DocumentDecodeError`]'s:
/// `Display` is intentionally rich for local, trusted CLI output and may
/// include the offending value, while `Debug` and
/// [`std::error::Error::source`] never expose the raw path or value, so an
/// `anyhow` chain that survives `crate::resolve::options::config::template::scrub_error_with`'s
/// Display/Debug screen can carry this typed cause to the Kubernetes
/// materializer's downcast without leaking authored content. The
/// materializer never formats this error — only [`Self::diagnostic`], which
/// composes the section prefix back onto the redacted leaf path.
pub struct ConfigV2SectionDecodeError {
    section: &'static str,
    inner: serde_path_to_error::Error<serde_json::Error>,
    /// Local-CLI-only `Display` suffix: static schema vocabulary
    /// a decode site appends when serde's per-side `expected` list cannot
    /// name every accepted key (the two-stage benchmark split routes the
    /// canonical option keys away from the regular side's list). Set by
    /// [`Self::with_accepted_keys_hint`]. Never consulted by
    /// [`Self::diagnostic`], which renders only the redacted path and the
    /// classified code, and absent from `Debug`, so the closed contract
    /// above is unchanged.
    display_hint: Option<String>,
    /// Local-CLI-only replacement for the inner serde message, used when
    /// that message carries a clause that is false for the section as a
    /// whole (see [`Self::with_accepted_keys_hint`]). Absent from
    /// [`Self::diagnostic`] and `Debug` for the same reason as
    /// `display_hint`.
    display_message: Option<String>,
}

/// serde's `deny_unknown_fields` renders an empty `expected` list as
/// "there are no fields". In a two-stage section that clause describes the
/// hand-owned side, which may declare no fields at all
/// (`benchmark.wandb`, `benchmark.accuracy`), so left in place beside the
/// accepted-key hint it reads as a contradiction: "there are no fields; the
/// wandb section also accepts the canonical option keys: project".
const EMPTY_EXPECTED_CLAUSE: &str = ", there are no fields";

impl std::fmt::Display for ConfigV2SectionDecodeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let path = self.inner.path().to_string();
        // serde_path_to_error renders the section-root path as "."; a
        // struct-level failure there (a missing required field) composes as
        // the bare section, exactly as the document-level decode renders it.
        let path = if path == "." { String::new() } else { path };
        let full = match (self.section.is_empty(), path.is_empty()) {
            (true, true) => String::new(),
            (true, false) => path,
            (false, true) => self.section.to_owned(),
            (false, false) => format!("{}.{path}", self.section),
        };
        let rendered;
        let message = match self.display_message.as_deref() {
            Some(message) => message,
            None => {
                rendered = self.inner.inner().to_string();
                rendered.as_str()
            }
        };
        write!(
            formatter,
            "decode Config-v2 authoring at `{full}`: {message}{}",
            self.display_hint.as_deref().unwrap_or("")
        )
    }
}

impl std::fmt::Debug for ConfigV2SectionDecodeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ConfigV2SectionDecodeError")
            .finish_non_exhaustive()
    }
}

impl std::error::Error for ConfigV2SectionDecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        None
    }
}

impl ConfigV2SectionDecodeError {
    /// The closed, value-free diagnostic for this failure, with the section
    /// prefix composed back into the redacted path.
    pub fn diagnostic(&self) -> RejectionDiagnostic {
        with_dataset_guidance(diagnostics::diagnostic_from_section_path_error_with(
            self.section,
            &self.inner,
            is_config_v2_open_map_field,
            custom_field_diagnostic(&self.inner.inner().to_string()),
        ))
    }

    /// Whether the inner serde failure is a `deny_unknown_fields`
    /// rejection of a direct child of the section root. Same message-prefix
    /// technique as [`diagnostics::classify_message`], plus the observed
    /// serde behavior the kube redaction relies on: `deny_unknown_fields`
    /// records the offending key as the final (here: only) path segment, so
    /// a single-segment path means the unknown key sits at the section root
    /// — exactly the case an accepted-keys hint describes. A nested leaf
    /// failure (`benchmark.phases[0]`) tracks more segments and gets no
    /// root-level hint.
    pub fn is_root_unknown_field(&self) -> bool {
        self.inner.inner().to_string().starts_with("unknown field ")
            && self.inner.path().iter().len() == 1
    }

    /// Make the local-CLI `Display` render name the canonical option keys
    /// the section accepts, which serde's per-side `expected` list cannot
    /// (the two-stage split routes those keys away from the regular side).
    ///
    /// The offending key is always preserved. When serde's `expected` list
    /// is the empty-list form — the hand-owned side declares no fields at
    /// all, as in `benchmark.wandb` and `benchmark.accuracy` — that clause
    /// is dropped rather than appended to, because it describes the
    /// hand-owned side and not the section, and reading it beside the
    /// accepted-key list states the opposite of the truth.
    ///
    /// Display-only: `spellings` is static schema vocabulary, and the kube
    /// [`Self::diagnostic`] path never renders either field.
    pub fn with_accepted_keys_hint(mut self, section: &str, spellings: &[&str]) -> Self {
        if !self.is_root_unknown_field() {
            return self;
        }
        let hint = format!(
            "; the {section} section also accepts the canonical option keys: {}",
            spellings.join(", ")
        );
        let inner = self.inner.inner().to_string();
        if let Some(head) = inner.strip_suffix(EMPTY_EXPECTED_CLAUSE) {
            self.display_message = Some(head.to_owned());
        }
        self.display_hint = Some(hint);
        self
    }
}

/// Decode one captured Config-v2 section map into its typed form under a
/// fresh `serde_path_to_error` tracker (see [`ConfigV2SectionDecodeError`]
/// for why the document-level tracker cannot see into a flattened section).
/// `section` is the section's document path (schema vocabulary, never
/// authored text); the returned error stores it — hence `&'static str`
/// rather than the borrow the diagnostics helper takes — and its `Display`
/// and kube diagnostic compose it back in.
///
/// The captured map re-enters the authoring tree
/// ([`crate::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value`] is
/// lossless for the 64-bit `Value` domain these captures hold) so EVERY
/// section decodes through the one typed deserializer
/// ([`crate::resolve::options::config::yaml_value::TreeDeserializer`]): the pydantic-lax scalar
/// coercions the oracle applies to every Config-v2 leaf (see the tree's
/// module docs) cover the `Value`-captured sections — endpoint, accuracy,
/// otel, wandb, mlflow, artifacts, runtime, serverMetrics, multiRun —
/// exactly like the tree-captured ones.
pub fn decode_config_v2_section<T: serde::de::DeserializeOwned>(
    section: &'static str,
    captured: serde_json::Map<String, serde_json::Value>,
) -> std::result::Result<T, ConfigV2SectionDecodeError> {
    let captured: Vec<(
        String,
        crate::resolve::options::config::yaml_value::ConfigYamlValue,
    )> = captured
        .into_iter()
        .map(|(key, value)| {
            (
                key,
                crate::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(
                    value,
                ),
            )
        })
        .collect();
    decode_config_v2_tree_section(section, &captured)
}

/// The authoring-tree variant of [`decode_config_v2_section`] for sections
/// that can carry exact-text records (the `benchmark` capture): the tree
/// deserializer reports with `serde_json`'s own error vocabulary, so
/// diagnostics are byte-identical to the `Value` decode.
pub fn decode_config_v2_tree_section<T: serde::de::DeserializeOwned>(
    section: &'static str,
    captured: &[(
        String,
        crate::resolve::options::config::yaml_value::ConfigYamlValue,
    )],
) -> std::result::Result<T, ConfigV2SectionDecodeError> {
    let node =
        crate::resolve::options::config::yaml_value::ConfigYamlValue::Mapping(captured.to_vec());
    serde_path_to_error::deserialize(
        crate::resolve::options::config::yaml_value::TreeDeserializer::new(&node),
    )
    .map_err(|inner| ConfigV2SectionDecodeError {
        section,
        inner,
        display_hint: None,
        display_message: None,
    })
}

/// Config-v2 authoring rejection for an intentionally-retired oracle key.
///
/// Raised by the retired-key pre-pass in
/// `crate::resolve::config::document::deserialize_config_v2_document` ahead of serde decode,
/// so an operator porting an oracle config can tell a deliberate removal
/// (this error, naming the key and why it has no native home) from a typo
/// (the generic `deny_unknown_fields` unknown-field error, unchanged).
///
/// The stored fields are closed vocabulary only: `section` is a static
/// schema path (`runtime` or `benchmark.runtime`), `kind` is
/// the static retired-key class (`runtime key`), `key` is
/// the authored spelling exactly as matched against the fixed retired-key
/// table (so it can only ever be one of that table's spellings, never
/// arbitrary authored text), and `guidance` is the table's static string.
/// The safety contract
/// is otherwise the siblings': `Display` is rich for local, trusted CLI
/// output, while `Debug` and [`std::error::Error::source`] expose nothing,
/// so an `anyhow` chain can carry the typed cause to the Kubernetes
/// materializer's downcast. The materializer never formats this error —
/// only [`Self::diagnostic`], which names the full field path (a recognized
/// retired key is schema-side vocabulary, not a tenant-authored map key, so
/// no `*` redaction applies) with [`diagnostics::DiagnosticCode::Unsupported`].
pub struct ConfigV2RetiredKeyError {
    section: &'static str,
    kind: &'static str,
    key: String,
    guidance: &'static str,
}

impl ConfigV2RetiredKeyError {
    pub fn new(
        section: &'static str,
        kind: &'static str,
        key: String,
        guidance: &'static str,
    ) -> Self {
        Self {
            section,
            kind,
            key,
            guidance,
        }
    }

    /// The closed, value-free diagnostic for this failure: the full field
    /// path, `Unsupported` (the key is recognized but deliberately has no
    /// native home), and the table's static guidance.
    pub fn diagnostic(&self) -> RejectionDiagnostic {
        RejectionDiagnostic::with_static_message(
            format!("{}.{}", self.section, self.key),
            diagnostics::DiagnosticCode::Unsupported,
            self.guidance,
        )
    }
}

impl std::fmt::Display for ConfigV2RetiredKeyError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "decode Config-v2 authoring at `{}`: Python AIPerf {} `{}` is not supported: {}",
            self.section, self.kind, self.key, self.guidance
        )
    }
}

impl std::fmt::Debug for ConfigV2RetiredKeyError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ConfigV2RetiredKeyError")
            .finish_non_exhaustive()
    }
}

impl std::error::Error for ConfigV2RetiredKeyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dataset_guidance_appends_without_replacing_a_value_free_cause() {
        for path in [
            "benchmark.dataset.prompts.isl",
            "benchmark.datasets[0].prompts.isl",
        ] {
            let cause = "invalid type: integer, expected a string";
            let original = RejectionDiagnostic::with_static_message(
                path,
                diagnostics::DiagnosticCode::InvalidType,
                cause,
            );
            let diagnostic = with_dataset_guidance(original.clone());
            assert_eq!(diagnostic.path, original.path);
            assert_eq!(diagnostic.code, original.code);
            let message = diagnostic.message.unwrap();
            assert!(message.starts_with(cause));
            assert!(message.contains(
                &crate::resolve::options::canonical_options::dataset::dataset_authoring_guidance(
                    path
                )
            ));
        }
    }

    #[test]
    fn audio_choice_guidance_is_typed_and_does_not_duplicate_nonempty_cause() {
        for (path, empty_cause) in [
            (
                "benchmark.dataset.audio.depths",
                "Config-v2 audio.depths must contain at least one value",
            ),
            (
                "benchmark.dataset.audio.sampleRates",
                "Config-v2 audio.sampleRates must contain at least one value",
            ),
        ] {
            for (cause, expected_count) in [
                ("invalid type: integer, expected a string", 0),
                (empty_cause, 1),
            ] {
                let code = if expected_count == 0 {
                    diagnostics::DiagnosticCode::InvalidType
                } else {
                    diagnostics::DiagnosticCode::InvalidValue
                };
                let original = RejectionDiagnostic::with_static_message(path, code, cause);
                let message = with_dataset_guidance(original).message.unwrap();
                assert!(message.contains("nonempty array"), "{message}");
                assert!(message.contains("integer bit depths"), "{message}");
                assert!(message.contains("numeric kHz sample rates"), "{message}");
                assert!(
                    message.contains("omit the field to use its default"),
                    "{message}"
                );
                assert_eq!(
                    message.matches("must contain at least one value").count(),
                    expected_count,
                    "{message}"
                );
            }
        }
    }

    #[test]
    fn dataset_guidance_leaves_other_diagnostics_unchanged() {
        let diagnostic = RejectionDiagnostic::with_static_message(
            "benchmark.endpoint.url",
            diagnostics::DiagnosticCode::InvalidType,
            "invalid type: integer, expected a string",
        );
        assert_eq!(with_dataset_guidance(diagnostic.clone()), diagnostic);
    }

    /// An authored key inside `mooncake_trace_to_hf_mapping` (a
    /// `BTreeMap<String, String>` on the authoring dataset) must be redacted
    /// from the section diagnostic path.
    #[test]
    fn an_authoring_open_map_key_is_redacted_in_the_diagnostic() {
        use crate::resolve::options::canonical_options::dataset::CanonicalDatasetYaml;

        for field in ["mooncake_trace_to_hf_mapping", "mooncakeTraceToHfMapping"] {
            let mut value = serde_json::json!({"name": "traces", "type": "file"});
            value[field] = serde_json::json!({"sk-CANARY-498": 42});
            let error = serde_path_to_error::deserialize::<_, CanonicalDatasetYaml>(value)
                .expect_err("a non-string mooncake mapping value must be refused");
            let diagnostic = diagnostics::diagnostic_from_section_path_error_with(
                "benchmark.datasets[0]",
                &error,
                is_config_v2_open_map_field,
                custom_field_diagnostic(&error.inner().to_string()),
            );
            let encoded = serde_json::to_string(&diagnostic).unwrap();
            assert!(!encoded.contains("sk-CANARY-498"), "{encoded}");
            assert_eq!(diagnostic.path, format!("benchmark.datasets[0].{field}.*"));
        }
    }
}
