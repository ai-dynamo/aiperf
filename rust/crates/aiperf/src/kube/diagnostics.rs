// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Bridges Config-v2 authoring failures to closed, value-free rejection
//! diagnostics shared by public `kube validate` and private job/sweep roles.
//! This policy lives separately from [`crate::kube::roles`]'s process wiring;
//! callers never need to format arbitrary authoring error chains.

use aiperf_core::kubernetes_contracts::diagnostics::{self, RejectionReport};
use aiperf_core::model::exchange::diagnostics::{DiagnosticCode, RejectionDiagnostic};
use aiperf_workloads::resolve::config::diagnostics::{
    ConfigV2DocumentDecodeError, ConfigV2RetiredKeyError, ConfigV2SectionDecodeError,
};

/// Closed materialization rejection policy shared by public validation and
/// private Kubernetes roles. Never display an arbitrary error chain: select
/// only typed redaction-aware authoring diagnostics or the fixed isolation
/// marker; every other cause stays generic and location-free. Secret scrubbing
/// preserves these typed causes unless a message actually requires rebuilding.
pub(crate) fn rejection_report_from_materialization_error(
    error: &anyhow::Error,
) -> RejectionReport {
    if is_isolated_environment_reference(error) {
        return RejectionReport::new(vec![RejectionDiagnostic::with_static_message(
            "benchmark",
            DiagnosticCode::InvalidValue,
            "environment reference requires a default",
        )]);
    }
    let diagnostic = error
        .chain()
        .find_map(|cause| {
            cause
                .downcast_ref::<ConfigV2DocumentDecodeError>()
                .map(ConfigV2DocumentDecodeError::diagnostic)
                .or_else(|| {
                    cause
                        .downcast_ref::<ConfigV2SectionDecodeError>()
                        .map(ConfigV2SectionDecodeError::diagnostic)
                })
                .or_else(|| {
                    cause.downcast_ref::<aiperf_workloads::resolve::options::canonical_options::dataset::DatasetAuthoringError>()
                        .map(|error| RejectionDiagnostic {
                            path: error.path().to_owned(),
                            code: DiagnosticCode::InvalidValue,
                            message: Some(error.message().to_owned()),
                        })
                })
                .or_else(|| {
                    cause.downcast_ref::<aiperf_core::config::validate::DatasetTimingValidationError>()
                        .map(|error| RejectionDiagnostic::with_static_message(
                            error.authoring_path(),
                            DiagnosticCode::InvalidValue, error.guidance(),
                        ))
                })
                .or_else(|| {
                    cause
                        .downcast_ref::<ConfigV2RetiredKeyError>()
                        .map(ConfigV2RetiredKeyError::diagnostic)
                })
                .or_else(|| {
                    cause
                        .downcast_ref::<crate::kube::inline_records::InlineRecordsRefusal>()
                        .map(|error| error.diagnostic())
                })
                .or_else(|| {
                    cause
                        .downcast_ref::<crate::kube::KubeRoutingRefusal>()
                        .map(crate::kube::KubeRoutingRefusal::diagnostic)
                })
                .or_else(|| {
                    cause
                        .downcast_ref::<aiperf_core::kubernetes_contracts::KubernetesContractError>()
                        .map(|error| {
                            let mut diagnostic =
                                error.diagnostic(diagnostics::is_kube_envelope_open_map_field);
                            if diagnostic.path == "spec.inlineRecords"
                                || diagnostic.path.starts_with("spec.inlineRecords.")
                                || diagnostic.path.starts_with("spec.inlineRecords[")
                            {
                                diagnostic.message =
                                    Some("invalid AIPerfJob inline records contract".to_owned());
                            }
                            diagnostic
                        })
                })
                .or_else(|| {
                    use aiperf_core::kubernetes_contracts::inline_records::InlineRecordsError;
                    cause.downcast_ref::<InlineRecordsError>().map(|error| {
                        let code = match error {
                            InlineRecordsError::TooLarge => DiagnosticCode::TooLarge,
                            InlineRecordsError::ConflictingSources => DiagnosticCode::Conflict,
                            InlineRecordsError::UnsupportedVersion => DiagnosticCode::Unsupported,
                            _ => DiagnosticCode::InvalidValue,
                        };
                        // Every Display arm of this owning error is a literal.
                        RejectionDiagnostic {
                            path: "spec.inlineRecords".to_owned(),
                            code,
                            message: Some(error.to_string()),
                        }
                    })
                })
                .or_else(|| {
                    cause
                        .downcast_ref::<aiperf_core::fsio::raw_json::RawJsonError>()
                        .map(|error| {
                            RejectionDiagnostic {
                                // This cause carries no dataset owner. Do not invent
                                // a singular records field for plural authoring.
                                path: "benchmark".to_owned(),
                                code: if matches!(error, aiperf_core::fsio::raw_json::RawJsonError::Limit)
                                {
                                    DiagnosticCode::TooLarge
                                } else {
                                    DiagnosticCode::InvalidValue
                                },
                                // RawJsonError is a closed, source-free vocabulary.
                                message: Some(error.to_string()),
                            }
                        })
                })
        })
        .unwrap_or_else(|| location_free_rejection(error));
    RejectionReport::new(vec![diagnostic])
}

/// The location-free fallback for a private materialization or sweep rejection
/// no typed cause accounted for.
///
/// A common authoring mistake (`endpoint: {}`, an empty `models.items`, a bad
/// `schemaVersion`, ...) fails through a plain `bail!`/`ensure!` in the
/// Config-v2 lowering rather than a typed decode error, so no tracker recorded
/// a path. The root cause's message still names the field, but the message
/// itself is withheld by the redaction policy (it may embed an authored
/// value). [`CONFIG_AUTHORING_REJECTION_RULES`] therefore maps a closed set of
/// fixed, value-free message prefixes to literal diagnostics, naming the field
/// without echoing anything the tenant wrote. Anything outside that closed set
/// keeps the base static class message: the rejection is still explained, and
/// the detail stays withheld.
pub(crate) fn location_free_rejection(error: &anyhow::Error) -> RejectionDiagnostic {
    error
        .chain()
        .last()
        .and_then(|root| {
            classify_static_rejection(CONFIG_AUTHORING_REJECTION_RULES, &root.to_string())
        })
        .unwrap_or_else(|| {
            RejectionDiagnostic::with_static_message(
                String::new(),
                DiagnosticCode::Invalid,
                "the rejection cause is not a closed Config-v2 diagnostic; its detail is \
                 withheld by the value-free redaction policy",
            )
        })
}

/// One closed, static classification of a rejection that reaches the
/// location-free fallback.
///
/// `prefix` is a fixed, value-free prefix of a message this workspace's own
/// config layer emits (`aiperf_core::config::validate` and the Config-v2 lowering in
/// `profile.rs`); each such message names a schema field path and, per the
/// redaction contract, never echoes an authored value. Only the
/// prefix is read, and `path`/`message` are literals, so a future message that
/// embedded authored text could only change whether a rule fires, never what
/// is emitted: this classification cannot widen the redaction policy.
pub(crate) struct StaticRejectionRule {
    pub(crate) prefix: &'static str,
    pub(crate) path: &'static str,
    pub(crate) code: DiagnosticCode,
    pub(crate) message: &'static str,
}

/// Match `root_message` against a closed rule table by fixed prefix and build
/// the static diagnostic for the first match, or `None` when no rule fires.
pub(crate) fn classify_static_rejection(
    rules: &[StaticRejectionRule],
    root_message: &str,
) -> Option<RejectionDiagnostic> {
    rules
        .iter()
        .find(|rule| root_message.starts_with(rule.prefix))
        .map(|rule| RejectionDiagnostic::with_static_message(rule.path, rule.code, rule.message))
}

/// Closed classification of the config-layer rejections that reach the
/// location-free fallback, keyed by a fixed prefix of the root cause's
/// `Display`. Each entry names the schema field the config layer's own message
/// already identifies, so the common authoring mistakes get a located
/// diagnostic instead of an empty path. Keep in sync with the messages in
/// `aiperf_core::config::validate` and the Config-v2 lowering in `profile.rs`; a
/// message that changes shape simply stops matching and degrades to the base
/// class message.
///
/// Shared with the sweep validator, whose coordinate materialization runs the
/// same Config-v2 lowering and can surface the same messages.
pub(crate) const CONFIG_AUTHORING_REJECTION_RULES: &[StaticRejectionRule] = &[
    // Classify only fixed producer prefixes; never retain an authored suffix or context.
    StaticRejectionRule {
        prefix: "Kubernetes sweep variables cannot carry credentials",
        path: "variables",
        code: DiagnosticCode::InvalidValue,
        message: "sweep variables cannot carry credentials or use credential-shaped names; use benchmark Secret-delivery fields for references",
    },
    StaticRejectionRule {
        prefix: "Kubernetes sweep parameters cannot carry credentials",
        path: "sweep.parameters",
        code: DiagnosticCode::InvalidValue,
        message: "sweep parameters cannot carry credentials; no per-coordinate Secret transport exists",
    },
    StaticRejectionRule {
        prefix: "Kubernetes scenario sweep runs cannot carry credentials",
        path: "sweep.runs",
        code: DiagnosticCode::InvalidValue,
        message: "scenario sweep runs cannot carry credentials; no per-coordinate Secret transport exists",
    },
    StaticRejectionRule {
        prefix: "Kubernetes sampling sweep dimensions cannot carry credentials",
        path: "sweep.dimensions",
        code: DiagnosticCode::InvalidValue,
        message: "sampling sweep dimensions cannot carry credentials; no per-coordinate Secret transport exists",
    },
    StaticRejectionRule {
        prefix: "Kubernetes adaptive sweep dimensions cannot carry credentials (search_space)",
        path: "sweep.search_space",
        code: DiagnosticCode::InvalidValue,
        message: "adaptive sweep dimensions cannot carry credentials; no per-coordinate Secret transport exists",
    },
    StaticRejectionRule {
        prefix: "Kubernetes adaptive sweep dimensions cannot carry credentials",
        path: "sweep.searchSpace",
        code: DiagnosticCode::InvalidValue,
        message: "adaptive sweep dimensions cannot carry credentials; no per-coordinate Secret transport exists",
    },
    StaticRejectionRule {
        prefix: "Config-v2 requires exactly one of benchmark.model or benchmark.models",
        path: "benchmark",
        code: DiagnosticCode::InvalidValue,
        message: "requires exactly one of model or models",
    },
    // `runtime.worker_groups` bound refusals name the field and the bound; only
    // the authored count is withheld. The upper bound is the product constant
    // `MAX_WORKER_GROUPS`, not tenant content, so the literal states it — and
    // `worker_groups_rules_name_the_product_ceiling` pins the number against
    // that constant so the two cannot drift.
    StaticRejectionRule {
        // Trailing delimiter so a future `>= 10` message cannot match.
        prefix: "runtime.worker_groups must be >= 1 (",
        path: "benchmark.runtime.worker_groups",
        code: DiagnosticCode::OutOfRange,
        message: "runtime.worker_groups must be >= 1",
    },
    StaticRejectionRule {
        prefix: "runtime.worker_groups must be <= ",
        path: "benchmark.runtime.worker_groups",
        code: DiagnosticCode::OutOfRange,
        message: "runtime.worker_groups must be <= 1024; 1024 is the largest worker-group \
                  topology AIPerf supports",
    },
    // The worker-topology derivation names the same field with its own
    // wording. Admission rejects out-of-range counts first, so these are a
    // defence-in-depth path; classify them too rather than let a future
    // reordering start withholding the same field's refusal.
    StaticRejectionRule {
        prefix: "BenchmarkRun runtime.worker_groups must be positive",
        path: "benchmark.runtime.worker_groups",
        code: DiagnosticCode::OutOfRange,
        message: "runtime.worker_groups must be >= 1",
    },
    StaticRejectionRule {
        prefix: "models.items must contain at least one model",
        path: "benchmark.models.items",
        code: DiagnosticCode::InvalidValue,
        message: "models.items must contain at least one model",
    },
    StaticRejectionRule {
        prefix: "models.items[",
        path: "benchmark.models.items",
        code: DiagnosticCode::InvalidValue,
        message: "a model item is invalid",
    },
    StaticRejectionRule {
        prefix: "Config-v2 endpoint requires url or urls",
        path: "benchmark.endpoint",
        code: DiagnosticCode::MissingField,
        message: "endpoint requires url or urls",
    },
    StaticRejectionRule {
        prefix: "Config-v2 endpoint.urls must not be empty",
        path: "benchmark.endpoint.urls",
        code: DiagnosticCode::InvalidValue,
        message: "endpoint.urls must not be empty",
    },
    StaticRejectionRule {
        prefix: "Config-v2 endpoint accepts exactly one of url or urls",
        path: "benchmark.endpoint",
        code: DiagnosticCode::Conflict,
        message: "endpoint accepts exactly one of url or urls",
    },
    StaticRejectionRule {
        prefix: "Config-v2 requires schemaVersion",
        path: "spec.schemaVersion",
        code: DiagnosticCode::InvalidValue,
        message: "Config-v2 requires schemaVersion \"2.0\"",
    },
    StaticRejectionRule {
        prefix: "Config-v2 authoring requires schemaVersion",
        path: "spec.schemaVersion",
        code: DiagnosticCode::MissingField,
        message: "Config-v2 authoring requires schemaVersion",
    },
    StaticRejectionRule {
        prefix: "Config-v2 authoring requires benchmark",
        path: "spec.benchmark",
        code: DiagnosticCode::MissingField,
        message: "Config-v2 authoring requires benchmark",
    },
    StaticRejectionRule {
        prefix: "Config-v2 authoring benchmark must be an object",
        path: "benchmark",
        code: DiagnosticCode::InvalidType,
        message: "benchmark must be an object",
    },
    StaticRejectionRule {
        prefix: "Config-v2 authoring benchmark.artifacts must be an object",
        path: "benchmark.artifacts",
        code: DiagnosticCode::InvalidType,
        message: "benchmark.artifacts must be an object",
    },
    StaticRejectionRule {
        prefix: "Config-v2 requires benchmark phases",
        path: "benchmark.phases",
        code: DiagnosticCode::InvalidValue,
        message: "Config-v2 requires benchmark phases",
    },
    StaticRejectionRule {
        prefix: "unsupported Config-v2 phase type",
        path: "benchmark.phases",
        code: DiagnosticCode::InvalidValue,
        message: "unsupported Config-v2 phase type",
    },
    StaticRejectionRule {
        prefix: "native Config-v2 profile does not support this dataset type",
        path: "benchmark.dataset.type",
        code: DiagnosticCode::InvalidValue,
        message: "native Config-v2 profile does not support this dataset type",
    },
];

/// Recognize only the fixed isolation marker, including its exact message
/// when the secret scrubber has rebuilt its typed cause as a plain message.
pub(crate) fn is_isolated_environment_reference(error: &anyhow::Error) -> bool {
    let marker =
        aiperf_workloads::resolve::options::config::env::IsolatedConfigV2EnvironmentReference
            .to_string();
    error.chain().any(|cause| {
        cause.is::<aiperf_workloads::resolve::options::config::env::IsolatedConfigV2EnvironmentReference>()
            || cause.to_string() == marker
    })
}

/// Format only the closed rejection DTO, never the source error or its chain.
pub(crate) fn materialization_error_text(error: &anyhow::Error) -> String {
    rejection_report_from_materialization_error(error)
        .diagnostics
        .into_iter()
        .map(|diagnostic| {
            let path = if diagnostic.path.is_empty() {
                "benchmark"
            } else {
                &diagnostic.path
            };
            let detail = diagnostic
                .message
                .map(|message| format!(": {message}"))
                .unwrap_or_default();
            format!(
                "invalid Kubernetes benchmark at {path} ({:?}){detail}",
                diagnostic.code
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::config::decode_diagnostics::is_config_v2_open_map_field;
    use aiperf_workloads::resolve::config::diagnostics::decode_config_v2_section;

    #[test]
    fn sweep_credential_policy_diagnostics_emit_only_static_literals() {
        let rules = CONFIG_AUTHORING_REJECTION_RULES
            .iter()
            .filter(|rule| rule.prefix.starts_with("Kubernetes "))
            .collect::<Vec<_>>();
        assert_eq!(
            rules.len(),
            6,
            "exercise every publication-policy class and alias"
        );
        for rule in rules {
            let error = anyhow::anyhow!("{}: rejected-input-canary", rule.prefix)
                .context("private context-canary");
            let diagnostic = location_free_rejection(&error);
            assert_eq!(diagnostic.path, rule.path);
            assert_eq!(diagnostic.message.as_deref(), Some(rule.message));
            let encoded = serde_json::to_string(&diagnostic).unwrap();
            assert!(!encoded.contains("canary"), "{encoded}");
        }
        let unknown = location_free_rejection(&anyhow::anyhow!("unknown rejected-input-canary"));
        assert!(!serde_json::to_string(&unknown).unwrap().contains("canary"));
        for field in ["searchSpace", "search_space"] {
            let mut sweep = serde_json::json!({"type": "adaptive_search"});
            sweep[field] = serde_json::json!([
                {"path": "variables.api_key", "choices": ["rejected-input-canary"]}
            ]);
            let error = crate::kube::roles::refuse_sweep_credentials(&sweep, None).unwrap_err();
            let diagnostic = location_free_rejection(&error);
            assert_eq!(diagnostic.path, format!("sweep.{field}"));
            assert!(
                !serde_json::to_string(&diagnostic)
                    .unwrap()
                    .contains("canary")
            );
        }
    }

    /// Both bound refusals classify out of the raw chain and come back
    /// value-free, so the kube DTO names the field instead of withholding it.
    #[test]
    fn worker_groups_bound_refusals_classify_value_free() {
        for (raw, expected) in [
            (
                "runtime.worker_groups must be >= 1 (got 0); 1 is the single-process path",
                "runtime.worker_groups must be >= 1",
            ),
            (
                "runtime.worker_groups must be <= 1024 (got 2048); 1024 is the largest \
                 worker-group topology AIPerf supports, so a larger count would be clamped",
                "runtime.worker_groups must be <= 1024",
            ),
            // The topology derivation's own wording for the same field.
            (
                "BenchmarkRun runtime.worker_groups must be positive",
                "runtime.worker_groups must be >= 1",
            ),
        ] {
            let diagnostic = location_free_rejection(&anyhow::anyhow!(raw.to_owned()));
            assert_eq!(diagnostic.path, "benchmark.runtime.worker_groups");
            assert!(
                diagnostic
                    .message
                    .as_deref()
                    .is_some_and(|m| m.contains(expected)),
                "{raw} -> {diagnostic:?}"
            );
            let rendered = format!("{diagnostic:?}");
            assert!(
                !rendered.contains("got "),
                "the authored count must be withheld: {rendered}"
            );
        }
    }

    #[test]
    fn worker_groups_rules_name_the_product_ceiling() {
        let ceiling = aiperf_core::config::model::MAX_WORKER_GROUPS;
        let rule = CONFIG_AUTHORING_REJECTION_RULES
            .iter()
            .find(|rule| rule.prefix == "runtime.worker_groups must be <= ")
            .expect("upper-bound rule");
        // Exact, so a shortened constant cannot pass on a longer literal.
        assert!(
            rule.message.contains(&format!("<= {ceiling}")),
            "the literal must state the ceiling {ceiling}: {}",
            rule.message
        );
        assert_eq!(rule.path, "benchmark.runtime.worker_groups");
    }

    #[test]
    fn open_map_field_names_are_recognized_regardless_of_ancestor_path() {
        assert!(is_config_v2_open_map_field("extra"));
        assert!(is_config_v2_open_map_field("benchmark.endpoint.extra"));
        assert!(is_config_v2_open_map_field("variables"));
        for spelling in [
            "resourceAttributes",
            "resource_attributes",
            "customResourceAttributes",
            "custom_resource_attributes",
        ] {
            assert!(is_config_v2_open_map_field(&format!(
                "benchmark.otel.{spelling}"
            )));
        }
        assert!(is_config_v2_open_map_field("benchmark.endpoint.headers"));
        assert!(is_config_v2_open_map_field("benchmark.mlflow.tags"));
    }

    #[test]
    fn config_v2_parity_otel_resource_attribute_error_keys_are_redacted() {
        #[derive(serde::Deserialize)]
        #[allow(dead_code)]
        struct OtelSection {
            #[serde(
                rename = "customResourceAttributes",
                alias = "custom_resource_attributes",
                alias = "resourceAttributes",
                alias = "resource_attributes"
            )]
            attributes: std::collections::BTreeMap<String, String>,
        }
        for spelling in [
            "customResourceAttributes",
            "custom_resource_attributes",
            "resourceAttributes",
            "resource_attributes",
        ] {
            let captured = serde_json::Map::from_iter([(
                spelling.to_owned(),
                serde_json::json!({"otel-authored-key-canary": [42]}),
            )]);
            let error = decode_config_v2_section::<OtelSection>("benchmark.otel", captured)
                .err()
                .expect("attribute value must be a string");
            let text = materialization_error_text(&anyhow::Error::new(error));
            assert!(
                text.contains(&format!("benchmark.otel.{spelling}.*")),
                "{text}"
            );
            assert!(!text.contains("otel-authored-key-canary"), "{text}");
        }
    }

    #[test]
    fn ordinary_schema_fields_are_not_open_maps() {
        assert!(!is_config_v2_open_map_field("benchmark.endpoint.url"));
        assert!(!is_config_v2_open_map_field("benchmark"));
        assert!(!is_config_v2_open_map_field(""));
    }

    #[test]
    fn a_sequence_index_is_never_an_open_map_field() {
        assert!(!is_config_v2_open_map_field("benchmark.phases[0]"));
    }

    #[derive(serde::Deserialize, Debug)]
    #[serde(deny_unknown_fields)]
    #[allow(dead_code)]
    struct Probe {
        #[serde(default)]
        extra: std::collections::BTreeMap<String, String>,
    }

    #[test]
    fn debug_never_exposes_the_raw_path_or_value_even_with_an_authored_map_key() {
        let value: serde_json::Value =
            serde_json::from_str(r#"{"extra":{"sk-SECRET-AS-KEY":42}}"#).unwrap();
        let path_error = serde_path_to_error::deserialize::<_, Probe>(value).unwrap_err();
        let error = ConfigV2DocumentDecodeError::from(path_error);

        // Display is intentionally rich (see the type's doc comment) and
        // does contain the authored key -- that is by design for local,
        // trusted CLI use, never for the Kubernetes boundary.
        assert!(format!("{error}").contains("sk-SECRET-AS-KEY"));

        // Debug, in both forms, and source() must not, since those are the
        // channels a caller could reach without going through the
        // intentionally-rich Display.
        assert!(!format!("{error:?}").contains("sk-SECRET-AS-KEY"));
        assert!(!format!("{error:#?}").contains("sk-SECRET-AS-KEY"));
        assert!(std::error::Error::source(&error).is_none());
    }

    #[derive(serde::Deserialize, Debug)]
    #[serde(deny_unknown_fields)]
    #[allow(dead_code)]
    struct SectionFragment {
        #[serde(default)]
        timeout: Option<f64>,
        #[serde(default)]
        headers: std::collections::BTreeMap<String, String>,
    }

    fn section_error(
        section: &'static str,
        entries: &[(&str, serde_json::Value)],
    ) -> ConfigV2SectionDecodeError {
        let captured = entries
            .iter()
            .map(|(key, value)| ((*key).to_owned(), value.clone()))
            .collect();
        decode_config_v2_section::<SectionFragment>(section, captured)
            .expect_err("the captured section must fail its typed decode")
    }

    #[test]
    fn materialization_error_text_uses_only_the_shared_closed_policy() {
        let errors = [
            (
                anyhow::Error::new(section_error(
                    "benchmark.endpoint",
                    &[("timeout", serde_json::json!("policy-private-canary"))],
                )),
                "benchmark.endpoint.timeout",
            ),
            (
                anyhow::Error::new(section_error(
                    "benchmark.endpoint",
                    &[("headers", serde_json::json!({"policy-private-canary":42}))],
                )),
                "benchmark.endpoint.headers.*",
            ),
            (
                anyhow::Error::new(
                    aiperf_workloads::resolve::options::config::env::IsolatedConfigV2EnvironmentReference,
                ),
                "benchmark",
            ),
            (anyhow::anyhow!("policy-private-canary"), "benchmark"),
        ];
        for (error, path) in errors {
            let error = error.context("policy-private-canary");
            let text = materialization_error_text(&error);
            assert!(text.contains(path), "{text}");
            assert!(!text.contains("policy-private-canary"));
        }
        let isolated = materialization_error_text(&anyhow::Error::new(
            aiperf_workloads::resolve::options::config::env::IsolatedConfigV2EnvironmentReference,
        ));
        assert!(isolated.contains("environment reference requires a default"));
    }

    #[test]
    fn owning_static_records_refusals_survive_context_without_allowlisting_strings() {
        use crate::kube::inline_records::InlineRecordsRefusal;
        use aiperf_core::kubernetes_contracts::inline_records::{
            InlineRecordsError, InlineRecordsOwner,
        };
        let errors = [
            (
                anyhow::Error::new(InlineRecordsRefusal::SweepCarriageUnsupported),
                "spec.inlineRecords",
                "inline records carriage is not supported for sweeps",
            ),
            (
                anyhow::Error::new(InlineRecordsRefusal::BareCarrierPlacement),
                "inlineRecords",
                "inlineRecords belongs to an AIPerfJob spec, not Config-v2 authoring",
            ),
            (
                anyhow::Error::new(InlineRecordsError::ConflictingSources),
                "spec.inlineRecords",
                "inline records conflicts with another dataset source",
            ),
            (
                anyhow::Error::new(InlineRecordsRefusal::Path(InlineRecordsOwner::Dataset)),
                "benchmark.dataset.path",
                "conflicts with a file path",
            ),
            (
                anyhow::Error::new(InlineRecordsRefusal::Rendered(InlineRecordsOwner::Datasets)),
                "benchmark.datasets[0]",
                "rendered inline records",
            ),
            (
                anyhow::Error::new(InlineRecordsError::TooLarge),
                "spec.inlineRecords",
                "carriage budget",
            ),
            (
                anyhow::Error::new(aiperf_core::fsio::raw_json::RawJsonError::DuplicateKeys),
                "benchmark",
                "duplicate raw JSON key",
            ),
        ];
        for (error, path, rule) in errors {
            let text = materialization_error_text(&error.context("policy-private-canary"));
            assert!(text.contains(path) && text.contains(rule), "{text}");
            assert!(!text.contains("policy-private-canary"));
        }
        let lookalike =
            anyhow::anyhow!("inline records conflicts with a file path: policy-private-canary");
        let text = materialization_error_text(&lookalike);
        assert!(!text.contains("conflicts with a file path"));
        assert!(!text.contains("policy-private-canary"));
    }

    #[test]
    fn dataset_lowering_causes_are_closed_located_and_actionable() {
        use aiperf_workloads::resolve::options::canonical_options::dataset::DatasetAuthoringError;
        for (root, suffix, accepted) in [
            (
                "Config-v2 audio.depths must contain at least one value: policy-private-canary",
                "audio.depths",
                "nonempty array of integer bit depths",
            ),
            (
                "Config-v2 audio.sampleRates must contain at least one value: policy-private-canary",
                "audio.sampleRates",
                "numeric kHz sample rates",
            ),
            (
                "public Config-v2 dataset requires dataset or source",
                "dataset",
                "semianalysis_cc_traces_weka_062126",
            ),
            (
                "unknown public dataset policy-private-canary",
                "dataset",
                "semianalysis_cc_traces_weka_062126",
            ),
            (
                "native Config-v2 profile does not support this dataset type",
                "type",
                "synthetic, file, public, agent_tasks",
            ),
            (
                "Hugging Face source dataset must not be empty",
                "source.dataset",
                "hugging_face",
            ),
        ] {
            for plural in [false, true] {
                let error = DatasetAuthoringError::from_lowering(anyhow::anyhow!(root), 0, plural);
                let report =
                    rejection_report_from_materialization_error(&anyhow::Error::new(error));
                let diagnostic = &report.diagnostics[0];
                let owner = if plural {
                    "benchmark.datasets[0]"
                } else {
                    "benchmark.dataset"
                };
                assert_eq!(diagnostic.path, format!("{owner}.{suffix}"));
                let encoded = serde_json::to_string(&report).unwrap();
                assert!(encoded.contains(accepted), "{encoded}");
                assert!(!encoded.contains("policy-private-canary"), "{encoded}");
                assert!(!encoded.contains("<unknown>"), "{encoded}");
            }
        }
    }

    #[test]
    fn model_choice_refusal_keeps_schema_guidance_without_the_raw_chain() {
        let error = anyhow::anyhow!(
            "Config-v2 requires exactly one of benchmark.model or benchmark.models"
        )
        .context("sk-CANARY-498");
        let report = rejection_report_from_materialization_error(&error);
        assert_eq!(report.diagnostics[0].path, "benchmark");
        assert_eq!(report.diagnostics[0].code, DiagnosticCode::InvalidValue);
        assert_eq!(
            report.diagnostics[0].message.as_deref(),
            Some("requires exactly one of model or models")
        );
        let text = materialization_error_text(&error);
        assert!(text.contains("model or models"), "{text}");
        assert!(!text.contains("sk-CANARY-498"), "{text}");
    }

    #[test]
    fn untyped_rejection_fallback_names_the_redaction_posture() {
        let report =
            rejection_report_from_materialization_error(&anyhow::anyhow!("policy-private-canary"));
        assert_eq!(report.diagnostics.len(), 1);
        let diagnostic = &report.diagnostics[0];
        assert!(diagnostic.path.is_empty());
        assert_eq!(diagnostic.code, DiagnosticCode::Invalid);
        // A bare location-free `invalid` names neither what was rejected nor
        // why; the fallback must say the cause is outside the closed
        // vocabulary instead.
        assert_eq!(
            diagnostic.message.as_deref(),
            Some(
                "the rejection cause is not a closed Config-v2 diagnostic; its detail is \
                 withheld by the value-free redaction policy"
            )
        );
        let encoded = serde_json::to_string(&report).unwrap();
        assert!(!encoded.contains("policy-private-canary"), "{encoded}");
    }

    #[test]
    fn unowned_raw_json_budget_diagnostic_keeps_common_path_and_size_code() {
        let error = anyhow::Error::new(aiperf_core::fsio::raw_json::RawJsonError::Limit)
            .context("private authored context");
        let report = rejection_report_from_materialization_error(&error);
        assert_eq!(report.diagnostics.len(), 1);
        assert_eq!(report.diagnostics[0].path, "benchmark");
        assert_eq!(report.diagnostics[0].code, DiagnosticCode::TooLarge);
        assert_eq!(
            report.diagnostics[0].message.as_deref(),
            Some("raw JSON limit exceeded")
        );
        let text = materialization_error_text(&error);
        assert!(!text.contains("benchmark.dataset.records"));
        assert!(!text.contains("private authored context"));
    }

    #[test]
    fn routing_diagnostics_preserve_rules_not_authored_keys_or_range_values() {
        use crate::kube::KubeRoutingRefusal;
        for (error, path, rule, private) in [
            (
                KubeRoutingRefusal::UnknownField("policy-private-canary".to_owned()),
                "multiRun.*",
                "unknown multi-run field",
                "policy-private-canary",
            ),
            (
                KubeRoutingRefusal::NumRunsRange(99),
                "multiRun.numRuns",
                "allowed range 1..=10",
                "99",
            ),
            (
                KubeRoutingRefusal::CooldownRange(99999.0),
                "multiRun.cooldownSeconds",
                "outside 0..=86400",
                "99999",
            ),
            (
                KubeRoutingRefusal::ConfidenceRange(99.0),
                "multiRun.confidenceLevel",
                "open range (0, 1)",
                "99",
            ),
        ] {
            assert!(
                error.to_string().contains(private),
                "trusted local Display stays rich"
            );
            assert!(!format!("{error:#?}").contains(private));
            let text = materialization_error_text(
                &anyhow::Error::new(error).context("static routing context"),
            );
            assert!(text.contains(path) && text.contains(rule), "{text}");
            assert!(!text.contains(private), "{text}");
        }
    }

    #[test]
    fn typed_kube_contract_causes_keep_redacted_outer_fields() {
        let value = serde_json::json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
            "metadata": {"name": "probe", "labels": {"policy-private-canary": 17}},
            "spec": {"benchmark": {}}
        });
        let error = aiperf_core::kubernetes_contracts::AIPerfJob::decode(
            &serde_json::to_vec(&value).unwrap(),
        )
        .unwrap_err();
        let text =
            materialization_error_text(&anyhow::Error::new(error).context("invalid AIPerfJob"));
        assert!(text.contains("metadata.labels.*"), "{text}");
        assert!(!text.contains("policy-private-canary"));
    }

    #[test]
    fn section_decode_error_composes_the_leaf_path_without_leaking_through_debug() {
        let error = section_error(
            "benchmark.endpoint",
            &[("timeout", serde_json::json!("sk-SECRET123"))],
        );

        // Display is intentionally rich for local, trusted CLI use (see the
        // type's doc comment): the full prefixed path and the authored value.
        let display = format!("{error}");
        assert!(display.contains("benchmark.endpoint.timeout"), "{display}");
        assert!(display.contains("sk-SECRET123"), "{display}");

        assert!(!format!("{error:?}").contains("sk-SECRET123"));
        assert!(!format!("{error:#?}").contains("sk-SECRET123"));
        assert!(std::error::Error::source(&error).is_none());

        let diagnostic = error.diagnostic();
        assert_eq!(diagnostic.path, "benchmark.endpoint.timeout");
        assert_eq!(diagnostic.code, DiagnosticCode::InvalidType);
        let encoded = serde_json::to_string(&diagnostic).unwrap();
        assert!(!encoded.contains("sk-SECRET123"));
    }

    #[test]
    fn section_decode_error_redacts_an_unknown_key() {
        let error = section_error(
            "benchmark.endpoint",
            &[("sk-SECRET-AS-KEY", serde_json::json!(true))],
        );

        let diagnostic = error.diagnostic();
        assert_eq!(diagnostic.path, "benchmark.endpoint.*");
        assert_eq!(diagnostic.code, DiagnosticCode::UnknownField);
        let encoded = serde_json::to_string(&diagnostic).unwrap();
        assert!(!encoded.contains("sk-SECRET-AS-KEY"));
    }

    #[test]
    fn section_decode_error_redacts_an_open_map_key_inside_the_section() {
        let error = section_error(
            "benchmark.endpoint",
            &[("headers", serde_json::json!({"sk-SECRET-KEY": 42}))],
        );

        let diagnostic = error.diagnostic();
        assert_eq!(diagnostic.path, "benchmark.endpoint.headers.*");
        let encoded = serde_json::to_string(&diagnostic).unwrap();
        assert!(!encoded.contains("sk-SECRET-KEY"));
    }

    #[test]
    fn section_decode_error_redacts_an_mlflow_tag_key() {
        // `benchmark.mlflow.tags` decodes as `BTreeMap<String, String>`
        // (profile.rs `ConfigMlflow`) under a fresh path tracker, so a
        // non-string tag value tracks the authored tag KEY as the leaf
        // segment; the key is arbitrary tenant-authored text and must never
        // reach a rejection diagnostic.
        #[derive(serde::Deserialize, Debug)]
        #[serde(deny_unknown_fields)]
        #[allow(dead_code)]
        struct MlflowFragment {
            #[serde(default)]
            tags: std::collections::BTreeMap<String, String>,
        }
        let captured: serde_json::Map<String, serde_json::Value> = [(
            "tags".to_owned(),
            serde_json::json!({"tenantcanary-diagnostics": 42}),
        )]
        .into_iter()
        .collect();
        let error = decode_config_v2_section::<MlflowFragment>("benchmark.mlflow", captured)
            .expect_err("a non-string tag value must fail the typed decode");

        let diagnostic = error.diagnostic();
        assert_eq!(diagnostic.path, "benchmark.mlflow.tags.*");
        assert_eq!(diagnostic.code, DiagnosticCode::InvalidType);
        let encoded = serde_json::to_string(&diagnostic).unwrap();
        assert!(!encoded.contains("tenantcanary-diagnostics"));
    }

    #[test]
    fn retired_key_error_names_the_key_in_display_but_not_debug() {
        let error = ConfigV2RetiredKeyError::new(
            "benchmark.runtime",
            "runtime key",
            "recordProcessors".to_owned(),
            "record-processor thread count is selected by the native runtime",
        );

        // Display is intentionally rich for local, trusted CLI use (see the
        // type's doc comment): section, authored spelling, and guidance. The
        // spelling is closed vocabulary (it matched the retired-key table),
        // never arbitrary authored text.
        let display = format!("{error}");
        assert_eq!(
            display,
            "decode Config-v2 authoring at `benchmark.runtime`: Python AIPerf runtime \
             key `recordProcessors` is not supported: record-processor thread count is \
             selected by the native runtime"
        );

        // Debug, in both forms, and source() expose nothing, matching the
        // sibling decode-error contract.
        assert!(!format!("{error:?}").contains("recordProcessors"));
        assert!(!format!("{error:#?}").contains("recordProcessors"));
        assert!(std::error::Error::source(&error).is_none());

        // The diagnostic names the full field path: a recognized retired key
        // is schema-side vocabulary, not a tenant-authored map key.
        let diagnostic = error.diagnostic();
        assert_eq!(diagnostic.path, "benchmark.runtime.recordProcessors");
        assert_eq!(diagnostic.code, DiagnosticCode::Unsupported);
        assert_eq!(
            diagnostic.message.as_deref(),
            Some("record-processor thread count is selected by the native runtime")
        );
    }
}
