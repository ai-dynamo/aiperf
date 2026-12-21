// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pod-template and scheduling configuration carried on an AIPerf workload.
//!
//! These mirror the Python AIPerf `PodTemplateConfig` and
//! `SchedulingConfig`. Kubernetes-native fragments (env, volumes, mounts,
//! tolerations, affinity, ...) are kept as [`serde_json::Value`] because the
//! operator treats them as opaque K8s input; the typed fields are the ones the
//! renderer branches on.

use std::collections::BTreeMap;

use aiperf_core::cpython_compat::repr::value_is_truthy;
use aiperf_core::kubernetes_contracts::lax;
use aiperf_core::kubernetes_contracts::to_camel;
use serde::Deserialize;
use serde_json::{Map, Value};

/// Kueue gang-scheduling configuration.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(default, rename_all = "camelCase")]
pub struct SchedulingConfig {
    /// Kueue `LocalQueue` name for gang-scheduling.
    pub queue_name: Option<String>,
    /// Kueue `WorkloadPriorityClass` name for admission ordering.
    ///
    /// Distinct from `pod_template.priority_class_name`, which is the native
    /// Kubernetes `PriorityClass` used by the default scheduler.
    pub priority_class: Option<String>,
}

/// Kubernetes pod-template configuration in K8s-native formats.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default, rename_all = "camelCase")]
pub struct PodTemplateConfig {
    /// Environment variables in K8s `EnvVar` format.
    pub env: Vec<Value>,
    /// Pod volumes in K8s `Volume` format.
    pub volumes: Vec<Value>,
    /// Volume mounts in K8s `VolumeMount` format.
    pub volume_mounts: Vec<Value>,
    /// Node selector labels.
    pub node_selector: BTreeMap<String, String>,
    /// Pod tolerations for scheduling on tainted nodes.
    pub tolerations: Vec<Value>,
    /// Pod affinity/anti-affinity rules in K8s `Affinity` format.
    pub affinity: Value,
    /// Additional pod annotations.
    pub annotations: BTreeMap<String, String>,
    /// Additional pod labels.
    pub labels: BTreeMap<String, String>,
    /// Image pull secrets in K8s `LocalObjectReference` shape.
    pub image_pull_secrets: Vec<Value>,
    /// Service account name for pods.
    pub service_account_name: Option<String>,
    /// Container `securityContext` overrides, merged into each container spec.
    pub container_security_context: Value,
    /// When true, all containers in the pod share one PID namespace.
    ///
    /// Decodes with the oracle's pydantic-lax bool coercion
    /// (`PodTemplateConfig` runs without
    /// `strict=True`), via the workspace's single lax implementation.
    #[serde(default, deserialize_with = "lax::lax_bool")]
    pub share_process_namespace: bool,
    /// Native K8s `PriorityClass` name for the pod.
    pub priority_class_name: Option<String>,
    /// K8s `RuntimeClass` name (e.g. `nvidia`).
    pub runtime_class_name: Option<String>,
    /// Name of the scheduler to dispatch the pod to.
    pub scheduler_name: Option<String>,
    /// Pod `TopologySpreadConstraints` in K8s format.
    pub topology_spread_constraints: Vec<Value>,
    /// Entries appended to the pod's `/etc/hosts`.
    pub host_aliases: Vec<Value>,
    /// Pod DNS policy.
    pub dns_policy: Option<String>,
    /// Pod DNS config in K8s `PodDNSConfig` format.
    pub dns_config: Value,
    /// Seconds the kubelet waits for the pod to terminate gracefully.
    ///
    /// Decodes with the oracle's pydantic-lax integer coercion, like
    /// [`PodTemplateConfig::share_process_namespace`].
    #[serde(default, deserialize_with = "lax::lax_opt_i64")]
    pub termination_grace_period_seconds: Option<i64>,
    /// Pod-level `securityContext` in K8s `PodSecurityContext` format.
    pub pod_security_context: Value,
    /// Init containers that run to completion before the main containers.
    pub init_containers: Vec<Value>,
    /// Escape hatch: raw `PodSpec` keys merged into the rendered pod spec last.
    pub extra_pod_spec: Value,
}

impl PodTemplateConfig {
    /// Project a pod template from a raw `spec.podTemplate` value.
    ///
    /// Unknown keys are ignored, mirroring
    /// `extract_kubernetes_placement`, which copies
    /// only the fields it models before validating.
    #[must_use]
    pub fn from_value(value: &Value) -> Self {
        serde_json::from_value(value.clone()).unwrap_or_default()
    }
}

/// Insert `value` under `key` when it is truthy, mirroring the Python
/// `if value:` guards in the pod-spec assembly.
pub(crate) fn insert_truthy(target: &mut Map<String, Value>, key: &str, value: &Value) {
    if value_is_truthy(value) {
        target.insert(key.to_owned(), value.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_value_projects_the_modelled_fields() {
        let template = PodTemplateConfig::from_value(&serde_json::json!({
            "env": [{"name": "A", "value": "1"}],
            "nodeSelector": {"gpu": "true"},
            "serviceAccountName": "sa",
            "shareProcessNamespace": true,
            "unknownField": "ignored",
        }));
        assert_eq!(template.env.len(), 1);
        assert_eq!(
            template.node_selector.get("gpu").map(String::as_str),
            Some("true")
        );
        assert_eq!(template.service_account_name.as_deref(), Some("sa"));
        assert!(template.share_process_namespace);
    }
}

/// A placement extraction refusal.
///
/// The message names the offending key, because the refusal reaches the user
/// through the CR condition and the admission webhook's rejection report.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum PlacementError {
    /// The value is not an object.
    #[error("{section} must be an object")]
    NotAnObject {
        /// The section name (`podTemplate` or `scheduling`).
        section: &'static str,
    },
    /// A key the closed model does not define.
    #[error("{section} has an unknown field `{key}`")]
    UnknownField {
        /// The section name.
        section: &'static str,
        /// The offending key, as authored.
        key: String,
    },
    /// A key was given under both its camelCase alias and its snake_case name.
    ///
    /// Python's `extra="forbid"` refuses the leftover alias rather than letting
    /// one spelling win, so this is an ambiguity to report, not to resolve.
    #[error("{section} gives `{key}` twice, under both spellings")]
    DuplicateField {
        /// The section name.
        section: &'static str,
        /// The canonical key that was given twice.
        key: String,
    },
    /// A known key carries a value of the wrong shape.
    ///
    /// Deliberately value-free. serde's own message for a type mismatch echoes
    /// the offending value, and an authored value can carry a credential or an
    /// environment reference, so the refusal names the section and nothing else.
    #[error("{section} has a field of the wrong type")]
    InvalidShape {
        /// The section name.
        section: &'static str,
    },
    /// A known key carries a value outside the domain its field declares.
    ///
    /// The oracle validates these on the model itself, so an authored value
    /// fails the CR closed at admission rather than being rendered into a
    /// manifest the apiserver then rejects. `podTemplate.dnsPolicy` is a
    /// four-member `Literal`, and `podTemplate.terminationGracePeriodSeconds`
    /// is `ge=0`.
    ///
    /// `message` is the oracle's own constraint line, so the user sees the
    /// refusal Python would have given them. pydantic's multi-line envelope and
    /// its `errors.pydantic.dev/<version>/...` URL are deliberately not
    /// reproduced: that URL is pinned to the installed pydantic release and
    /// would rot on every dependency bump.
    #[error("{section}.{field}: {message}")]
    FieldConstraint {
        /// The section name.
        section: &'static str,
        /// The offending field, in its camelCase spelling.
        field: &'static str,
        /// The oracle's constraint text for that field.
        message: &'static str,
    },
}

/// The exact `Literal[...]` domain of `podTemplate.dnsPolicy`.
///
/// Case-sensitive, because pydantic's `Literal` is an exact match: `"none"` is
/// not `"None"` and is refused.
const DNS_POLICIES: [&str; 4] = ["ClusterFirst", "ClusterFirstWithHostNet", "Default", "None"];

/// The oracle's constraint text for an out-of-domain `dnsPolicy`.
const DNS_POLICY_MESSAGE: &str =
    "Input should be 'ClusterFirst', 'ClusterFirstWithHostNet', 'Default' or 'None'";

/// The oracle's constraint text for a negative `terminationGracePeriodSeconds`.
const TERMINATION_GRACE_MESSAGE: &str = "Input should be greater than or equal to 0";

/// Refuse a value outside the domain its field declares.
///
/// Runs on the normalized (camelCase) object, once the key set is known good.
/// The grace-period bound judges the value after the oracle's pydantic-lax
/// coercion (a quoted `"-30"` IS the negative integer the oracle refuses
/// here); a value the oracle would not coerce at all falls through to serde
/// and is refused as [`PlacementError::InvalidShape`], which keeps this
/// refusal value-free like its sibling.
///
/// An absent or `null` field is accepted, matching the oracle's `| None`.
///
/// The emitted text is the oracle's constraint line alone. pydantic's
/// multi-line envelope and its `errors.pydantic.dev/<version>/...` URL are
/// deliberately not reproduced — that URL is pinned to the installed pydantic
/// release and would rot on every dependency bump — matching the terse
/// single-line refusals of `parse_image_pull_policy` and
/// `validate_results_ttl_days`. Do not "complete" this to byte-exactness.
fn validate_field_domains(value: &Value) -> Result<(), PlacementError> {
    let Some(object) = value.as_object() else {
        return Ok(());
    };
    if let Some(dns_policy) = object.get("dnsPolicy").and_then(Value::as_str)
        && !DNS_POLICIES.contains(&dns_policy)
    {
        return Err(PlacementError::FieldConstraint {
            section: "podTemplate",
            field: "dnsPolicy",
            message: DNS_POLICY_MESSAGE,
        });
    }
    if let Some(grace) = object
        .get("terminationGracePeriodSeconds")
        .and_then(lax::i64_value)
        && grace < 0
    {
        return Err(PlacementError::FieldConstraint {
            section: "podTemplate",
            field: "terminationGracePeriodSeconds",
            message: TERMINATION_GRACE_MESSAGE,
        });
    }
    Ok(())
}

/// The exact key set `PodTemplateConfig` defines, in camelCase.
///
/// Python's model sets `extra="forbid"`, so an unknown key is a refusal rather
/// than something to ignore. The list is the model's field set and must move
/// with it.
const POD_TEMPLATE_KEYS: [&str; 23] = [
    "env",
    "volumes",
    "volumeMounts",
    "nodeSelector",
    "tolerations",
    "affinity",
    "annotations",
    "labels",
    "imagePullSecrets",
    "serviceAccountName",
    "containerSecurityContext",
    "shareProcessNamespace",
    "priorityClassName",
    "runtimeClassName",
    "schedulerName",
    "topologySpreadConstraints",
    "hostAliases",
    "dnsPolicy",
    "dnsConfig",
    "terminationGracePeriodSeconds",
    "podSecurityContext",
    "initContainers",
    "extraPodSpec",
];

/// The exact key set `SchedulingConfig` defines, in camelCase.
const SCHEDULING_KEYS: [&str; 2] = ["queueName", "priorityClass"];

impl PodTemplateConfig {
    /// Project a pod template, refusing anything the closed model does not define.
    ///
    /// Python's `PodTemplateConfig` sets `extra="forbid"` and
    /// `populate_by_name=True`: an unknown key is refused, and a field may be
    /// given under either its camelCase alias or its snake_case name. This
    /// reproduces both, which [`Self::from_value`] deliberately does not — that
    /// one is for callers that only render and have already validated.
    ///
    /// The two scalar leaves (`shareProcessNamespace`,
    /// `terminationGracePeriodSeconds`) decode with the oracle's pydantic-lax
    /// coercion through [`lax`], the workspace's single lax implementation, so
    /// an authored `"true"` or `"30"` is accepted exactly as the oracle accepts
    /// it — the same contract the CR wrapper's admission decode applies.
    ///
    /// Field constraints the oracle declares on the model are enforced too, so
    /// an authored value fails the CR closed instead of being rendered into a
    /// manifest the apiserver then rejects: `dnsPolicy`'s `Literal` domain and
    /// `terminationGracePeriodSeconds`'s `ge=0` (see
    /// `validate_field_domains`).
    ///
    /// # Errors
    ///
    /// [`PlacementError::NotAnObject`] when `value` is not an object,
    /// [`PlacementError::UnknownField`] for a key outside the closed set, and
    /// [`PlacementError::FieldConstraint`] for a value outside its field's
    /// declared domain.
    pub fn from_value_strict(value: &Value) -> Result<Self, PlacementError> {
        let normalized = normalize_keys(value, "podTemplate", &POD_TEMPLATE_KEYS)?;
        validate_field_domains(&normalized)?;
        serde_json::from_value(normalized).map_err(|_| PlacementError::InvalidShape {
            section: "podTemplate",
        })
    }
}

impl SchedulingConfig {
    /// Project the scheduling stanza, refusing anything the closed model does
    /// not define. See [`PodTemplateConfig::from_value_strict`].
    ///
    /// # Errors
    ///
    /// [`PlacementError::NotAnObject`] when `value` is not an object, and
    /// [`PlacementError::UnknownField`] for a key outside the closed set.
    pub fn from_value_strict(value: &Value) -> Result<Self, PlacementError> {
        let normalized = normalize_keys(value, "scheduling", &SCHEDULING_KEYS)?;
        serde_json::from_value(normalized).map_err(|_| PlacementError::InvalidShape {
            section: "scheduling",
        })
    }
}

/// Refuse any key outside `known` and return an object whose keys are all in
/// their camelCase spelling.
///
/// Both halves are needed. Python's `alias_generator=to_camel` with
/// `populate_by_name=True` accepts a field under either name, so
/// `node_selector` and `nodeSelector` are the same key — but serde's
/// `rename_all = "camelCase"` knows only the camelCase one, so the snake_case
/// spelling has to be rewritten rather than merely tolerated.
///
/// Only the top level is rewritten: the nested values are opaque Kubernetes
/// fragments whose own keys are the user's, not this model's.
fn normalize_keys(
    value: &Value,
    section: &'static str,
    known: &[&str],
) -> Result<Value, PlacementError> {
    let Some(object) = value.as_object() else {
        return Err(PlacementError::NotAnObject { section });
    };
    let mut normalized = Map::with_capacity(object.len());
    for (key, entry) in object {
        let camel = to_camel(key);
        if !known.contains(&camel.as_str()) {
            return Err(PlacementError::UnknownField {
                section,
                key: key.clone(),
            });
        }
        if normalized.insert(camel.clone(), entry.clone()).is_some() {
            return Err(PlacementError::DuplicateField {
                section,
                key: camel,
            });
        }
    }
    Ok(Value::Object(normalized))
}

#[cfg(test)]
mod strict_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_known_key_set_is_accepted() {
        let value = json!({
            "nodeSelector": {"gpu": "true"},
            "imagePullSecrets": [{"name": "s"}],
            "shareProcessNamespace": true,
            "extraPodSpec": {"hostNetwork": true},
        });
        let template = PodTemplateConfig::from_value_strict(&value).expect("accepted");
        assert_eq!(
            template.node_selector.get("gpu").map(String::as_str),
            Some("true")
        );
        assert!(template.share_process_namespace);
    }

    #[test]
    fn snake_case_aliases_are_accepted_like_python() {
        // Python sets `populate_by_name=True`, so a field may be given under
        // either its camelCase alias or its snake_case name.
        let value = json!({
            "node_selector": {"gpu": "true"},
            "image_pull_secrets": [{"name": "s"}],
            "share_process_namespace": true,
        });
        let template = PodTemplateConfig::from_value_strict(&value).expect("accepted");
        assert_eq!(
            template.node_selector.get("gpu").map(String::as_str),
            Some("true")
        );
        assert_eq!(template.image_pull_secrets.len(), 1);
        assert!(template.share_process_namespace);
    }

    #[test]
    fn an_unknown_key_is_refused_not_ignored() {
        // Python's model is `extra="forbid"`; silently dropping the key would
        // run a benchmark that is not the one that was authored.
        let value = json!({"nodeSelector": {"gpu": "true"}, "notAField": 1});
        let error = PodTemplateConfig::from_value_strict(&value).expect_err("must refuse");
        assert_eq!(
            error.to_string(),
            "podTemplate has an unknown field `notAField`"
        );
    }

    #[test]
    fn an_unknown_snake_case_key_is_refused_too() {
        let value = json!({"not_a_field": 1});
        assert!(matches!(
            PodTemplateConfig::from_value_strict(&value),
            Err(PlacementError::UnknownField { .. })
        ));
    }

    #[test]
    fn a_non_object_is_refused() {
        assert_eq!(
            PodTemplateConfig::from_value_strict(&json!([]))
                .expect_err("must refuse")
                .to_string(),
            "podTemplate must be an object"
        );
        assert_eq!(
            SchedulingConfig::from_value_strict(&json!("x"))
                .expect_err("must refuse")
                .to_string(),
            "scheduling must be an object"
        );
    }

    #[test]
    fn an_out_of_domain_dns_policy_is_refused_with_the_oracles_text() {
        // The oracle declares `Literal["ClusterFirst", "ClusterFirstWithHostNet",
        // "Default", "None"] | None` on the model, so an authored value fails the
        // CR closed at admission instead of reaching the apiserver. The match is
        // exact and case-sensitive: `"none"` is not `"None"`.
        for refused in [
            "Bogus",
            "none",
            "clusterfirst",
            "",
            "ClusterFirstWithHostnet",
        ] {
            let error = PodTemplateConfig::from_value_strict(&json!({"dnsPolicy": refused}))
                .expect_err("must refuse");
            assert_eq!(
                error.to_string(),
                "podTemplate.dnsPolicy: Input should be 'ClusterFirst', \
                 'ClusterFirstWithHostNet', 'Default' or 'None'",
                "{refused:?}"
            );
        }
        for accepted in ["ClusterFirst", "ClusterFirstWithHostNet", "Default", "None"] {
            assert!(
                PodTemplateConfig::from_value_strict(&json!({"dnsPolicy": accepted})).is_ok(),
                "{accepted:?} is in the domain"
            );
        }
        // `| None`: absent and explicit null are both accepted.
        assert!(PodTemplateConfig::from_value_strict(&json!({"dnsPolicy": null})).is_ok());
        assert!(PodTemplateConfig::from_value_strict(&json!({})).is_ok());
    }

    #[test]
    fn a_negative_termination_grace_period_is_refused_with_the_oracles_text() {
        let error = PodTemplateConfig::from_value_strict(&json!({
            "terminationGracePeriodSeconds": -5
        }))
        .expect_err("must refuse");
        assert_eq!(
            error.to_string(),
            "podTemplate.terminationGracePeriodSeconds: Input should be greater than or equal to 0"
        );
        // The bound is inclusive, and `| None` accepts absent and explicit null.
        assert!(
            PodTemplateConfig::from_value_strict(&json!({"terminationGracePeriodSeconds": 0}))
                .is_ok()
        );
        assert!(
            PodTemplateConfig::from_value_strict(&json!({"terminationGracePeriodSeconds": 45}))
                .is_ok()
        );
        assert!(
            PodTemplateConfig::from_value_strict(&json!({"terminationGracePeriodSeconds": null}))
                .is_ok()
        );
    }

    #[test]
    fn scalar_leaves_decode_with_the_oracles_lax_coercion() {
        // The oracle's `PodTemplateConfig` runs pydantic in lax mode (measured
        // against the pinned oracle, pydantic 2.13.4): quoted scalars,
        // integral floats, and 0/1 integers all coerce.
        let template = PodTemplateConfig::from_value_strict(&json!({
            "shareProcessNamespace": "true",
            "terminationGracePeriodSeconds": "30",
        }))
        .expect("the oracle's lax spellings are accepted");
        assert!(template.share_process_namespace);
        assert_eq!(template.termination_grace_period_seconds, Some(30));
        for accepted in [
            json!({"shareProcessNamespace": "t"}),
            json!({"shareProcessNamespace": 1}),
            json!({"shareProcessNamespace": "OFF"}),
            json!({"terminationGracePeriodSeconds": "30.0"}),
            json!({"terminationGracePeriodSeconds": 30.0}),
            json!({"terminationGracePeriodSeconds": "1_0"}),
        ] {
            assert!(
                PodTemplateConfig::from_value_strict(&accepted).is_ok(),
                "{accepted} must be accepted like the oracle"
            );
        }
    }

    #[test]
    fn scalar_leaves_reject_what_the_oracle_rejects() {
        // pydantic's bool strings are never whitespace-trimmed, and a bool
        // rejects a null exactly like the oracle's non-optional field.
        for refused in [
            json!({"shareProcessNamespace": " true"}),
            json!({"shareProcessNamespace": "tru"}),
            json!({"shareProcessNamespace": null}),
            json!({"shareProcessNamespace": 2}),
            json!({"terminationGracePeriodSeconds": "30.5"}),
        ] {
            assert!(
                PodTemplateConfig::from_value_strict(&refused).is_err(),
                "{refused} must be refused like the oracle"
            );
        }
        // A quoted negative coerces first, then fails the `ge=0` domain with
        // the oracle's own constraint text — never silently accepted.
        let error = PodTemplateConfig::from_value_strict(&json!({
            "terminationGracePeriodSeconds": "-30"
        }))
        .expect_err("a coerced negative fails the domain");
        assert_eq!(
            error.to_string(),
            "podTemplate.terminationGracePeriodSeconds: Input should be greater than or equal to 0"
        );
    }

    #[test]
    fn a_wrong_typed_constrained_field_stays_value_free() {
        // A non-string `dnsPolicy` and a fractional grace period are refused by
        // serde as `InvalidShape`, which must not echo the authored value.
        let secret = "sk-live-do-not-echo-0123456789";
        for value in [
            json!({"dnsPolicy": 5}),
            json!({"dnsPolicy": [secret]}),
            json!({"terminationGracePeriodSeconds": 5.5}),
            json!({"terminationGracePeriodSeconds": secret}),
        ] {
            let message = PodTemplateConfig::from_value_strict(&value)
                .expect_err("must refuse")
                .to_string();
            assert_eq!(message, "podTemplate has a field of the wrong type");
            assert!(!message.contains(secret));
        }
    }

    #[test]
    fn scheduling_accepts_both_spellings_and_refuses_others() {
        assert_eq!(
            SchedulingConfig::from_value_strict(&json!({"queueName": "lq"}))
                .expect("accepted")
                .queue_name
                .as_deref(),
            Some("lq")
        );
        assert_eq!(
            SchedulingConfig::from_value_strict(&json!({"queue_name": "lq"}))
                .expect("accepted")
                .queue_name
                .as_deref(),
            Some("lq")
        );
        assert_eq!(
            SchedulingConfig::from_value_strict(&json!({"priority_class": "pc"}))
                .expect("accepted")
                .priority_class
                .as_deref(),
            Some("pc")
        );
        assert!(SchedulingConfig::from_value_strict(&json!({"queue": "lq"})).is_err());
    }

    #[test]
    fn the_lenient_projection_still_ignores_unknown_keys() {
        // `from_value` is for callers that only render; it must not start
        // refusing, or every existing golden would change behaviour.
        let value = json!({"nodeSelector": {"gpu": "true"}, "notAField": 1});
        let template = PodTemplateConfig::from_value(&value);
        assert_eq!(
            template.node_selector.get("gpu").map(String::as_str),
            Some("true")
        );
    }

    #[test]
    fn an_image_pull_policy_is_case_insensitive_and_canonicalized() {
        assert_eq!(
            parse_image_pull_policy("Always").expect("always"),
            ImagePullPolicy::Always
        );
        assert_eq!(
            parse_image_pull_policy("always").expect("always"),
            ImagePullPolicy::Always
        );
        assert_eq!(
            parse_image_pull_policy("ALWAYS").expect("always"),
            ImagePullPolicy::Always
        );
        assert_eq!(
            parse_image_pull_policy("ifnotpresent").expect("ifnotpresent"),
            ImagePullPolicy::IfNotPresent
        );
        // The manifest carries the canonical spelling, not what was authored.
        assert_eq!(ImagePullPolicy::Always.as_str(), "Always");
        assert_eq!(ImagePullPolicy::IfNotPresent.as_str(), "IfNotPresent");
        assert!(parse_image_pull_policy("Sometimes").is_err());
        assert!(parse_image_pull_policy("").is_err());
    }

    #[test]
    fn results_ttl_days_is_range_checked() {
        assert_eq!(validate_results_ttl_days(1).expect("in range"), 1);
        assert_eq!(validate_results_ttl_days(365).expect("in range"), 365);
        assert!(validate_results_ttl_days(0).is_err());
        assert!(validate_results_ttl_days(366).is_err());
        assert!(validate_results_ttl_days(-1).is_err());
        assert_eq!(
            validate_results_ttl_days(0)
                .expect_err("must refuse")
                .to_string(),
            "resultsTtlDays has an unknown field `0`"
        );
    }

    #[test]
    fn a_key_given_under_both_spellings_is_ambiguous_and_refused() {
        // Python's `extra="forbid"` refuses the leftover alias rather than
        // letting one spelling win, so this must not silently pick one.
        let value = json!({"nodeSelector": {"a": "1"}, "node_selector": {"b": "2"}});
        let error = PodTemplateConfig::from_value_strict(&value).expect_err("must refuse");
        assert_eq!(
            error.to_string(),
            "podTemplate gives `nodeSelector` twice, under both spellings"
        );
    }

    #[test]
    fn a_wrong_typed_field_is_refused_without_echoing_the_value() {
        // serde's own message for a type mismatch echoes the offending value,
        // and an authored value can carry a credential or an env reference.
        let secret = "sk-live-do-not-echo-0123456789";
        let value = json!({"nodeSelector": {"gpu": secret}, "shareProcessNamespace": secret});
        let error = PodTemplateConfig::from_value_strict(&value).expect_err("must refuse");
        let message = error.to_string();
        assert_eq!(message, "podTemplate has a field of the wrong type");
        assert!(
            !message.contains(secret),
            "the refusal must not echo an authored value: {message}"
        );
    }
}

/// Kubernetes image pull policies.
///
/// Mirrors the oracle's `ImagePullPolicy`, a
/// `CaseInsensitiveStrEnum`: the accepted spellings are case-insensitive, and
/// the value the manifest carries is the canonical one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ImagePullPolicy {
    /// Query the registry for a digest on every launch.
    Always,
    /// Never fetch; fail if the image is not already present.
    Never,
    /// Pull only when the image is not already present locally.
    IfNotPresent,
}

impl ImagePullPolicy {
    /// The canonical spelling the manifest carries.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Always => "Always",
            Self::Never => "Never",
            Self::IfNotPresent => "IfNotPresent",
        }
    }

    /// Parse case-insensitively, as `CaseInsensitiveStrEnum` does.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().as_str() {
            "always" => Some(Self::Always),
            "never" => Some(Self::Never),
            "ifnotpresent" => Some(Self::IfNotPresent),
            _ => None,
        }
    }
}

/// The inclusive range `resultsTtlDays` accepts.
pub const RESULTS_TTL_DAYS_RANGE: std::ops::RangeInclusive<i64> = 1..=365;

/// Validate and canonicalize an authored image pull policy.
///
/// # Errors
///
/// [`PlacementError::UnknownField`] naming the section, since the refusal has
/// to reach the user through the CR condition.
pub fn parse_image_pull_policy(value: &str) -> Result<ImagePullPolicy, PlacementError> {
    ImagePullPolicy::parse(value).ok_or_else(|| PlacementError::UnknownField {
        section: "imagePullPolicy",
        key: value.to_owned(),
    })
}

/// Validate an authored `resultsTtlDays`.
///
/// # Errors
///
/// [`PlacementError::UnknownField`] naming the section when the value is
/// outside [`RESULTS_TTL_DAYS_RANGE`].
pub fn validate_results_ttl_days(value: i64) -> Result<i64, PlacementError> {
    if RESULTS_TTL_DAYS_RANGE.contains(&value) {
        Ok(value)
    } else {
        Err(PlacementError::UnknownField {
            section: "resultsTtlDays",
            key: value.to_string(),
        })
    }
}
