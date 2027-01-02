// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The manifest-affecting subset of the operator's `AIPERF_K8S_*` settings.
//!
//! These are the settings that change a rendered manifest: container
//! resources, health-probe timing, ports, JobSet-level tuning, and the
//! results-sidecar log level. They mirror `aiperf.kubernetes.environment`
//! exactly, including each group's own environment prefix — a group's
//! variables are read independently of the root prefix.
//!
//! [`ManifestEnvironment::from_map`] takes an explicit environment map so the
//! whole matrix is testable without mutating process state, matching the
//! sibling `config` module's discipline.
//!
//! Recorded divergences from the Python oracle's Kubernetes environment
//! settings:
//!
//! - The oracle's pydantic settings raise `ValidationError` at import on an
//!   unparseable, out-of-range, or non-`Literal` value, so the Python operator
//!   refuses to start. This module keeps the field default for such a value
//!   (the [`ManifestEnvironment::from_map`] policy): the operator still
//!   starts, and every rendered manifest is in range. Fail-closed startup
//!   parity for the operator-process settings lives in the sibling
//!   `config` module, whose `from_env` returns a `Result`.
//! - The oracle's root Kubernetes settings read a working-directory `.env`
//!   file; its nested groups (resources, health, ports, and JobSet) read only
//!   the process environment, as this module does. The divergence here is
//!   limited to root fields such as `SHARE_PROCESS_NAMESPACE` and
//!   `RESULTS_SIDECAR_LOG_LEVEL`: the native container does not implicitly
//!   read a working-directory configuration file.
//! - OS values that cannot be represented as Unicode keep that field's
//!   default, like other malformed manifest tuning values, without panicking
//!   or changing unrelated valid overrides.

use std::collections::BTreeMap;

use aiperf_core::kubernetes_contracts::vocabulary::ports::{
    API_SERVICE_PORT_ENV, DEFAULT_API_SERVICE_PORT,
};
use serde_json::{Map, Value, json};

fn unicode_environment(
    entries: impl IntoIterator<Item = (std::ffi::OsString, std::ffi::OsString)>,
) -> BTreeMap<String, String> {
    entries
        .into_iter()
        .filter_map(|(name, value)| Some((name.into_string().ok()?, value.into_string().ok()?)))
        .collect()
}

/// A container's CPU and memory request (and, in guaranteed mode, limit).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResourceSettings {
    /// CPU quantity, e.g. `75m`.
    pub cpu: String,
    /// Memory quantity, e.g. `192Mi`.
    pub memory: String,
}

impl ResourceSettings {
    /// Render the Kubernetes `resources` block for this setting.
    ///
    /// `burstable` emits requests only (no limits) so a container can burst
    /// beyond its reservation without being OOM-killed; otherwise requests and
    /// limits are equal, giving Guaranteed QoS.
    #[must_use]
    pub fn to_k8s_resources(&self, burstable: bool) -> Value {
        let mut requests = Map::new();
        requests.insert("cpu".to_owned(), Value::String(self.cpu.clone()));
        requests.insert("memory".to_owned(), Value::String(self.memory.clone()));
        let mut resources = Map::new();
        resources.insert("requests".to_owned(), Value::Object(requests));
        if !burstable {
            let mut limits = Map::new();
            limits.insert("cpu".to_owned(), Value::String(self.cpu.clone()));
            limits.insert("memory".to_owned(), Value::String(self.memory.clone()));
            resources.insert("limits".to_owned(), Value::Object(limits));
        }
        Value::Object(resources)
    }
}

/// Health-probe timing shared by every container, from `AIPERF_K8S_HEALTH_*`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HealthSettings {
    /// Seconds before the first probe.
    pub initial_delay_seconds: i64,
    /// Seconds between probe checks.
    pub period_seconds: i64,
    /// Seconds before a probe times out.
    pub timeout_seconds: i64,
    /// Consecutive failures before the container is restarted/marked unready.
    pub failure_threshold: i64,
    /// Consecutive successes before the container is marked healthy.
    pub success_threshold: i64,
    /// Seconds between startup-probe checks.
    pub startup_period_seconds: i64,
    /// Consecutive startup-probe failures before the pod is killed.
    pub startup_failure_threshold: i64,
    /// Seconds a remote dataset download may delay workload startup.
    pub dataset_download_startup_budget_seconds: i64,
}

impl Default for HealthSettings {
    fn default() -> Self {
        Self {
            initial_delay_seconds: 5,
            period_seconds: 10,
            timeout_seconds: 5,
            failure_threshold: 10,
            success_threshold: 1,
            startup_period_seconds: 5,
            startup_failure_threshold: 30,
            dataset_download_startup_budget_seconds: 3600,
        }
    }
}

/// Ports exposed by the native controller and the results sidecar.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PortSettings {
    /// Native controller API port.
    pub api_service: i64,
    /// Results-sidecar port.
    pub results_sidecar: i64,
}

impl Default for PortSettings {
    fn default() -> Self {
        Self {
            api_service: i64::from(DEFAULT_API_SERVICE_PORT),
            results_sidecar: i64::from(
                aiperf_core::kubernetes_contracts::vocabulary::ports::DEFAULT_RESULTS_SIDECAR_PORT,
            ),
        }
    }
}

/// JobSet-level tuning, from `AIPERF_K8S_JOBSET_*`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JobSetSettings {
    /// Seconds to keep a finished JobSet; `None` disables the TTL.
    pub ttl_seconds_after_finished: Option<i64>,
    /// Controller Job backoff limit.
    pub controller_backoff_limit: i64,
    /// Worker Job backoff limit.
    pub worker_backoff_limit: i64,
    /// Path the run-config ConfigMap is mounted at.
    pub config_mount_path: String,
    /// Operator-wide default Kueue LocalQueue name; empty disables it.
    pub kueue_default_queue_name: String,
    /// Operator-wide default Kueue WorkloadPriorityClass; empty disables it.
    pub kueue_default_priority_class: String,
}

impl Default for JobSetSettings {
    fn default() -> Self {
        Self {
            ttl_seconds_after_finished: Some(300),
            controller_backoff_limit: 0,
            worker_backoff_limit: 20,
            config_mount_path: "/etc/aiperf".to_owned(),
            kueue_default_queue_name: String::new(),
            kueue_default_priority_class: String::new(),
        }
    }
}

/// The manifest-affecting operator settings, resolved from the environment.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ManifestEnvironment {
    /// Native controller container resources.
    pub system_controller: ResourceSettings,
    /// Sweep-controller container resources.
    pub sweep_controller: ResourceSettings,
    /// Results-sidecar container resources.
    pub results_sidecar: ResourceSettings,
    /// Native worker-group container resources.
    pub worker_pod: ResourceSettings,
    /// Health-probe timing.
    pub health: HealthSettings,
    /// Controller and sidecar ports.
    pub ports: PortSettings,
    /// JobSet-level tuning.
    pub jobset: JobSetSettings,
    /// Results-sidecar log level, retaining the accepted level spellings.
    pub results_sidecar_log_level: String,
    /// Whether JobSet pods share a single PID namespace.
    pub share_process_namespace: bool,
}

impl Default for ManifestEnvironment {
    fn default() -> Self {
        Self {
            system_controller: ResourceSettings {
                cpu: "75m".to_owned(),
                memory: "192Mi".to_owned(),
            },
            sweep_controller: ResourceSettings {
                cpu: "75m".to_owned(),
                memory: "512Mi".to_owned(),
            },
            results_sidecar: ResourceSettings {
                cpu: "25m".to_owned(),
                memory: "192Mi".to_owned(),
            },
            worker_pod: ResourceSettings {
                cpu: "3350m".to_owned(),
                memory: "6Gi".to_owned(),
            },
            health: HealthSettings::default(),
            ports: PortSettings::default(),
            jobset: JobSetSettings::default(),
            results_sidecar_log_level: "info".to_owned(),
            share_process_namespace: false,
        }
    }
}

impl ManifestEnvironment {
    /// Read the settings from this process's environment.
    #[must_use]
    pub fn from_env() -> Self {
        let env = unicode_environment(std::env::vars_os());
        Self::from_map(&env)
    }

    /// Read the settings from an explicit environment map.
    ///
    /// A variable that is absent keeps its default. A present but
    /// unparseable, out-of-range, or out-of-domain value also keeps the
    /// default: a malformed tuning value must not stop the operator from
    /// rendering a manifest, the rendered manifest must stay within the
    /// apiserver-valid range, and the value is never echoed. The Python
    /// oracle instead refuses to start on such a value; see the module-level
    /// divergence note.
    #[must_use]
    pub fn from_map(env: &BTreeMap<String, String>) -> Self {
        let defaults = Self::default();
        Self {
            system_controller: resources(
                env,
                "AIPERF_K8S_SYSTEM_CONTROLLER_",
                &defaults.system_controller,
            ),
            sweep_controller: resources(
                env,
                "AIPERF_K8S_SWEEP_CONTROLLER_",
                &defaults.sweep_controller,
            ),
            results_sidecar: resources(
                env,
                "AIPERF_K8S_RESULTS_SIDECAR_",
                &defaults.results_sidecar,
            ),
            worker_pod: resources(env, "AIPERF_K8S_WORKER_POD_", &defaults.worker_pod),
            // The bounds mirror the `ge`/`le` constraints of the Python
            // fields in the oracle's Kubernetes environment settings.
            health: HealthSettings {
                initial_delay_seconds: bounded_int(
                    env,
                    "AIPERF_K8S_HEALTH_INITIAL_DELAY_SECONDS",
                    defaults.health.initial_delay_seconds,
                    0,
                    300,
                ),
                period_seconds: bounded_int(
                    env,
                    "AIPERF_K8S_HEALTH_PERIOD_SECONDS",
                    defaults.health.period_seconds,
                    1,
                    300,
                ),
                timeout_seconds: bounded_int(
                    env,
                    "AIPERF_K8S_HEALTH_TIMEOUT_SECONDS",
                    defaults.health.timeout_seconds,
                    1,
                    60,
                ),
                failure_threshold: bounded_int(
                    env,
                    "AIPERF_K8S_HEALTH_FAILURE_THRESHOLD",
                    defaults.health.failure_threshold,
                    1,
                    20,
                ),
                success_threshold: bounded_int(
                    env,
                    "AIPERF_K8S_HEALTH_SUCCESS_THRESHOLD",
                    defaults.health.success_threshold,
                    1,
                    10,
                ),
                startup_period_seconds: bounded_int(
                    env,
                    "AIPERF_K8S_HEALTH_STARTUP_PERIOD_SECONDS",
                    defaults.health.startup_period_seconds,
                    1,
                    30,
                ),
                startup_failure_threshold: bounded_int(
                    env,
                    "AIPERF_K8S_HEALTH_STARTUP_FAILURE_THRESHOLD",
                    defaults.health.startup_failure_threshold,
                    1,
                    120,
                ),
                dataset_download_startup_budget_seconds: bounded_int(
                    env,
                    "AIPERF_K8S_HEALTH_DATASET_DOWNLOAD_STARTUP_BUDGET_SECONDS",
                    defaults.health.dataset_download_startup_budget_seconds,
                    60,
                    86400,
                ),
            },
            ports: PortSettings {
                api_service: bounded_int(
                    env,
                    API_SERVICE_PORT_ENV,
                    defaults.ports.api_service,
                    1,
                    65535,
                ),
                results_sidecar: bounded_int(
                    env,
                    "AIPERF_K8S_PORT_RESULTS_SIDECAR",
                    defaults.ports.results_sidecar,
                    1,
                    65535,
                ),
            },
            jobset: JobSetSettings {
                ttl_seconds_after_finished: optional_non_negative_int(
                    env,
                    "AIPERF_K8S_JOBSET_TTL_SECONDS_AFTER_FINISHED",
                    defaults.jobset.ttl_seconds_after_finished,
                ),
                controller_backoff_limit: bounded_int(
                    env,
                    "AIPERF_K8S_JOBSET_CONTROLLER_BACKOFF_LIMIT",
                    defaults.jobset.controller_backoff_limit,
                    0,
                    10,
                ),
                worker_backoff_limit: bounded_int(
                    env,
                    "AIPERF_K8S_JOBSET_WORKER_BACKOFF_LIMIT",
                    defaults.jobset.worker_backoff_limit,
                    0,
                    20,
                ),
                config_mount_path: string(
                    env,
                    "AIPERF_K8S_JOBSET_CONFIG_MOUNT_PATH",
                    &defaults.jobset.config_mount_path,
                ),
                kueue_default_queue_name: string(
                    env,
                    "AIPERF_K8S_JOBSET_KUEUE_DEFAULT_QUEUE_NAME",
                    &defaults.jobset.kueue_default_queue_name,
                ),
                kueue_default_priority_class: string(
                    env,
                    "AIPERF_K8S_JOBSET_KUEUE_DEFAULT_PRIORITY_CLASS",
                    &defaults.jobset.kueue_default_priority_class,
                ),
            },
            results_sidecar_log_level: log_level(
                env,
                "AIPERF_K8S_RESULTS_SIDECAR_LOG_LEVEL",
                &defaults.results_sidecar_log_level,
            ),
            share_process_namespace: boolean(
                env,
                "AIPERF_K8S_SHARE_PROCESS_NAMESPACE",
                defaults.share_process_namespace,
            ),
        }
    }
}

fn string(env: &BTreeMap<String, String>, name: &str, default: &str) -> String {
    env.get(name).cloned().unwrap_or_else(|| default.to_owned())
}

/// Parse one bounded integer setting, keeping the default when the value is
/// absent, unparseable, or outside `min..=max`.
///
/// The grammar is pydantic's `int` coercion (the shared
/// [`aiperf_core::env::parse_python_int`]); the bounds mirror the
/// `ge`/`le` constraints of the Python fields. The oracle raises
/// `ValidationError` at import on a range violation, so the Python operator
/// never starts; this module keeps the default so the operator still renders
/// a manifest whose values are always in range (a `containerPort: 0` would
/// make the apiserver reject every JobSet).
fn bounded_int(
    env: &BTreeMap<String, String>,
    name: &str,
    default: i64,
    min: i64,
    max: i64,
) -> i64 {
    env.get(name)
        .and_then(|text| aiperf_core::env::parse_python_int(text))
        .filter(|value| (min..=max).contains(value))
        .unwrap_or(default)
}

fn optional_non_negative_int(
    env: &BTreeMap<String, String>,
    name: &str,
    default: Option<i64>,
) -> Option<i64> {
    match env.get(name) {
        None => default,
        Some(text) => aiperf_core::env::parse_python_int(text)
            .filter(|value| *value >= 0)
            .or(default),
    }
}

/// Pydantic's twelve case-insensitive boolean spellings, without trimming —
/// pydantic refuses `" true"`. The grammar is the shared
/// `aiperf_core::env::parse_python_bool`; where the oracle refuses an
/// unrecognized spelling at startup, this module's malformed-value policy
/// keeps the default.
fn boolean(env: &BTreeMap<String, String>, name: &str, default: bool) -> bool {
    env.get(name)
        .and_then(|text| aiperf_core::env::python_bool_spelling(text))
        .unwrap_or(default)
}

/// The exact accepted `RESULTS_SIDECAR_LOG_LEVEL` domain: case-sensitive, no
/// trimming.
const RESULTS_SIDECAR_LOG_LEVELS: &[&str] =
    &["critical", "error", "warning", "info", "debug", "trace"];

/// Parse the results-sidecar log level, keeping the default when the value
/// is absent or outside the `Literal` domain. The oracle refuses to start on
/// an out-of-domain value; this module keeps the default so the sidecar env
/// never carries a level outside the accepted sidecar domain.
fn log_level(env: &BTreeMap<String, String>, name: &str, default: &str) -> String {
    match env.get(name) {
        Some(text) if RESULTS_SIDECAR_LOG_LEVELS.contains(&text.as_str()) => text.clone(),
        _ => default.to_owned(),
    }
}

fn resources(
    env: &BTreeMap<String, String>,
    prefix: &str,
    default: &ResourceSettings,
) -> ResourceSettings {
    ResourceSettings {
        cpu: string(env, &format!("{prefix}CPU"), &default.cpu),
        memory: string(env, &format!("{prefix}MEMORY"), &default.memory),
    }
}

/// The pod-level security context applied to every replicated job.
///
/// Public because the AIPerfSweep controller-pod builder renders its own pod
/// spec and must apply the identical baseline, so the two paths cannot diverge.
#[must_use]
pub fn pod_security_context() -> Value {
    json!({
        "runAsNonRoot": true,
        "runAsUser": 1000,
        "runAsGroup": 1000,
        "fsGroup": 1000,
        "seccompProfile": {"type": "RuntimeDefault"},
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn parity_non_unicode_manifest_environment_keeps_field_defaults() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;
        let invalid = OsString::from_vec(vec![0xff]);
        let map = unicode_environment([
            (invalid.clone(), "ignored".into()),
            ("UNRELATED".into(), invalid.clone()),
            ("AIPERF_K8S_PORT_API_SERVICE".into(), invalid),
            ("AIPERF_K8S_PORT_RESULTS_SIDECAR".into(), "8080.0".into()),
        ]);
        let settings = ManifestEnvironment::from_map(&map);
        assert_eq!(settings.ports.api_service, 9090);
        assert_eq!(settings.ports.results_sidecar, 8080);
    }

    #[test]
    fn defaults_match_the_python_settings() {
        let env = ManifestEnvironment::default();
        assert_eq!(env.system_controller.cpu, "75m");
        assert_eq!(env.system_controller.memory, "192Mi");
        assert_eq!(env.sweep_controller.memory, "512Mi");
        assert_eq!(env.results_sidecar.cpu, "25m");
        assert_eq!(env.worker_pod.cpu, "3350m");
        assert_eq!(env.worker_pod.memory, "6Gi");
        assert_eq!(env.health.startup_failure_threshold, 30);
        assert_eq!(env.health.dataset_download_startup_budget_seconds, 3600);
        assert_eq!(env.health.success_threshold, 1);
        assert_eq!(env.ports.api_service, 9090);
        assert_eq!(
            env.ports.results_sidecar,
            i64::from(
                aiperf_core::kubernetes_contracts::vocabulary::ports::DEFAULT_RESULTS_SIDECAR_PORT
            )
        );
        assert_eq!(env.jobset.ttl_seconds_after_finished, Some(300));
        assert_eq!(env.jobset.controller_backoff_limit, 0);
        assert_eq!(env.jobset.worker_backoff_limit, 20);
        assert_eq!(env.jobset.config_mount_path, "/etc/aiperf");
        assert_eq!(env.results_sidecar_log_level, "info");
        assert!(!env.share_process_namespace);
    }

    #[test]
    fn burstable_emits_requests_only_and_guaranteed_emits_both() {
        let settings = ResourceSettings {
            cpu: "500m".to_owned(),
            memory: "1Gi".to_owned(),
        };
        assert_eq!(
            settings.to_k8s_resources(true),
            json!({"requests": {"cpu": "500m", "memory": "1Gi"}})
        );
        assert_eq!(
            settings.to_k8s_resources(false),
            json!({
                "requests": {"cpu": "500m", "memory": "1Gi"},
                "limits": {"cpu": "500m", "memory": "1Gi"},
            })
        );
    }

    #[test]
    fn from_map_overrides_and_falls_back_on_malformed_values() {
        let mut env = BTreeMap::new();
        env.insert("AIPERF_K8S_WORKER_POD_CPU".to_owned(), "8".to_owned());
        env.insert(
            "AIPERF_K8S_PORT_API_SERVICE".to_owned(),
            "not-a-port".to_owned(),
        );
        env.insert(
            "AIPERF_K8S_SHARE_PROCESS_NAMESPACE".to_owned(),
            "true".to_owned(),
        );
        env.insert(
            "AIPERF_K8S_JOBSET_TTL_SECONDS_AFTER_FINISHED".to_owned(),
            "-1".to_owned(),
        );
        let resolved = ManifestEnvironment::from_map(&env);
        assert_eq!(resolved.worker_pod.cpu, "8");
        assert_eq!(resolved.worker_pod.memory, "6Gi");
        // A malformed port keeps the default rather than failing the render.
        assert_eq!(resolved.ports.api_service, 9090);
        assert!(resolved.share_process_namespace);
        // A negative TTL is rejected, keeping the default.
        assert_eq!(resolved.jobset.ttl_seconds_after_finished, Some(300));
    }

    #[test]
    fn boolean_parser_uses_pydantic_spellings_and_keeps_default_on_malformed() {
        let env_with = |value: &str| {
            let mut env = BTreeMap::new();
            env.insert("X".to_owned(), value.to_owned());
            env
        };
        // Pydantic's twelve case-insensitive spellings, verified against
        // pydantic-settings 2.15: t/y/T/Y are truthy, f/n are falsy.
        for truthy in ["1", "true", "t", "yes", "y", "on", "TRUE", "tRuE", "T", "Y"] {
            assert!(boolean(&env_with(truthy), "X", false), "{truthy:?}");
        }
        for falsy in ["0", "false", "f", "no", "n", "off", "FALSE"] {
            assert!(!boolean(&env_with(falsy), "X", true), "{falsy:?}");
        }
        // Pydantic refuses these at startup (bool_parsing); this module's
        // malformed-value policy keeps the default instead.
        for malformed in ["maybe", " true ", "", "2", "-1"] {
            assert!(
                boolean(&env_with(malformed), "X", true),
                "{malformed:?} keeps a true default"
            );
            assert!(
                !boolean(&env_with(malformed), "X", false),
                "{malformed:?} keeps a false default"
            );
        }
    }

    #[test]
    fn share_process_namespace_honors_short_pydantic_spellings() {
        let resolved = |value: &str| {
            let mut env = BTreeMap::new();
            env.insert(
                "AIPERF_K8S_SHARE_PROCESS_NAMESPACE".to_owned(),
                value.to_owned(),
            );
            ManifestEnvironment::from_map(&env).share_process_namespace
        };
        for truthy in ["t", "y", "T", "Y"] {
            assert!(resolved(truthy), "{truthy:?} must enable the feature");
        }
    }

    #[test]
    fn int_values_follow_the_pydantic_grammar() {
        let port = |value: &str| {
            let mut env = BTreeMap::new();
            env.insert("AIPERF_K8S_PORT_API_SERVICE".to_owned(), value.to_owned());
            ManifestEnvironment::from_map(&env).ports.api_service
        };
        // Spellings pydantic-settings accepts for an `int` field, verified
        // against pydantic-settings 2.15.
        assert_eq!(port(" 8080 "), 8080);
        assert_eq!(port("+8080"), 8080);
        assert_eq!(port("8_080"), 8080);
        assert_eq!(port("8080.0"), 8080);
        assert_eq!(port("9000.000"), 9000);
        assert_eq!(port("9_0.0"), 90);
        assert_eq!(port("08"), 8);
        assert_eq!(port("1_000.0"), 1000);
        // Spellings pydantic refuses keep the default under this module's
        // policy rather than failing the render.
        for malformed in [
            "0x10", "1e3", "8.5", "abc", "", "9__0", "_90", "90_", "8_0.0_0", "+ 80",
        ] {
            assert_eq!(port(malformed), 9090, "{malformed:?} keeps the default");
        }
    }

    #[test]
    fn ttl_seconds_uses_the_pydantic_grammar_and_stays_non_negative() {
        let ttl = |value: &str| {
            let mut env = BTreeMap::new();
            env.insert(
                "AIPERF_K8S_JOBSET_TTL_SECONDS_AFTER_FINISHED".to_owned(),
                value.to_owned(),
            );
            ManifestEnvironment::from_map(&env)
                .jobset
                .ttl_seconds_after_finished
        };
        assert_eq!(ttl(" 42 "), Some(42));
        assert_eq!(ttl("4_2"), Some(42));
        assert_eq!(ttl("42.0"), Some(42));
        assert_eq!(ttl("0"), Some(0));
        // Pydantic raises on a negative TTL (ge=0) and on `none`; the default
        // is kept here.
        assert_eq!(ttl("-1"), Some(300));
        assert_eq!(ttl("none"), Some(300));
    }

    #[test]
    fn out_of_range_values_keep_the_default() {
        let resolved = |pairs: &[(&str, &str)]| {
            let env: BTreeMap<String, String> = pairs
                .iter()
                .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
                .collect();
            ManifestEnvironment::from_map(&env)
        };
        // Each Python field carries ge/le bounds and a violation refuses
        // operator startup; this module keeps the default so the rendered
        // manifest stays within the apiserver-valid range. Bounds are from
        // the oracle's Kubernetes environment settings.
        assert_eq!(
            resolved(&[("AIPERF_K8S_PORT_RESULTS_SIDECAR", "0")])
                .ports
                .results_sidecar,
            9091
        );
        assert_eq!(
            resolved(&[("AIPERF_K8S_PORT_API_SERVICE", "65536")])
                .ports
                .api_service,
            9090
        );
        assert_eq!(
            resolved(&[("AIPERF_K8S_JOBSET_CONTROLLER_BACKOFF_LIMIT", "99")])
                .jobset
                .controller_backoff_limit,
            0
        );
        assert_eq!(
            resolved(&[("AIPERF_K8S_JOBSET_WORKER_BACKOFF_LIMIT", "21")])
                .jobset
                .worker_backoff_limit,
            20
        );
        assert_eq!(
            resolved(&[("AIPERF_K8S_JOBSET_WORKER_BACKOFF_LIMIT", "-1")])
                .jobset
                .worker_backoff_limit,
            20
        );
        assert_eq!(
            resolved(&[("AIPERF_K8S_HEALTH_PERIOD_SECONDS", "0")])
                .health
                .period_seconds,
            10
        );
        assert_eq!(
            resolved(&[("AIPERF_K8S_HEALTH_TIMEOUT_SECONDS", "61")])
                .health
                .timeout_seconds,
            5
        );
        assert_eq!(
            resolved(&[("AIPERF_K8S_HEALTH_STARTUP_FAILURE_THRESHOLD", "121")])
                .health
                .startup_failure_threshold,
            30
        );
        assert_eq!(
            resolved(&[(
                "AIPERF_K8S_HEALTH_DATASET_DOWNLOAD_STARTUP_BUDGET_SECONDS",
                "59"
            )])
            .health
            .dataset_download_startup_budget_seconds,
            3600
        );
        assert_eq!(
            resolved(&[(
                "AIPERF_K8S_HEALTH_DATASET_DOWNLOAD_STARTUP_BUDGET_SECONDS",
                "7200"
            )])
            .health
            .dataset_download_startup_budget_seconds,
            7200
        );
        assert_eq!(
            resolved(&[("AIPERF_K8S_HEALTH_INITIAL_DELAY_SECONDS", "-1")])
                .health
                .initial_delay_seconds,
            5
        );
        // In-range edges are honored.
        assert_eq!(
            resolved(&[("AIPERF_K8S_PORT_API_SERVICE", "1")])
                .ports
                .api_service,
            1
        );
        assert_eq!(
            resolved(&[("AIPERF_K8S_PORT_API_SERVICE", "65535")])
                .ports
                .api_service,
            65535
        );
        assert_eq!(
            resolved(&[("AIPERF_K8S_JOBSET_CONTROLLER_BACKOFF_LIMIT", "10")])
                .jobset
                .controller_backoff_limit,
            10
        );
        assert_eq!(
            resolved(&[("AIPERF_K8S_HEALTH_INITIAL_DELAY_SECONDS", "0")])
                .health
                .initial_delay_seconds,
            0
        );
    }

    #[test]
    fn results_sidecar_log_level_is_the_literal_domain() {
        let level = |value: &str| {
            let mut env = BTreeMap::new();
            env.insert(
                "AIPERF_K8S_RESULTS_SIDECAR_LOG_LEVEL".to_owned(),
                value.to_owned(),
            );
            ManifestEnvironment::from_map(&env).results_sidecar_log_level
        };
        for accepted in ["critical", "error", "warning", "info", "debug", "trace"] {
            assert_eq!(level(accepted), accepted);
        }
        // Pydantic's Literal is exact and case-sensitive; a violation refuses
        // startup there and keeps the default here.
        for refused in ["DEBUG", " info ", "bogus", ""] {
            assert_eq!(level(refused), "info", "{refused:?} keeps the default");
        }
    }

    #[test]
    fn pod_security_context_is_the_hardened_baseline() {
        assert_eq!(
            pod_security_context(),
            json!({
                "runAsNonRoot": true,
                "runAsUser": 1000,
                "runAsGroup": 1000,
                "fsGroup": 1000,
                "seccompProfile": {"type": "RuntimeDefault"},
            })
        );
    }
}

#[cfg(test)]
mod chart_defaults {
    use super::DEFAULT_API_SERVICE_PORT;

    /// The Helm chart is the deployment contract for the controller API port:
    /// one value drives the controller Pod's `prometheus.io/port` annotation,
    /// the port the controller role binds, and the port the operator and the
    /// results-server bridge dial. Pinning the chart against the constant in
    /// core's shared Kubernetes vocabulary is what stops the two from drifting.
    ///
    /// The chart file is read as text rather than through a YAML parser so the
    /// check adds no dependency edge (and therefore no lockfile change) to a
    /// crate this gate only reads.
    #[test]
    fn chart_api_service_port_matches_the_shared_default() {
        let chart = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../deploy/helm/aiperf-operator/values.yaml");
        let values = std::fs::read_to_string(chart).expect("chart values.yaml");
        let mut chart_ports = values.lines().filter_map(|line| {
            let rest = line.trim_start().strip_prefix("apiServicePort:")?;
            Some(rest.trim().trim_matches('"').to_owned())
        });
        let chart_port = chart_ports
            .next()
            .expect("Values.operator.env.apiServicePort is declared");
        assert!(
            chart_ports.next().is_none(),
            "apiServicePort must be declared exactly once in values.yaml"
        );
        assert_eq!(
            chart_port.parse::<u16>().expect("the chart port parses"),
            DEFAULT_API_SERVICE_PORT,
            "Values.operator.env.apiServicePort must match DEFAULT_API_SERVICE_PORT"
        );
    }
}
