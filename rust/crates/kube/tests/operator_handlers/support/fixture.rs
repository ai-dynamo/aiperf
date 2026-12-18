// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The shared preflight fixture: a `PreflightRequest` whose owned inputs the
//! suites mutate per case, mirroring the Python preflight fixture's `_make_checker`.

use std::rc::Rc;

use aiperf_core::clock::SimClock;
use aiperf_kube::operator::handlers::preflight::{OperatorPreflightChecker, PreflightRequest};
use aiperf_kube::operator::objects::environment::ManifestEnvironment;
use aiperf_kube::operator::objects::jobset::ResourceMode;
use aiperf_kube::operator::objects::placement::{PodTemplateConfig, SchedulingConfig};
use serde_json::{Value, json};

/// Owned request inputs; `request()` borrows them in the contract's shape.
pub struct Fixture {
    /// Target namespace.
    pub namespace: String,
    /// The rendered JobSet manifest.
    pub jobset: Value,
    /// ConfigMap payload size.
    pub configmap_data_size_bytes: usize,
    /// Serialized benchmark run used by the remote-dataset check.
    pub run_config: Vec<u8>,
    /// Materializer peak for the controller container, MiB.
    pub controller_peak_mib: u64,
    /// Materializer peak for a worker container, MiB.
    pub worker_peak_mib: u64,
    /// Materializer warnings.
    pub memory_warnings: Vec<String>,
    /// The rendering policy.
    pub resource_mode: ResourceMode,
    /// The authored image.
    pub image: String,
    /// The authored image pull policy.
    pub image_pull_policy: Option<String>,
    /// The authored service account name.
    pub service_account_name: Option<String>,
    /// The authored scheduling config.
    pub scheduling: SchedulingConfig,
    /// The authored pod template.
    pub pod_template: PodTemplateConfig,
    /// Worker pod count.
    pub num_pods: i64,
    /// Strict-mode capacity policy (`AIPERF_PREFLIGHT_STRICT_RESOURCES`).
    pub strict_resources: bool,
    /// Strict-mode observation window, seconds.
    pub strict_confirm_seconds: f64,
    /// Resolved server-metrics switch for version preflight.
    pub server_metrics_enabled: bool,
}

impl Default for Fixture {
    /// The happy-path fixture: a public tagged image, a JobSet whose
    /// controller/worker limits comfortably exceed the estimated peaks, one
    /// worker pod, no secrets, no tolerations, no selector.
    fn default() -> Self {
        let run = aiperf_core::config::model::BenchmarkRun {
            benchmark_id: "preflight".to_owned(),
            artifact_dir: "/tmp/preflight".into(),
            cfg: Default::default(),
            cli_command: None,
            label: String::new(),
            random_seed: Some(42),
            planned_replay_traces: Default::default(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: Default::default(),
        };
        let (projection, _) =
            aiperf_core::protocol::controller::join::projection::SecretFreeRun::extract(&run)
                .expect("empty preflight projection");
        let run_config =
            aiperf_core::protocol::controller::encode_controller_projection(&projection)
                .expect("encode preflight projection")
                .into_bytes();
        Self {
            namespace: "test-ns".to_owned(),
            jobset: json!({
                "apiVersion": "jobset.x-k8s.io/v1alpha2",
                "kind": "JobSet",
                "metadata": {"name": "test-job", "namespace": "test-ns"},
                "spec": {
                    "replicatedJobs": [
                        {
                            "name": "controller",
                            "template": {
                                "spec": {
                                    "template": {
                                        "spec": {
                                            "containers": [{
                                                "name": "controller",
                                                "resources": {"limits": {"memory": "512Mi"}},
                                            }],
                                        }
                                    }
                                }
                            },
                        },
                        {
                            "name": "worker-group",
                            "template": {
                                "spec": {
                                    "template": {
                                        "spec": {
                                            "containers": [{
                                                "name": "worker-group",
                                                "resources": {"limits": {"memory": "6Gi"}},
                                            }],
                                        }
                                    }
                                }
                            },
                        },
                    ]
                },
            }),
            configmap_data_size_bytes: 1024,
            run_config,
            controller_peak_mib: 256,
            worker_peak_mib: 3072,
            memory_warnings: Vec::new(),
            resource_mode: ResourceMode::Burstable,
            image: "nvcr.io/nvidia/aiperf:latest".to_owned(),
            image_pull_policy: None,
            service_account_name: None,
            scheduling: SchedulingConfig::default(),
            pod_template: PodTemplateConfig::default(),
            num_pods: 1,
            strict_resources: false,
            strict_confirm_seconds: 12.0,
            server_metrics_enabled: false,
        }
    }
}

impl Fixture {
    /// The request borrowing this fixture.
    pub fn request(&self) -> PreflightRequest<'_> {
        PreflightRequest {
            namespace: &self.namespace,
            jobset: &self.jobset,
            benchmark: &Value::Null,
            now: chrono::DateTime::UNIX_EPOCH,
            configmap_data_size_bytes: self.configmap_data_size_bytes,
            run_config: &self.run_config,
            controller_peak_mib: self.controller_peak_mib,
            worker_peak_mib: self.worker_peak_mib,
            memory_warnings: &self.memory_warnings,
            resource_mode: self.resource_mode,
            image: &self.image,
            image_pull_policy: self.image_pull_policy.as_deref(),
            service_account_name: self.service_account_name.as_deref(),
            scheduling: &self.scheduling,
            pod_template: &self.pod_template,
            num_pods: self.num_pods,
            strict_resources: self.strict_resources,
            strict_confirm_seconds: self.strict_confirm_seconds,
            server_metrics_enabled: self.server_metrics_enabled,
        }
    }

    /// A checker over the given client with the default manifest environment
    /// and a simulated clock.
    pub fn checker(&self, client: &kube::Client) -> OperatorPreflightChecker<'_> {
        self.checker_with_dyn_clock(client, Rc::new(SimClock::new()))
    }

    /// A checker over the given client and caller-held clock, for suites
    /// that drive time themselves (the strict-mode capacity window polls on
    /// the injected clock; the scripted apiserver's tower buffer needs a
    /// really-driven Tokio runtime, so multi-sleep window cases use a
    /// `RealClock` with a sub-second window inside `#[tokio::test]`).
    pub fn checker_with_dyn_clock(
        &self,
        client: &kube::Client,
        clock: Rc<dyn aiperf_core::clock::Clock>,
    ) -> OperatorPreflightChecker<'_> {
        OperatorPreflightChecker::new(
            client.clone(),
            clock,
            1_700_000_000_000_000_000,
            ManifestEnvironment::default(),
            self.request(),
        )
    }
}
