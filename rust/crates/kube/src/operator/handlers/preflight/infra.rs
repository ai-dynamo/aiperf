// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Infrastructure-level pre-flight checks (controllers, DNS, policies, Kueue,
//! PSA).
//!
//! Ports the Python AIPerf operator's `preflight._infra`.

use aiperf_core::kubernetes_contracts::vocabulary::kueue;
use k8s_openapi::api::apps::v1::Deployment;
use k8s_openapi::api::core::v1::{Namespace, ServiceAccount};
use k8s_openapi::api::networking::v1::NetworkPolicy;
use kube::api::ListParams;

use crate::operator::handlers::preflight::checker::{
    OperatorPreflightChecker, custom_resource, namespaced_custom_api,
};
use crate::operator::handlers::preflight::error::{PreflightError, is_cluster_client_error};
use crate::operator::handlers::preflight::models::{CheckResult, CheckStatus};

/// The namespace the JobSet controller deploys into.
const JOBSET_SYSTEM_NAMESPACE: &str = "jobset-system";
/// The namespace CoreDNS deploys into.
const KUBE_SYSTEM_NAMESPACE: &str = "kube-system";
/// The canonical CoreDNS / kube-dns label selector.
const COREDNS_LABEL_SELECTOR: &str = "k8s-app=kube-dns";
/// The Kueue default-queue namespace annotation.
const KUEUE_DEFAULT_QUEUE_ANNOTATION: &str = "kueue.x-k8s.io/default-queue-name";
/// The namespace label carrying the enforced Pod Security Admission level.
const PSA_ENFORCE_LABEL: &str = "pod-security.kubernetes.io/enforce";

impl OperatorPreflightChecker<'_> {
    /// Check if the JobSet controller is running in jobset-system.
    pub async fn check_jobset_controller(&self) -> Result<CheckResult, PreflightError> {
        let api = kube::Api::<Deployment>::namespaced(self.client.clone(), JOBSET_SYSTEM_NAMESPACE);
        let deployments = match api.list(&ListParams::default()).await {
            Ok(list) => list.items,
            Err(error) => {
                let kube::Error::Api(status) = &error else {
                    return Err(error.into());
                };
                if status.code == 403 {
                    return Ok(CheckResult::new(
                        "JobSet Controller",
                        CheckStatus::Skip,
                        "Cannot check jobset-system namespace (permission denied)",
                    ));
                }
                return Ok(CheckResult::new(
                    "JobSet Controller",
                    CheckStatus::Warn,
                    format!("Could not verify JobSet controller: {error}"),
                ));
            }
        };
        for deploy in &deployments {
            let name = deploy.metadata.name.as_deref().unwrap_or("");
            if name.to_lowercase().contains("jobset") {
                let ready = deploy
                    .status
                    .as_ref()
                    .and_then(|status| status.ready_replicas)
                    .unwrap_or(0);
                if ready > 0 {
                    return Ok(CheckResult::new(
                        "JobSet Controller",
                        CheckStatus::Pass,
                        "JobSet controller is running",
                    ));
                }
                return Ok(CheckResult::new(
                    "JobSet Controller",
                    CheckStatus::Warn,
                    "JobSet controller found but not ready",
                )
                .with_hints(vec!["Check: kubectl get pods -n jobset-system".to_owned()]));
            }
        }
        Ok(CheckResult::new(
            "JobSet Controller",
            CheckStatus::Warn,
            "JobSet controller not found in jobset-system namespace",
        ))
    }

    /// Verify the custom service account exists if specified.
    pub async fn check_service_account(&self) -> Result<CheckResult, PreflightError> {
        let Some(sa_name) = self
            .request
            .service_account_name
            .filter(|name| !name.is_empty())
        else {
            return Ok(CheckResult::new(
                "Service Account",
                CheckStatus::Skip,
                "No custom service account specified",
            ));
        };
        let api =
            kube::Api::<ServiceAccount>::namespaced(self.client.clone(), self.request.namespace);
        match api.get(sa_name).await {
            Ok(_) => Ok(CheckResult::new(
                "Service Account",
                CheckStatus::Pass,
                format!("Service account '{sa_name}' exists"),
            )),
            Err(error) => {
                let kube::Error::Api(status) = &error else {
                    return Err(error.into());
                };
                if status.code == 404 {
                    return Ok(CheckResult::new(
                        "Service Account",
                        CheckStatus::Fail,
                        format!(
                            "Service account '{sa_name}' not found in namespace '{}'. Pod creation will fail.",
                            self.request.namespace
                        ),
                    )
                    .with_hints(vec![format!(
                        "kubectl create serviceaccount {sa_name} -n {}",
                        self.request.namespace
                    )]));
                }
                Ok(CheckResult::new(
                    "Service Account",
                    CheckStatus::Warn,
                    format!("Could not verify service account: {error}"),
                ))
            }
        }
    }

    /// Verify CoreDNS is running in kube-system.
    pub async fn check_dns(&self) -> Result<CheckResult, PreflightError> {
        let api = kube::Api::<Deployment>::namespaced(self.client.clone(), KUBE_SYSTEM_NAMESPACE);
        let params = ListParams {
            label_selector: Some(COREDNS_LABEL_SELECTOR.to_owned()),
            ..Default::default()
        };
        let deployments = match api.list(&params).await {
            Ok(list) => list.items,
            Err(error) => {
                let kube::Error::Api(status) = &error else {
                    return Err(error.into());
                };
                if status.code == 403 {
                    return Ok(CheckResult::new(
                        "DNS Resolution",
                        CheckStatus::Skip,
                        "Cannot check kube-system namespace (permission denied)",
                    ));
                }
                return Ok(CheckResult::new(
                    "DNS Resolution",
                    CheckStatus::Warn,
                    format!("Could not verify DNS: {error}"),
                ));
            }
        };
        // The Python AIPerf check returns on the first item in both branches,
        // so only the first deployment is inspected — deliberately, not by
        // accident.
        let Some(deploy) = deployments.first() else {
            return Ok(CheckResult::new(
                "DNS Resolution",
                CheckStatus::Warn,
                "CoreDNS not found in kube-system",
            ));
        };
        let ready = deploy
            .status
            .as_ref()
            .and_then(|status| status.ready_replicas)
            .unwrap_or(0);
        if ready > 0 {
            return Ok(CheckResult::new(
                "DNS Resolution",
                CheckStatus::Pass,
                "CoreDNS is running",
            ));
        }
        Ok(CheckResult::new(
            "DNS Resolution",
            CheckStatus::Warn,
            "CoreDNS found but not ready",
        )
        .with_hints(vec![
            "Check: kubectl get pods -n kube-system -l k8s-app=kube-dns".to_owned(),
        ]))
    }

    /// Warn if restrictive network policies exist in the namespace.
    pub async fn check_network_policies(&self) -> Result<CheckResult, PreflightError> {
        let api =
            kube::Api::<NetworkPolicy>::namespaced(self.client.clone(), self.request.namespace);
        let policies = match api.list(&ListParams::default()).await {
            Ok(list) => list.items,
            Err(error) => {
                let kube::Error::Api(status) = &error else {
                    return Err(error.into());
                };
                if status.code == 403 {
                    return Ok(CheckResult::new(
                        "Network Policies",
                        CheckStatus::Skip,
                        "Cannot check network policies (permission denied)",
                    ));
                }
                return Ok(CheckResult::new(
                    "Network Policies",
                    CheckStatus::Warn,
                    format!("Could not check network policies: {error}"),
                ));
            }
        };
        if policies.is_empty() {
            return Ok(CheckResult::new(
                "Network Policies",
                CheckStatus::Pass,
                "No network policies found (unrestricted)",
            ));
        }
        let policy_names: Vec<&str> = policies
            .iter()
            .map(|policy| policy.metadata.name.as_deref().unwrap_or(""))
            .collect();
        Ok(CheckResult::new(
            "Network Policies",
            CheckStatus::Warn,
            format!(
                "Found {} network policy(ies): {}. Ensure pod-to-pod communication is allowed.",
                policies.len(),
                policy_names.join(", ")
            ),
        ))
    }

    /// Verify the Kueue queue configuration.
    ///
    /// If `scheduling.queueName` is set, verify the LocalQueue exists. If not
    /// set, check whether Kueue is installed and warn that the job will
    /// bypass gang-scheduling unless a namespace default queue is configured.
    /// The authored queue name is read, never the operator-default-resolved
    /// JobSet label.
    pub async fn check_kueue_queue(&self) -> Result<CheckResult, PreflightError> {
        let queue_name = self
            .request
            .scheduling
            .queue_name
            .as_deref()
            .filter(|name| !name.is_empty());

        if let Some(queue_name) = queue_name {
            return self.verify_kueue_local_queue(queue_name).await;
        }

        if !self.is_kueue_installed().await? {
            return Ok(CheckResult::new(
                "Kueue Queue",
                CheckStatus::Skip,
                "Kueue not installed (queue check skipped)",
            ));
        }

        if self.namespace_has_default_queue().await? {
            return Ok(CheckResult::new(
                "Kueue Queue",
                CheckStatus::Pass,
                "No explicit queue specified but namespace has kueue.x-k8s.io/default-queue-name annotation",
            ));
        }

        Ok(CheckResult::new(
            "Kueue Queue",
            CheckStatus::Warn,
            "Kueue is installed but no queue configured. Job will bypass gang-scheduling and quota management.",
        )
        .with_hints(vec![
            "Set scheduling.queueName in the CR spec, or".to_owned(),
            format!(
                "Annotate the namespace: kubectl annotate namespace {} kueue.x-k8s.io/default-queue-name=<queue-name>",
                self.request.namespace
            ),
        ]))
    }

    /// Verify a specific Kueue LocalQueue exists.
    async fn verify_kueue_local_queue(
        &self,
        queue_name: &str,
    ) -> Result<CheckResult, PreflightError> {
        let resource = custom_resource(
            kueue::GROUP,
            kueue::VERSION,
            "LocalQueue",
            kueue::LOCAL_QUEUE_PLURAL,
        );
        let api = namespaced_custom_api(&self.client, self.request.namespace, &resource);
        match api.get(queue_name).await {
            Ok(_) => Ok(CheckResult::new(
                "Kueue Queue",
                CheckStatus::Pass,
                format!("Kueue LocalQueue '{queue_name}' exists"),
            )),
            Err(error) => {
                let kube::Error::Api(status) = &error else {
                    return Err(error.into());
                };
                if status.code == 404 {
                    // Distinguish "CRD not installed" from "queue not found"
                    // so the error identifies the missing prerequisite. An
                    // explicitly queued JobSet is suspended until Kueue admits
                    // it, so missing Kueue must fail closed rather than leave
                    // the workload stuck.
                    if !self.is_kueue_installed().await? {
                        return Ok(CheckResult::new(
                            "Kueue Queue",
                            CheckStatus::Fail,
                            format!(
                                "Kueue is not installed, but LocalQueue '{queue_name}' was explicitly requested. Install Kueue or remove scheduling.queueName from spec."
                            ),
                        ));
                    }
                    return Ok(CheckResult::new(
                        "Kueue Queue",
                        CheckStatus::Fail,
                        format!(
                            "Kueue LocalQueue '{queue_name}' not found. Create it or remove scheduling.queueName from spec."
                        ),
                    ));
                }
                let code = if status.code == 0 {
                    "unknown".to_owned()
                } else {
                    status.code.to_string()
                };
                Ok(CheckResult::new(
                    "Kueue Queue",
                    CheckStatus::Warn,
                    format!("Could not verify Kueue queue: HTTP {code}"),
                ))
            }
        }
    }

    /// Check if the Kueue CRD is available on the cluster: any cluster-API failure reads as "not
    /// installed"; a response that cannot be decoded propagates, as the
    /// Python client's uncaught decode errors do.
    async fn is_kueue_installed(&self) -> Result<bool, PreflightError> {
        let resource = custom_resource(
            kueue::GROUP,
            kueue::VERSION,
            "LocalQueue",
            kueue::LOCAL_QUEUE_PLURAL,
        );
        let api = namespaced_custom_api(&self.client, self.request.namespace, &resource);
        match api
            .list(&ListParams {
                limit: Some(1),
                ..Default::default()
            })
            .await
        {
            Ok(_) => Ok(true),
            Err(error) if is_cluster_client_error(&error) => Ok(false),
            Err(error) => Err(error.into()),
        }
    }

    /// Check if the namespace has a Kueue default queue annotation.
    async fn namespace_has_default_queue(&self) -> Result<bool, PreflightError> {
        let api = kube::Api::<Namespace>::all(self.client.clone());
        match api.get(self.request.namespace).await {
            Ok(namespace) => {
                let has_default = namespace
                    .metadata
                    .annotations
                    .as_ref()
                    .and_then(|annotations| annotations.get(KUEUE_DEFAULT_QUEUE_ANNOTATION))
                    .is_some_and(|value| !value.is_empty());
                Ok(has_default)
            }
            Err(error) if is_cluster_client_error(&error) => Ok(false),
            Err(error) => Err(error.into()),
        }
    }

    /// Check namespace PSA labels for compatibility.
    pub async fn check_pod_security_admission(&self) -> Result<CheckResult, PreflightError> {
        let api = kube::Api::<Namespace>::all(self.client.clone());
        let namespace = match api.get(self.request.namespace).await {
            Ok(namespace) => namespace,
            Err(error) => {
                if let kube::Error::Api(status) = &error
                    && status.code == 404
                {
                    return Ok(CheckResult::new(
                        "Pod Security Admission",
                        CheckStatus::Warn,
                        format!("Namespace '{}' not found", self.request.namespace),
                    ));
                }
                if is_cluster_client_error(&error) {
                    return Ok(CheckResult::new(
                        "Pod Security Admission",
                        CheckStatus::Warn,
                        format!("Could not check PSA: {error}"),
                    ));
                }
                return Err(error.into());
            }
        };
        let labels = namespace.metadata.labels.as_ref();
        let psa_enforce = labels.and_then(|labels| labels.get(PSA_ENFORCE_LABEL));
        let Some(psa_enforce) = psa_enforce.filter(|value| !value.is_empty()) else {
            return Ok(CheckResult::new(
                "Pod Security Admission",
                CheckStatus::Pass,
                "No PSA enforcement label on namespace",
            ));
        };

        // Workload containers and the private-subPath cache initializer run as
        // non-root with seccomp=RuntimeDefault and drop all capabilities.
        // This is compatible with "baseline", not proof of full restricted admission.
        if psa_enforce == "privileged" || psa_enforce == "baseline" {
            return Ok(CheckResult::new(
                "Pod Security Admission",
                CheckStatus::Pass,
                format!("PSA enforce level '{psa_enforce}' is compatible"),
            ));
        }
        if psa_enforce == "restricted" {
            return Ok(CheckResult::new(
                "Pod Security Admission",
                CheckStatus::Warn,
                "PSA enforce level 'restricted' is set; the AIPerf pod template has not been verified against all restricted constraints (runAsNonRoot, allowPrivilegeEscalation, seccompProfile, host paths).",
            )
            .with_hints(vec![
                "Confirm the controller/worker pod templates set runAsNonRoot=true, allowPrivilegeEscalation=false, seccompProfile.type=RuntimeDefault, and drop ALL capabilities, or relax the namespace PSA level.".to_owned(),
            ]));
        }
        Ok(CheckResult::new(
            "Pod Security Admission",
            CheckStatus::Warn,
            format!("Unknown PSA enforce level '{psa_enforce}'"),
        ))
    }
}
