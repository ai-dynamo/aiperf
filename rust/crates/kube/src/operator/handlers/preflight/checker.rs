// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The tiered `OperatorPreflightChecker` and the `run_preflight` entry point.
//!
//! Ports the Python AIPerf operator's `preflight._checker`. Runs 20 checks across three
//! tiers: tier 1 (Kubernetes version, JobSet CRD) and tier 2 (RBAC) are
//! blocking and sequential with short-circuit on FAIL; the remaining seventeen
//! run concurrently. Everything lives under one total timeout budget driven
//! by the injected [`Clock`] — a blocking-tier timeout is a FAIL, and a
//! concurrent-tier timeout keeps the completed results and adds a WARN.
//!
//! [`Clock`]: aiperf_core::clock::Clock

use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::time::Duration;

use crate::operator::objects::environment::ManifestEnvironment;
use crate::operator::objects::jobset::ResourceMode;
use crate::operator::objects::placement::{PodTemplateConfig, SchedulingConfig};
use aiperf_core::clock::TimeoutElapsed;
use aiperf_core::clock::timeout_at;
use aiperf_core::clock::{Clock, UtcMonotonicAnchor};
use futures::stream::{FuturesUnordered, StreamExt};
use kube::api::{ApiResource, DynamicObject};
use kube::core::GroupVersionKind;
use serde_json::Value;

use crate::operator::handlers::preflight::error::{PreflightError, is_transient};
use crate::operator::handlers::preflight::models::{CheckResult, CheckStatus, PreflightReport};

/// The hint attached to both timeout results.
const TIMEOUT_HINT: &str = "Increase AIPERF_PREFLIGHT_TIMEOUT or check cluster responsiveness";

/// Everything preflight needs to know about the workload being admitted.
///
/// The fields are the exact inputs `OperatorPreflightChecker` reads in the
/// Python port — the rendered JobSet and ConfigMap size from the native
/// materializer, the materializer's memory estimate, and the *authored*
/// placement fields from the CR spec. The authored `scheduling.queue_name`
/// and `resource_mode` are rendering-policy inputs, not manifest facts: the
/// renderer resolves `queue_name or AIPERF_K8S_JOBSET_KUEUE_DEFAULT_QUEUE_NAME`
/// into the JobSet label, so a manifest-derived value would answer a
/// different question than the Python check does.
pub struct PreflightRequest<'a> {
    /// Target namespace for the AIPerfJob deployment.
    pub namespace: &'a str,
    /// The exact JobSet object the operator will create.
    pub jobset: &'a Value,
    /// Authored Config-v2 benchmark; only remote file-reference positions are read.
    pub benchmark: &'a Value,
    /// Wall-clock observation from the reconciliation clock's UTC anchor.
    pub now: chrono::DateTime<chrono::Utc>,
    /// The exact mounted ConfigMap payload size.
    pub configmap_data_size_bytes: usize,
    /// Exact serialized run used by the remote-dataset credential check.
    pub run_config: &'a [u8],
    /// Peak memory the materializer estimated for the controller container,
    /// MiB. Validated positive by the native side; never absent on an
    /// ordinary create.
    pub controller_peak_mib: u64,
    /// Peak memory the materializer estimated for a worker container, MiB.
    pub worker_peak_mib: u64,
    /// Warnings the materializer already raised about the estimate.
    pub memory_warnings: &'a [String],
    /// The rendering policy (`spec.resourceMode`), NOT a manifest fact.
    /// [`ResourceMode::None`] short-circuits the resource checks with the
    /// skip result.
    pub resource_mode: ResourceMode,
    /// The authored container image.
    pub image: &'a str,
    /// The authored image pull policy, if any. Carried for the create
    /// handler's completeness; no preflight check reads it (the Python
    /// checker reads `deploy_config.image` only).
    pub image_pull_policy: Option<&'a str>,
    /// The authored service account name (`pod_template.service_account_name`),
    /// if any.
    pub service_account_name: Option<&'a str>,
    /// The authored scheduling config. `queue_name` is the AUTHORED value,
    /// possibly `None` — never the operator-default-resolved label.
    pub scheduling: &'a SchedulingConfig,
    /// The authored pod template (tolerations, node selector, secrets,
    /// volumes, env).
    pub pod_template: &'a PodTemplateConfig,
    /// Number of worker pods to deploy.
    pub num_pods: i64,
    /// Operator policy (`AIPERF_PREFLIGHT_STRICT_RESOURCES`), forwarded per
    /// request by the create handler: FAIL the `Node Resources` check
    /// instead of WARN when the cluster provably cannot fit the benchmark
    /// (required CPU/memory exceeds total schedulable *allocatable*, so the
    /// JobSet pods would stay Pending no matter how long the monitor waits).
    /// Transient free-capacity shortfalls still WARN.
    pub strict_resources: bool,
    /// Strict-mode capacity observation window in seconds
    /// (`AIPERF_PREFLIGHT_STRICT_CONFIRM_SECONDS`). Advertised allocatable
    /// oscillates (kubelet re-asserts real capacity between CI test-floor
    /// re-applications, tainted/NotReady nodes recover, autoscalers add
    /// capacity), so the strict path polls for this long and rejects only
    /// when NO sample fits; any fitting sample downgrades to the normal
    /// WARN/PASS evaluation. Sleeps route through the injected clock.
    pub strict_confirm_seconds: f64,
    /// Resolved `cfg.server_metrics.enabled`; native sidecar failure isolation
    /// requires Kubernetes 1.29 when collection is enabled.
    pub server_metrics_enabled: bool,
}

/// Validates cluster readiness before deploying an AIPerfJob.
///
/// Ports `OperatorPreflightChecker`. Runs 20 checks across three tiers,
/// including credential-free remote-dataset diagnostics in every feature build.
/// Blocking checks (FAIL) prevent resource creation; warning
/// checks (WARN) are logged but do not block.
///
/// The Python checker also carries `total_workers`; no check reads it
/// (the create handler passes the worker replica count twice), so the port omits it.
pub struct OperatorPreflightChecker<'a> {
    /// Kubernetes API client for cluster queries.
    pub(crate) client: kube::Client,
    /// The injected clock; every deadline and duration routes through it.
    pub(crate) clock: Rc<dyn Clock>,
    /// UTC instant projected by the owning EngineClock for credential expiry.
    pub(crate) utc_now_ns: i64,
    /// UTC projection used only for apiserver-supplied deletion timestamps.
    pub(crate) utc_anchor: Option<UtcMonotonicAnchor>,
    /// Manifest-affecting operator settings (controller/worker resources).
    pub(crate) environment: ManifestEnvironment,
    /// The workload's preflight inputs.
    pub(crate) request: PreflightRequest<'a>,
}

/// A check future boxed for the checker's lifetime.
type CheckFuture<'s> = Pin<Box<dyn Future<Output = Result<CheckResult, PreflightError>> + 's>>;

/// A check future after the dispatcher's timing/classification wrap.
type TimedFuture<'s> = Pin<Box<dyn Future<Output = CheckResult> + 's>>;

/// A check scheduled for one tier: the future plus the name the dispatcher
/// uses if the check raises.
pub(crate) struct ScheduledCheck<'s> {
    /// The title-cased function name the Python dispatcher derives when a
    /// check raises (`_run_check`: `check_fn.__name__.removeprefix("_check_")`
    /// `.replace("_", " ").title()`). Deliberately different from the check's
    /// own display name for five checks ("Jobset Crd", "Rbac Permissions",
    /// "Jobset Controller", "Dns", "Configmap Size", "Per Node
    /// Schedulability") — the derived name is what lands in the failure
    /// summary, so the port reproduces it exactly.
    error_name: &'static str,
    future: CheckFuture<'s>,
}

/// Run one check with timing and error classification.
///
/// Fail-closed: any error type the classifier does not recognize is a
/// permanent FAIL, so a single broken check cannot abort the rest of
/// preflight. Transient classification (→ WARN) gates on the error *type*,
/// never message text. A check whose error renders to an empty string gets
/// the "Transient API error (will retry)" message regardless of
/// classification, matching `str(e).strip()` in the Python.
async fn run_check(
    clock: &Rc<dyn Clock>,
    error_name: &'static str,
    check: CheckFuture<'_>,
) -> CheckResult {
    let start_ns = clock.now_ns();
    let mut result = match check.await {
        Ok(result) => result,
        Err(error) => {
            let message = error.to_string();
            CheckResult {
                name: error_name.to_owned(),
                status: if is_transient(&error) {
                    CheckStatus::Warn
                } else {
                    CheckStatus::Fail
                },
                message: if message.trim().is_empty() {
                    "Transient API error (will retry)".to_owned()
                } else {
                    format!("Check failed with error: {message}")
                },
                details: Vec::new(),
                hints: Vec::new(),
                duration_ms: None,
            }
        }
    };
    result.duration_ms = Some((clock.now_ns() - start_ns) as f64 / 1e6);
    result
}

/// The timeout check result: FAIL when the
/// blocking tiers did not finish, WARN when the concurrent tier partially
/// completed. The timeout result is not timed (`duration_ms` stays absent),
/// matching the Python, which builds it without `_run_check`.
fn timeout_result(status: CheckStatus, timeout: Duration, pending: Option<usize>) -> CheckResult {
    let timeout_seconds = timeout.as_secs_f64();
    let message = match pending {
        None => format!("Pre-flight checks timed out after {timeout_seconds:.0}s"),
        Some(pending) => format!(
            "Pre-flight checks timed out after {timeout_seconds:.0}s; {pending} check(s) did not complete"
        ),
    };
    CheckResult::new("Preflight Timeout", status, message).with_hints(vec![TIMEOUT_HINT.to_owned()])
}

/// Run all pre-flight checks with tiered short-circuiting.
///
/// Tier 1 + tier 2 run sequentially under `asyncio.timeout(remaining)`; the
/// concurrent tier uses `asyncio.wait`, so results from tasks that already
/// completed are collected even when the budget is exhausted mid-flight, and
/// the still-pending tasks are cancelled. The biased select below reproduces
/// both: completed checks are drained before the timer branch is considered.
pub(crate) async fn run_tiers(
    clock: &Rc<dyn Clock>,
    timeout: Duration,
    tier1: Vec<ScheduledCheck<'_>>,
    tier2: ScheduledCheck<'_>,
    tier3: Vec<ScheduledCheck<'_>>,
) -> PreflightReport {
    let mut results = PreflightReport::default();
    let timeout_ns = i64::try_from(timeout.as_nanos()).unwrap_or(i64::MAX);
    let deadline_ns = clock.now_ns().saturating_add(timeout_ns);

    let blocking = async {
        for check in tier1 {
            let result = run_check(clock, check.error_name, check.future).await;
            let failed = result.status == CheckStatus::Fail;
            results.add(result);
            if failed {
                return false;
            }
        }
        let result = run_check(clock, tier2.error_name, tier2.future).await;
        let failed = result.status == CheckStatus::Fail;
        results.add(result);
        !failed
    };
    match timeout_at(clock, deadline_ns, blocking).await {
        Err(TimeoutElapsed) => {
            results.add(timeout_result(CheckStatus::Fail, timeout, None));
            return results;
        }
        Ok(false) => return results,
        Ok(true) => {}
    }

    let remaining_ns = deadline_ns.saturating_sub(clock.now_ns()).max(0);
    let mut tasks: FuturesUnordered<TimedFuture<'_>> = tier3
        .into_iter()
        .map(|check| Box::pin(run_check(clock, check.error_name, check.future)) as TimedFuture<'_>)
        .collect();
    let timer = clock.clone().sleep(remaining_ns);
    tokio::pin!(timer);
    let pending_count;
    loop {
        tokio::select! {
            biased;
            item = tasks.next() => match item {
                Some(result) => results.add(result),
                // All concurrent checks completed before the budget expired.
                None => { pending_count = 0; break; }
            },
            () = &mut timer => { pending_count = tasks.len(); break; }
        }
    }
    // Dropping the set cancels the still-pending checks, as
    // `asyncio.wait`'s callers do with `t.cancel()`.
    drop(tasks);
    if pending_count > 0 {
        results.add(timeout_result(
            CheckStatus::Warn,
            timeout,
            Some(pending_count),
        ));
    }
    results
}

impl<'a> OperatorPreflightChecker<'a> {
    /// Build a checker over the apiserver client, the injected clock, the
    /// manifest-affecting operator settings, and the workload's preflight
    /// inputs.
    #[must_use]
    pub fn new(
        client: kube::Client,
        clock: Rc<dyn Clock>,
        utc_now_ns: i64,
        environment: ManifestEnvironment,
        request: PreflightRequest<'a>,
    ) -> Self {
        Self {
            client,
            clock,
            utc_now_ns,
            utc_anchor: None,
            environment,
            request,
        }
    }

    /// Supply the UTC projection needed to evaluate deletion-grace expiry.
    #[must_use]
    pub fn with_utc_anchor(mut self, utc_anchor: Option<UtcMonotonicAnchor>) -> Self {
        self.utc_anchor = utc_anchor;
        self
    }

    /// Skip resource-based checks when pod resources are intentionally
    /// omitted.
    pub(crate) fn resource_mode_skip(&self, check_name: &'static str) -> Option<CheckResult> {
        if self.request.resource_mode != ResourceMode::None {
            return None;
        }
        Some(CheckResult::new(
            check_name,
            CheckStatus::Skip,
            "Skipped because spec.resourceMode=none omits controller/worker CPU and memory requests/limits.",
        ))
    }

    /// Run all pre-flight checks with tiered short-circuiting.
    pub async fn run_all(&self, timeout: Duration) -> PreflightReport {
        let tier1 = [CheckId::KubernetesVersion, CheckId::JobsetCrd]
            .map(|id| id.schedule(self))
            .into_iter()
            .collect();
        let tier2 = CheckId::RbacPermissions.schedule(self);
        let tier3 = [
            CheckId::JobsetController,
            CheckId::ServiceAccount,
            CheckId::NodeResources,
            CheckId::NodeSelectorMatch,
            CheckId::PerNodeSchedulability,
            CheckId::ResourceQuotas,
            CheckId::MemoryEstimation,
            CheckId::Secrets,
            CheckId::RemoteDatasets,
            CheckId::ImageReference,
            CheckId::Dns,
            CheckId::NetworkPolicies,
            CheckId::KueueQueue,
            CheckId::ConfigmapSize,
            CheckId::DryRun,
            CheckId::PodSecurityAdmission,
            CheckId::Tolerations,
        ]
        .map(|id| id.schedule(self))
        .into_iter()
        .collect();
        run_tiers(&self.clock, timeout, tier1, tier2, tier3).await
    }
}

/// The twenty checks in tier order.
#[derive(Clone, Copy)]
enum CheckId {
    /// `_check_kubernetes_version`.
    KubernetesVersion,
    /// `_check_jobset_crd`.
    JobsetCrd,
    /// `_check_rbac_permissions`.
    RbacPermissions,
    /// `_check_jobset_controller`.
    JobsetController,
    /// `_check_service_account`.
    ServiceAccount,
    /// `_check_node_resources`.
    NodeResources,
    /// `_check_node_selector_match`.
    NodeSelectorMatch,
    /// `_check_per_node_schedulability`.
    PerNodeSchedulability,
    /// `_check_resource_quotas`.
    ResourceQuotas,
    /// `_check_memory_estimation`.
    MemoryEstimation,
    /// `_check_secrets`.
    Secrets,
    /// Anonymous remote-source and pod credential checks.
    RemoteDatasets,
    /// `_check_image_reference`.
    ImageReference,
    /// `_check_dns`.
    Dns,
    /// `_check_network_policies`.
    NetworkPolicies,
    /// `_check_kueue_queue`.
    KueueQueue,
    /// `_check_configmap_size`.
    ConfigmapSize,
    /// `_check_dry_run`.
    DryRun,
    /// `_check_pod_security_admission`.
    PodSecurityAdmission,
    /// `_check_tolerations`.
    Tolerations,
}

impl CheckId {
    /// The name the dispatcher gives a result when the check raises
    /// (`_run_check`'s title-cased function name).
    fn error_name(self) -> &'static str {
        match self {
            Self::KubernetesVersion => "Kubernetes Version",
            Self::JobsetCrd => "Jobset Crd",
            Self::RbacPermissions => "Rbac Permissions",
            Self::JobsetController => "Jobset Controller",
            Self::ServiceAccount => "Service Account",
            Self::NodeResources => "Node Resources",
            Self::NodeSelectorMatch => "Node Selector Match",
            Self::PerNodeSchedulability => "Per Node Schedulability",
            Self::ResourceQuotas => "Resource Quotas",
            Self::MemoryEstimation => "Memory Estimation",
            Self::Secrets => "Secrets",
            Self::RemoteDatasets => "Remote Datasets",
            Self::ImageReference => "Image Reference",
            Self::Dns => "Dns",
            Self::NetworkPolicies => "Network Policies",
            Self::KueueQueue => "Kueue Queue",
            Self::ConfigmapSize => "Configmap Size",
            Self::DryRun => "Dry Run",
            Self::PodSecurityAdmission => "Pod Security Admission",
            Self::Tolerations => "Tolerations",
        }
    }

    /// Schedule the check against the checker.
    fn schedule<'s, 'a>(self, checker: &'s OperatorPreflightChecker<'a>) -> ScheduledCheck<'s> {
        let future: CheckFuture<'s> = match self {
            Self::KubernetesVersion => Box::pin(checker.check_kubernetes_version()),
            Self::JobsetCrd => Box::pin(checker.check_jobset_crd()),
            Self::RbacPermissions => Box::pin(checker.check_rbac_permissions()),
            Self::JobsetController => Box::pin(checker.check_jobset_controller()),
            Self::ServiceAccount => Box::pin(checker.check_service_account()),
            Self::NodeResources => Box::pin(checker.check_node_resources()),
            Self::NodeSelectorMatch => Box::pin(checker.check_node_selector_match()),
            Self::PerNodeSchedulability => Box::pin(checker.check_per_node_schedulability()),
            Self::ResourceQuotas => Box::pin(checker.check_resource_quotas()),
            Self::MemoryEstimation => Box::pin(checker.check_memory_estimation()),
            Self::Secrets => Box::pin(checker.check_secrets()),
            Self::RemoteDatasets => Box::pin(checker.check_remote_datasets()),
            Self::ImageReference => Box::pin(checker.check_image_reference()),
            Self::Dns => Box::pin(checker.check_dns()),
            Self::NetworkPolicies => Box::pin(checker.check_network_policies()),
            Self::KueueQueue => Box::pin(checker.check_kueue_queue()),
            Self::ConfigmapSize => Box::pin(checker.check_configmap_size()),
            Self::DryRun => Box::pin(checker.check_dry_run()),
            Self::PodSecurityAdmission => Box::pin(checker.check_pod_security_admission()),
            Self::Tolerations => Box::pin(checker.check_tolerations()),
        };
        ScheduledCheck {
            error_name: self.error_name(),
            future,
        }
    }
}

/// The `ApiResource` for an external custom resource (JobSet, Kueue
/// LocalQueue).
pub(crate) fn custom_resource(group: &str, version: &str, kind: &str, plural: &str) -> ApiResource {
    ApiResource::from_gvk_with_plural(&GroupVersionKind::gvk(group, version, kind), plural)
}

/// A cluster-scoped dynamic API client for the custom resource.
pub(crate) fn cluster_custom_api(
    client: &kube::Client,
    resource: &ApiResource,
) -> kube::Api<DynamicObject> {
    kube::Api::all_with(client.clone(), resource)
}

/// A namespaced dynamic API client for the custom resource.
pub(crate) fn namespaced_custom_api(
    client: &kube::Client,
    namespace: &str,
    resource: &ApiResource,
) -> kube::Api<DynamicObject> {
    kube::Api::namespaced_with(client.clone(), namespace, resource)
}

/// Run the whole pre-flight suite for one admitted workload.
///
/// This is the create handler's entry point: it builds
/// an [`OperatorPreflightChecker`] over the handler's client and clock, with
/// the manifest-affecting operator settings read from the process environment
/// (the same source the Python `K8sEnvironment` singleton reads). Check
/// failures are reported in-band in the returned report — this function
/// returns `Err` only for request-validation failures, of which there are
/// currently none; the `Result` keeps the failure channel explicit for the
/// caller.
///
/// The clock is the bare [`Clock`] seam plus an optional UTC anchor: deadlines
/// use monotonic time, while apiserver deletion timestamps require the anchored
/// UTC projection supplied by the production caller.
pub async fn run_preflight(
    client: &kube::Client,
    clock: Rc<dyn Clock>,
    utc_now_ns: i64,
    utc_anchor: Option<UtcMonotonicAnchor>,
    request: PreflightRequest<'_>,
    timeout: Duration,
) -> Result<PreflightReport, PreflightError> {
    let checker = OperatorPreflightChecker::new(
        client.clone(),
        clock,
        utc_now_ns,
        ManifestEnvironment::from_env(),
        request,
    )
    .with_utc_anchor(utc_anchor);
    Ok(checker.run_all(timeout).await)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use aiperf_core::clock::SimClock;
    use aiperf_core::clock::drive_sim_body;

    use super::*;

    /// The `_run_check` error-name derivation
    /// (`check_fn.__name__.removeprefix("_check_").replace("_", " ").title()`)
    /// is user-visible through the failure summary, so lock all twenty.
    #[test]
    fn error_names_match_python_title_casing() {
        let expected = [
            (CheckId::KubernetesVersion, "Kubernetes Version"),
            (CheckId::JobsetCrd, "Jobset Crd"),
            (CheckId::RbacPermissions, "Rbac Permissions"),
            (CheckId::JobsetController, "Jobset Controller"),
            (CheckId::ServiceAccount, "Service Account"),
            (CheckId::NodeResources, "Node Resources"),
            (CheckId::NodeSelectorMatch, "Node Selector Match"),
            (CheckId::PerNodeSchedulability, "Per Node Schedulability"),
            (CheckId::ResourceQuotas, "Resource Quotas"),
            (CheckId::MemoryEstimation, "Memory Estimation"),
            (CheckId::Secrets, "Secrets"),
            (CheckId::RemoteDatasets, "Remote Datasets"),
            (CheckId::ImageReference, "Image Reference"),
            (CheckId::Dns, "Dns"),
            (CheckId::NetworkPolicies, "Network Policies"),
            (CheckId::KueueQueue, "Kueue Queue"),
            (CheckId::ConfigmapSize, "Configmap Size"),
            (CheckId::DryRun, "Dry Run"),
            (CheckId::PodSecurityAdmission, "Pod Security Admission"),
            (CheckId::Tolerations, "Tolerations"),
        ];
        for (id, name) in expected {
            assert_eq!(id.error_name(), name);
        }
    }

    /// The twenty check function names in tier order, including Remote Datasets once.
    const CHECK_NAMES: [&str; 20] = [
        "_check_kubernetes_version",
        "_check_jobset_crd",
        "_check_rbac_permissions",
        "_check_jobset_controller",
        "_check_service_account",
        "_check_node_resources",
        "_check_node_selector_match",
        "_check_per_node_schedulability",
        "_check_resource_quotas",
        "_check_memory_estimation",
        "_check_secrets",
        "_check_remote_datasets",
        "_check_image_reference",
        "_check_dns",
        "_check_network_policies",
        "_check_kueue_queue",
        "_check_configmap_size",
        "_check_dry_run",
        "_check_pod_security_admission",
        "_check_tolerations",
    ];

    /// Synthetic check behavior for the orchestration tests (the Python suite
    /// monkeypatches the check methods with `AsyncMock`s).
    enum Behavior {
        /// Return PASS named after the check function.
        Pass,
        /// Return FAIL named after the check function.
        Fail,
        /// Never complete.
        Stall,
    }

    fn synthetic(
        name: &'static str,
        behavior: Behavior,
        ran: Rc<RefCell<Vec<&'static str>>>,
    ) -> ScheduledCheck<'static> {
        ScheduledCheck {
            error_name: name,
            future: Box::pin(async move {
                ran.borrow_mut().push(name);
                match behavior {
                    Behavior::Pass => Ok(CheckResult::new(name, CheckStatus::Pass, "ok")),
                    Behavior::Fail => Ok(CheckResult::new(name, CheckStatus::Fail, "denied")),
                    Behavior::Stall => std::future::pending().await,
                }
            }),
        }
    }

    /// Build the full synthetic tier layout; `failures` names the checks that
    /// fail, `stalled` the checks that never complete.
    fn synthetic_tiers(
        failures: &[&str],
        stalled: &[&str],
        ran: &Rc<RefCell<Vec<&'static str>>>,
    ) -> (
        Vec<ScheduledCheck<'static>>,
        ScheduledCheck<'static>,
        Vec<ScheduledCheck<'static>>,
    ) {
        let build = |name: &'static str| {
            let behavior = if failures.contains(&name) {
                Behavior::Fail
            } else if stalled.contains(&name) {
                Behavior::Stall
            } else {
                Behavior::Pass
            };
            synthetic(name, behavior, ran.clone())
        };
        let tier1 = CHECK_NAMES[..2].iter().map(|name| build(name)).collect();
        let tier2 = build(CHECK_NAMES[2]);
        let tier3 = CHECK_NAMES[3..].iter().map(|name| build(name)).collect();
        (tier1, tier2, tier3)
    }

    /// Every check preserves its result and its timing.
    #[test]
    fn all_checks_preserve_results_and_timing() {
        let sim = Rc::new(SimClock::new());
        let clock: Rc<dyn Clock> = sim.clone();
        let ran = Rc::new(RefCell::new(Vec::new()));
        let (tier1, tier2, tier3) = synthetic_tiers(&[], &[], &ran);
        let results = drive_sim_body(sim, async move {
            run_tiers(&clock, Duration::from_secs(5), tier1, tier2, tier3).await
        });
        assert!(results.passed());
        let names: Vec<&str> = results.checks.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names[..3], CHECK_NAMES[..3]);
        assert_eq!(
            names.iter().collect::<std::collections::BTreeSet<_>>(),
            CHECK_NAMES
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
        );
        assert!(results.checks.iter().all(|c| c.duration_ms.is_some()));
        let mut ran_sorted = ran.borrow().clone();
        ran_sorted.sort_unstable();
        let mut expected = CHECK_NAMES.to_vec();
        expected.sort_unstable();
        assert_eq!(ran_sorted, expected);
    }

    /// A blocking tier's failure short-circuits the remaining tiers.
    #[test]
    fn blocking_tiers_short_circuit() {
        for failed_index in 0..3 {
            let sim = Rc::new(SimClock::new());
            let clock: Rc<dyn Clock> = sim.clone();
            let ran = Rc::new(RefCell::new(Vec::new()));
            let (tier1, tier2, tier3) = synthetic_tiers(&[CHECK_NAMES[failed_index]], &[], &ran);
            let results = drive_sim_body(sim, async move {
                run_tiers(&clock, Duration::from_secs(5), tier1, tier2, tier3).await
            });
            assert!(!results.passed());
            assert_eq!(results.checks.len(), failed_index + 1);
            for skipped in &CHECK_NAMES[failed_index + 1..] {
                assert!(
                    !ran.borrow().contains(skipped),
                    "{skipped} must not run after a blocking failure"
                );
            }
        }
    }

    /// A blocking tier that times out fails.
    #[test]
    fn blocking_tier_timeout_fails() {
        let sim = Rc::new(SimClock::new());
        let clock: Rc<dyn Clock> = sim.clone();
        let ran = Rc::new(RefCell::new(Vec::new()));
        let (tier1, tier2, tier3) = synthetic_tiers(&[], &[CHECK_NAMES[0]], &ran);
        let results = drive_sim_body(sim, async move {
            run_tiers(&clock, Duration::ZERO, tier1, tier2, tier3).await
        });
        assert!(!results.passed());
        let last = results.checks.last().unwrap();
        assert_eq!(last.name, "Preflight Timeout");
        assert_eq!(last.status, CheckStatus::Fail);
        assert_eq!(last.message, "Pre-flight checks timed out after 0s");
        assert_eq!(last.hints, [TIMEOUT_HINT]);
        for name in &CHECK_NAMES[1..] {
            assert!(
                !ran.borrow().contains(name),
                "{name} must not run after the tier-1 timeout"
            );
        }
    }

    /// Results from checks that already completed are collected even when the
    /// budget is exhausted mid-flight; the pending count is reported.
    #[test]
    fn concurrent_timeout_retains_completed_results() {
        let sim = Rc::new(SimClock::new());
        let clock: Rc<dyn Clock> = sim.clone();
        let ran = Rc::new(RefCell::new(Vec::new()));
        let (tier1, tier2, tier3) = synthetic_tiers(&[], &["_check_dns"], &ran);
        let results = drive_sim_body(sim, async move {
            run_tiers(&clock, Duration::from_secs(5), tier1, tier2, tier3).await
        });
        assert!(results.passed());
        assert_eq!(results.checks.len(), CHECK_NAMES.len());
        let (last, rest) = results.checks.split_last().unwrap();
        let names: std::collections::BTreeSet<&str> =
            rest.iter().map(|c| c.name.as_str()).collect();
        let expected: std::collections::BTreeSet<&str> = CHECK_NAMES
            .iter()
            .copied()
            .filter(|name| *name != "_check_dns")
            .collect();
        assert_eq!(names, expected);
        assert_eq!(last.name, "Preflight Timeout");
        assert_eq!(last.status, CheckStatus::Warn);
        assert!(
            last.message.contains("1 check(s) did not complete"),
            "{}",
            last.message
        );
        assert_eq!(
            last.message,
            "Pre-flight checks timed out after 5s; 1 check(s) did not complete"
        );
    }

    /// A transient error downgrades the check to WARN; anything else is FAIL.
    #[test]
    fn dispatch_preserves_exception_classification() {
        let sim = Rc::new(SimClock::new());
        let clock: Rc<dyn Clock> = sim.clone();
        let transient = PreflightError::Client(kube::Error::ReadEvents(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "x",
        )));
        let permanent = PreflightError::InvalidQuantity {
            kind: "CPU",
            value: "bogus".to_owned(),
        };
        for (error, expected) in [
            (transient, CheckStatus::Warn),
            (permanent, CheckStatus::Fail),
        ] {
            let result = drive_sim_body(sim.clone(), async {
                run_check(
                    &clock,
                    "Dns",
                    Box::pin(async move { Err(error) }) as CheckFuture<'static>,
                )
                .await
            });
            assert_eq!(result.status, expected);
            assert_eq!(result.name, "Dns");
            assert!(result.message.starts_with("Check failed with error: "));
        }
    }
}
