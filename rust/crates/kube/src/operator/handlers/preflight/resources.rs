// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Resource-related pre-flight checks (nodes, quotas, memory estimation,
//! tolerations).
//!
//! Ports the Python AIPerf operator's `preflight._resources`, plus the shared helpers from
//! `preflight._common` that only this module and `capacity` use
//! (`_is_node_ready_typed`, `controller_resource_requirements`).

use std::collections::BTreeMap;
use std::rc::Rc;
use std::time::Duration;

use crate::operator::objects::environment::ManifestEnvironment;
use crate::operator::objects::resource_quota::{
    format_cpu, format_memory, parse_cpu, parse_memory_bytes, parse_memory_gib,
};
use aiperf_core::clock::Clock;
use k8s_openapi::api::core::v1::{Node, ResourceQuota};
use kube::api::ListParams;
use serde_json::Value;

use crate::operator::handlers::preflight::capacity::{node_free, requested_by_node};
use crate::operator::handlers::preflight::checker::OperatorPreflightChecker;
use crate::operator::handlers::preflight::error::{PreflightError, is_cluster_client_error};
use crate::operator::handlers::preflight::models::{CheckResult, CheckStatus};

/// Total controller-pod CPU cores and memory GiB: the native controller container plus its results
/// sidecar (`CONTROLLER_RESOURCE_KEYS = ("SYSTEM_CONTROLLER", "RESULTS_SIDECAR")`).
pub(crate) fn controller_resource_requirements(
    environment: &ManifestEnvironment,
) -> Result<(f64, f64), PreflightError> {
    let mut cpu = 0.0;
    let mut memory = 0.0;
    for settings in [&environment.system_controller, &environment.results_sidecar] {
        cpu += parse_cpu(&settings.cpu).ok_or_else(|| PreflightError::InvalidQuantity {
            kind: "CPU",
            value: settings.cpu.clone(),
        })?;
        memory +=
            parse_memory_gib(&settings.memory).ok_or_else(|| PreflightError::InvalidQuantity {
                kind: "memory",
                value: settings.memory.clone(),
            })?;
    }
    Ok((cpu, memory))
}

/// The worker pod's configured CPU cores and memory GiB
/// (`K8sEnvironment.WORKER_POD`).
pub(crate) fn worker_resource_requirements(
    environment: &ManifestEnvironment,
) -> Result<(f64, f64), PreflightError> {
    let cpu =
        parse_cpu(&environment.worker_pod.cpu).ok_or_else(|| PreflightError::InvalidQuantity {
            kind: "CPU",
            value: environment.worker_pod.cpu.clone(),
        })?;
    let memory = parse_memory_gib(&environment.worker_pod.memory).ok_or_else(|| {
        PreflightError::InvalidQuantity {
            kind: "memory",
            value: environment.worker_pod.memory.clone(),
        }
    })?;
    Ok((cpu, memory))
}

/// Check if a typed `V1Node` indicates Ready status.
pub(crate) fn is_node_ready(node: &Node) -> bool {
    let Some(status) = node.status.as_ref() else {
        return false;
    };
    status.conditions.as_ref().is_some_and(|conditions| {
        conditions
            .iter()
            .any(|condition| condition.type_ == "Ready" && condition.status == "True")
    })
}

/// Return true if a single toleration tolerates a (key, effect) taint.
///
/// Implements the K8s toleration matching rules used by the scheduler:
/// `operator=Exists` with an empty key tolerates all taints (and may further
/// scope by effect); `operator=Exists` with a key tolerates any taint with
/// that key; `operator=Equal` (or unset, the default) requires a key match;
/// an empty effect on the toleration matches any effect. Value matching is
/// intentionally loose — capacity-planning preflight only needs to know
/// whether the *node* is potentially usable, not whether a specific pod will
/// actually land. Conservative on the FAIL side.
pub(crate) fn toleration_matches_taint(
    toleration: &Value,
    taint_key: &str,
    taint_effect: &str,
) -> bool {
    let operator = toleration
        .get("operator")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .unwrap_or("Equal");
    let toleration_key = toleration.get("key").and_then(Value::as_str).unwrap_or("");
    let toleration_effect = toleration
        .get("effect")
        .and_then(Value::as_str)
        .unwrap_or("");

    if operator == "Exists" && toleration_key.is_empty() {
        // Tolerates all taints (optionally scoped by effect).
        return toleration_effect.is_empty() || toleration_effect == taint_effect;
    }
    if toleration_key != taint_key {
        return false;
    }
    toleration_effect.is_empty() || toleration_effect == taint_effect
}

/// Return true if the node's NoSchedule/NoExecute taints are all tolerated.
/// PreferNoSchedule is treated as schedulable (it's
/// a soft preference).
pub(crate) fn node_is_schedulable_for(node: &Node, tolerations: &[Value]) -> bool {
    let taints = node
        .spec
        .as_ref()
        .and_then(|spec| spec.taints.as_deref())
        .unwrap_or(&[]);
    for taint in taints {
        let effect = taint.effect.as_str();
        if effect != "NoSchedule" && effect != "NoExecute" {
            continue;
        }
        let key = taint.key.as_str();
        if !tolerations
            .iter()
            .any(|toleration| toleration_matches_taint(toleration, key, effect))
        {
            return false;
        }
    }
    true
}

/// Return true if the node's labels satisfy every nodeSelector entry.
pub(crate) fn node_matches_selector(node: &Node, node_selector: &BTreeMap<String, String>) -> bool {
    if node_selector.is_empty() {
        return true;
    }
    let labels = node.metadata.labels.as_ref();
    node_selector
        .iter()
        .all(|(key, value)| labels.and_then(|l| l.get(key)) == Some(value))
}

/// Nodes that are Ready, tolerate their own taints, and match the selector.
pub(crate) fn matching_schedulable_nodes<'n>(
    nodes: &'n [Node],
    node_selector: &BTreeMap<String, String>,
    tolerations: &[Value],
) -> Vec<&'n Node> {
    nodes
        .iter()
        .filter(|node| {
            is_node_ready(node)
                && node_is_schedulable_for(node, tolerations)
                && node_matches_selector(node, node_selector)
        })
        .collect()
}

/// Parse a Kubernetes memory string to MiB (`parse_memory_mib`): bytes ÷
/// 1 MiB, rounded down but never to zero for a nonzero input (a sub-MiB
/// request still needs a page).
fn parse_memory_mib(value: &str) -> Option<i64> {
    let total_bytes = parse_memory_bytes(value)?;
    if total_bytes <= 0.0 {
        return Some(0);
    }
    #[allow(clippy::cast_possible_truncation)]
    Some(((total_bytes / 1024f64.powi(2)) as i64).max(1))
}

/// The memory ceiling a rendered JobSet container actually has.
///
/// The two are not interchangeable, and the check that consumes this must not
/// conflate them: `burstable` — the default `resourceMode` — renders requests
/// only, deliberately, "so a container can burst beyond its reservation without
/// being OOM-killed" (the `operator-objects` environment renderer). Reporting a
/// request as a limit warns about an OOM kill that the chosen mode exists to
/// prevent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemoryCeiling {
    /// A real `resources.limits.memory`.
    Limit(i64),
    /// No limit is set; the value is the `resources.requests.memory`
    /// reservation.
    Request(i64),
}

/// Whether `peak` reaches the port's warning threshold against `ceiling_mib`.
///
/// Python compares unbounded ints (`peak * 100 > ceiling * 85`); `u128` keeps
/// the port exact for any representable MiB value. One definition, so the two
/// ceiling kinds cannot drift apart on the threshold.
#[must_use]
fn peak_reaches_ceiling(peak: u64, ceiling_mib: i64) -> bool {
    u128::from(peak) * 100 > (ceiling_mib as u128) * 85
}

/// Read one rendered JobSet container's memory ceiling without Config-v2.
/// Walks
/// `spec.replicatedJobs[].template.spec.template.spec.containers[]` looking
/// for `container_name`; a container with no parseable limit (or request)
/// yields `None`.
pub(crate) fn jobset_memory_ceiling_mib(
    manifest: &Value,
    container_name: &str,
) -> Option<MemoryCeiling> {
    let replicated_jobs = manifest.get("spec")?.get("replicatedJobs")?.as_array()?;
    for replicated_job in replicated_jobs {
        let Some(template) = replicated_job.get("template") else {
            continue;
        };
        let containers = template
            .get("spec")
            .and_then(|pod_spec| pod_spec.get("template"))
            .and_then(|template_spec| template_spec.get("spec"))
            .and_then(|workload_spec| workload_spec.get("containers"))
            .and_then(Value::as_array);
        let Some(containers) = containers else {
            continue;
        };
        for container in containers {
            if container.get("name").and_then(Value::as_str) != Some(container_name) {
                continue;
            }
            let resources = container
                .get("resources")
                .filter(|value| value.is_object())?;
            let limits = resources.get("limits").filter(|value| value.is_object());
            let requests = resources.get("requests");
            // Prefer a real limit; fall back to the request, carrying which one
            // this is as the constructor so the warning can name it correctly.
            // The annotation coerces both fn items to one fn pointer type.
            let (source, ceiling): (&Value, fn(i64) -> MemoryCeiling) = match limits {
                Some(limits) => (limits, MemoryCeiling::Limit),
                None => (requests?, MemoryCeiling::Request),
            };
            let memory = source.get("memory").and_then(Value::as_str)?;
            return parse_memory_mib(memory).map(ceiling);
        }
    }
    None
}

/// Python's `f"{value:,}"` thousands grouping for non-negative integers
/// (used by the ConfigMap size message).
pub(crate) fn format_thousands(value: usize) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, c) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Free and allocatable CPU/mem summed over Ready, placement-eligible nodes
/// (`_CapacityTotals` in the Python strict-mode change this ports).
#[derive(Clone, Copy, Debug)]
struct CapacityTotals {
    /// Ready nodes whose taints are tolerated.
    ready_nodes: usize,
    /// Ready nodes excluded for untolerated NoSchedule/NoExecute taints.
    skipped_tainted: usize,
    /// Allocatable minus running-pod requests, CPU cores.
    free_cpu: f64,
    /// Allocatable minus running-pod requests, memory GiB.
    free_memory: f64,
    /// Raw allocatable, CPU cores.
    allocatable_cpu: f64,
    /// Raw allocatable, memory GiB.
    allocatable_memory: f64,
    /// Whether running-pod requests were subtracted (false ⇒ free == allocatable).
    free_known: bool,
}

impl CapacityTotals {
    /// True when even total allocatable cannot fit the requirement.
    fn allocatable_shortfall(&self, required_cpu: f64, required_mem: f64) -> bool {
        required_cpu > self.allocatable_cpu || required_mem > self.allocatable_memory
    }

    /// True when currently-free capacity cannot fit the requirement.
    fn free_shortfall(&self, required_cpu: f64, required_mem: f64) -> bool {
        required_cpu > self.free_cpu || required_mem > self.free_memory
    }
}

/// The outcome of one capacity read: the summed totals, or the WARN the
/// caller surfaces directly when the node list is unavailable or empty.
type CapacityRead = Result<CapacityTotals, CheckResult>;

/// Poll `sample` across the strict confirmation window on `clock`.
///
/// A free function (not a method) so tests drive the loop with scripted
/// samples under a `SimClock` — no apiserver needed. Any fitting sample
/// proves the shortfall is not stable; `None` means the node list could not
/// be read during the window (shortfall not provable — the caller falls back
/// to the WARN path with its original totals). The final sample lands exactly
/// at the window edge: a shortfall at t=10 of a 12s window must not reject a
/// node recovering at t=11 without observing the window's last instant.
async fn observe_window(
    clock: &Rc<dyn Clock>,
    required_cpu: f64,
    required_mem: f64,
    window_seconds: f64,
    poll_interval: Duration,
    mut sample: impl AsyncFnMut() -> Result<CapacityRead, PreflightError>,
) -> Result<Option<(CapacityTotals, bool)>, PreflightError> {
    let window_ns = (window_seconds.max(0.0) * 1e9) as i64;
    let deadline_ns = clock.now_ns().saturating_add(window_ns);
    loop {
        let totals = match sample().await? {
            Ok(totals) => totals,
            // Unreadable node list: shortfall not provable.
            Err(_) => return Ok(None),
        };
        if !totals.allocatable_shortfall(required_cpu, required_mem) {
            return Ok(Some((totals, true)));
        }
        let remaining_ns = deadline_ns.saturating_sub(clock.now_ns());
        if remaining_ns <= 0 {
            return Ok(Some((totals, false)));
        }
        let step = poll_interval.min(Duration::from_nanos(remaining_ns as u64));
        clock.clone().sleep(step.as_nanos() as i64).await;
    }
}

impl OperatorPreflightChecker<'_> {
    /// Sum free and allocatable capacity over Ready, untainted-for-us nodes
    /// (`_capacity_totals`).
    async fn capacity_totals(&self, tolerations: &[Value]) -> Result<CapacityRead, PreflightError> {
        let api = kube::Api::<Node>::all(self.client.clone());
        let nodes = match api.list(&ListParams::default()).await {
            Ok(list) => list.items,
            Err(error) if is_cluster_client_error(&error) => {
                return Ok(Err(CheckResult::new(
                    "Node Resources",
                    CheckStatus::Warn,
                    format!("Could not check node resources: {error}"),
                )));
            }
            Err(error) => return Err(error.into()),
        };
        if nodes.is_empty() {
            return Ok(Err(CheckResult::new(
                "Node Resources",
                CheckStatus::Warn,
                "No nodes found in cluster",
            )));
        }

        let requested = requested_by_node(&self.client).await?;

        let mut totals = CapacityTotals {
            ready_nodes: 0,
            skipped_tainted: 0,
            free_cpu: 0.0,
            free_memory: 0.0,
            allocatable_cpu: 0.0,
            allocatable_memory: 0.0,
            free_known: requested.is_some(),
        };
        for node in &nodes {
            if !is_node_ready(node) {
                continue;
            }
            if !node_is_schedulable_for(node, tolerations) {
                totals.skipped_tainted += 1;
                continue;
            }
            totals.ready_nodes += 1;
            let (cpu, memory) = node_free(node, requested.as_ref())?;
            totals.free_cpu += cpu;
            totals.free_memory += memory;
            let (alloc_cpu, alloc_memory) = node_free(node, None)?;
            totals.allocatable_cpu += alloc_cpu;
            totals.allocatable_memory += alloc_memory;
        }
        Ok(Ok(totals))
    }

    /// Total CPU cores / memory GiB the benchmark needs (controller + workers)
    /// (`_required_capacity`).
    fn required_capacity(&self) -> Result<(f64, f64), PreflightError> {
        let (ctrl_cpu, ctrl_mem) = controller_resource_requirements(&self.environment)?;
        let (worker_cpu, worker_mem) = worker_resource_requirements(&self.environment)?;
        let num_pods = self.request.num_pods as f64;
        Ok((
            ctrl_cpu + worker_cpu * num_pods,
            ctrl_mem + worker_mem * num_pods,
        ))
    }

    /// The strict-mode FAIL for a capacity shortfall that no sample across
    /// the observation window could fit (`_provable_capacity_failure`).
    fn provable_capacity_failure(
        totals: &CapacityTotals,
        required_cpu: f64,
        required_mem: f64,
        window_seconds: f64,
    ) -> CheckResult {
        let tainted_suffix = if totals.skipped_tainted > 0 {
            format!(" ({} tainted node(s) excluded)", totals.skipped_tainted)
        } else {
            String::new()
        };
        CheckResult::new(
            "Node Resources",
            CheckStatus::Fail,
            format!(
                "Cluster cannot fit this benchmark (no sample across a {window_seconds:.0}s observation window could fit it). Need {} CPU, {} mem but only {} CPU, {} mem allocatable across {} schedulable node(s){tainted_suffix}. Failing fast because AIPERF_PREFLIGHT_STRICT_RESOURCES=true.",
                format_cpu(required_cpu),
                format_memory(required_mem),
                format_cpu(totals.allocatable_cpu),
                format_memory(totals.allocatable_memory),
                totals.ready_nodes,
            ),
        )
        .with_hints(vec![
            "Reduce worker count or add cluster capacity".to_owned(),
            "Unset AIPERF_PREFLIGHT_STRICT_RESOURCES to only warn".to_owned(),
        ])
    }

    /// Poll node capacity across the strict confirmation window
    /// (`_observe_capacity_window`).
    ///
    /// Advertised allocatable oscillates under the CI test floor (kubelet
    /// re-asserts real capacity between the reconciler's 5s re-applications)
    /// and recovers when tainted/NotReady nodes heal, so two endpoint samples
    /// can both land in lowered windows even while capacity recovers in
    /// between. Poll instead: any fitting sample proves the shortfall is not
    /// stable and downgrades to the normal WARN/PASS evaluation on those
    /// totals; a FAIL is produced only when NO sample across the window fits.
    ///
    /// Returns `Some((totals, recovered))` — totals from the first fitting
    /// sample when recovered, else the last sample — or `None` when the node
    /// list could not be read during the window (shortfall not provable; the
    /// caller falls back to the WARN path with its original totals).
    async fn observe_capacity_window(
        &self,
        tolerations: &[Value],
        required_cpu: f64,
        required_mem: f64,
    ) -> Result<Option<(CapacityTotals, bool)>, PreflightError> {
        /// Poll cadence inside the window (the Python port's 2.5s).
        const POLL_INTERVAL: Duration = Duration::from_millis(2500);
        observe_window(
            &self.clock,
            required_cpu,
            required_mem,
            self.request.strict_confirm_seconds,
            POLL_INTERVAL,
            async || self.capacity_totals(tolerations).await,
        )
        .await
    }

    /// Check aggregate free CPU/mem across schedulable Ready nodes.
    ///
    /// Nodes carrying NoSchedule/NoExecute taints that aren't tolerated by the
    /// authored tolerations are excluded from the capacity sum, and
    /// `allocatable` is reduced by what Running pods already requested — a
    /// fully-booked cluster must not report PASS only to leave every AIPerf
    /// pod Pending.
    ///
    /// Strict mode (`AIPERF_PREFLIGHT_STRICT_RESOURCES`, forwarded per request)
    /// FAILs only when NO sample across a bounded observation window can fit
    /// the job: capacity is polled for
    /// `AIPERF_PREFLIGHT_STRICT_CONFIRM_SECONDS`, and any fitting sample (a
    /// test floor restored between kubelet re-assertions, a recovering
    /// NotReady/tainted node, an autoscaler mid-scale-up) downgrades to the
    /// normal WARN/PASS evaluation instead of permanently rejecting the job.
    pub async fn check_node_resources(&self) -> Result<CheckResult, PreflightError> {
        if let Some(skip) = self.resource_mode_skip("Node Resources") {
            return Ok(skip);
        }

        let tolerations = &self.request.pod_template.tolerations;
        let mut totals = match self.capacity_totals(tolerations).await? {
            Ok(totals) => totals,
            Err(warn) => return Ok(warn),
        };

        let (required_cpu, required_mem) = self.required_capacity()?;

        if self.request.strict_resources
            && totals.allocatable_shortfall(required_cpu, required_mem)
            && let Some((observed, recovered)) = self
                .observe_capacity_window(tolerations, required_cpu, required_mem)
                .await?
        {
            totals = observed;
            if !recovered {
                return Ok(Self::provable_capacity_failure(
                    &totals,
                    required_cpu,
                    required_mem,
                    self.request.strict_confirm_seconds,
                ));
            }
        }

        let tainted_suffix = if totals.skipped_tainted > 0 {
            format!(" ({} tainted node(s) excluded)", totals.skipped_tainted)
        } else {
            String::new()
        };
        let capacity_label = if totals.free_known {
            "free"
        } else {
            "allocatable"
        };
        let unknown_suffix = if totals.free_known {
            ""
        } else {
            " (could not list running pods; showing total allocatable, not free)"
        };

        if totals.ready_nodes == 0 {
            return Ok(CheckResult::new(
                "Node Resources",
                CheckStatus::Warn,
                format!("No Ready, schedulable nodes available{tainted_suffix}"),
            )
            .with_hints(vec![
                "Add tolerations or untaint nodes".to_owned(),
                "Check node Ready condition".to_owned(),
            ]));
        }

        if totals.free_shortfall(required_cpu, required_mem) {
            return Ok(CheckResult::new(
                "Node Resources",
                CheckStatus::Warn,
                format!(
                    "Cluster may not have enough resources. Need {} CPU, {} mem but only {} CPU, {} mem {} across {} schedulable node(s){}{}.",
                    format_cpu(required_cpu),
                    format_memory(required_mem),
                    format_cpu(totals.free_cpu),
                    format_memory(totals.free_memory),
                    capacity_label,
                    totals.ready_nodes,
                    tainted_suffix,
                    unknown_suffix
                ),
            )
            .with_hints(vec![
                "Reduce worker count or add cluster capacity".to_owned(),
            ]));
        }

        Ok(CheckResult::new(
            "Node Resources",
            CheckStatus::Pass,
            format!(
                "Cluster has sufficient resources ({} schedulable nodes, {} CPU, {} {} mem){}{}",
                totals.ready_nodes,
                format_cpu(totals.free_cpu),
                format_memory(totals.free_memory),
                capacity_label,
                tainted_suffix,
                unknown_suffix
            ),
        ))
    }

    /// Verify matching Ready nodes exist for the nodeSelector.
    pub async fn check_node_selector_match(&self) -> Result<CheckResult, PreflightError> {
        let node_selector = &self.request.pod_template.node_selector;
        if node_selector.is_empty() {
            return Ok(CheckResult::new(
                "Node Selector Match",
                CheckStatus::Skip,
                "No nodeSelector specified",
            ));
        }

        let api = kube::Api::<Node>::all(self.client.clone());
        let nodes = match api.list(&ListParams::default()).await {
            Ok(list) => list.items,
            Err(error) if is_cluster_client_error(&error) => {
                return Ok(CheckResult::new(
                    "Node Selector Match",
                    CheckStatus::Warn,
                    format!("Could not check node selectors: {error}"),
                ));
            }
            Err(error) => return Err(error.into()),
        };

        let matching = nodes
            .iter()
            .filter(|node| is_node_ready(node) && node_matches_selector(node, node_selector))
            .count();

        if matching == 0 {
            // Python joins the nodeSelector dict in CR-declaration order; the
            // typed port stores it in a `BTreeMap`, so the labels list in
            // sorted order. The set equality the message asserts is
            // unchanged.
            let selector_str = node_selector
                .iter()
                .map(|(key, value)| format!("{key}={value}"))
                .collect::<Vec<_>>()
                .join(", ");
            return Ok(CheckResult::new(
                "Node Selector Match",
                CheckStatus::Fail,
                format!(
                    "No node matches nodeSelector {{{selector_str}}}. Label nodes with: kubectl label node <name> {selector_str}"
                ),
            ));
        }

        Ok(CheckResult::new(
            "Node Selector Match",
            CheckStatus::Pass,
            format!("{matching} node(s) match nodeSelector"),
        ))
    }

    /// Check that at least one matching Ready node can fit the largest pod.
    ///
    /// Two-phase: first a structural check against raw allocatable (a node
    /// too small to ever hold one pod is a misconfiguration, not a transient
    /// booking), then — when the pod list is available — a free-capacity
    /// check that subtracts what's already requested by pods scheduled on the
    /// node.
    pub async fn check_per_node_schedulability(&self) -> Result<CheckResult, PreflightError> {
        if let Some(skip) = self.resource_mode_skip("Per-Node Schedulability") {
            return Ok(skip);
        }

        let api = kube::Api::<Node>::all(self.client.clone());
        let nodes = match api.list(&ListParams::default()).await {
            Ok(list) => list.items,
            Err(error) if is_cluster_client_error(&error) => {
                return Ok(CheckResult::new(
                    "Per-Node Schedulability",
                    CheckStatus::Warn,
                    format!("Could not check per-node schedulability: {error}"),
                ));
            }
            Err(error) => return Err(error.into()),
        };

        let (ctrl_cpu, ctrl_mem) = controller_resource_requirements(&self.environment)?;
        let (worker_cpu, worker_mem) = worker_resource_requirements(&self.environment)?;
        let max_pod_cpu = ctrl_cpu.max(worker_cpu);
        let max_pod_mem = ctrl_mem.max(worker_mem);

        let node_selector = &self.request.pod_template.node_selector;
        let tolerations = &self.request.pod_template.tolerations;
        let matching_nodes = matching_schedulable_nodes(&nodes, node_selector, tolerations);

        // `any(...)` short-circuits on the first fit; a malformed allocatable
        // on a later node is never evaluated once one fits, matching the
        // Python generator.
        let mut any_structural_fit = false;
        for node in &matching_nodes {
            let (cpu, memory) = node_free(node, None)?;
            if cpu >= max_pod_cpu && memory >= max_pod_mem {
                any_structural_fit = true;
                break;
            }
        }
        if !any_structural_fit {
            return Ok(CheckResult::new(
                "Per-Node Schedulability",
                CheckStatus::Fail,
                format!(
                    "No single node can fit the largest pod ({} CPU, {} mem). Add larger nodes or reduce pod resource requirements.",
                    format_cpu(max_pod_cpu),
                    format_memory(max_pod_mem)
                ),
            ));
        }

        if let Some(requested) = requested_by_node(&self.client).await? {
            let mut any_free_fit = false;
            for node in &matching_nodes {
                let (cpu, memory) = node_free(node, Some(&requested))?;
                if cpu >= max_pod_cpu && memory >= max_pod_mem {
                    any_free_fit = true;
                    break;
                }
            }
            if !any_free_fit {
                return Ok(CheckResult::new(
                    "Per-Node Schedulability",
                    CheckStatus::Warn,
                    format!(
                        "No node currently has enough free capacity for the largest pod ({} CPU, {} mem) once already-scheduled pods are accounted for.",
                        format_cpu(max_pod_cpu),
                        format_memory(max_pod_mem)
                    ),
                )
                .with_hints(vec![
                    "Pods will stay Pending until running workloads release capacity".to_owned(),
                    "Reduce worker count, free capacity, or add nodes".to_owned(),
                ]));
            }
        }

        Ok(CheckResult::new(
            "Per-Node Schedulability",
            CheckStatus::Pass,
            "At least one node can fit the largest pod",
        ))
    }

    /// Check if the deployment would exceed namespace resource quotas.
    pub async fn check_resource_quotas(&self) -> Result<CheckResult, PreflightError> {
        if let Some(skip) = self.resource_mode_skip("Resource Quotas") {
            return Ok(skip);
        }

        let api =
            kube::Api::<ResourceQuota>::namespaced(self.client.clone(), self.request.namespace);
        let initial_quotas = match api.list(&ListParams::default()).await {
            Ok(list) => list.items,
            // The Python catches only `ApiException` here; transport failures
            // propagate to the dispatcher's transient classification.
            Err(kube::Error::Api(_)) => {
                return Ok(CheckResult::new(
                    "Resource Quotas",
                    CheckStatus::Warn,
                    "Could not check resource quotas",
                ));
            }
            Err(error) => return Err(error.into()),
        };
        if initial_quotas.is_empty() {
            return Ok(CheckResult::new(
                "Resource Quotas",
                CheckStatus::Pass,
                "No resource quotas configured",
            ));
        }

        // Preserve the established environment-quantity validation even though
        // restart planning below uses the actual rendered JobSet geometry.
        controller_resource_requirements(&self.environment)?;
        worker_resource_requirements(&self.environment)?;
        let before = match super::quota_accounting::quota_accounting(
            &self.client,
            self.request.namespace,
            self.request.jobset,
            &self.clock,
            self.utc_anchor,
        )
        .await
        {
            Ok(accounting) => accounting,
            Err(error) => {
                return Ok(CheckResult::new(
                    "Resource Quotas",
                    CheckStatus::Warn,
                    format!("Could not check resource quotas: {error}"),
                ));
            }
        };
        let quotas = match api.list(&ListParams::default()).await {
            Ok(list) => list.items,
            Err(kube::Error::Api(_)) => {
                return Ok(CheckResult::new(
                    "Resource Quotas",
                    CheckStatus::Warn,
                    "Could not check resource quotas",
                ));
            }
            Err(error) => return Err(error.into()),
        };
        if quotas.is_empty() {
            return Ok(CheckResult::new(
                "Resource Quotas",
                CheckStatus::Pass,
                "No resource quotas configured",
            ));
        }

        // The second inventory brackets the quota read. Any owned Pod introduced
        // or mutated in between produces uncertainty instead of a false pass or
        // a duplicate charge against a different inventory.
        let accounting = match super::quota_accounting::quota_accounting(
            &self.client,
            self.request.namespace,
            self.request.jobset,
            &self.clock,
            self.utc_anchor,
        )
        .await
        {
            Ok(accounting) => accounting,
            Err(error) => {
                return Ok(CheckResult::new(
                    "Resource Quotas",
                    CheckStatus::Warn,
                    format!("Could not check resource quotas: {error}"),
                ));
            }
        };
        if before != accounting {
            let error = super::quota_accounting::ExistingQuotaError::SnapshotChanged;
            return Ok(CheckResult::new(
                "Resource Quotas",
                CheckStatus::Warn,
                format!("Could not check resource quotas: {error}"),
            ));
        }

        let mut violation = None;
        let mut uncertainty = None;
        let mut checked_quotas = 0;
        for quota in &quotas {
            let scope_matches = quota.spec.as_ref().map_or(Some(true), |spec| {
                super::quota_accounting::quota_scope_matches(spec, &accounting)
            });
            match scope_matches {
                Some(false) => continue,
                Some(true) => checked_quotas += 1,
                None => {
                    if uncertainty.is_none() {
                        uncertainty = Some(super::quota_accounting::ExistingQuotaError::Scoped);
                    }
                    continue;
                }
            }
            // Use spec.hard (set immediately on creation) rather than
            // status.hard (which may be empty until the quota controller
            // first reconciles).
            let hard: BTreeMap<String, String> = quota
                .spec
                .as_ref()
                .and_then(|spec| spec.hard.as_ref())
                .map(|hard| hard.iter().map(|(k, v)| (k.clone(), v.0.clone())).collect())
                .unwrap_or_default();
            let used: BTreeMap<String, String> = quota
                .status
                .as_ref()
                .and_then(|status| status.used.as_ref())
                .map(|used| used.iter().map(|(k, v)| (k.clone(), v.0.clone())).collect())
                .unwrap_or_default();
            match super::quota_accounting::incremental_quota_violation(&hard, &used, &accounting) {
                Ok(Some(found)) => {
                    if violation.is_none() {
                        violation = Some(found);
                    }
                }
                Ok(None) => {}
                Err(error) => {
                    if uncertainty.is_none() {
                        uncertainty = Some(error);
                    }
                }
            }
        }

        if let Some(violation) = violation {
            return Ok(CheckResult::new(
                "Resource Quotas",
                CheckStatus::Fail,
                format!(
                    "Benchmark would exceed {violation}. Request a quota increase or reduce worker count."
                ),
            ));
        }
        if let Some(error) = uncertainty {
            return Ok(CheckResult::new(
                "Resource Quotas",
                CheckStatus::Warn,
                format!("Could not check resource quotas: {error}"),
            ));
        }
        Ok(CheckResult::new(
            "Resource Quotas",
            CheckStatus::Pass,
            format!(
                "Within resource quota limits ({} quota(s) checked)",
                checked_quotas
            ),
        ))
    }

    /// Compare native memory facts with the rendered JobSet limits.
    ///
    /// The Python guards on `isinstance(self.deployment,
    /// NativeMaterializedDeployment)` and warns "No native memory estimate
    /// was supplied for this workload" otherwise; the typed
    /// [`crate::operator::handlers::preflight::checker::PreflightRequest`] always carries the materializer's
    /// estimate, so that branch is unreachable here.
    pub async fn check_memory_estimation(&self) -> Result<CheckResult, PreflightError> {
        if let Some(skip) = self.resource_mode_skip("Memory Estimation") {
            return Ok(skip);
        }

        let controller_peak = self.request.controller_peak_mib;
        let worker_peak = self.request.worker_peak_mib;
        let mut warnings: Vec<String> = self.request.memory_warnings.to_vec();
        let manifest = self.request.jobset;
        let controller_ceiling = jobset_memory_ceiling_mib(manifest, "controller");
        let worker_ceiling = jobset_memory_ceiling_mib(manifest, "worker-group");
        for (role, peak, ceiling) in [
            ("controller", controller_peak, controller_ceiling),
            ("worker pod", worker_peak, worker_ceiling),
        ] {
            match ceiling {
                None => warnings.push(format!(
                    "Native estimate: {role} peak is {peak} MiB, but its rendered container has no memory limit."
                )),
                Some(MemoryCeiling::Limit(limit)) if peak_reaches_ceiling(peak, limit) => {
                    warnings.push(format!(
                        "Native estimate: {role} peak ({peak} MiB) is within 15% of its rendered memory limit ({limit} MiB). Risk of OOM kill."
                    ));
                }
                // No limit is set — the default `burstable` mode renders requests
                // only, precisely so the container is not OOM-killed for bursting
                // past its reservation. The peak still warrants naming, but the
                // warning must not claim a limit exists or an OOM kill is coming.
                Some(MemoryCeiling::Request(request)) if peak_reaches_ceiling(peak, request) => {
                    warnings.push(format!(
                        "Native estimate: {role} peak ({peak} MiB) is within 15% of its rendered memory request ({request} MiB); no memory limit is set, so the container may exceed its reservation."
                    ));
                }
                _ => {}
            }
        }
        if !warnings.is_empty() {
            return Ok(CheckResult::new(
                "Memory Estimation",
                CheckStatus::Warn,
                format!("OOM risk detected: {}", warnings.join("; ")),
            ));
        }
        Ok(CheckResult::new(
            "Memory Estimation",
            CheckStatus::Pass,
            "Native Config-v2 memory estimate is within rendered JobSet container limits",
        ))
    }

    /// If tolerations are specified, verify tainted nodes exist.
    pub async fn check_tolerations(&self) -> Result<CheckResult, PreflightError> {
        let tolerations = &self.request.pod_template.tolerations;
        if tolerations.is_empty() {
            return Ok(CheckResult::new(
                "Tolerations",
                CheckStatus::Skip,
                "No tolerations specified",
            ));
        }

        let api = kube::Api::<Node>::all(self.client.clone());
        let nodes = match api.list(&ListParams::default()).await {
            Ok(list) => list.items,
            Err(error) if is_cluster_client_error(&error) => {
                return Ok(CheckResult::new(
                    "Tolerations",
                    CheckStatus::Warn,
                    format!("Could not check tolerations: {error}"),
                ));
            }
            Err(error) => return Err(error.into()),
        };

        // Taint keys from our tolerations (truthy keys only).
        let toleration_keys: std::collections::HashSet<&str> = tolerations
            .iter()
            .filter_map(|toleration| toleration.get("key").and_then(Value::as_str))
            .filter(|key| !key.is_empty())
            .collect();

        for node in &nodes {
            let taints = node
                .spec
                .as_ref()
                .and_then(|spec| spec.taints.as_deref())
                .unwrap_or(&[]);
            for taint in taints {
                if toleration_keys.contains(taint.key.as_str()) {
                    return Ok(CheckResult::new(
                        "Tolerations",
                        CheckStatus::Pass,
                        "Tainted nodes exist matching configured tolerations",
                    ));
                }
            }
        }

        Ok(CheckResult::new(
            "Tolerations",
            CheckStatus::Warn,
            "No nodes have taints matching the specified tolerations. Tolerations may be unnecessary.",
        ))
    }
}

#[cfg(test)]
mod tests {
    use k8s_openapi::api::core::v1::{NodeCondition, NodeSpec, NodeStatus, Taint};
    use k8s_openapi::apimachinery::pkg::api::resource::Quantity;
    use k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta;
    use serde_json::json;

    use super::*;

    fn node(labels: &[(&str, &str)], taints: Vec<Taint>, ready: bool) -> Node {
        Node {
            metadata: ObjectMeta {
                name: Some("n".to_owned()),
                labels: Some(
                    labels
                        .iter()
                        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                        .collect(),
                ),
                ..Default::default()
            },
            spec: Some(NodeSpec {
                taints: Some(taints),
                ..Default::default()
            }),
            status: Some(NodeStatus {
                conditions: Some(vec![NodeCondition {
                    type_: "Ready".to_owned(),
                    status: if ready { "True" } else { "False" }.to_owned(),
                    ..Default::default()
                }]),
                allocatable: Some(BTreeMap::from([
                    ("cpu".to_owned(), Quantity("16".to_owned())),
                    ("memory".to_owned(), Quantity("64Gi".to_owned())),
                ])),
                ..Default::default()
            }),
        }
    }

    /// The scheduler's toleration matching rules.
    #[test]
    fn toleration_matching_rules() {
        let exists_all = json!({"operator": "Exists"});
        assert!(toleration_matches_taint(&exists_all, "any", "NoSchedule"));

        let exists_scoped = json!({"operator": "Exists", "effect": "NoSchedule"});
        assert!(toleration_matches_taint(
            &exists_scoped,
            "any",
            "NoSchedule"
        ));
        assert!(!toleration_matches_taint(
            &exists_scoped,
            "any",
            "NoExecute"
        ));

        let exists_keyed = json!({"operator": "Exists", "key": "gpu"});
        assert!(toleration_matches_taint(&exists_keyed, "gpu", "NoExecute"));
        assert!(!toleration_matches_taint(
            &exists_keyed,
            "other",
            "NoSchedule"
        ));

        let equal = json!({"key": "gpu", "value": "true"});
        assert!(toleration_matches_taint(&equal, "gpu", "NoSchedule"));
        assert!(!toleration_matches_taint(&equal, "other", "NoSchedule"));

        let equal_effect = json!({"operator": "Equal", "key": "gpu", "effect": "NoExecute"});
        assert!(!toleration_matches_taint(
            &equal_effect,
            "gpu",
            "NoSchedule"
        ));
        assert!(toleration_matches_taint(&equal_effect, "gpu", "NoExecute"));

        // An empty-string operator is the default (`or "Equal"`).
        let empty_operator = json!({"operator": "", "key": "gpu"});
        assert!(toleration_matches_taint(
            &empty_operator,
            "gpu",
            "NoSchedule"
        ));
        assert!(!toleration_matches_taint(
            &empty_operator,
            "other",
            "NoSchedule"
        ));
    }

    /// PreferNoSchedule is schedulable; untolerated
    /// NoSchedule/NoExecute taints exclude the node.
    #[test]
    fn node_schedulability() {
        let tainted = node(
            &[],
            vec![Taint {
                key: "gpu".to_owned(),
                effect: "NoSchedule".to_owned(),
                value: Some("true".to_owned()),
                ..Default::default()
            }],
            true,
        );
        assert!(!node_is_schedulable_for(&tainted, &[]));
        assert!(node_is_schedulable_for(
            &tainted,
            &[json!({"key": "gpu", "operator": "Exists"})]
        ));

        let soft = node(
            &[],
            vec![Taint {
                key: "gpu".to_owned(),
                effect: "PreferNoSchedule".to_owned(),
                value: None,
                ..Default::default()
            }],
            true,
        );
        assert!(node_is_schedulable_for(&soft, &[]));
    }

    /// Selector matching and the combined filter.
    #[test]
    fn selector_matching() {
        let labeled = node(&[("gpu", "true"), ("pool", "a")], vec![], true);
        let selector = BTreeMap::from([("gpu".to_owned(), "true".to_owned())]);
        assert!(node_matches_selector(&labeled, &selector));
        let wrong = BTreeMap::from([("gpu".to_owned(), "false".to_owned())]);
        assert!(!node_matches_selector(&labeled, &wrong));
        let empty = BTreeMap::new();
        assert!(node_matches_selector(&labeled, &empty));

        let not_ready = node(&[("gpu", "true")], vec![], false);
        assert!(matching_schedulable_nodes(&[not_ready], &selector, &[]).is_empty());
    }

    /// The rendered-JobSet memory limit walk,
    /// including the "container found but limit absent → None" early return.
    #[test]
    fn jobset_memory_limit_extraction() {
        let manifest = |containers: Value| {
            json!({
                "spec": {
                    "replicatedJobs": [{
                        "template": {
                            "spec": {"template": {"spec": {"containers": containers}}}
                        }
                    }]
                }
            })
        };
        let containers = json!([
            {"name": "controller", "resources": {"limits": {"memory": "512Mi"}}},
            {"name": "worker-group", "resources": {"requests": {"memory": "6Gi"}}},
        ]);
        let value = manifest(containers);
        // The two are distinguished, not merged: a limit is a limit, and a
        // request with no limit is reported as a request so the warning cannot
        // claim an OOM kill that `burstable` mode exists to prevent.
        assert_eq!(
            jobset_memory_ceiling_mib(&value, "controller"),
            Some(MemoryCeiling::Limit(512))
        );
        assert_eq!(
            jobset_memory_ceiling_mib(&value, "worker-group"),
            Some(MemoryCeiling::Request(6144))
        );
        assert_eq!(jobset_memory_ceiling_mib(&value, "missing"), None);

        // A limit wins over a request when both are present.
        let both = manifest(json!([{
            "name": "controller",
            "resources": {"limits": {"memory": "512Mi"}, "requests": {"memory": "256Mi"}},
        }]));
        assert_eq!(
            jobset_memory_ceiling_mib(&both, "controller"),
            Some(MemoryCeiling::Limit(512))
        );

        // A bare-number quantity is bytes, per the Kubernetes grammar.
        let bytes = manifest(
            json!([{"name": "controller", "resources": {"limits": {"memory": "134217728"}}}]),
        );
        assert_eq!(
            jobset_memory_ceiling_mib(&bytes, "controller"),
            Some(MemoryCeiling::Limit(128))
        );

        // A sub-MiB quantity still needs a page.
        let tiny =
            manifest(json!([{"name": "controller", "resources": {"limits": {"memory": "1024"}}}]));
        assert_eq!(
            jobset_memory_ceiling_mib(&tiny, "controller"),
            Some(MemoryCeiling::Limit(1))
        );

        // Malformed quantity → None (the Python `except ValueError`).
        let bad =
            manifest(json!([{"name": "controller", "resources": {"limits": {"memory": "lots"}}}]));
        assert_eq!(jobset_memory_ceiling_mib(&bad, "controller"), None);

        // Container present but no resources block → None.
        let bare = manifest(json!([{"name": "controller"}]));
        assert_eq!(jobset_memory_ceiling_mib(&bare, "controller"), None);

        // No replicatedJobs → None.
        assert_eq!(
            jobset_memory_ceiling_mib(&json!({"spec": {}}), "controller"),
            None
        );
    }

    /// `f"{value:,}"` grouping.
    #[test]
    fn thousands_grouping() {
        assert_eq!(format_thousands(0), "0");
        assert_eq!(format_thousands(12), "12");
        assert_eq!(format_thousands(1024), "1,024");
        assert_eq!(format_thousands(1_048_576), "1,048,576");
    }

    /// Strict-mode window mechanics (`_observe_capacity_window` /
    /// `_provable_capacity_failure` in the Python change this ports), driven
    /// on a `SimClock` with scripted capacity samples — no apiserver needed.
    mod strict_window {
        use std::cell::RefCell;
        use std::collections::VecDeque;

        use aiperf_core::clock::SimClock;
        use aiperf_core::clock::drive_sim_body;

        use super::*;

        /// A totals row at the given allocatable (free == allocatable).
        fn totals(cpu: f64, mem_gib: f64) -> CapacityTotals {
            CapacityTotals {
                ready_nodes: 1,
                skipped_tainted: 0,
                free_cpu: cpu,
                free_memory: mem_gib,
                allocatable_cpu: cpu,
                allocatable_memory: mem_gib,
                free_known: true,
            }
        }

        /// Run `observe_window` over the scripted reads on a fresh SimClock,
        /// returning (outcome, reads consumed, final virtual ns).
        fn drive(
            window_seconds: f64,
            poll_interval: Duration,
            script: Vec<CapacityRead>,
        ) -> (Option<(CapacityTotals, bool)>, usize, i64) {
            let queue = Rc::new(RefCell::new(VecDeque::from(script)));
            let reads = Rc::new(RefCell::new(0usize));
            let sim = Rc::new(SimClock::new());
            let clock: Rc<dyn Clock> = sim.clone();
            let outcome = drive_sim_body(sim.clone(), {
                let queue = queue.clone();
                let reads = reads.clone();
                async move {
                    observe_window(
                        &clock,
                        3.5,
                        6.4,
                        window_seconds,
                        poll_interval,
                        async move || {
                            *reads.borrow_mut() += 1;
                            Ok::<CapacityRead, PreflightError>(
                                queue
                                    .borrow_mut()
                                    .pop_front()
                                    .expect("test scripted fewer reads than the poll consumed"),
                            )
                        },
                    )
                    .await
                }
            })
            .expect("scripted sampler never hits the API error path");
            (outcome, *reads.borrow(), sim.now_ns())
        }

        /// Every sample across the full window insufficient ⇒ not recovered;
        /// the final sample lands exactly at the window edge via the
        /// shortened last sleep (reads at t = 0, 2.5, 5, 7.5, 10, 12).
        #[test]
        fn full_window_shortfall_is_not_recovered() {
            let (outcome, reads, now_ns) = drive(
                12.0,
                Duration::from_millis(2500),
                vec![
                    Ok(totals(1.0, 1.0)),
                    Ok(totals(1.0, 1.0)),
                    Ok(totals(1.0, 1.0)),
                    Ok(totals(1.0, 1.0)),
                    Ok(totals(1.0, 1.0)),
                    Ok(totals(1.0, 1.0)),
                ],
            );
            let (last, recovered) = outcome.expect("all samples read fine");
            assert!(!recovered);
            assert_eq!(last.allocatable_cpu, 1.0);
            assert_eq!(reads, 6);
            assert_eq!(now_ns, 12_000_000_000);
        }

        /// The endpoint-sampling regression: capacity low at t=0 AND at t=12
        /// (both endpoint reads would miss it), raised only for the sample in
        /// between — the poll must sleep through the low samples and observe
        /// the raised one.
        #[test]
        fn mid_window_recovery_is_observed() {
            let (outcome, reads, now_ns) = drive(
                12.0,
                Duration::from_millis(2500),
                // t=0 low, t=2.5 low, t=5 raised.
                vec![
                    Ok(totals(1.0, 1.0)),
                    Ok(totals(1.0, 1.0)),
                    Ok(totals(32.0, 32.0)),
                ],
            );
            let (totals, recovered) = outcome.expect("samples read fine");
            assert!(recovered);
            assert_eq!(totals.allocatable_cpu, 32.0);
            assert_eq!(reads, 3);
            assert_eq!(now_ns, 5_000_000_000);
        }

        /// A node recovering at t=11 of a 12s window must be caught by the
        /// final shortened sample, not rejected at t=10.
        #[test]
        fn recovery_at_window_edge_is_observed() {
            let (outcome, reads, now_ns) = drive(
                12.0,
                Duration::from_millis(2500),
                // t=0, 2.5, 5, 7.5, 10 low; t=12 raised.
                vec![
                    Ok(totals(1.0, 1.0)),
                    Ok(totals(1.0, 1.0)),
                    Ok(totals(1.0, 1.0)),
                    Ok(totals(1.0, 1.0)),
                    Ok(totals(1.0, 1.0)),
                    Ok(totals(32.0, 32.0)),
                ],
            );
            let (_totals, recovered) = outcome.expect("samples read fine");
            assert!(recovered);
            assert_eq!(reads, 6);
            assert_eq!(now_ns, 12_000_000_000);
        }

        /// An unreadable node list makes the shortfall unprovable: None, so
        /// the caller falls back to the WARN path with its original totals.
        #[test]
        fn unreadable_sample_yields_none() {
            let warn = CheckResult::new("Node Resources", CheckStatus::Warn, "unreadable");
            let (outcome, reads, _now) = drive(12.0, Duration::from_millis(2500), vec![Err(warn)]);
            assert!(outcome.is_none());
            assert_eq!(reads, 1);
        }

        /// A zero-length window takes exactly one sample and fails fast.
        #[test]
        fn zero_window_samples_once() {
            let (outcome, reads, now_ns) =
                drive(0.0, Duration::from_millis(2500), vec![Ok(totals(1.0, 1.0))]);
            let (_totals, recovered) = outcome.expect("sample read fine");
            assert!(!recovered);
            assert_eq!(reads, 1);
            assert_eq!(now_ns, 0);
        }

        /// The strict FAIL names the window, the required vs allocatable
        /// figures, and the opt-out hint.
        #[test]
        fn provable_failure_message_contract() {
            let mut short = totals(1.0, 1.0);
            let result =
                OperatorPreflightChecker::provable_capacity_failure(&short, 3.5, 6.4, 12.0);
            assert_eq!(result.status, CheckStatus::Fail);
            assert_eq!(
                result.message,
                "Cluster cannot fit this benchmark (no sample across a 12s observation window could fit it). Need 3.5 CPU, 6.4Gi mem but only 1.0 CPU, 1.0Gi mem allocatable across 1 schedulable node(s). Failing fast because AIPERF_PREFLIGHT_STRICT_RESOURCES=true."
            );
            assert_eq!(
                result.hints,
                [
                    "Reduce worker count or add cluster capacity",
                    "Unset AIPERF_PREFLIGHT_STRICT_RESOURCES to only warn"
                ]
            );

            short.skipped_tainted = 2;
            let result =
                OperatorPreflightChecker::provable_capacity_failure(&short, 3.5, 6.4, 12.0);
            assert!(
                result
                    .message
                    .contains("node(s) (2 tainted node(s) excluded)."),
                "{}",
                result.message
            );
        }
    }
}
