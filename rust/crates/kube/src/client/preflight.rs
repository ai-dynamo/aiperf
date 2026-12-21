// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Planned workload placement and free-capacity diagnostics.

use super::*;
use std::collections::BTreeMap;

type Resources = BTreeMap<String, f64>;

/// Pure expiry gate, run before connecting to Kubernetes or replacing a job.
pub(super) fn require_unexpired_datasets(document: &Value) -> Result<()> {
    crate::operator::handlers::preflight::remote_datasets::require_unexpired(
        &document["spec"]["benchmark"],
        chrono::Utc::now(),
    )
    .map_err(anyhow::Error::msg)
}

pub(super) async fn remote_dataset_check(spec: &Value) -> Value {
    use crate::operator::handlers::preflight::{CheckStatus, remote_datasets};
    let template =
        crate::operator::objects::placement::PodTemplateConfig::from_value(&spec["podTemplate"]);
    let check = remote_datasets::check(
        &spec["benchmark"],
        &template,
        remote_datasets::CredentialEvidence::DeclarationOnly,
        aiperf_core::clock::RealClock::new(),
        chrono::Utc::now(),
    )
    .await;
    let mut value = serde_json::json!({
        "name": check.name, "status": check.status.as_str(),
        "severity": if check.status == CheckStatus::Fail { "error" } else { "warn" },
        "ok": matches!(check.status, CheckStatus::Pass | CheckStatus::Skip),
        "message": check.message, "hints": check.hints,
        "outcome": if check.status == CheckStatus::Skip { "not_evaluated" } else { check.status.as_str() },
    });
    if check.status == CheckStatus::Skip {
        value["skipped"] = serde_json::json!("No remote dataset references");
    }
    value
}

pub(super) async fn require_remote_dataset_credentials(document: &Value) -> Result<()> {
    let check = remote_dataset_check(&document["spec"]).await;
    let message = check["message"]
        .as_str()
        .unwrap_or("remote dataset preflight failed");
    let hints = check["hints"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>()
        .join(" ");
    ensure!(
        check["status"] != "fail",
        "Remote Datasets: {message}. {hints}"
    );
    if check["status"] == "warn" {
        aiperf_core::terminal::output::emit_err(&format!(
            "WARN Remote Datasets: {message}. {hints}\n"
        ))?;
    }
    Ok(())
}

fn quantities(value: Option<&Value>) -> Result<Resources> {
    let Some(value) = value else {
        return Ok(Resources::new());
    };
    value
        .as_object()
        .context("resource quantities must be a mapping")?
        .iter()
        .map(|(key, value)| {
            let amount = value
                .as_str()
                .and_then(quantity_value)
                .with_context(|| format!("cannot evaluate resource quantity for {key}"))?;
            ensure!(amount.is_finite(), "resource quantity overflow for {key}");
            Ok((key.clone(), amount))
        })
        .collect()
}

fn add(total: &mut Resources, values: &Resources) {
    for (key, value) in values {
        *total.entry(key.clone()).or_default() += value;
    }
}

fn maximum(total: &mut Resources, values: &Resources) {
    for (key, value) in values {
        let entry = total.entry(key.clone()).or_default();
        *entry = entry.max(*value);
    }
}

fn container_requests(container: &Value) -> Result<Resources> {
    let mut requests = quantities(container.pointer("/resources/requests"))?;
    // Admission defaults an omitted request from a corresponding limit.
    for (key, limit) in quantities(container.pointer("/resources/limits"))? {
        requests.entry(key).or_insert(limit);
    }
    Ok(requests)
}

/// Apply the namespace's container admission defaults before capacity accounting.
pub(super) fn apply_limit_defaults(document: &mut Value, ranges: &[LimitRange]) -> Result<()> {
    let mut defaults = serde_json::Map::new();
    let mut requests = serde_json::Map::new();
    for range in ranges {
        let value = serde_json::to_value(range)?;
        for entry in value
            .pointer("/spec/limits")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter(|entry| entry["type"] == "Container")
        {
            for (source, target) in [
                ("default", &mut defaults),
                ("defaultRequest", &mut requests),
            ] {
                for (key, value) in entry[source].as_object().into_iter().flatten() {
                    ensure!(
                        target.get(key).is_none_or(|previous| previous == value),
                        "conflicting LimitRange defaults; admission outcome unknown"
                    );
                    target.insert(key.clone(), value.clone());
                }
            }
        }
    }
    fn walk(
        value: &mut Value,
        defaults: &serde_json::Map<String, Value>,
        requests: &serde_json::Map<String, Value>,
    ) -> Result<()> {
        match value {
            Value::Object(map) => {
                for (key, child) in map {
                    if matches!(key.as_str(), "containers" | "initContainers") {
                        if child.is_null() {
                            continue;
                        }
                        for container in child
                            .as_array_mut()
                            .context("container declarations must be a list")?
                        {
                            ensure!(
                                container.is_object(),
                                "container declaration must be a mapping"
                            );
                            if container["resources"].is_null() {
                                container["resources"] = serde_json::json!({});
                            }
                            ensure!(
                                container["resources"].is_object(),
                                "container resources must be a mapping"
                            );
                            for field in ["requests", "limits"] {
                                if container["resources"][field].is_null() {
                                    container["resources"][field] = serde_json::json!({});
                                }
                                ensure!(
                                    container["resources"][field].is_object(),
                                    "container resource quantities must be a mapping"
                                );
                            }
                            // API request-from-explicit-limit defaulting precedes
                            // the namespace LimitRanger admission plugin.
                            let explicit_limits = container
                                .pointer("/resources/limits")
                                .and_then(Value::as_object)
                                .cloned()
                                .unwrap_or_default();
                            for (resource, amount) in explicit_limits {
                                if container["resources"]["requests"].get(&resource).is_none() {
                                    container["resources"]["requests"][&resource] = amount;
                                }
                            }
                            for (field, defaults) in [("limits", defaults), ("requests", requests)]
                            {
                                for (resource, amount) in defaults {
                                    if container["resources"][field].get(resource).is_none() {
                                        container["resources"][field][resource] = amount.clone();
                                    }
                                }
                            }
                        }
                    } else {
                        walk(child, defaults, requests)?;
                    }
                }
            }
            Value::Array(values) => {
                for value in values {
                    walk(value, defaults, requests)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
    walk(document, &defaults, &requests)
}

pub(super) fn within_limit_ranges(resources: &[&Value], ranges: &[LimitRange]) -> Result<bool> {
    for resource in resources {
        for spec in rendered_pod_specs(resource) {
            for range in ranges {
                let range = serde_json::to_value(range)?;
                for entry in range
                    .pointer("/spec/limits")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    ensure!(
                        entry["type"] != "Pod",
                        "Pod LimitRange constraints require admission evaluation"
                    );
                    if entry["type"] != "Container" {
                        continue;
                    }
                    for container in spec["containers"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .chain(spec["initContainers"].as_array().into_iter().flatten())
                    {
                        let requests = container_requests(container)?;
                        let limits = quantities(container.pointer("/resources/limits"))?;
                        for (key, minimum) in quantities(entry.get("min"))? {
                            if requests.get(&key).is_none_or(|value| *value < minimum)
                                || limits.get(&key).is_some_and(|value| *value < minimum)
                            {
                                return Ok(false);
                            }
                        }
                        for (key, maximum) in quantities(entry.get("max"))? {
                            if limits.get(&key).is_none_or(|value| *value > maximum)
                                || requests.get(&key).is_some_and(|value| *value > maximum)
                            {
                                return Ok(false);
                            }
                        }
                        for (key, ratio) in quantities(entry.get("maxLimitRequestRatio"))? {
                            let Some(limit) = limits.get(&key) else {
                                return Ok(false);
                            };
                            if requests
                                .get(&key)
                                .is_none_or(|request| *request <= 0.0 || limit / request > ratio)
                            {
                                return Ok(false);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(true)
}

fn pod_requests(spec: &Value) -> Result<Resources> {
    pod_resources(spec, false)
}

fn pod_resources(spec: &Value, limits: bool) -> Result<Resources> {
    ensure!(
        spec.get("resources").is_none_or(Value::is_null),
        "Pod-level resources require admission-aware accounting"
    );
    let container_resources = |container: &Value| {
        if limits {
            quantities(container.pointer("/resources/limits"))
        } else {
            container_requests(container)
        }
    };
    let mut applications = Resources::new();
    for container in spec["containers"]
        .as_array()
        .context("pod has no containers")?
    {
        add(&mut applications, &container_resources(container)?);
    }
    let mut sidecars = Resources::new();
    let mut initialization = Resources::new();
    for container in spec["initContainers"].as_array().into_iter().flatten() {
        let mut requests = container_resources(container)?;
        if container["restartPolicy"] == "Always" {
            add(&mut sidecars, &requests);
            maximum(&mut initialization, &sidecars);
        } else {
            add(&mut requests, &sidecars);
            maximum(&mut initialization, &requests);
        }
    }
    add(&mut applications, &sidecars);
    maximum(&mut applications, &initialization);
    for (key, overhead) in quantities(spec.get("overhead"))? {
        if !limits || applications.get(&key).is_some_and(|amount| *amount > 0.0) {
            *applications.entry(key).or_default() += overhead;
        }
    }
    if !limits {
        applications.insert("pods".to_owned(), 1.0);
    }
    Ok(applications)
}

pub(super) fn workload_totals(resources: &[&Value]) -> Result<Resources> {
    let mut total = Resources::new();
    for (spec, count) in planned_pods(resources)? {
        let requests = pod_requests(spec)?;
        for (key, value) in requests {
            *total.entry(key).or_default() += value * count as f64;
        }
    }
    Ok(total)
}

/// Evaluate only reconciled, unscoped quota dimensions with known workload demand.
pub(super) fn quota_capacity(resources: &[&Value], quotas: &[ResourceQuota]) -> Result<bool> {
    let requests = workload_totals(resources)?;
    let mut limits = Resources::new();
    let pods = planned_pods(resources)?;
    for (spec, count) in &pods {
        for (key, amount) in pod_resources(spec, true)? {
            *limits.entry(key).or_default() += amount * *count as f64;
        }
    }
    for quota in quotas {
        let quota = serde_json::to_value(quota)?;
        ensure!(
            quota
                .pointer("/spec/scopes")
                .and_then(Value::as_array)
                .is_none_or(Vec::is_empty)
                && quota
                    .pointer("/spec/scopeSelector")
                    .is_none_or(Value::is_null),
            "scoped quota matching requires admission evaluation"
        );
        let authored = quantities(quota.pointer("/spec/hard"))?;
        let hard = quantities(quota.pointer("/status/hard"))?;
        let used = quantities(quota.pointer("/status/used"))?;
        ensure!(
            !authored.is_empty() && authored == hard,
            "quota status is missing or has not reconciled its authored constraints"
        );
        for (key, ceiling) in hard {
            let consumed = used.get(&key).context("quota usage is incomplete")?;
            let (resource, totals, use_limits) = if let Some(resource) = key.strip_prefix("limits.")
            {
                (resource, &limits, true)
            } else if let Some(resource) = key.strip_prefix("requests.") {
                (resource, &requests, false)
            } else {
                ensure!(
                    matches!(key.as_str(), "cpu" | "memory" | "pods"),
                    "quota object-count or storage dimension is not evaluated"
                );
                (key.as_str(), &requests, false)
            };
            ensure!(
                matches!(resource, "cpu" | "memory" | "pods" | "ephemeral-storage")
                    || resource.contains('/'),
                "quota resource dimension is not evaluated"
            );
            if matches!(resource, "cpu" | "memory") {
                for (spec, _) in &pods {
                    for container in spec["containers"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .chain(spec["initContainers"].as_array().into_iter().flatten())
                    {
                        let declared = if use_limits {
                            quantities(container.pointer("/resources/limits"))?
                        } else {
                            container_requests(container)?
                        };
                        ensure!(
                            declared.contains_key(resource),
                            "quota-constrained container CPU or memory is undeclared"
                        );
                    }
                }
            }
            let demand = totals.get(resource).copied().unwrap_or(0.0);
            ensure!(demand.is_finite(), "quota demand exceeds diagnostic bounds");
            if consumed + demand > ceiling {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn planned_pods<'a>(resources: &[&'a Value]) -> Result<Vec<(&'a Value, u64)>> {
    let mut pods = Vec::new();
    for resource in resources {
        if let Some(jobs) = resource
            .pointer("/spec/replicatedJobs")
            .and_then(Value::as_array)
        {
            for job in jobs {
                let replicas = job.get("replicas").and_then(Value::as_u64).unwrap_or(1);
                let parallelism = job
                    .pointer("/template/spec/parallelism")
                    .and_then(Value::as_u64)
                    .unwrap_or(1);
                let count = replicas
                    .checked_mul(parallelism)
                    .context("planned pod count overflow")?;
                ensure!(
                    count <= 100_000,
                    "planned pod count exceeds diagnostic bound"
                );
                pods.push((
                    job.pointer("/template/spec/template/spec")
                        .context("planned JobSet has no pod spec")?,
                    count,
                ));
            }
        } else if let Some(spec) = resource.pointer("/spec/template/spec") {
            pods.push((
                spec,
                resource
                    .pointer("/spec/parallelism")
                    .and_then(Value::as_u64)
                    .unwrap_or(1),
            ));
        }
    }
    Ok(pods)
}

pub(super) fn node_ready(node: &Node) -> bool {
    node.metadata.deletion_timestamp.is_none()
        && node
            .spec
            .as_ref()
            .is_none_or(|spec| !spec.unschedulable.unwrap_or(false))
        && node
            .status
            .as_ref()
            .and_then(|status| status.conditions.as_ref())
            .is_some_and(|conditions| {
                conditions
                    .iter()
                    .any(|condition| condition.type_ == "Ready" && condition.status == "True")
            })
}

fn expression_matches(expression: &Value, labels: &BTreeMap<String, String>) -> Result<bool> {
    let key = expression["key"]
        .as_str()
        .context("placement expression has no key")?;
    let value = labels.get(key);
    let values = expression["values"].as_array();
    let contains = value.is_some_and(|value| {
        values.is_some_and(|values| values.iter().any(|item| item.as_str() == Some(value)))
    });
    Ok(match expression["operator"].as_str() {
        Some("In") => contains,
        Some("NotIn") => !contains,
        Some("Exists") => value.is_some(),
        Some("DoesNotExist") => value.is_none(),
        Some(operator @ ("Gt" | "Lt")) => {
            let expected = values
                .and_then(|values| values.first())
                .and_then(Value::as_str)
                .and_then(|value| value.parse::<i64>().ok());
            match (value.and_then(|value| value.parse::<i64>().ok()), expected) {
                (Some(actual), Some(expected)) => {
                    if operator == "Gt" {
                        actual > expected
                    } else {
                        actual < expected
                    }
                }
                _ => false,
            }
        }
        _ => anyhow::bail!("cannot evaluate placement expression operator"),
    })
}

fn placement_matches(spec: &Value, node: &Node) -> Result<bool> {
    if !node_ready(node) {
        return Ok(false);
    }
    let name = node.metadata.name.as_deref().unwrap_or("");
    if spec
        .get("nodeName")
        .and_then(Value::as_str)
        .is_some_and(|selected| selected != name)
    {
        return Ok(false);
    }
    let labels = node.metadata.labels.clone().unwrap_or_default();
    if spec["nodeSelector"].as_object().is_some_and(|selector| {
        selector
            .iter()
            .any(|(key, value)| labels.get(key).map(String::as_str) != value.as_str())
    }) {
        return Ok(false);
    }
    for taint in node
        .spec
        .as_ref()
        .and_then(|spec| spec.taints.as_ref())
        .into_iter()
        .flatten()
    {
        if !matches!(taint.effect.as_str(), "NoSchedule" | "NoExecute") {
            continue;
        }
        let tolerated = spec["tolerations"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|toleration| {
                let effect = toleration
                    .get("effect")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let key = toleration.get("key").and_then(Value::as_str).unwrap_or("");
                (effect.is_empty() || effect == taint.effect)
                    && (key.is_empty() || key == taint.key)
                    && match toleration
                        .get("operator")
                        .and_then(Value::as_str)
                        .unwrap_or("Equal")
                    {
                        "Exists" => true,
                        "Equal" => {
                            key == taint.key
                                && toleration
                                    .get("value")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    == taint.value.as_deref().unwrap_or("")
                        }
                        _ => false,
                    }
            });
        if !tolerated {
            return Ok(false);
        }
    }
    if let Some(terms) = spec.pointer(
        "/affinity/nodeAffinity/requiredDuringSchedulingIgnoredDuringExecution/nodeSelectorTerms",
    ) {
        let mut any = false;
        for term in terms.as_array().context("invalid required node affinity")? {
            let mut matched = false;
            for field in ["matchExpressions", "matchFields"] {
                if let Some(expressions) = term[field].as_array() {
                    if !expressions.is_empty() {
                        matched = true;
                    }
                    for expression in expressions {
                        let fields =
                            BTreeMap::from([("metadata.name".to_owned(), name.to_owned())]);
                        if !expression_matches(
                            expression,
                            if field == "matchFields" {
                                &fields
                            } else {
                                &labels
                            },
                        )? {
                            matched = false;
                            break;
                        }
                    }
                    if !matched && !expressions.is_empty() {
                        break;
                    }
                }
            }
            any |= matched;
        }
        if !any {
            return Ok(false);
        }
    }
    ensure!(
        spec.pointer("/affinity/podAffinity/requiredDuringSchedulingIgnoredDuringExecution")
            .is_none()
            && spec
                .pointer("/affinity/podAntiAffinity/requiredDuringSchedulingIgnoredDuringExecution")
                .is_none()
            && spec["topologySpreadConstraints"]
                .as_array()
                .is_none_or(Vec::is_empty),
        "free-capacity placement unknown for pod-affinity/topology-spread constraints"
    );
    Ok(true)
}

/// Preserve newer API fields before the pinned typed SDK can discard them.
pub(super) fn free_capacity_from_inventory(
    resources: &[&Value],
    nodes: &[Node],
    pods: &[DynamicObject],
) -> Result<bool> {
    let mut decoded = Vec::with_capacity(pods.len());
    for pod in pods {
        let terminal = pod
            .data
            .pointer("/status/phase")
            .and_then(Value::as_str)
            .is_some_and(|phase| matches!(phase, "Succeeded" | "Failed"));
        let bound_here = pod
            .data
            .pointer("/spec/nodeName")
            .and_then(Value::as_str)
            .is_some_and(|name| {
                nodes
                    .iter()
                    .any(|node| node.metadata.name.as_deref() == Some(name))
            });
        ensure!(
            terminal
                || !bound_here
                || pod
                    .data
                    .pointer("/spec/resources")
                    .is_none_or(Value::is_null),
            "active Pod-level resources require admission-aware accounting"
        );
        decoded.push(
            serde_json::to_value(pod)
                .ok()
                .and_then(|value| serde_json::from_value::<Pod>(value).ok())
                .context("active Pod inventory could not be decoded")?,
        );
    }
    free_capacity(resources, nodes, &decoded)
}

/// A deterministic placement witness, not a reservation or scheduler guarantee.
pub(super) fn free_capacity(resources: &[&Value], nodes: &[Node], pods: &[Pod]) -> Result<bool> {
    let mut capacity = Vec::new();
    for node in nodes {
        let value = serde_json::to_value(node)?;
        capacity.push(quantities(value.pointer("/status/allocatable"))?);
    }
    for pod in pods {
        if pod
            .status
            .as_ref()
            .and_then(|status| status.phase.as_deref())
            .is_some_and(|phase| matches!(phase, "Succeeded" | "Failed"))
        {
            continue;
        }
        let Some(spec) = pod.spec.as_ref() else {
            continue;
        };
        let Some(index) = nodes
            .iter()
            .position(|node| node.metadata.name == spec.node_name)
        else {
            continue;
        };
        for (key, amount) in pod_requests(&serde_json::to_value(spec)?)? {
            *capacity[index].entry(key).or_default() -= amount;
        }
    }
    for (spec, count) in planned_pods(resources)? {
        let requests = pod_requests(spec)?;
        for _ in 0..count {
            let mut selected = None;
            for (index, node) in nodes.iter().enumerate() {
                if placement_matches(spec, node)? && requests_fit_node(&requests, &capacity[index])
                {
                    selected = Some(index);
                    break;
                }
            }
            let Some(index) = selected else {
                return Ok(false);
            };
            for (key, amount) in &requests {
                *capacity[index].entry(key.clone()).or_default() -= amount;
            }
        }
    }
    Ok(true)
}

pub(super) fn referenced_secrets_exist(
    resources: &[&Value],
    secrets: &[Secret],
    generated: &[Value],
) -> bool {
    let known = |name: &str, key: Option<&str>| {
        secrets.iter().any(|secret| {
            secret.metadata.name.as_deref() == Some(name)
                && key.is_none_or(|key| {
                    secret
                        .data
                        .as_ref()
                        .is_some_and(|data| data.contains_key(key))
                })
        }) || generated.iter().any(|document| {
            document["kind"] == "Secret"
                && document["metadata"]["name"] == name
                && key.is_none_or(|key| {
                    document["data"].get(key).is_some() || document["stringData"].get(key).is_some()
                })
        })
    };
    fn references_ok(value: &Value, known: &impl Fn(&str, Option<&str>) -> bool) -> bool {
        match value {
            Value::Object(map) => map.iter().all(|(key, child)| {
                let reference = match key.as_str() {
                    "secretKeyRef" | "secretRef" => child.get("name").and_then(Value::as_str),
                    "secret" => child
                        .get("secretName")
                        .or_else(|| child.get("name"))
                        .and_then(Value::as_str),
                    _ => return references_ok(child, known),
                };
                let Some(name) = reference.filter(|name| !name.is_empty()) else {
                    return false;
                };
                let item_key = child
                    .get("key")
                    .and_then(Value::as_str)
                    .filter(|key| !key.is_empty());
                if key == "secretKeyRef" && item_key.is_none() {
                    return false;
                }
                let optional = child["optional"] == true;
                let items_exist = child.get("items").is_none_or(|items| {
                    items.as_array().is_some_and(|items| {
                        items.iter().all(|item| {
                            item.get("key")
                                .and_then(Value::as_str)
                                .filter(|key| !key.is_empty())
                                .is_some_and(|key| optional || known(name, Some(key)))
                        })
                    })
                });
                (optional || known(name, item_key)) && items_exist && references_ok(child, known)
            }),
            Value::Array(values) => values.iter().all(|value| references_ok(value, known)),
            _ => true,
        }
    }
    resources
        .iter()
        .flat_map(|resource| rendered_pod_specs(resource))
        .all(|spec| references_ok(spec, &known))
}

fn deployment_ready(deployment: &Deployment) -> bool {
    deployment.metadata.deletion_timestamp.is_none()
        && deployment.status.as_ref().is_some_and(|status| {
            status
                .ready_replicas
                .or(status.available_replicas)
                .unwrap_or(0)
                > 0
                && deployment.metadata.generation.is_none_or(|generation| {
                    status
                        .observed_generation
                        .is_some_and(|observed| observed >= generation)
                })
        })
}

/// A confirmed-absent JobSet controller gates: oracle CLI parity
/// (`check_jobset_controller` FAILs "JobSet controller
/// not found"). With the JobSet CRD installed but no controller, JobSets are
/// accepted yet never reconciled, so every benchmark hangs with no pods
/// while preflight reports readiness. Found-but-unready and unverifiable
/// discovery stay advisory (oracle WARN/SKIP); only confirmed absence —
/// both discovery namespaces listed without error and nothing found — is
/// error-severity.
fn jobset_controller_check(candidates: &[Deployment], discovery_errors: Vec<String>) -> Value {
    let ready = candidates.iter().any(deployment_ready);
    let outcome = if ready {
        "ready"
    } else if !discovery_errors.is_empty() {
        "unknown"
    } else if candidates.is_empty() {
        "missing"
    } else {
        "unready"
    };
    let severity = if ready {
        "info"
    } else if outcome == "missing" {
        "error"
    } else {
        "warn"
    };
    serde_json::json!({
        "name":"jobset_controller","severity":severity,"ok":ready,
        "outcome":outcome,
        "discovery_errors":discovery_errors,
        "note":"JobSet controller discovery covers jobset-system and kube-system; installation outside these namespaces requires separate verification",
    })
}

pub(super) async fn infrastructure_checks(client: Client, namespace: &str) -> Vec<Value> {
    let mut checks = Vec::new();
    let mut candidates = Vec::new();
    let mut discovery_errors = Vec::new();
    for namespace in ["jobset-system", "kube-system"] {
        let deployments: Api<Deployment> = Api::namespaced(client.clone(), namespace);
        match deployments.list(&ListParams::default().limit(256)).await {
            Ok(list) => {
                if list
                    .metadata
                    .continue_
                    .as_ref()
                    .is_some_and(|token| !token.is_empty())
                {
                    discovery_errors.push("deployment discovery truncated".to_owned());
                }
                candidates.extend(list.items.into_iter().filter(|deployment| {
                    deployment
                        .metadata
                        .name
                        .as_deref()
                        .is_some_and(|name| name.to_ascii_lowercase().contains("jobset"))
                        || deployment.metadata.labels.as_ref().is_some_and(|labels| {
                            labels
                                .get("app.kubernetes.io/name")
                                .is_some_and(|name| name == "jobset")
                        })
                }));
            }
            Err(error) => discovery_errors.push(api_error_note(&error)),
        }
    }
    checks.push(jobset_controller_check(&candidates, discovery_errors));
    let dns: Api<Deployment> = Api::namespaced(client.clone(), "kube-system");
    let outcome = dns
        .list(&ListParams::default().labels("k8s-app=kube-dns").limit(256))
        .await;
    let ready = outcome
        .as_ref()
        .is_ok_and(|list| list.items.iter().any(deployment_ready));
    checks.push(serde_json::json!({
        "name":"coredns_controller","severity":if ready {"info"} else {"warn"},"ok":ready,
        "outcome":if ready {"ready"} else if outcome.is_err() {"unknown"} else {"missing_or_unready"},
        "error":outcome.as_ref().err().map(api_error_note),
        "note":"Controller readiness is not endpoint DNS resolution proof",
    }));
    let policies: Api<k8s_openapi::api::networking::v1::NetworkPolicy> =
        Api::namespaced(client, namespace);
    let outcome = policies.list(&ListParams::default().limit(256)).await;
    let empty = outcome.as_ref().is_ok_and(|list| {
        list.items.is_empty()
            && list
                .metadata
                .continue_
                .as_ref()
                .is_none_or(String::is_empty)
    });
    checks.push(serde_json::json!({
        "name":"network_policies","severity":if empty {"info"} else {"warn"},"ok":empty,
        "outcome":if empty {"none_observed"} else if outcome.is_err() {"unknown"} else {"review_required"},
        "error":outcome.as_ref().err().map(api_error_note),
        "note":"Policy presence requires review; this check does not prove effective CNI connectivity",
    }));
    checks
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn node() -> Node {
        serde_json::from_value(json!({"metadata":{"name":"n", "labels":{"pool":"gpu"}},"spec":{},"status":{"conditions":[{"type":"Ready","status":"True"}],"allocatable":{"cpu":"4","memory":"8Gi","pods":"10"}}})).unwrap()
    }

    fn workload(cpu: &str, replicas: u64) -> Value {
        json!({"spec":{"replicatedJobs":[{"replicas":replicas,"template":{"spec":{"parallelism":1,"template":{"spec":{"containers":[{"name":"c","resources":{"requests":{"cpu":cpu}}}]}}}}}]}})
    }

    fn deployment(name: &str, ready_replicas: i32) -> Deployment {
        serde_json::from_value(
            json!({"metadata":{"name":name},"status":{"readyReplicas":ready_replicas}}),
        )
        .unwrap()
    }

    #[test]
    fn missing_jobset_controller_gates_with_error_severity() {
        // Oracle CLI parity: `check_jobset_controller` FAILs "JobSet
        // controller not found" and the CLI
        // exits 1 — JobSets would be accepted but never reconciled.
        let check = jobset_controller_check(&[], vec![]);
        assert_eq!(check["severity"], "error", "{check}");
        assert_eq!(check["ok"], false, "{check}");
        assert_eq!(check["outcome"], "missing", "{check}");
    }

    #[test]
    fn ready_jobset_controller_is_info_and_passing() {
        let check = jobset_controller_check(&[deployment("jobset-controller", 1)], vec![]);
        assert_eq!(check["severity"], "info", "{check}");
        assert_eq!(check["ok"], true, "{check}");
        assert_eq!(check["outcome"], "ready", "{check}");
    }

    #[test]
    fn unready_jobset_controller_stays_advisory() {
        // Oracle WARN: "JobSet controller found but not ready" never gated.
        let check = jobset_controller_check(&[deployment("jobset-controller", 0)], vec![]);
        assert_eq!(check["severity"], "warn", "{check}");
        assert_eq!(check["ok"], false, "{check}");
        assert_eq!(check["outcome"], "unready", "{check}");
    }

    #[test]
    fn unverifiable_jobset_controller_discovery_stays_advisory() {
        // Oracle SKIP/WARN on API errors: discovery that could not run is
        // not confirmed absence and must not gate.
        let check = jobset_controller_check(&[], vec!["forbidden".to_owned()]);
        assert_eq!(check["severity"], "warn", "{check}");
        assert_eq!(check["ok"], false, "{check}");
        assert_eq!(check["outcome"], "unknown", "{check}");
    }

    #[test]
    fn ready_free_capacity_is_per_pod_and_subtracts_running_requests() {
        let n = node();
        let w = workload("2", 2);
        assert!(free_capacity(&[&w], std::slice::from_ref(&n), &[]).unwrap());
        let pod: Pod = serde_json::from_value(json!({"metadata":{"name":"busy"},"spec":{"nodeName":"n","containers":[{"name":"c","resources":{"requests":{"cpu":"1"}}}]},"status":{"phase":"Running"}})).unwrap();
        assert!(!free_capacity(&[&w], std::slice::from_ref(&n), &[pod]).unwrap());
        let too_large = workload("5", 1);
        assert!(!free_capacity(&[&too_large], &[n], &[]).unwrap());
    }

    #[test]
    fn cordon_readiness_placement_and_tolerations_are_effective() {
        let mut n = node();
        let w = workload("1", 1);
        n.spec.as_mut().unwrap().unschedulable = Some(true);
        assert!(!free_capacity(&[&w], std::slice::from_ref(&n), &[]).unwrap());
        n.spec.as_mut().unwrap().unschedulable = Some(false);
        n.status.as_mut().unwrap().conditions.as_mut().unwrap()[0].status = "False".to_owned();
        assert!(!free_capacity(&[&w], std::slice::from_ref(&n), &[]).unwrap());
        n = node();
        n.spec.as_mut().unwrap().taints = Some(vec![
            serde_json::from_value(
                json!({"key":"dedicated","value":"bench","effect":"NoSchedule"}),
            )
            .unwrap(),
        ]);
        assert!(!free_capacity(&[&w], std::slice::from_ref(&n), &[]).unwrap());
        let mut tolerated = w;
        tolerated["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]["tolerations"] =
            json!([{"key":"dedicated","value":"bench","effect":"NoSchedule"}]);
        assert!(free_capacity(&[&tolerated], &[n], &[]).unwrap());
    }

    #[test]
    fn admission_defaults_contribute_to_effective_requests_and_limit_validation() {
        let range: LimitRange = serde_json::from_value(json!({"metadata":{"name":"defaults"},"spec":{"limits":[{"type":"Container","defaultRequest":{"cpu":"2"},"default":{"cpu":"3"},"min":{"cpu":"1"},"max":{"cpu":"4"}}]}})).unwrap();
        let mut resource = workload("1", 1);
        resource["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]["containers"]
            [0]["resources"]
            .as_object_mut()
            .unwrap()
            .remove("requests");
        apply_limit_defaults(&mut resource, std::slice::from_ref(&range)).unwrap();
        assert_eq!(workload_totals(&[&resource]).unwrap()["cpu"], 2.0);
        assert!(within_limit_ranges(&[&resource], std::slice::from_ref(&range)).unwrap());
        resource["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]["containers"]
            [0]["resources"]["requests"]["cpu"] = json!("500m");
        assert!(!within_limit_ranges(&[&resource], &[range]).unwrap());
    }

    #[test]
    fn secret_references_cover_init_env_from_and_projected_item_keys() {
        let secret: Secret = serde_json::from_value(
            json!({"metadata":{"name":"inputs"},"data":{"present":"Zml4dHVyZQ=="}}),
        )
        .unwrap();
        for (reference, expected) in [
            (
                json!({"initContainers":[{"env":[{"valueFrom":{"secretKeyRef":{"name":"inputs","key":"","optional":true}}}]}]}),
                false,
            ),
            (
                json!({"volumes":[{"projected":{"sources":[{"secret":{"name":"inputs","optional":true,"items":[{"key":"","path":"input"}]}}]}}]}),
                false,
            ),
            (
                json!({"initContainers":[{"envFrom":[{"secretRef":{"name":"","optional":true}}]}]}),
                false,
            ),
            (
                json!({"initContainers":[{"env":[{"valueFrom":{"secretKeyRef":{"name":"inputs","key":"present"}}}]}]}),
                true,
            ),
            (
                json!({"initContainers":[{"envFrom":[{"secretRef":{"name":"inputs"}}]}]}),
                true,
            ),
            (
                json!({"volumes":[{"projected":{"sources":[{"secret":{"name":"inputs","items":[{"key":"missing","path":"input"}]}}]}}]}),
                false,
            ),
            (
                json!({"volumes":[{"projected":{"sources":[{"secret":{"name":"inputs","optional":true,"items":[{"key":"missing","path":"input"}]}}]}}]}),
                true,
            ),
            (
                json!({"volumes":[{"secret":{"secretName":"absent"}}]}),
                false,
            ),
            (
                json!({"volumes":[{"secret":{"secretName":"absent","optional":true}}]}),
                true,
            ),
            (
                json!({"initContainers":[{"env":[{"valueFrom":{"secretKeyRef":{"name":"inputs"}}}]}]}),
                false,
            ),
        ] {
            let mut resource = workload("1", 1);
            resource["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]
                .as_object_mut()
                .unwrap()
                .extend(reference.as_object().unwrap().clone());
            assert_eq!(
                referenced_secrets_exist(&[&resource], std::slice::from_ref(&secret), &[]),
                expected,
                "{reference}"
            );
        }
    }

    #[test]
    fn malformed_resource_defaults_return_value_free_errors_without_panicking() {
        for invalid in [
            json!("do-not-reflect"),
            json!({"requests":"do-not-reflect"}),
        ] {
            let mut resource = workload("1", 1);
            resource["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]["containers"]
                [0]["resources"] = invalid;
            let error = apply_limit_defaults(&mut resource, &[]).unwrap_err();
            assert!(!error.to_string().contains("do-not-reflect"));
        }
    }

    #[test]
    fn explicit_limits_default_requests_before_namespace_defaults() {
        let range: LimitRange = serde_json::from_value(json!({"metadata":{},"spec":{"limits":[{"type":"Container","defaultRequest":{"cpu":"1"}}]}})).unwrap();
        let mut resource = workload("1", 1);
        resource["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]["containers"]
            [0]["resources"] = json!({"limits":{"cpu":"4"}});
        apply_limit_defaults(&mut resource, &[range]).unwrap();
        assert_eq!(workload_totals(&[&resource]).unwrap()["cpu"], 4.0);
    }

    #[test]
    fn minimum_only_ranges_accept_requests_without_limits_but_ratios_do_not() {
        let resource = workload("200m", 1);
        let range: LimitRange = serde_json::from_value(
            json!({"metadata":{},"spec":{"limits":[{"type":"Container","min":{"cpu":"100m"}}]}}),
        )
        .unwrap();
        assert!(within_limit_ranges(&[&resource], &[range]).unwrap());
        let ratio: LimitRange = serde_json::from_value(json!({"metadata":{},"spec":{"limits":[{"type":"Container","maxLimitRequestRatio":{"cpu":"2"}}]}})).unwrap();
        assert!(!within_limit_ranges(&[&resource], &[ratio]).unwrap());
        let pod: LimitRange = serde_json::from_value(
            json!({"metadata":{},"spec":{"limits":[{"type":"Pod","max":{"cpu":"1"}}]}}),
        )
        .unwrap();
        assert!(within_limit_ranges(&[&resource], &[pod]).is_err());
    }

    #[test]
    fn quota_checks_limits_and_refuses_unreconciled_or_unsupported_accounting() {
        let mut resource = workload("100m", 1);
        resource["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]["containers"]
            [0]["resources"]["limits"] = json!({"cpu":"2"});
        let value = json!({"metadata":{},"spec":{"hard":{"limits.cpu":"1"}},"status":{"hard":{"limits.cpu":"1"},"used":{"limits.cpu":"0"}}});
        let quota = serde_json::from_value(value.clone()).unwrap();
        assert!(!quota_capacity(&[&resource], &[quota]).unwrap());
        let requests = json!({"metadata":{},"spec":{"hard":{"requests.cpu":"1"}},"status":{"hard":{"requests.cpu":"1"},"used":{"requests.cpu":"0"}}});
        assert!(
            quota_capacity(
                &[&resource],
                &[serde_json::from_value(requests.clone()).unwrap()]
            )
            .unwrap()
        );
        let mut cases = Vec::new();
        let mut scoped = requests.clone();
        scoped["spec"]["scopes"] = json!(["BestEffort"]);
        cases.push(scoped);
        let mut missing = requests.clone();
        missing.as_object_mut().unwrap().remove("status");
        cases.push(missing);
        let mut empty = requests.clone();
        empty["status"] = json!({});
        cases.push(empty);
        let mut stale = requests.clone();
        stale["spec"]["hard"]["requests.cpu"] = json!("2");
        cases.push(stale);
        let mut no_usage = requests.clone();
        no_usage["status"]["used"] = json!({});
        cases.push(no_usage);
        cases.push(json!({"metadata":{},"spec":{"hard":{"count/jobs.batch":"1"}},"status":{"hard":{"count/jobs.batch":"1"},"used":{"count/jobs.batch":"0"}}}));
        for case in cases {
            assert!(
                quota_capacity(
                    &[&resource],
                    &[serde_json::from_value(case.clone()).unwrap()]
                )
                .is_err(),
                "{case}"
            );
        }
    }

    #[test]
    fn pod_level_resources_survive_raw_inventory_as_unknown_not_free_capacity() {
        let mut resource = workload("1", 1);
        resource["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]["resources"] =
            json!({"requests":{"cpu":"8"}});
        assert!(free_capacity(&[&resource], &[node()], &[]).is_err());
        let raw = json!({"apiVersion":"v1","kind":"Pod","metadata":{"name":"active"},"spec":{"nodeName":"n","resources":{"requests":{"cpu":"8"}},"containers":[{"name":"c","resources":{"requests":{"cpu":"1"}}}]},"status":{"phase":"Running"}});
        let active: DynamicObject = serde_json::from_value(raw.clone()).unwrap();
        assert!(free_capacity_from_inventory(&[&workload("1", 1)], &[node()], &[active]).is_err());
        let mut complete = raw;
        complete["status"]["phase"] = json!("Succeeded");
        assert!(
            free_capacity_from_inventory(
                &[&workload("1", 1)],
                &[node()],
                &[serde_json::from_value(complete).unwrap()]
            )
            .unwrap()
        );
    }

    #[test]
    fn first_fit_failure_is_only_a_missing_witness() {
        let mut nodes = vec![node(), node()];
        for (index, cpu) in ["5", "6"].into_iter().enumerate() {
            nodes[index].metadata.name = Some(format!("n{index}"));
            nodes[index]
                .status
                .as_mut()
                .unwrap()
                .allocatable
                .as_mut()
                .unwrap()
                .insert(
                    "cpu".to_owned(),
                    k8s_openapi::apimachinery::pkg::api::resource::Quantity(cpu.to_owned()),
                );
        }
        let mut workload = workload("3", 2);
        workload["spec"]["replicatedJobs"].as_array_mut().unwrap().push(json!({"replicas":1,"template":{"spec":{"parallelism":1,"template":{"spec":{"containers":[{"name":"c","resources":{"requests":{"cpu":"4"}}}]}}}}}));
        assert!(!free_capacity(&[&workload], &nodes, &[]).unwrap());
    }

    #[test]
    fn init_sidecars_overhead_and_replica_totals_match_pod_accounting() {
        let spec = json!({"containers":[{"resources":{"requests":{"cpu":"1"}}}],"initContainers":[{"restartPolicy":"Always","resources":{"requests":{"cpu":"500m"}}},{"resources":{"requests":{"cpu":"3"}}}],"overhead":{"cpu":"100m"}});
        assert!((pod_requests(&spec).unwrap()["cpu"] - 3.6).abs() < 1e-9);
        let mut w = workload("1", 2);
        w["spec"]["replicatedJobs"]
            .as_array_mut()
            .unwrap()
            .push(workload("3", 1)["spec"]["replicatedJobs"][0].clone());
        assert_eq!(workload_totals(&[&w]).unwrap()["cpu"], 5.0);
    }
}
