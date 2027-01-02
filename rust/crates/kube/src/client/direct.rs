// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! UID-anchored direct workload submission, discovery and teardown.

use super::*;

const MODE_LABEL: &str = "aiperf.nvidia.com/deployment-mode";
const JOB_LABEL: &str = "aiperf.nvidia.com/job-id";
const ANCHOR_ANNOTATION: &str = "aiperf.nvidia.com/direct-anchor-uid";

struct ObservedResource {
    resource: ApiResource,
    object: DynamicObject,
}

/// Complete verified membership retained across destructive-command confirmation.
pub(super) struct Target {
    pub(super) anchor: DynamicObject,
    members: Vec<ObservedResource>,
}

fn identity(object: &DynamicObject) -> Result<(&str, &str, &str)> {
    Ok((
        object
            .metadata
            .name
            .as_deref()
            .filter(|value| !value.is_empty())
            .context("resource has no name")?,
        object
            .metadata
            .uid
            .as_deref()
            .filter(|value| !value.is_empty())
            .context("resource has no UID; refusing unfenced mutation")?,
        object
            .metadata
            .resource_version
            .as_deref()
            .filter(|value| !value.is_empty())
            .context("resource has no resourceVersion; refusing unfenced mutation")?,
    ))
}

fn api_resource(kind: &str) -> ApiResource {
    let group = match kind {
        "Role" | "RoleBinding" => "rbac.authorization.k8s.io",
        "JobSet" => JOBSET_GROUP,
        _ => "",
    };
    let version = if kind == "JobSet" {
        JOBSET_VERSION
    } else {
        "v1"
    };
    ApiResource::from_gvk(&GroupVersionKind::gvk(group, version, kind))
}

async fn get_optional(api: &Api<DynamicObject>, name: &str) -> Result<Option<DynamicObject>> {
    match api.get(name).await {
        Ok(object) => Ok(Some(object)),
        Err(kube::Error::Api(status)) if status.code == 404 => Ok(None),
        Err(error) => Err(error).context("observe direct resource"),
    }
}

async fn delete_one(client: Client, namespace: &str, resource: &ObservedResource) -> Result<()> {
    let (name, uid, version) = identity(&resource.object)?;
    let api: Api<DynamicObject> = Api::namespaced_with(client, namespace, &resource.resource);
    let params = DeleteParams {
        preconditions: Some(Preconditions {
            uid: Some(uid.to_owned()),
            resource_version: Some(version.to_owned()),
        }),
        propagation_policy: Some(kube::api::PropagationPolicy::Foreground),
        ..Default::default()
    };
    match api.delete(name, &params).await {
        Ok(_) => Ok(()),
        Err(kube::Error::Api(error)) if error.code == 404 => Ok(()),
        Err(error) => Err(error).context("delete UID-fenced direct resource"),
    }
}

async fn rollback(client: Client, namespace: &str, created: &[ObservedResource]) -> Result<()> {
    for resource in created.iter().rev() {
        delete_and_wait(client.clone(), namespace, resource)
            .await
            .context(
                "direct rollback incomplete; support resources and anchor retained for inspection",
            )?;
    }
    Ok(())
}

fn ownership_anchor(documents: &[Value]) -> Result<&Value> {
    let mut anchors = documents
        .iter()
        .filter(|document| document["kind"] == "ConfigMap");
    let anchor = anchors
        .next()
        .context("direct deployment requires a ConfigMap ownership anchor")?;
    ensure!(
        anchors.next().is_none(),
        "direct deployment requires exactly one ConfigMap ownership anchor"
    );
    Ok(anchor)
}

pub(super) async fn submit(
    client: Client,
    namespace: &str,
    documents: &[Value],
) -> Result<Vec<Value>> {
    let anchor_document = ownership_anchor(documents)?;
    let job_id = documents
        .iter()
        .find_map(|document| {
            document
                .pointer("/metadata/labels/aiperf.nvidia.com~1job-id")
                .and_then(Value::as_str)
        })
        .context("direct deployment has no benchmark identity")?;
    ensure_dns_subdomain(job_id, "job ID")?;
    let (_, anchor_name) = resource_identity(anchor_document)?;
    // Finish every fallible local extraction/decode before acquiring resources.
    // Once creation starts, ownership metadata is stamped through typed fields.
    let prepared = std::iter::once(anchor_document)
        .chain(
            documents
                .iter()
                .filter(|document| document["kind"] != "ConfigMap"),
        )
        .map(|document| {
            let resource = resource_from_document(document)?;
            let (kind, name) = resource_identity(document)?;
            ensure_dns_subdomain(&name, "direct Kubernetes resource name")?;
            let object: DynamicObject = serde_json::from_value(document.clone()).map_err(|_| {
                anyhow::anyhow!(
                    "decode anchored direct resource: invalid Kubernetes object metadata"
                )
            })?;
            ensure!(
                object
                    .metadata
                    .namespace
                    .as_deref()
                    .is_none_or(|value| value == namespace),
                "direct Kubernetes resource namespace does not match submission namespace"
            );
            Ok((resource, kind, name, object))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut created: Vec<ObservedResource> = Vec::new();
    let mut responses = Vec::new();
    let mut anchor_uid: Option<String> = None;
    for (resource, kind, name, mut object) in prepared {
        let labels = object.metadata.labels.get_or_insert_default();
        labels.insert(MODE_LABEL.to_owned(), "direct".to_owned());
        labels.insert(JOB_LABEL.to_owned(), job_id.to_owned());
        if let Some(uid) = anchor_uid.as_ref() {
            object
                .metadata
                .annotations
                .get_or_insert_default()
                .insert(ANCHOR_ANNOTATION.to_owned(), uid.clone());
            object.metadata.owner_references = Some(vec![
                k8s_openapi::apimachinery::pkg::apis::meta::v1::OwnerReference {
                    api_version: "v1".to_owned(),
                    kind: "ConfigMap".to_owned(),
                    name: anchor_name.clone(),
                    uid: uid.clone(),
                    controller: Some(true),
                    block_owner_deletion: Some(false),
                },
            ]);
        } else {
            object.data["immutable"] = serde_json::json!(true);
        }
        let api: Api<DynamicObject> = Api::namespaced_with(client.clone(), namespace, &resource);
        let outcome = api.create(&PostParams::default(), &object).await;
        let response = match outcome {
            Ok(response) => response,
            Err(error) => {
                let rejected = matches!(&error, kube::Error::Api(status) if matches!(status.code, 400 | 401 | 403 | 404 | 405 | 409 | 410 | 413 | 415 | 422));
                // Keep the typed error as the source so the dispatch boundary
                // redacts and terminal-escapes its remote Status text.
                if !rejected {
                    return Err(anyhow::Error::new(error).context(format!(
                        "direct {kind} creation outcome is indeterminate; ownership anchor and support resources retained. Inspect the exact run before retrying"
                    )));
                }
                let cleanup = rollback(client.clone(), namespace, &created).await;
                let cleanup_note = if cleanup.is_err() {
                    " (Rollback was incomplete; retain and inspect the ownership anchor.)"
                } else {
                    ""
                };
                if matches!(&error, kube::Error::Api(status) if status.code == 409) {
                    let existing = api.get(&name).await.ok();
                    let owner_conflict = existing.as_ref().is_some_and(|existing| {
                        existing
                            .metadata
                            .owner_references
                            .as_ref()
                            .is_some_and(|owners| {
                                owners.iter().any(|owner| {
                                    owner.controller == Some(true)
                                        && owner.uid != anchor_uid.as_deref().unwrap_or("")
                                })
                            })
                    });
                    anyhow::bail!(
                        "direct {kind} {name} already exists in namespace {namespace}{}; direct mode refuses to adopt existing workload resources. Delete the prior direct-mode resources (including the key-bearing bootstrap Secrets) or choose a unique --name.{cleanup_note}",
                        if owner_conflict {
                            " with a different controller owner"
                        } else {
                            ""
                        }
                    );
                }
                return Err(anyhow::Error::new(error).context(format!(
                    "create direct {kind} in namespace {namespace}{cleanup_note}"
                )));
            }
        };
        // The acknowledgement is our only deletion authority, including rollback.
        // A complete identity for a different object grants no such authority.
        let acknowledgement = identity(&response).and_then(|(ack_name, _, _)| {
            ensure!(
                ack_name == name
                    && response.metadata.namespace.as_deref() == Some(namespace)
                    && response.types == object.types,
                "direct create acknowledgement does not match the requested resource"
            );
            Ok(())
        });
        if let Err(error) = acknowledgement {
            return Err(error).context("direct create acknowledgement lacks deletion authority; indeterminate creation, ownership anchor and support resources retained");
        }
        if anchor_uid.is_none() {
            anchor_uid = response.metadata.uid.clone();
        }
        responses.push(serde_json::to_value(&response)?);
        created.push(ObservedResource {
            resource,
            object: response,
        });
    }
    Ok(responses)
}

fn belongs_to_anchor(object: &DynamicObject, job_id: &str, anchor: &DynamicObject) -> bool {
    let Some(uid) = anchor.metadata.uid.as_deref() else {
        return false;
    };
    object.metadata.labels.as_ref().is_some_and(|labels| {
        labels
            .get(MODE_LABEL)
            .is_some_and(|value| value == "direct")
            && labels.get(JOB_LABEL).is_some_and(|value| value == job_id)
    }) && object
        .metadata
        .annotations
        .as_ref()
        .is_some_and(|annotations| {
            annotations
                .get(ANCHOR_ANNOTATION)
                .is_some_and(|value| value == uid)
        })
        && object
            .metadata
            .owner_references
            .as_ref()
            .is_some_and(|owners| {
                owners.iter().any(|owner| {
                    owner.api_version == "v1"
                        && owner.kind == "ConfigMap"
                        && Some(&owner.name) == anchor.metadata.name.as_ref()
                        && owner.uid == uid
                        && owner.controller == Some(true)
                })
            })
}

pub(super) async fn resolve(
    client: Client,
    namespace: &str,
    job_id: &str,
) -> Result<Option<Target>> {
    ensure_dns_subdomain(job_id, "job ID")?;
    let root = format!("aiperf-{job_id}");
    let config_name = format!("{root}-config");
    let configs: Api<DynamicObject> =
        Api::namespaced_with(client.clone(), namespace, &api_resource("ConfigMap"));
    let Some(anchor) = get_optional(&configs, &config_name)
        .await
        .context("discover direct ownership anchor")?
    else {
        return Ok(None);
    };
    if !anchor.metadata.labels.as_ref().is_some_and(|labels| {
        labels
            .get(MODE_LABEL)
            .is_some_and(|value| value == "direct")
    }) {
        return Ok(None);
    }
    ensure!(
        anchor.metadata.labels.as_ref().is_some_and(|labels| labels
            .get(MODE_LABEL)
            .is_some_and(|value| value == "direct")
            && labels.get(JOB_LABEL).is_some_and(|value| value == job_id)),
        "direct ownership anchor is unverified; refusing suffix-based resource deletion"
    );
    identity(&anchor)?;
    let mut members = Vec::new();
    // The workload is removed before its bootstrap material and authority.
    for (kind, name) in [
        ("JobSet", root.clone()),
        ("Secret", format!("{root}-bootstrap")),
        ("RoleBinding", root.clone()),
        ("Role", root),
    ] {
        let resource = api_resource(kind);
        let api: Api<DynamicObject> = Api::namespaced_with(client.clone(), namespace, &resource);
        if let Some(object) = get_optional(&api, &name)
            .await
            .with_context(|| format!("observe owned direct {kind}"))?
        {
            ensure!(
                belongs_to_anchor(&object, job_id, &anchor),
                "direct {kind} {name} ownership does not match the observed anchor; nothing deleted"
            );
            identity(&object)?;
            members.push(ObservedResource { resource, object });
        }
    }
    members.push(ObservedResource {
        resource: api_resource("ConfigMap"),
        object: anchor.clone(),
    });
    Ok(Some(Target { anchor, members }))
}

pub(super) async fn delete(client: Client, namespace: &str, target: &Target) -> Result<()> {
    for member in &target.members {
        delete_and_wait(client.clone(), namespace, member).await?;
    }
    Ok(())
}

async fn delete_and_wait(client: Client, namespace: &str, member: &ObservedResource) -> Result<()> {
    delete_one(client.clone(), namespace, member).await?;
    let (name, uid, _) = identity(&member.object)?;
    let api: Api<DynamicObject> = Api::namespaced_with(client, namespace, &member.resource);
    // Allow the default 30-second Pod grace period plus foreground GC propagation.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(120);
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        ensure!(
            !remaining.is_zero(),
            "direct resource deletion is still pending; support resources retained for safe retry"
        );
        let current = tokio::time::timeout(remaining, get_optional(&api, name))
            .await
            .context("direct teardown observation deadline")??;
        let Some(current) = current else {
            return Ok(());
        };
        ensure!(
            current.metadata.uid.as_deref() == Some(uid),
            "direct resource was replaced during teardown; refusing further deletion"
        );
        tokio::time::sleep(Duration::from_millis(100).min(remaining)).await;
    }
}

pub(super) async fn inventory(client: Client, namespace: Option<&str>) -> Result<Vec<Value>> {
    let api: Api<DynamicObject> = match namespace {
        Some(namespace) => Api::namespaced_with(client.clone(), namespace, &jobset_resource()),
        None => Api::all_with(client.clone(), &jobset_resource()),
    };
    let list = list_all_pages(
        &api,
        &ListParams::default()
            .labels(JOB_LABEL)
            .limit(MAX_INVENTORY_PAGE),
        "direct JobSets",
        true,
    )
    .await
    .context("discover direct JobSets")?;
    let mut resources = Vec::new();
    for object in list {
        if let Some(value) = project(client.clone(), object).await? {
            resources.push(value);
        }
    }
    Ok(resources)
}

async fn owned_pods(
    client: Client,
    namespace: &str,
    jobset: &DynamicObject,
    pods: Vec<Pod>,
) -> Result<Vec<Pod>> {
    let uid = jobset
        .metadata
        .uid
        .as_deref()
        .filter(|uid| !uid.is_empty())
        .context("JobSet has no incarnation UID")?;
    let resource = ApiResource::from_gvk(&GroupVersionKind::gvk("batch", "v1", "Job"));
    let jobs: Api<DynamicObject> = Api::namespaced_with(client, namespace, &resource);
    let mut cache: std::collections::BTreeMap<String, std::collections::BTreeMap<String, bool>> =
        std::collections::BTreeMap::new();
    let mut owned = Vec::new();
    for pod in pods {
        let Some(owner) = pod
            .metadata
            .owner_references
            .as_ref()
            .and_then(|owners| owners.iter().find(|owner| owner.controller == Some(true)))
        else {
            continue;
        };
        let matches = if owner.kind == "JobSet"
            && owner.api_version == format!("{JOBSET_GROUP}/{JOBSET_VERSION}")
        {
            owner.uid == uid
        } else if owner.kind == "Job" && owner.api_version == "batch/v1" {
            if let Some(matches) = cache
                .get(owner.name.as_str())
                .and_then(|uids| uids.get(owner.uid.as_str()))
            {
                *matches
            } else {
                let job = get_optional(&jobs, &owner.name).await?;
                let matches = job.is_some_and(|job| {
                    job.metadata.uid.as_deref() == Some(owner.uid.as_str())
                        && job
                            .metadata
                            .owner_references
                            .as_ref()
                            .is_some_and(|owners| {
                                owners.iter().any(|owner| {
                                    owner.controller == Some(true)
                                        && owner.kind == "JobSet"
                                        && owner.api_version
                                            == format!("{JOBSET_GROUP}/{JOBSET_VERSION}")
                                        && owner.uid == uid
                                })
                            })
                });
                cache
                    .entry(owner.name.clone())
                    .or_default()
                    .insert(owner.uid.clone(), matches);
                matches
            }
        } else {
            false
        };
        if matches {
            owned.push(pod);
        }
    }
    Ok(owned)
}

pub(super) async fn project(client: Client, object: DynamicObject) -> Result<Option<Value>> {
    if object
        .metadata
        .owner_references
        .as_ref()
        .is_some_and(|owners| {
            owners
                .iter()
                .any(|owner| owner.controller == Some(true) && owner.api_version.starts_with(GROUP))
        })
    {
        return Ok(None);
    }
    let Some(job_id) = object
        .metadata
        .labels
        .as_ref()
        .and_then(|labels| labels.get(JOB_LABEL))
    else {
        return Ok(None);
    };
    let namespace = object
        .metadata
        .namespace
        .as_deref()
        .context("direct JobSet has no namespace")?;
    let pods: Api<Pod> = Api::namespaced(client.clone(), namespace);
    // The configured client bounds each request. An additional deadline around
    // the whole inventory would reject healthy workloads as their page and
    // ownership-lookup counts grow.
    let pods: Result<Vec<Pod>> = async {
        let list = list_all_pages(
            &pods,
            &ListParams::default()
                .labels(&format!("{JOB_LABEL}={job_id}"))
                .limit(MAX_INVENTORY_PAGE),
            "direct Pods",
            false,
        )
        .await?;
        owned_pods(client, namespace, &object, list).await
    }
    .await;
    let mut value = serde_json::to_value(&object)?;
    let conditions = value
        .pointer("/status/conditions")
        .and_then(Value::as_array);
    let has_condition = |kind: &str| {
        conditions.is_some_and(|conditions| {
            conditions
                .iter()
                .any(|condition| condition["type"] == kind && condition["status"] == "True")
        })
    };
    // JobSet v0.8.0 has no Cancelled condition, and Suspended is not terminal
    // cancellation. Match the oracle's terminal precedence: Completed, Failed.
    let phase = if has_condition("Completed") {
        "Completed"
    } else if has_condition("Failed") {
        "Failed"
    } else if pods.as_ref().is_ok_and(|list| {
        list.iter().any(|pod| {
            pod.metadata.deletion_timestamp.is_none()
                && pod
                    .status
                    .as_ref()
                    .and_then(|status| status.phase.as_deref())
                    == Some("Running")
        })
    }) {
        "Running"
    } else if pods.is_err() {
        "Unknown"
    } else {
        "Pending"
    };
    value["status"]["phase"] = serde_json::json!(phase);
    value["deploymentMode"] = serde_json::json!("direct");
    value["jobId"] = serde_json::json!(job_id);
    value["status"]["podInventoryVerified"] = serde_json::json!(pods.is_ok());
    value["status"]["podInventoryError"] = serde_json::json!(
        pods.as_ref()
            .err()
            .map(|_| "Pod inventory or ownership could not be verified")
    );
    value["status"]["pods"] = serde_json::json!(pods.as_ref().map(Vec::len).ok());
    value["status"]["readyPods"] = serde_json::json!(pods.as_ref().ok().map(|list| {
        list.iter()
            .filter(|pod| {
                pod.metadata.deletion_timestamp.is_none()
                    && pod.status.as_ref().is_some_and(|status| {
                        status.phase.as_deref() == Some("Running")
                            && status.conditions.as_ref().is_some_and(|conditions| {
                                conditions.iter().any(|condition| {
                                    condition.type_ == "Ready" && condition.status == "True"
                                })
                            })
                    })
            })
            .count()
    }));
    Ok(Some(value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::BodyExt as _;
    use serde_json::json;
    use std::sync::Mutex;

    type Requests = Arc<Mutex<Vec<(http::Method, String, Value)>>>;

    fn direct_documents() -> Vec<Value> {
        vec![
            json!({"apiVersion":"v1","kind":"ConfigMap","immutable":false,"metadata":{
                "name":"anchor","namespace":"bench","labels":{
                    "aiperf.nvidia.com/job-id":"run","aiperf.nvidia.com/deployment-mode":"wrong"
                }
            }}),
            json!({"apiVersion":"v1","kind":"Secret","metadata":{
                "name":"bootstrap","namespace":"bench","labels":{
                    "aiperf.nvidia.com/job-id":"wrong","aiperf.nvidia.com/deployment-mode":"wrong"
                }
            }}),
            json!({"apiVersion":"rbac.authorization.k8s.io/v1","kind":"Role","metadata":{
                "name":"permissions","namespace":"bench"
            }}),
            json!({"apiVersion":"jobset.x-k8s.io/v1alpha2","kind":"JobSet","metadata":{
                "name":"reject","namespace":"bench"
            }}),
        ]
    }

    fn submit_client(scenario: &'static str) -> (Client, Requests) {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = requests.clone();
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let recorded = recorded.clone();
            async move {
                let method = request.method().clone();
                let path = request.uri().path().to_owned();
                let bytes = request.into_body().collect().await.unwrap().to_bytes();
                let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                recorded
                    .lock()
                    .unwrap()
                    .push((method.clone(), path, body.clone()));
                let rejected_post =
                    method == http::Method::POST && body["metadata"]["name"] == "reject";
                if rejected_post && scenario == "remote-502" {
                    // A gateway body the SDK cannot decode as a Status.
                    return Ok::<_, std::convert::Infallible>(
                        http::Response::builder()
                            .status(502)
                            .body(kube::client::Body::from(
                                b"gateway failure\napi_key=probe-gateway-secret".to_vec(),
                            ))
                            .unwrap(),
                    );
                }
                if rejected_post && scenario == "remote-422" {
                    let status = json!({"apiVersion":"v1","kind":"Status","code":422,
                        "status":"Failure","reason":"Invalid",
                        "message":"denied \u{202e}\u{1b}[2J\nX-API-Key probe-secret\n"});
                    return Ok(http::Response::builder()
                        .status(422)
                        .body(kube::client::Body::from(status.to_string().into_bytes()))
                        .unwrap());
                }
                let (code, response) = if method == http::Method::POST
                    && body["metadata"]["name"] != "reject"
                {
                    let mut response = body;
                    let name = response["metadata"]["name"].as_str().unwrap();
                    response["metadata"]["uid"] = json!(format!("uid-{name}"));
                    response["metadata"]["resourceVersion"] = json!("17");
                    if response["metadata"]["name"] == "bootstrap" {
                        match scenario {
                            "ack-namespace" => response["metadata"]["namespace"] = json!("foreign"),
                            "ack-kind" => response["kind"] = json!("ConfigMap"),
                            "ack-apiVersion" => response["apiVersion"] = json!("foreign/v1"),
                            _ => {}
                        }
                    }
                    (201, response)
                } else {
                    let code = match method {
                        http::Method::POST => 422,
                        http::Method::DELETE if scenario == "delete-conflict" => 409,
                        http::Method::DELETE if scenario != "delete-404" => 200,
                        http::Method::GET if scenario == "wait-get-error" => 403,
                        _ => 404,
                    };
                    (
                        code,
                        json!({"apiVersion":"v1","kind":"Status","code":code,
                        "status":if code == 200 {"Success"} else {"Failure"},
                        "reason":"fixture","message":"fixture"}),
                    )
                };
                Ok::<_, std::convert::Infallible>(
                    http::Response::builder()
                        .status(code)
                        .body(kube::client::Body::from(response.to_string().into_bytes()))
                        .unwrap(),
                )
            }
        });
        (Client::new(service, "bench"), requests)
    }

    #[tokio::test]
    async fn remote_status_text_stays_in_the_typed_error_source() {
        for scenario in ["remote-422", "remote-502"] {
            let (client, _) = submit_client(scenario);
            let error = submit(client, "bench", &direct_documents())
                .await
                .unwrap_err();
            // The dispatch boundary escapes and redacts remote Status text only
            // when the typed SDK error survives in the chain.
            assert!(
                error.chain().any(|cause| cause.is::<kube::Error>()),
                "{scenario}: {error:#}"
            );
            let context = error.to_string();
            assert!(!context.contains("probe"), "{scenario}: {context:?}");
            assert!(
                !context.contains(['\u{202e}', '\x1b', '\n']),
                "{scenario}: {context:?}"
            );
        }
    }

    #[tokio::test]
    async fn rollback_is_reverse_uid_and_version_fenced_with_anchor_last() {
        for scenario in [
            "rejected",
            "delete-404",
            "delete-conflict",
            "wait-get-error",
        ] {
            let (client, requests) = submit_client(scenario);
            let error = submit(client, "bench", &direct_documents())
                .await
                .unwrap_err();
            let incomplete = matches!(scenario, "delete-conflict" | "wait-get-error");
            assert_eq!(
                error.to_string().contains("Rollback was incomplete"),
                incomplete
            );
            let requests = requests.lock().unwrap();
            let deletes: Vec<_> = requests
                .iter()
                .filter(|(method, _, _)| *method == http::Method::DELETE)
                .collect();
            let expected = [
                (
                    "/apis/rbac.authorization.k8s.io/v1/namespaces/bench/roles/permissions",
                    "uid-permissions",
                ),
                (
                    "/api/v1/namespaces/bench/secrets/bootstrap",
                    "uid-bootstrap",
                ),
                ("/api/v1/namespaces/bench/configmaps/anchor", "uid-anchor"),
            ];
            assert_eq!(deletes.len(), if incomplete { 1 } else { 3 });
            for ((_, path, body), (expected_path, uid)) in deletes.iter().zip(expected) {
                assert_eq!(path, expected_path);
                assert_eq!(
                    body["preconditions"],
                    json!({"uid":uid,"resourceVersion":"17"})
                );
                assert_eq!(body["propagationPolicy"], "Foreground");
            }
            assert!(
                !requests
                    .iter()
                    .any(|(method, _, _)| *method == http::Method::PATCH)
            );
        }
    }

    #[tokio::test]
    async fn mismatched_acknowledgement_namespace_or_type_retains_support() {
        for scenario in ["ack-namespace", "ack-kind", "ack-apiVersion"] {
            let (client, requests) = submit_client(scenario);
            let error = submit(client, "bench", &direct_documents())
                .await
                .unwrap_err();
            assert!(error.to_string().contains("indeterminate creation"));
            let requests = requests.lock().unwrap();
            assert_eq!(requests.len(), 2);
            assert!(
                requests
                    .iter()
                    .all(|(method, _, _)| *method == http::Method::POST)
            );
        }
    }

    #[tokio::test]
    async fn typed_ownership_stamping_preserves_the_immutable_anchor_contract() {
        let (client, requests) = submit_client("success");
        let mut documents = direct_documents();
        documents.pop();
        assert_eq!(submit(client, "bench", &documents).await.unwrap().len(), 3);
        let requests = requests.lock().unwrap();
        assert_eq!(requests[0].2["immutable"], true);
        for (index, (_, _, body)) in requests.iter().enumerate() {
            assert_eq!(body["metadata"]["labels"][MODE_LABEL], "direct");
            assert_eq!(body["metadata"]["labels"][JOB_LABEL], "run");
            if index > 0 {
                assert_eq!(
                    body["metadata"]["annotations"][ANCHOR_ANNOTATION],
                    "uid-anchor"
                );
                assert_eq!(body["metadata"]["ownerReferences"][0]["uid"], "uid-anchor");
            }
        }
    }

    #[tokio::test]
    async fn malformed_later_document_never_acquires_any_resources() {
        for invalid in [
            json!({"kind":"JobSet","metadata":{"name":"run"}}),
            json!({"apiVersion":"v1","metadata":{"name":"run"}}),
            json!({"apiVersion":"v1","kind":"JobSet","metadata":{}}),
            json!({"apiVersion":"v1","kind":"JobSet","metadata":{"name":""}}),
            json!({"apiVersion":"v1","kind":"JobSet","metadata":{"name":"run","namespace":"foreign"}}),
            json!({"apiVersion":"v1","kind":"JobSet","metadata":{
                "name":"run","annotations":"private-metadata-canary"
            }}),
            json!({"apiVersion":"v1","kind":"JobSet","metadata":{
                "name":"run","labels":{"private":"private-metadata-canary"},
                "ownerReferences":"private-metadata-canary"
            }}),
        ] {
            let (client, requests) = submit_client("success");
            let mut documents = direct_documents();
            documents[3] = invalid;
            let error = submit(client, "bench", &documents).await.unwrap_err();
            let note = format!("{error:#}");
            assert!(
                note.contains("direct Kubernetes resource")
                    || note.contains("decode anchored direct resource"),
                "{note}"
            );
            assert!(!note.contains("private-metadata-canary"));
            assert!(requests.lock().unwrap().is_empty(), "{note}");
        }
    }

    #[tokio::test]
    async fn unnamed_or_foreign_namespace_anchor_and_secret_fail_before_any_post() {
        for index in [0, 1] {
            for mutation in ["absent-name", "empty-name", "foreign-namespace"] {
                let (client, requests) = submit_client("success");
                let mut documents = direct_documents();
                let metadata = &mut documents[index]["metadata"];
                match mutation {
                    "absent-name" => {
                        metadata.as_object_mut().unwrap().remove("name");
                    }
                    "empty-name" => metadata["name"] = json!(""),
                    _ => metadata["namespace"] = json!("foreign"),
                }
                let error = submit(client, "bench", &documents).await.unwrap_err();
                assert!(
                    error.to_string().contains("direct Kubernetes resource"),
                    "{error:#}"
                );
                assert!(requests.lock().unwrap().is_empty());
            }
        }
    }

    #[test]
    fn ownership_anchor_requires_exactly_one_config_map() {
        assert!(ownership_anchor(&[]).is_err());
        assert!(ownership_anchor(&[json!({"kind":"JobSet"})]).is_err());
        let documents = [
            json!({"kind":"JobSet"}),
            json!({"kind":"ConfigMap","metadata":{"name":"anchor"}}),
            json!({"kind":"Secret"}),
        ];
        assert_eq!(ownership_anchor(&documents).unwrap(), &documents[1]);
        let ambiguous = [
            json!({"kind":"ConfigMap","metadata":{"name":"anchor"}}),
            json!({"kind":"ConfigMap","metadata":{"name":"other"}}),
        ];
        assert!(ownership_anchor(&ambiguous).is_err());
    }

    #[tokio::test]
    async fn direct_projection_matches_oracle_terminal_precedence() {
        let service = tower::service_fn(|request: http::Request<kube::client::Body>| async move {
            assert_eq!(request.uri().path(), "/api/v1/namespaces/bench/pods");
            let body = serde_json::to_vec(&json!({
                "apiVersion": "v1",
                "kind": "PodList",
                "metadata": {"resourceVersion": "1"},
                "items": []
            }))
            .expect("encode empty Pod inventory");
            Ok::<_, std::convert::Infallible>(
                http::Response::builder()
                    .status(http::StatusCode::OK)
                    .header("content-type", "application/json")
                    .body(kube::client::Body::from(body))
                    .expect("build Pod inventory response"),
            )
        });
        let client = Client::new(service, "bench");
        let object: DynamicObject = serde_json::from_value(json!({
            "apiVersion": "jobset.x-k8s.io/v1alpha2",
            "kind": "JobSet",
            "metadata": {
                "name": "aiperf-terminal",
                "namespace": "bench",
                "uid": "jobset-uid",
                "labels": {"aiperf.nvidia.com/job-id": "terminal"}
            },
            "status": {
                "conditions": [
                    {"type": "Failed", "status": "True"},
                    {"type": "Completed", "status": "True"}
                ]
            }
        }))
        .expect("decode direct JobSet");

        let projected = project(client, object)
            .await
            .expect("project direct JobSet")
            .expect("direct JobSet is included");
        assert_eq!(projected["status"]["phase"], "Completed");
        assert!(super::super::list_phase_matches(
            &projected, false, false, false
        ));
        assert!(super::super::list_phase_matches(
            &projected, false, true, false
        ));
        assert!(!super::super::list_phase_matches(
            &projected, false, false, true
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn direct_projection_has_no_inventory_wide_deadline() {
        let page = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let serving_page = std::sync::Arc::clone(&page);
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let page = std::sync::Arc::clone(&serving_page);
            async move {
                assert_eq!(request.uri().path(), "/api/v1/namespaces/bench/pods");
                let index = page.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let query = request.uri().query().unwrap_or_default();
                if index == 0 {
                    assert!(!query.contains("continue="));
                } else {
                    assert_eq!(index, 1, "no extra inventory request");
                    assert!(query.contains("continue=next"));
                }
                // Each simulated operation fits the configured per-request
                // bound, while their sum exceeds 30 seconds. The yield makes
                // the removed aggregate timeout decisive on the second page.
                tokio::time::advance(Duration::from_secs(20)).await;
                tokio::task::yield_now().await;
                let items = if index == 0 {
                    Vec::new()
                } else {
                    vec![json!({
                        "metadata": {
                            "name": "slow-worker",
                            "namespace": "bench",
                            "ownerReferences": [{
                                "apiVersion": "jobset.x-k8s.io/v1alpha2",
                                "kind": "JobSet",
                                "name": "aiperf-slow",
                                "uid": "jobset-uid",
                                "controller": true
                            }]
                        },
                        "spec": {"containers": [{"name": "worker", "image": "fixture"}]},
                        "status": {
                            "phase": "Running",
                            "conditions": [{"type": "Ready", "status": "True"}]
                        }
                    })]
                };
                let mut body = json!({
                    "apiVersion": "v1",
                    "kind": "PodList",
                    "metadata": {"resourceVersion": "1"},
                    "items": items
                });
                if index == 0 {
                    body["metadata"]["continue"] = json!("next");
                }
                Ok::<_, std::convert::Infallible>(
                    http::Response::builder()
                        .status(http::StatusCode::OK)
                        .header("content-type", "application/json")
                        .body(kube::client::Body::from(
                            serde_json::to_vec(&body).expect("encode paged Pod inventory"),
                        ))
                        .expect("build paged Pod inventory response"),
                )
            }
        });
        let client = Client::new(service, "bench");
        let object: DynamicObject = serde_json::from_value(json!({
            "apiVersion": "jobset.x-k8s.io/v1alpha2",
            "kind": "JobSet",
            "metadata": {
                "name": "aiperf-slow",
                "namespace": "bench",
                "uid": "jobset-uid",
                "labels": {"aiperf.nvidia.com/job-id": "slow"}
            },
            "status": {"conditions": []}
        }))
        .expect("decode direct JobSet");

        let projected = project(client, object)
            .await
            .expect("project paged direct JobSet")
            .expect("direct JobSet is included");
        assert_eq!(projected["status"]["phase"], "Running");
        assert_eq!(projected["status"]["podInventoryVerified"], true);
        assert_eq!(projected["status"]["pods"], 1);
        assert_eq!(projected["status"]["readyPods"], 1);
        assert_eq!(page.load(std::sync::atomic::Ordering::SeqCst), 2);
    }
}
