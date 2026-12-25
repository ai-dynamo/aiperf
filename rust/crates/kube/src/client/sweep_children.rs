// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compensating submission of private sweep children, fenced to create acknowledgments.

use super::*;

struct CreatedResource {
    resource: ApiResource,
    name: String,
    preconditions: Preconditions,
}

async fn rollback(client: Client, namespace: &str, created: &[CreatedResource]) -> Result<()> {
    let mut failures = Vec::new();
    for resource in created.iter().rev() {
        let api: Api<DynamicObject> =
            Api::namespaced_with(client.clone(), namespace, &resource.resource);
        let params = DeleteParams {
            preconditions: Some(resource.preconditions.clone()),
            ..Default::default()
        };
        match api.delete(&resource.name, &params).await {
            Ok(_) => {}
            Err(kube::Error::Api(status)) if status.code == 404 => {}
            Err(error) => failures.push(format!(
                "{} {} ({})",
                resource.resource.kind,
                resource.name,
                api_error_note(&error)
            )),
        }
    }
    ensure!(
        failures.is_empty(),
        "sweep-child rollback incomplete; UID/resourceVersion-fenced deletion failed for {}. No name-only deletion was attempted; inspect retained resources before retrying",
        failures.join(", ")
    );
    Ok(())
}

pub(super) async fn submit(
    client: Client,
    namespace: &str,
    documents: &[Value],
) -> Result<Vec<Value>> {
    // Validate every local envelope before the first API effect.
    let prepared = documents
        .iter()
        .map(|document| {
            Ok((
                resource_from_document(document)?,
                resource_identity(document)?,
                serde_json::from_value::<DynamicObject>(document.clone())
                    .context("decode sweep-child Kubernetes resource")?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut created = Vec::with_capacity(documents.len());
    let result = async {
        let mut responses = Vec::with_capacity(documents.len());
        for (document, (resource, (kind, name), object)) in documents.iter().zip(prepared) {
            let api: Api<DynamicObject> =
                Api::namespaced_with(client.clone(), namespace, &resource);
            match api.create(&PostParams::default(), &object).await {
                Ok(response) => {
                    let uid = response.metadata.uid.clone().filter(|value| !value.is_empty());
                    let version = response.metadata.resource_version.clone().filter(|value| !value.is_empty());
                    ensure!(
                        response.metadata.name.as_deref() == Some(name.as_str())
                            && response.metadata.namespace.as_deref() == Some(namespace)
                            && uid.is_some() && version.is_some(),
                        "sweep child {kind} {name} create acknowledgment lacks trustworthy name/namespace/UID/resourceVersion; effects are indeterminate. No name-only cleanup was attempted; inspect retained resources before retrying"
                    );
                    created.push(CreatedResource {
                        resource,
                        name,
                        preconditions: Preconditions { uid, resource_version: version },
                    });
                    responses.push(serde_json::to_value(response).context("encode Kubernetes API response")?);
                }
                Err(kube::Error::Api(error)) if error.code == 409 => {
                    let existing = api.get(&name).await.context("read conflicting sweep child")?;
                    let existing = serde_json::to_value(existing).context("encode existing sweep child")?;
                    let epoch = "/metadata/labels/aiperf.nvidia.com~1sweep-run-epoch";
                    let epoch_matches = document.pointer(epoch).and_then(Value::as_str)
                        .filter(|value| !value.is_empty())
                        .is_some_and(|expected| existing.pointer(epoch).and_then(Value::as_str) == Some(expected));
                    if epoch_matches && is_exact_controller_owned(document, &existing) {
                        // Adoption never establishes creation by this attempt.
                        responses.push(existing);
                        continue;
                    }
                    let owner_conflict = if controller_owner_identity(document) != controller_owner_identity(&existing) {
                        " with a different controller owner"
                    } else {
                        ""
                    };
                    let reason = if existing.pointer("/metadata/deletionTimestamp").and_then(Value::as_str).is_some() {
                        "is still mid-deletion; the prior sweep may have a stuck finalizer"
                    } else if !owner_conflict.is_empty() {
                        "is not owned by this sweep"
                    } else {
                        "is owned by this sweep but its execution contract does not match the planned variation"
                    };
                    anyhow::bail!(
                        "sweep child {kind} {name} already exists in namespace {namespace}{owner_conflict}: {reason}. Verify retained results, then delete the stale child before retrying."
                    );
                }
                // The typed error stays the source, so the dispatch boundary
                // redacts and terminal-escapes its remote Status text.
                Err(error) => {
                    return Err(anyhow::Error::new(error).context(format!(
                        "create sweep child {kind} {name} in namespace {namespace} failed; inspect effects before retrying"
                    )));
                }
            }
        }
        Ok(responses)
    }.await;
    match result {
        Ok(responses) => Ok(responses),
        // The submission error stays the source either way, so its typed API
        // status survives; a failed rollback is reported as outer context.
        Err(error) => match rollback(client, namespace, &created).await {
            Ok(()) => Err(error),
            Err(rollback_error) => Err(error.context(format!(
                "sweep-child submission failed and its rollback also failed: {rollback_error}"
            ))),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::BodyExt as _;
    use serde_json::json;
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct Trace {
        creates: usize,
        deletes: Vec<(String, Value)>,
    }

    fn config_map(name: &str) -> Value {
        let mut annotations = serde_json::Map::new();
        for key in [
            "private-sweep-child",
            "private-run-config",
            "private-run-digest",
            "private-sweep-uid",
            "private-sweep-generation",
            "private-worker-replicas",
            "private-total-workers",
            "private-remote-dataset",
        ] {
            annotations.insert(format!("aiperf.nvidia.com/{key}"), json!("bound"));
        }
        json!({"apiVersion":"v1","kind":"ConfigMap","immutable":true,
            "metadata":{"name":name,"namespace":"bench","annotations":annotations,
                "labels":{"aiperf.nvidia.com/sweep-run-epoch":"epoch-1"},
                "ownerReferences":[{"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfSweep","name":"sweep","uid":"sweep-uid","controller":true}]},
            "data":{"run_config.json":"{}"}})
    }

    fn mock_client(scenario: &'static str, failure_code: u16) -> (Client, Arc<Mutex<Trace>>) {
        let trace = Arc::new(Mutex::new(Trace::default()));
        let recorded = trace.clone();
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let trace = recorded.clone();
            async move {
                let method = request.method().clone();
                let path = request.uri().path().to_owned();
                let bytes = request.into_body().collect().await.unwrap().to_bytes();
                let mut code = 200;
                let value = if method == http::Method::POST {
                    let mut object: Value = serde_json::from_slice(&bytes).unwrap();
                    let mut trace = trace.lock().unwrap();
                    trace.creates += 1;
                    if object["metadata"]["name"] == "fail" || scenario.starts_with("adopted") {
                        code = if scenario.starts_with("adopted") && trace.creates == 1 {
                            409
                        } else {
                            failure_code
                        };
                        json!({"apiVersion":"v1","kind":"Status","status":"Failure","reason":"Conflict","message":"refused","code":code})
                    } else {
                        object["metadata"]["uid"] = json!("created-uid");
                        object["metadata"]["resourceVersion"] = json!("17");
                        if scenario == "missing-uid" {
                            object["metadata"].as_object_mut().unwrap().remove("uid");
                        }
                        if scenario == "missing-version" {
                            object["metadata"]
                                .as_object_mut()
                                .unwrap()
                                .remove("resourceVersion");
                        }
                        object
                    }
                } else if method == http::Method::GET {
                    let mut existing = config_map(if scenario.starts_with("adopted") {
                        "created"
                    } else {
                        "fail"
                    });
                    if !scenario.starts_with("adopted") {
                        existing["data"]["run_config.json"] = json!("different execution contract");
                    }
                    if scenario == "adopted-stale" {
                        existing["metadata"]["labels"]["aiperf.nvidia.com/sweep-run-epoch"] =
                            json!("epoch-old");
                    }
                    if scenario == "adopted-missing" {
                        existing["metadata"]
                            .as_object_mut()
                            .unwrap()
                            .remove("labels");
                    }
                    existing
                } else {
                    let body: Value = serde_json::from_slice(&bytes).unwrap();
                    // A replacement survives only when the delete carries the old UID.
                    code = if scenario == "replaced"
                        && body.pointer("/preconditions/uid").and_then(Value::as_str)
                            == Some("created-uid")
                    {
                        409
                    } else if scenario == "rollback-failed" {
                        500
                    } else {
                        200
                    };
                    trace.lock().unwrap().deletes.push((path, body));
                    json!({"apiVersion":"v1","kind":"Status","status":if code == 200 {"Success"} else {"Failure"},"reason":"Conflict","message":"identity changed","code":code})
                };
                Ok::<_, std::convert::Infallible>(
                    http::Response::builder()
                        .status(code)
                        .body(kube::client::Body::from(value.to_string().into_bytes()))
                        .unwrap(),
                )
            }
        });
        (Client::new(service, "bench"), trace)
    }

    #[tokio::test]
    async fn rollback_fences_both_conflict_and_create_failure_to_the_acknowledged_identity() {
        for code in [409, 422] {
            for (kind, plural) in [("ConfigMap", "configmaps"), ("Secret", "secrets")] {
                let (client, trace) = mock_client("created", code);
                let mut first = config_map("created");
                first["kind"] = json!(kind);
                if kind == "Secret" {
                    first["data"] = json!({"key":"Y2FuYXJ5"});
                }
                assert!(
                    submit(client, "bench", &[first, config_map("fail")])
                        .await
                        .is_err()
                );
                let trace = trace.lock().unwrap();
                assert_eq!(trace.deletes.len(), 1);
                assert!(trace.deletes[0].0.ends_with(&format!("/{plural}/created")));
                assert_eq!(
                    trace.deletes[0].1["preconditions"],
                    json!({"uid":"created-uid","resourceVersion":"17"})
                );
            }
        }
    }

    #[tokio::test]
    async fn rollback_refuses_replaced_resources_and_reports_incomplete_cleanup() {
        let (client, trace) = mock_client("replaced", 422);
        let error = submit(
            client,
            "bench",
            &[config_map("created"), config_map("fail")],
        )
        .await
        .unwrap_err();
        assert!(format!("{error:#}").contains("rollback incomplete"));
        assert_eq!(
            trace.lock().unwrap().deletes[0].1["preconditions"]["uid"],
            "created-uid"
        );
    }

    #[tokio::test]
    async fn incomplete_acknowledgments_never_enable_name_only_cleanup_or_further_creates() {
        for scenario in ["missing-uid", "missing-version"] {
            let (client, trace) = mock_client(scenario, 422);
            let error = submit(
                client,
                "bench",
                &[config_map("created"), config_map("fail")],
            )
            .await
            .unwrap_err();
            assert!(error.to_string().contains("effects are indeterminate"));
            let trace = trace.lock().unwrap();
            assert_eq!(trace.creates, 1);
            assert!(trace.deletes.is_empty());
        }
    }

    #[tokio::test]
    async fn rollback_never_deletes_adopted_resources() {
        let (client, trace) = mock_client("adopted", 422);
        assert!(
            submit(
                client,
                "bench",
                &[config_map("created"), config_map("fail")]
            )
            .await
            .is_err()
        );
        assert_eq!(trace.lock().unwrap().creates, 2);
        assert!(trace.lock().unwrap().deletes.is_empty());
    }
    #[tokio::test]
    async fn conflict_adoption_requires_nonempty_matching_sweep_epoch() {
        for scenario in ["adopted", "adopted-stale", "adopted-missing"] {
            let (client, trace) = mock_client(scenario, 422);
            let result = submit(client, "bench", &[config_map("created")]).await;
            assert_eq!(
                result.is_ok(),
                scenario == "adopted",
                "{scenario}: {result:?}"
            );
            assert_eq!(trace.lock().unwrap().creates, 1);
            assert!(trace.lock().unwrap().deletes.is_empty());
        }
    }

    #[tokio::test]
    async fn rollback_runs_in_reverse_and_retains_all_partial_failures() {
        for scenario in ["created", "rollback-failed"] {
            let (client, trace) = mock_client(scenario, 422);
            let error = submit(
                client,
                "bench",
                &[
                    config_map("first"),
                    config_map("second"),
                    config_map("fail"),
                ],
            )
            .await
            .unwrap_err();
            if scenario == "rollback-failed" {
                assert!(format!("{error:#}").contains("rollback incomplete"));
            }
            // The create refusal stays the typed source whether or not the
            // rollback succeeds, so its API status reaches the renderer.
            assert!(
                error.chain().any(|cause| matches!(
                    cause.downcast_ref::<kube::Error>(),
                    Some(kube::Error::Api(status)) if status.code == 422
                )),
                "{scenario}: {error:#}"
            );
            let trace = trace.lock().unwrap();
            assert_eq!(trace.deletes.len(), 2);
            assert!(trace.deletes[0].0.ends_with("/second"));
            assert!(trace.deletes[1].0.ends_with("/first"));
            for (_, body) in &trace.deletes {
                assert_eq!(
                    body["preconditions"],
                    json!({"uid":"created-uid","resourceVersion":"17"})
                );
            }
        }
    }
}
