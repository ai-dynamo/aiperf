// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real Kubernetes exec framing over loopback, with the owning Pod API fixture.

use super::*;

use aiperf_test_support::isolation;

#[derive(Clone, Copy, Debug)]
enum PredecessorProbe {
    Absent,
    Present,
    Malformed,
    Multiple,
    FailedStatus,
    MissingStatus,
    ActivationDrift,
}

fn incarnation(id: &str, started_at: &str, image_id: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "Id": id,
        "Image": image_id,
        "RestartCount": 0,
        "Config": {"Image": "registry.example/main:latest"},
        "State": {"Running": true, "StartedAt": started_at},
        "Mounts": [{"Type": "bind", "Source": "/__aiperf_helper", "Destination": "/__aiperf_helper", "RW": false}]
    }))
    .unwrap()
}

// Tungstenite fixes the header callback's error type to an HTTP response.
#[allow(clippy::result_large_err)]
async fn probe_client(
    case: PredecessorProbe,
    pause: Arc<ExecPause>,
) -> (Client, Arc<Mutex<ApiState>>, tokio::task::JoinHandle<()>) {
    use futures::SinkExt;
    use tokio_tungstenite::tungstenite::{
        Message,
        handshake::server::{Request as WsRequest, Response as WsResponse},
    };

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let old = "f".repeat(64);
        let new = "e".repeat(64);
        for step in 0..4 {
            let (socket, _) = listener.accept().await.unwrap();
            let mut socket = tokio_tungstenite::accept_hdr_async(
                socket,
                |request: &WsRequest, mut response: WsResponse| {
                    let uri = request.uri().to_string();
                    assert!(uri.contains("command=docker"));
                    assert!(!uri.contains("stdin=true"));
                    assert!(!uri.contains("tty=true"));
                    if step == 0 || step == 3 {
                        assert!(uri.contains("command=inspect"));
                        assert!(uri.contains(if step == 0 { &old } else { &new }));
                    } else {
                        assert!(uri.contains("command=ps"));
                        assert!(uri.contains("command=--no-trunc"));
                        if step == 1 {
                            assert!(uri.contains("com.docker.compose.project"));
                            assert!(uri.contains("com.docker.compose.service"));
                        } else {
                            assert!(uri.contains(&old));
                        }
                    }
                    response.headers_mut().insert(
                        "sec-websocket-protocol",
                        "v4.channel.k8s.io".parse().unwrap(),
                    );
                    Ok(response)
                },
            )
            .await
            .unwrap();
            if step == 2 && matches!(case, PredecessorProbe::ActivationDrift) {
                pause.entered.notify_one();
                pause.release.notified().await;
            }
            let output = match step {
                1 => format!("{old}\n{new}\n").into_bytes(),
                2 => match case {
                    PredecessorProbe::Present => format!("{old}\n").into_bytes(),
                    PredecessorProbe::Malformed => b"not-an-id\n".to_vec(),
                    PredecessorProbe::Multiple => format!("{old}\n{new}\n").into_bytes(),
                    _ => Vec::new(),
                },
                3 => incarnation(
                    &new,
                    "2026-10-19T02:00:00Z",
                    &format!("sha256:{}", "8".repeat(64)),
                ),
                _ => Vec::new(),
            };
            if !output.is_empty() {
                let mut payload = vec![1];
                payload.extend(output);
                socket.send(Message::Binary(payload.into())).await.unwrap();
            }
            if step == 2 && matches!(case, PredecessorProbe::MissingStatus) {
                socket.close(None).await.unwrap();
            } else {
                let failed =
                    step == 0 || (step == 2 && matches!(case, PredecessorProbe::FailedStatus));
                let mut payload = vec![3];
                payload.extend_from_slice(if failed {
                    br#"{"status":"Failure"}"#
                } else {
                    br#"{"status":"Success"}"#
                });
                socket.send(Message::Binary(payload.into())).await.unwrap();
            }
        }
    });
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let exec = Client::try_from(kube::Config::new(
        format!("http://{address}").parse().unwrap(),
    ))
    .unwrap();
    let (api, state) = stateful_client(false);
    let routed = Client::new(
        service_fn(move |request: Request<Body>| {
            let client = if request.uri().path().ends_with("/exec") {
                exec.clone()
            } else {
                api.clone()
            };
            async move { client.send(request).await }
        }),
        "user-eval",
    );
    (routed, state, server)
}

#[tokio::test]
async fn real_exec_recreate_keeps_uncertain_predecessors_cleanup_only() {
    if isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(real_exec_recreate_keeps_uncertain_predecessors_cleanup_only)
        ),
        &[],
    ) {
        return;
    }
    for case in [
        PredecessorProbe::Absent,
        PredecessorProbe::Present,
        PredecessorProbe::Malformed,
        PredecessorProbe::Multiple,
        PredecessorProbe::FailedStatus,
        PredecessorProbe::MissingStatus,
        PredecessorProbe::ActivationDrift,
    ] {
        let pause = Arc::new(ExecPause::default());
        let (client, state, server) = probe_client(case, pause.clone()).await;
        let provider = dind_provider(client).await;
        let spec = spec();
        let label = EnvLabel::new("run").unwrap();
        let topology = topology_request();
        let open = provider
            .admit(TaskAdmissionRequest {
                source_install: None,
                topology: Some(&topology),
                spec: &spec,
                label: &label,
                task_id: "dind-probe-recreate",
                execution: Some(&execution()),
                role: TaskRole::Agent,
            })
            .unwrap();
        let created = provider.create(&open).await.unwrap();
        mark_ready_with_cleanup_identity(&state);
        let outer = provider.inspect(&created.identity).await.unwrap();
        let activation = service_activation();
        let activated = provider
            .activate_service(&open, &outer.identity, &activation)
            .await
            .unwrap();
        let observation = async {
            if matches!(case, PredecessorProbe::ActivationDrift) {
                let mutate = async {
                    pause.entered.notified().await;
                    provider
                        .revalidate_activation_for_probe(
                            &activated.identity,
                            &outer,
                            &activation,
                            &incarnation(
                                &activation.container_id,
                                "2026-10-19T01:00:00Z",
                                &activation.image_id,
                            ),
                        )
                        .unwrap();
                    pause.release.notify_one();
                };
                let (result, ()) = tokio::join!(provider.inspect(&activated.identity), mutate);
                result
            } else {
                provider.inspect(&activated.identity).await
            }
        };
        let observed = tokio::time::timeout(std::time::Duration::from_secs(10), async {
            let observed = observation.await;
            server.await.unwrap();
            observed
        })
        .await
        .unwrap();
        if matches!(case, PredecessorProbe::ActivationDrift) {
            assert!(matches!(observed, Err(TaskRuntimeError::Identity)));
            complete_observed_pod_cleanup(&provider, &activated.identity, &state).await;
            continue;
        }
        let observed = observed.unwrap();
        let transition = observed.recreate.as_ref().unwrap();
        let absent = matches!(case, PredecessorProbe::Absent);
        assert_eq!(transition.previous_generation_absent, absent, "{case:?}");
        assert_eq!(transition.previous_generation_retired, absent, "{case:?}");
        assert!(matches!(
            provider.command_context_base(&activated.identity).await,
            Err(TaskRuntimeError::Identity)
        ));
        assert_eq!(
            provider
                .command_context_base(&observed.identity)
                .await
                .unwrap()
                .cwd,
            "/app"
        );
        if !absent {
            complete_observed_pod_cleanup(&provider, &activated.identity, &state).await;
        } else {
            complete_observed_pod_cleanup(&provider, &observed.identity, &state).await;
        }
        assert!(provider.delete(&observed.identity).await.unwrap().is_absent);
        assert!(state.lock().unwrap().stored.is_none());
    }
}
