// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end coverage for `endpoint.server_profiler`.

use crate::common;
use common::*;

#[cfg(unix)]
use std::{sync::Arc, time::Duration};

#[cfg(unix)]
async fn cancel_with_held_profiler_hook(hold_start: bool) {
    use axum::{http::StatusCode, routing::post};
    use nix::{
        sys::signal::{Signal, kill},
        unistd::Pid,
    };
    use tokio::sync::{Semaphore, watch};

    struct ReleaseOnDrop(Arc<Semaphore>);
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            self.0.add_permits(1);
        }
    }

    for trust in ["token", "mac"] {
        let (entered, mut observed) = watch::channel(false);
        let release = Arc::new(Semaphore::new(0));
        let route_release = release.clone();
        let path = if hold_start {
            "/held_start"
        } else {
            "/held_stop"
        };
        let mock = MockServer::start_with_router(
            MockServerConfig {
                fast: true,
                no_tokenizer: true,
                workers: 8,
                ..Default::default()
            },
            move |router, state| {
                router.route(
                    path,
                    post(move || {
                        let state = state.clone();
                        let entered = entered.clone();
                        let release = route_release.clone();
                        async move {
                            if hold_start {
                                state.profiler_state().note_start();
                            } else {
                                state.profiler_state().note_stop();
                            }
                            entered.send_replace(true);
                            release.acquire().await.unwrap().forget();
                            StatusCode::OK
                        }
                    }),
                )
            },
        );
        let h = AIPerfHarness {
            mock,
            artifact_dir: tempfile::tempdir().unwrap(),
        };
        let option = if hold_start {
            "--server-profiler-start-path"
        } else {
            "--server-profiler-stop-path"
        };
        let mut run = h.spawn_env(
            &format!(
                "--model m --tokenizer builtin --url {} --endpoint-type chat \
             --request-count 12 --concurrency 3 --worker-groups 3 --workers-max 3 \
             --server-profiler {option} {path} --ui simple",
                h.mock.url,
            ),
            &[
                (aiperf_core::protocol::controller::join::DISTRIBUTED_TRUST_ENV, trust),
                ("AIPERF_LOG", "warn,aiperf_engine::distributed=debug,aiperf_distributed_artifact=debug,aiperf_distributed_partition=debug"),
                ("NO_COLOR", "1"),
            ],
        );
        let _release_on_failure = ReleaseOnDrop(release.clone());
        tokio::time::timeout(scaled_deadline(Duration::from_secs(30)), async {
            while !*observed.borrow_and_update() {
                observed.changed().await.unwrap();
            }
        })
        .await
        .expect("native parent reached held profiler hook");
        assert!(run.try_wait().unwrap().is_none(), "hook is still held");
        assert_eq!(h.mock.state.profiler_state().starts(), 1);
        assert_eq!(
            h.mock.state.profiler_state().stops(),
            u64::from(!hold_start)
        );
        if hold_start {
            assert_eq!(
                h.mock
                    .state
                    .recorder
                    .metrics
                    .aiperf
                    .REQUESTS_TOTAL
                    .with_label_values(&["/v1/chat/completions", "POST", "200"])
                    .get(),
                0,
                "Ready cannot release inference while the start hook is held",
            );
        }
        let mut drains = run.phase_drain_observer();
        kill(
            Pid::from_raw(i32::try_from(run.id()).unwrap()),
            Signal::SIGINT,
        )
        .unwrap();
        let latched = tokio::time::timeout(scaled_deadline(Duration::from_secs(15)), async {
            while *drains.borrow_and_update() != [0, 1, 2].into_iter().collect() {
                drains
                    .changed()
                    .await
                    .expect("worker cancellation observer remains open");
            }
        })
        .await;
        if latched.is_err() {
            let groups = drains.borrow().clone();
            release.add_permits(1);
            let result = run.finish();
            panic!(
                "all planned groups must latch cancel before hook release; observed={groups:?}, exit={}, stdout:\n{}\nstderr:\n{}",
                result.exit_code, result.stdout, result.stderr
            );
        }
        release.add_permits(1);
        tokio::time::timeout(scaled_deadline(Duration::from_secs(45)), async {
            let mut interval = tokio::time::interval(Duration::from_millis(20));
            while run.try_wait().unwrap().is_none() {
                interval.tick().await;
            }
        })
        .await
        .expect("graceful profiler cancellation completes without escalation");
        let result = run.finish();
        let console = format!("{}\n{}", result.stdout, result.stderr);
        assert_eq!(h.mock.state.profiler_state().starts(), 1);
        assert_eq!(h.mock.state.profiler_state().stops(), 1);
        if hold_start {
            // The start hook is held, so the phase gate never opens and no
            // profiling record completes. docs/rust/reference/cli-exit-codes.md
            // keeps exit 1 with the `No profile results to export` diagnostic
            // for exactly that case.
            assert_eq!(result.exit_code, 1, "{console}");
            assert!(
                console.contains("No profile results to export"),
                "the zero-record cancellation diagnostic must be reported: {console}"
            );
            // A zero-record cancellation writes no profile export, so the
            // cancelled-artifact marker has nothing to read; the start/stop
            // counters above are the evidence the cancel reached the profiler.
            assert!(
                !result
                    .artifacts
                    .dir
                    .join("profile_export_aiperf.json")
                    .exists(),
                "a zero-record cancellation must not write a profile export"
            );
        } else {
            // The stop hook is only reached after the phase completes, so the
            // profiling requests finished and their receipts drained: this is a
            // clean single-run partial export, which exits 0 and writes a
            // cancelled export.
            assert_eq!(result.exit_code, 0, "{console}");
            assert!(
                result.artifacts.was_cancelled(),
                "cancelled artifacts required: {}",
                result.stderr
            );
        }
        assert!(
            !console.contains("worker groups did not acknowledge cancel before escalation"),
            "{console}"
        );
        assert!(
            !console.contains("cancelled distributed partial report drain timed out"),
            "{console}"
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn distributed_profiler_cancel_while_ready_hook_pending_drains_receipts() {
    cancel_with_held_profiler_hook(true).await;
}

#[cfg(unix)]
#[tokio::test]
async fn distributed_profiler_cancel_while_stop_pending_drains_receipts() {
    cancel_with_held_profiler_hook(false).await;
}

#[tokio::test]
async fn server_profiler_starts_and_stops_around_profiling() {
    let h = AIPerfHarness::new().await;
    assert_eq!(h.mock.state.profiler_state().starts(), 0);
    assert_eq!(h.mock.state.profiler_state().stops(), 0);

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count 8 --concurrency 2 --workers-max 1 \
         --warmup-request-count 3 \
         --server-profiler --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "server_profiler run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, 8);
    assert_eq!(
        h.mock.state.profiler_state().starts(),
        1,
        "profiler must start once for the profiling phase"
    );
    assert_eq!(
        h.mock.state.profiler_state().stops(),
        1,
        "profiler must stop once after profiling drain"
    );
}

#[tokio::test]
async fn separate_profiler_origins_receive_json_and_exports_hide_secrets() {
    const URL_SECRET_ONE: &str = "PLANTED-PROFILER-URL-SECRET-1";
    const URL_SECRET_TWO: &str = "PLANTED-PROFILER-URL-SECRET-2";
    const BODY_SECRET: &str = "PLANTED-PROFILER-BODY-SECRET";
    let profiler_one = MockServer::start_with_router(
        MockServerConfig {
            fast: true,
            no_tokenizer: true,
            request_capture_capacity: 16,
            ..Default::default()
        },
        |router, _| router,
    );
    let profiler_two = MockServer::start_with_router(
        MockServerConfig {
            fast: true,
            no_tokenizer: true,
            request_capture_capacity: 16,
            ..Default::default()
        },
        |router, _| router,
    );
    let h = AIPerfHarness::new().await;
    let start_body =
        format!("{{\"num_steps\":2,\"output_dir\":\"/tmp/capture\",\"token\":\"{BODY_SECRET}\"}}");
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count 4 --concurrency 1 --workers-max 1 --warmup-request-count 2 \
         --server-profiler-url '{}?token={}' '{}?token={}' \
         --server-profiler-start-body '{}' --api-key sk-separate-profiler \
         --header content-type:text/plain --header x-gateway-route:control-parity --ui simple",
        h.mock.url, profiler_one.url, URL_SECRET_ONE, profiler_two.url, URL_SECRET_TWO, start_body,
    ));
    assert!(r.success(), "separate profiler run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, 4);

    for profiler in [&profiler_one, &profiler_two] {
        let captures = profiler.state.request_captures();
        let starts: Vec<_> = captures
            .iter()
            .filter(|capture| capture.route == "/start_profile")
            .collect();
        let stops: Vec<_> = captures
            .iter()
            .filter(|capture| capture.route == "/stop_profile")
            .collect();
        assert_eq!(starts.len(), 1, "one start on each profiler origin");
        assert_eq!(stops.len(), 1, "one stop on each profiler origin");
        assert_eq!(starts[0].body, start_body.as_bytes());
        assert_eq!(
            starts[0]
                .header("content-type")
                .map(String::from_utf8_lossy),
            Some("application/json".into())
        );
        assert_eq!(
            starts[0]
                .header("authorization")
                .map(String::from_utf8_lossy),
            Some("Bearer sk-separate-profiler".into())
        );
        assert_eq!(
            starts[0]
                .header("x-gateway-route")
                .map(String::from_utf8_lossy),
            Some("control-parity".into())
        );
        assert!(stops[0].body.is_empty(), "profiler stop stays empty");
        assert!(
            captures
                .iter()
                .all(|capture| capture.route != "/reset_prefix_cache"),
            "separate profiler targets must not receive cache reset"
        );
    }

    let export = r.artifacts.json();
    assert_eq!(
        export["input_config"]["endpoint"]["server_profiler"]["start_body"],
        "<redacted>"
    );
    let raw_export = std::fs::read_to_string(r.artifacts.dir.join("profile_export_aiperf.json"))
        .expect("read the raw profile export");
    for secret in [URL_SECRET_ONE, URL_SECRET_TWO, BODY_SECRET] {
        assert!(
            !raw_export.contains(secret),
            "profiler credential leaked into raw profile_export_aiperf.json"
        );
    }
}

#[tokio::test]
async fn server_profiler_stop_failure_preserves_successful_run() {
    let h = AIPerfHarness::new().await;

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count 6 --concurrency 2 --workers-max 1 \
         --server-profiler --server-profiler-stop-path /missing_stop \
         --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "stop failure must warn without failing the benchmark: {}",
        r.stderr
    );
    assert_eq!(r.artifacts.request_count() as u32, 6);
    assert_eq!(h.mock.state.profiler_state().starts(), 1);
    assert_eq!(
        h.mock.state.profiler_state().stops(),
        0,
        "failed stop path must not increment the mock stop counter"
    );
}

#[tokio::test]
async fn distributed_server_profiler_is_controller_owned() {
    let h = AIPerfHarness::new().await;

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count 12 --concurrency 3 --worker-groups 3 --workers-max 3 \
         --server-profiler --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "distributed server_profiler run failed: {}",
        r.stderr
    );
    assert_eq!(r.artifacts.request_count() as u32, 12);
    assert_eq!(
        h.mock.state.profiler_state().starts(),
        1,
        "distributed profiler start must be controller-owned (one POST, not one per worker group)"
    );
    assert_eq!(
        h.mock.state.profiler_state().stops(),
        1,
        "distributed profiler stop must be controller-owned"
    );
    assert!(
        r.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "distributed path must remain active with server_profiler enabled"
    );
}
