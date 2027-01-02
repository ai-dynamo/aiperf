// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production dataset downloads honor ambient proxy policy.

use std::time::Duration;

use aiperf_workloads::dataset::{DatasetFetcher, HttpDatasetFetcher};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const CHILD: &str = "AIPERF_DATASET_PROXY_FETCH_CHILD";

#[test]
fn production_fetcher_dials_the_ambient_connect_proxy() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        if std::env::var_os(CHILD).is_some() {
            let directory = tempfile::tempdir().unwrap();
            let error = HttpDatasetFetcher::new(directory.path())
                .fetch_uncached("https://proxied.invalid/data.jsonl", None, None)
                .await
                .expect_err("the proxy refuses the tunnel");
            assert!(
                error
                    .to_string()
                    .contains("proxy CONNECT to proxied.invalid:443 returned HTTP 403"),
                "{error}"
            );
            assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0);
            return;
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let proxy = tokio::spawn(async move {
            let (mut stream, _) = tokio::time::timeout(Duration::from_secs(5), listener.accept())
                .await
                .expect("production fetcher must connect to the proxy")
                .unwrap();
            let mut head = Vec::new();
            while !head.ends_with(b"\r\n\r\n") {
                assert!(head.len() < 8192, "bounded CONNECT request head");
                let byte = tokio::time::timeout(Duration::from_secs(5), stream.read_u8())
                    .await
                    .unwrap()
                    .unwrap();
                head.push(byte);
            }
            assert!(head.starts_with(b"CONNECT proxied.invalid:443 HTTP/1.1\r\n"));
            assert!(String::from_utf8_lossy(&head).contains("Host: proxied.invalid:443\r\n"));
            stream
                .write_all(
                    b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .await
                .unwrap();
        });
        let mut command = tokio::process::Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                &format!(
                    "{}::production_fetcher_dials_the_ambient_connect_proxy",
                    module_path!().split_once("::").unwrap().1
                ),
                "--nocapture",
            ])
            .kill_on_drop(true);
        for name in [
            "HTTP_PROXY",
            "http_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
            "NO_PROXY",
            "no_proxy",
        ] {
            command.env_remove(name);
        }
        let output = tokio::time::timeout(
            Duration::from_secs(10),
            command
                .env(CHILD, "1")
                .env("HTTPS_PROXY", format!("http://{address}"))
                .output(),
        )
        .await
        .expect("bounded fetcher child")
        .unwrap();
        proxy.await.unwrap();
        assert!(
            output.status.success()
                && String::from_utf8_lossy(&output.stdout).contains("test result: ok. 1 passed;"),
            "fetcher child must execute exactly one passing test: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    });
}
