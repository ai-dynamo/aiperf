// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The dependency graph compiles both rustls providers (`aws-lc-rs` via the
//! workspace pin, `ring` via rcgen/rustls defaults) into the binary, so rustls
//! cannot auto-determine the process-level CryptoProvider. Every production
//! rustls consumer except the kube client passes
//! `aws_lc_rs::default_provider()` explicitly; `main()` installs it once at
//! the top, so kube client construction never hits an ambiguous provider.

use std::process::{Command, Output};

fn run_with_stub_kubeconfig(args: &[&str]) -> Output {
    let dir = tempfile::tempdir().expect("tempdir");
    let kubeconfig = dir.path().join("kubeconfig.yaml");
    std::fs::write(
        &kubeconfig,
        "apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: https://127.0.0.1:1\ncontexts:\n- name: stub\n  context:\n    cluster: stub\n    user: stub\ncurrent-context: stub\nusers:\n- name: stub\n  user:\n    token: stub\n",
    )
    .expect("write stub kubeconfig");
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(args)
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .env("PATH", empty_path.path())
        .env("KUBECONFIG", &kubeconfig);
    // The ambient proxy environment must not leak in: the kube client is
    // built with the http-proxy feature disabled and fails fast on a set
    // HTTP(S)_PROXY.
    for proxy in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
    ] {
        command.env_remove(proxy);
    }
    command.output().expect("run native aiperf binary")
}

#[test]
fn kube_client_construction_does_not_panic_on_ambiguous_crypto_provider() {
    let output = run_with_stub_kubeconfig(&["kube", "list", "-n", "bench"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    // The stub apiserver (127.0.0.1:1) is unreachable, so the leaf must fail
    // with exit 1 and the TCP connect error — proving the client was really
    // constructed (an exit-101 rustls panic or an early exit-2 usage error
    // would both fail this pair).
    assert_eq!(
        output.status.code(),
        Some(1),
        "the unreachable stub apiserver must produce exit 1, not a panic or usage error: {stderr}"
    );
    assert!(
        stderr.contains("tcp connect error") || stderr.contains("Connection refused"),
        "the failure must be the apiserver connect error, proving client construction: {stderr}"
    );
}
