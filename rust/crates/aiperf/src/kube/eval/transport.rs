// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit-context, bounded Kubernetes control transport for public eval commands.

use crate::kube::deployment::contracts::allocation::AllocationSlot;
use crate::kube::deployment::contracts::deployment::AIPerfEval;
use aiperf_kube::client::config::{KubeconfigPolicy, ResolveError};
use anyhow::{Result, ensure};
use futures::AsyncReadExt as _;
use kube::Client;
use kube::api::{ListParams, Patch, PatchParams, PostParams};
use kube::core::Request;
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::time::Duration;

use super::{MAX_DOCUMENT, Observed, ReceiptReference, Selection, Target, text};

pub(super) struct Transport {
    client: Client,
    namespace: String,
}

fn unavailable() -> anyhow::Error {
    anyhow::anyhow!(
        "eval Kubernetes request refused or unavailable; reobserve the same context/namespace/UID before retrying"
    )
}

impl Transport {
    pub(super) async fn new(selection: &Selection) -> Result<Self> {
        // The explicit policy: intentionally no Config::infer, default
        // namespace, in-cluster fallback, last-benchmark record or
        // process-level context mutation.
        let mut config = aiperf_kube::client::config::resolve(
            selection.kubeconfig.as_deref(),
            Some(&selection.context),
            KubeconfigPolicy::Explicit,
        )
        .await
        .map_err(|error| {
            if let Some(message) = error.provider_configuration_diagnostic() {
                return anyhow::anyhow!("{message}");
            }
            match error {
                ResolveError::Read(_) => anyhow::anyhow!("cannot read selected eval kubeconfig"),
                _ => anyhow::anyhow!("cannot load explicit eval Kubernetes context"),
            }
        })?;
        config.config.connect_timeout = Some(Duration::from_secs(30));
        config.config.read_timeout = Some(Duration::from_secs(30));
        config.config.write_timeout = Some(Duration::from_secs(30));
        let client = aiperf_kube::client::prepare_scoped_kubernetes_client(config).await?;
        Ok(Self {
            client,
            namespace: selection.namespace.clone(),
        })
    }

    fn eval_path(&self, name: Option<&str>) -> String {
        let base = format!(
            "/apis/aiperf.nvidia.com/v1alpha1/namespaces/{}/aiperfevals",
            self.namespace
        );
        name.map_or(base.clone(), |name| format!("{base}/{name}"))
    }

    async fn response(&self, request: hyper::Request<Vec<u8>>) -> Result<Value> {
        let stream = self
            .client
            .request_stream(request)
            .await
            .map_err(|_| unavailable())?;
        let mut bytes = Vec::new();
        stream
            .take(MAX_DOCUMENT + 1)
            .read_to_end(&mut bytes)
            .await
            .map_err(|_| unavailable())?;
        ensure!(
            bytes.len() as u64 <= MAX_DOCUMENT,
            "eval Kubernetes response exceeds byte limit"
        );
        serde_json::from_slice(&bytes)
            .map_err(|_| anyhow::anyhow!("invalid eval Kubernetes response"))
    }

    pub(super) async fn public_bytes(&self, path: &str, maximum: u64) -> Result<Vec<u8>> {
        let request = Request::new(path.to_owned()).list(&ListParams::default())?;
        let stream = self
            .client
            .request_stream(request)
            .await
            .map_err(|_| unavailable())?;
        let mut bytes = Vec::new();
        stream
            .take(maximum + 1)
            .read_to_end(&mut bytes)
            .await
            .map_err(|_| unavailable())?;
        ensure!(
            bytes.len() as u64 <= maximum,
            "eval public results exceed byte limit"
        );
        Ok(bytes)
    }

    pub(super) async fn public_file(
        &self,
        path: &str,
        expected: &aiperf_eval::model::report::generation::PublicBlob,
        output: &mut tokio::fs::File,
    ) -> Result<()> {
        let request = Request::new(path.to_owned()).list(&ListParams::default())?;
        let stream = self
            .client
            .request_stream(request)
            .await
            .map_err(|_| unavailable())?;
        copy_public_file(stream, expected, output).await
    }

    pub(super) async fn get(&self, path: &str) -> Result<Value> {
        let request = Request::new(path.to_owned()).list(&ListParams::default())?;
        self.response(request).await
    }

    pub(super) async fn create(&self, resource: &Value) -> Result<Value> {
        let request = Request::new(self.eval_path(None))
            .create(&PostParams::default(), serde_json::to_vec(resource)?)?;
        self.response(request).await
    }

    pub(super) async fn patch(&self, name: &str, patch: &Value) -> Result<Value> {
        let request = Request::new(self.eval_path(None)).patch(
            name,
            &PatchParams::default(),
            &Patch::Merge(patch),
        )?;
        self.response(request).await
    }

    pub(super) async fn observe(&self, target: &Target) -> Result<Observed> {
        let value = self.get(&self.eval_path(Some(&target.name))).await?;
        Observed::decode(value, &self.namespace, &target.name, target.uid.as_deref())
    }

    pub(super) async fn observe_bound(&self, name: &str, uid: &str) -> Result<Observed> {
        let value = self.get(&self.eval_path(Some(name))).await?;
        Observed::decode(value, &self.namespace, name, Some(uid))
    }

    pub(super) async fn slot_descriptor(&self, resource: &AIPerfEval) -> Result<AllocationSlot> {
        let reference = &resource.spec.runtime.slot;
        let path = format!(
            "/api/v1/namespaces/{}/configmaps/{}",
            reference.namespace, reference.object.name
        );
        let value = self.get(&path).await?;
        ensure!(
            text(&value, "/metadata/uid")? == reference.object.uid
                && text(&value, "/metadata/name")? == reference.object.name
                && text(&value, "/metadata/namespace")? == reference.namespace
                && value["immutable"] == true
                && value
                    .pointer("/metadata/deletionTimestamp")
                    .is_none_or(Value::is_null),
            "eval slot descriptor identity or immutability differs"
        );
        let slot: AllocationSlot = serde_json::from_str(text_blob(&value, "/data/slot.json")?)
            .map_err(|_| anyhow::anyhow!("invalid immutable eval slot descriptor"))?;
        resource.spec.validate_slot(&slot)?;
        Ok(slot)
    }

    pub(super) async fn slot(&self, resource: &AIPerfEval) -> Result<AllocationSlot> {
        let slot = self.slot_descriptor(resource).await?;
        // Early, useful prerequisite diagnostics only; the operator independently
        // authorizes the slot and atomically acquires it before starting effects.
        for namespace in [&slot.control_namespace, &slot.workload_namespace] {
            let value = self
                .get(&format!("/api/v1/namespaces/{}", namespace.name))
                .await?;
            ensure!(
                text(&value, "/metadata/uid")? == namespace.uid
                    && value
                        .pointer("/metadata/deletionTimestamp")
                        .is_none_or(Value::is_null),
                "eval slot namespace UID differs or is deleting"
            );
        }
        let value = self
            .get(&format!(
                "/api/v1/namespaces/{}/persistentvolumeclaims/{}",
                slot.control_namespace.name, slot.pvc.name
            ))
            .await?;
        ensure!(
            text(&value, "/metadata/uid")? == slot.pvc.uid
                && value.pointer("/status/phase").and_then(Value::as_str) == Some("Bound")
                && value
                    .pointer("/metadata/deletionTimestamp")
                    .is_none_or(Value::is_null),
            "eval slot PVC UID differs, is deleting, or storage is not Bound"
        );
        Ok(slot)
    }

    pub(super) async fn receipt<T: DeserializeOwned>(
        &self,
        reference: &Value,
        observed: &Observed,
    ) -> Result<T> {
        let reference: ReceiptReference = serde_json::from_value(reference.clone())
            .map_err(|_| anyhow::anyhow!("invalid eval receipt reference"))?;
        ensure!(
            reference.namespace == observed.resource.spec.runtime.slot.namespace
                && crate::kube::deployment::contracts::is_dns_label(&reference.name)
                && crate::kube::deployment::contracts::is_uid(&reference.uid),
            "eval receipt reference escapes admitted slot"
        );
        let value = self
            .get(&format!(
                "/api/v1/namespaces/{}/configmaps/{}",
                reference.namespace, reference.name
            ))
            .await?;
        ensure!(
            text(&value, "/metadata/uid")? == reference.uid
                && text(&value, "/metadata/name")? == reference.name
                && text(&value, "/metadata/namespace")? == reference.namespace
                && value["immutable"] == true
                && value
                    .pointer("/metadata/deletionTimestamp")
                    .is_none_or(Value::is_null),
            "eval receipt UID or immutable object binding differs"
        );
        serde_json::from_str(text_blob(&value, "/data/receipt.json")?)
            .map_err(|_| anyhow::anyhow!("invalid strict immutable eval receipt"))
    }
}

async fn copy_public_file(
    mut stream: impl futures::AsyncRead + Unpin,
    expected: &aiperf_eval::model::report::generation::PublicBlob,
    output: &mut tokio::fs::File,
) -> Result<()> {
    use sha2::{Digest as _, Sha256};
    use tokio::io::AsyncWriteExt as _;
    let mut remaining = expected.bytes;
    let mut hash = Sha256::new();
    let mut buffer = [0; 64 * 1024];
    loop {
        let count = stream.read(&mut buffer).await.map_err(|_| unavailable())?;
        if count == 0 {
            break;
        }
        ensure!(
            count as u64 <= remaining,
            "eval public result exceeds its declared length"
        );
        output.write_all(&buffer[..count]).await?;
        hash.update(&buffer[..count]);
        remaining -= count as u64;
    }
    ensure!(
        remaining == 0 && format!("{:x}", hash.finalize()) == expected.sha256,
        "eval public report member digest or length differs"
    );
    output.flush().await?;
    Ok(())
}

fn text_blob<'a>(value: &'a Value, pointer: &str) -> Result<&'a str> {
    value
        .pointer(pointer)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty() && value.len() as u64 <= MAX_DOCUMENT)
        .ok_or_else(|| anyhow::anyhow!("eval immutable ConfigMap lacks bounded document"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest as _, Sha256};
    use std::io::Read as _;

    #[tokio::test]
    async fn service_proxy_consumer_streams_large_members_and_rejects_wrong_identity() {
        let length = (32 << 20) + 1;
        let mut hash = Sha256::new();
        for _ in 0..512 {
            hash.update([b'x'; 64 * 1024]);
        }
        hash.update(b"x");
        let identity = aiperf_eval::model::report::generation::PublicBlob {
            bytes: length,
            sha256: format!("{:x}", hash.finalize()),
        };
        for (bytes, byte, valid) in [
            (length, b'x', true),
            (length - 1, b'x', false),
            (length + 1, b'x', false),
            (length, b'y', false),
        ] {
            let stream = futures::io::AllowStdIo::new(std::io::repeat(byte).take(bytes));
            let mut output = tokio::fs::File::from_std(tempfile::tempfile().unwrap());
            assert_eq!(
                copy_public_file(stream, &identity, &mut output)
                    .await
                    .is_ok(),
                valid
            );
            assert!(output.metadata().await.unwrap().len() <= length);
        }
    }

    fn two_context_kubeconfig(dir: &std::path::Path) -> std::path::PathBuf {
        let path = dir.join("config");
        std::fs::write(
            &path,
            r#"apiVersion: v1
kind: Config
current-context: first
contexts:
- name: first
  context: {cluster: loopback, user: user, namespace: first-ns}
- name: second
  context: {cluster: loopback, user: user, namespace: second-ns}
clusters:
- name: loopback
  cluster: {server: "http://127.0.0.1:1"}
users:
- name: user
  user: {token: fixture-token}
"#,
        )
        .expect("write kubeconfig fixture");
        path
    }

    fn connect(kubeconfig: Option<std::path::PathBuf>, context: &str) -> Result<Transport> {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let selection = Selection {
            kubeconfig,
            context: context.to_owned(),
            namespace: "explicit-ns".to_owned(),
        };
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime")
            .block_on(Transport::new(&selection))
    }

    /// Explicit policy: the selected file (or the standard kubeconfig) and the
    /// exact context; the namespace is the explicit one, never the context's.
    #[test]
    fn explicit_eval_selection_uses_the_exact_context_and_explicit_namespace() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = two_context_kubeconfig(dir.path());
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(explicit_eval_selection_uses_the_exact_context_and_explicit_namespace)
            ),
            &[("KUBECONFIG", Some(path.to_str().expect("utf-8 path")))],
        ) {
            return;
        }
        let transport = connect(Some(path), "second").expect("explicit file");
        assert_eq!(transport.namespace, "explicit-ns");
        assert_eq!(transport.client.default_namespace(), "second-ns");
        let transport = connect(None, "second").expect("standard kubeconfig");
        assert_eq!(transport.client.default_namespace(), "second-ns");
    }

    /// Explicit policy: no in-cluster fallback, no current-context fallback,
    /// and content-free refusals.
    #[test]
    fn explicit_eval_selection_never_falls_back_and_refuses_without_detail() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = two_context_kubeconfig(dir.path());
        let missing = dir.path().join("missing");
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(explicit_eval_selection_never_falls_back_and_refuses_without_detail)
            ),
            &[
                ("KUBECONFIG", Some(missing.to_str().expect("utf-8 path"))),
                ("KUBERNETES_SERVICE_HOST", Some("10.0.0.1")),
                ("KUBERNETES_SERVICE_PORT", Some("443")),
            ],
        ) {
            return;
        }
        for selected in [None, Some(missing)] {
            let error = connect(selected, "first").err().expect("refused");
            assert_eq!(format!("{error:#}"), "cannot read selected eval kubeconfig");
        }
        let error = connect(Some(path), "absent").err().expect("refused");
        assert_eq!(
            format!("{error:#}"),
            "cannot load explicit eval Kubernetes context"
        );
    }
}
