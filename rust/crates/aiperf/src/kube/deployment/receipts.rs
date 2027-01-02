// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Create-only API publication of already-durable native terminal evidence.

use std::{collections::BTreeMap, future::Future, rc::Rc};

use aiperf_core::clock::Clock;
use aiperf_core::clock::timeout;

use crate::kube::deployment::contracts::{
    ObjectIdentity, contract_digest,
    deployment::EvalBootstrap,
    receipt::{ReceiptBinding, ReleaseReceipt, ResultReceipt, WriterIdentity},
};
use k8s_openapi::api::core::v1::ConfigMap;
use kube::{Api, Client, api::PostParams};

use crate::kube::deployment::seals::{DurableRelease, DurableResult};

const MAX_RECEIPT_BYTES: usize = 256 << 10;
const IDENTITY_LABEL: &str = "aiperf.nvidia.com/eval-identity";
const KIND_LABEL: &str = "aiperf.nvidia.com/eval-receipt";

/// Closed API publication category; upstream/authored diagnostics are never reflected.
#[derive(Clone, Copy, Debug, thiserror::Error)]
pub enum ReceiptError {
    /// Bootstrap, publisher, acknowledged object or immutable receipt bytes disagree.
    #[error("invalid eval terminal receipt binding")]
    Binding,
    /// A transient or ambiguous API operation left publication unconfirmed.
    #[error("eval terminal receipt publication unavailable")]
    Unavailable,
}

fn classify(error: kube::Error) -> ReceiptError {
    match error {
        kube::Error::Api(response)
            if matches!(response.code, 400 | 401 | 403 | 404 | 410 | 422) =>
        {
            ReceiptError::Binding
        }
        _ => ReceiptError::Unavailable,
    }
}

/// Publisher bound to the exact admitted native writer, not a task-provided identity.
/// The supervising role must retain live authority and bound each awaited call;
/// publication neither renews authority nor proves fencing/storage durability.
pub struct ReceiptPublisher {
    client: Client,
    bootstrap: EvalBootstrap,
    writer: WriterIdentity,
}

impl ReceiptPublisher {
    /// Bind an explicit in-cluster client and admitted role before publication.
    pub fn new(
        client: Client,
        bootstrap: EvalBootstrap,
        writer: WriterIdentity,
    ) -> Result<Self, ReceiptError> {
        bootstrap.validate().map_err(|_| ReceiptError::Binding)?;
        writer.validate().map_err(|_| ReceiptError::Binding)?;
        if writer.epoch != bootstrap.writer_epoch {
            return Err(ReceiptError::Binding);
        }
        Ok(Self {
            client,
            bootstrap,
            writer,
        })
    }

    fn validate_binding(&self, binding: &ReceiptBinding) -> Result<(), ReceiptError> {
        binding.validate().map_err(|_| ReceiptError::Binding)?;
        if binding.eval_uid != self.bootstrap.eval.uid
            || binding.spec_sha256 != self.bootstrap.spec_sha256
            || binding.slot_sha256 != self.bootstrap.spec.runtime.slot.sha256
            || binding.publishing_writer != self.writer
        {
            return Err(ReceiptError::Binding);
        }
        Ok(())
    }

    /// Publish the result's original durable cut, including unresolved cleanup.
    pub async fn result(&self, result: &DurableResult) -> Result<ObjectIdentity, ReceiptError> {
        let receipt = result
            .receipt(&self.writer)
            .map_err(|_| ReceiptError::Binding)?;
        receipt.validate().map_err(|_| ReceiptError::Binding)?;
        self.publish("result", &receipt.binding, &receipt).await
    }

    /// Publish independent complete release evidence, never inferred from result presence.
    pub async fn release(&self, release: &DurableRelease) -> Result<ObjectIdentity, ReceiptError> {
        let receipt = release
            .receipt(&self.writer)
            .map_err(|_| ReceiptError::Binding)?;
        receipt.validate().map_err(|_| ReceiptError::Binding)?;
        self.publish("release", &receipt.binding, &receipt).await
    }

    /// Retain controller authority through the caller's bounded public delivery.
    /// Release publication may revoke that authority, so it must come last even
    /// when delivery fails; the durable result and release cuts stay independent.
    pub(crate) async fn terminal<T>(
        &self,
        result: &DurableResult,
        release: Option<&DurableRelease>,
        clock: &Rc<dyn Clock>,
        delivery: impl Future<Output = T>,
    ) -> Result<T, ReceiptError> {
        timeout(clock, 10_000_000_000, self.result(result))
            .await
            .map_err(|_| ReceiptError::Unavailable)??;
        let delivered = delivery.await;
        if let Some(release) = release {
            timeout(clock, 10_000_000_000, self.release(release))
                .await
                .map_err(|_| ReceiptError::Unavailable)??;
        }
        Ok(delivered)
    }

    /// Exercises the original authority-preserving delivery and release ordering.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub async fn terminal_for_probe<T>(
        &self,
        result: &DurableResult,
        release: Option<&DurableRelease>,
        clock: &Rc<dyn Clock>,
        delivery: impl Future<Output = T>,
    ) -> Result<T, ReceiptError> {
        self.terminal(result, release, clock, delivery).await
    }

    async fn publish(
        &self,
        kind: &str,
        binding: &ReceiptBinding,
        receipt: &impl serde::Serialize,
    ) -> Result<ObjectIdentity, ReceiptError> {
        self.validate_binding(binding)?;
        let name = receipt_name(kind, binding)?;
        let bytes = serde_json::to_string(receipt).map_err(|_| ReceiptError::Binding)?;
        if bytes.len() > MAX_RECEIPT_BYTES {
            return Err(ReceiptError::Binding);
        }
        let namespace = &self.bootstrap.slot.control_namespace.name;
        let identity = contract_digest(&binding.eval_uid).map_err(|_| ReceiptError::Binding)?;
        let labels = BTreeMap::from([
            (IDENTITY_LABEL.to_owned(), identity[..32].to_owned()),
            (KIND_LABEL.to_owned(), kind.to_owned()),
        ]);
        let body = ConfigMap {
            metadata: kube::api::ObjectMeta {
                name: Some(name.clone()),
                namespace: Some(namespace.clone()),
                labels: Some(labels.clone()),
                ..Default::default()
            },
            immutable: Some(true),
            data: Some(BTreeMap::from([("receipt.json".to_owned(), bytes.clone())])),
            ..Default::default()
        };
        let maps: Api<ConfigMap> = Api::namespaced(self.client.clone(), namespace);
        let observed = match maps.create(&PostParams::default(), &body).await {
            Ok(observed) => observed,
            Err(kube::Error::Api(response)) if response.code == 409 => {
                maps.get(&name).await.map_err(classify)?
            }
            Err(error) => return Err(classify(error)),
        };
        if observed.metadata.name.as_deref() != Some(&name)
            || observed.metadata.namespace.as_deref() != Some(namespace)
            || observed.metadata.deletion_timestamp.is_some()
            || observed
                .metadata
                .owner_references
                .as_ref()
                .is_some_and(|owners| !owners.is_empty())
            || observed.immutable != Some(true)
            || observed
                .binary_data
                .as_ref()
                .is_some_and(|data| !data.is_empty())
            || observed.data.as_ref() != body.data.as_ref()
            || labels.iter().any(|(key, value)| {
                observed
                    .metadata
                    .labels
                    .as_ref()
                    .and_then(|labels| labels.get(key))
                    != Some(value)
            })
        {
            return Err(ReceiptError::Binding);
        }
        let identity = ObjectIdentity {
            name,
            uid: observed.metadata.uid.ok_or(ReceiptError::Binding)?,
        };
        identity.validate().map_err(|_| ReceiptError::Binding)?;
        Ok(identity)
    }
}

/// Deterministic publisher-bound create-only name, shared by native validation callers.
pub fn receipt_name(kind: &str, binding: &ReceiptBinding) -> Result<String, ReceiptError> {
    if !matches!(kind, "result" | "release") {
        return Err(ReceiptError::Binding);
    }
    binding.validate().map_err(|_| ReceiptError::Binding)?;
    let digest = contract_digest(&(&binding.eval_uid, &binding.publishing_writer))
        .map_err(|_| ReceiptError::Binding)?;
    Ok(format!("ae-{}-{kind}", &digest[..32]))
}

/// Strict bounded receipt decoding for public generation consumers.
pub fn decode_result(bytes: &[u8]) -> Result<ResultReceipt, ReceiptError> {
    if bytes.len() > MAX_RECEIPT_BYTES {
        return Err(ReceiptError::Binding);
    }
    let receipt: ResultReceipt =
        serde_json::from_slice(bytes).map_err(|_| ReceiptError::Binding)?;
    receipt.validate().map_err(|_| ReceiptError::Binding)?;
    Ok(receipt)
}

/// Strict bounded independent release decoding; never substitutes a result receipt.
pub fn decode_release(bytes: &[u8]) -> Result<ReleaseReceipt, ReceiptError> {
    if bytes.len() > MAX_RECEIPT_BYTES {
        return Err(ReceiptError::Binding);
    }
    let receipt: ReleaseReceipt =
        serde_json::from_slice(bytes).map_err(|_| ReceiptError::Binding)?;
    receipt.validate().map_err(|_| ReceiptError::Binding)?;
    Ok(receipt)
}

#[cfg(test)]
#[path = "receipts_tests.rs"]
mod tests;
