// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact-identity Kubernetes authority renewal; no task, input, or PVC effects.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;

use crate::kube::deployment::contracts::allocation::{AllocationClaim, AllocationSlot};
use crate::kube::deployment::contracts::contract_digest;
use crate::kube::deployment::contracts::deployment::{AIPerfEval, EvalBootstrap};
use crate::kube::deployment::contracts::receipt::{
    PAUSE_RECEIPT_SCHEMA, PauseReceipt, ReceiptBinding, WriterIdentity,
};
use aiperf_core::clock::Clock;
use aiperf_core::clock::UtcMonotonicAnchor;
use k8s_openapi::api::coordination::v1::Lease;
use k8s_openapi::api::core::v1::{ConfigMap, Namespace, PersistentVolumeClaim, Pod};
use k8s_openapi::apimachinery::pkg::apis::meta::v1::MicroTime;
use kube::api::{ApiResource, DynamicObject, PostParams};
use kube::core::GroupVersionKind;
use kube::{Api, Client};

use crate::kube::deployment::authority::{
    AuthorityError, AuthorityIdentity, AuthorityObservation, PauseInterval,
};
use crate::kube::deployment::supervisor::{AuthoritySource, SupervisorEvent};

const SAFE_HORIZON_NS: i64 = 5_000_000_000;
const LEASE_SECONDS: i32 = 15;

/// Deterministic one-object allocation claim name, independent of user labels.
pub fn claim_name(slot: &AllocationSlot) -> Result<String, AuthorityError> {
    let digest = slot.digest().map_err(|_| AuthorityError::Binding)?;
    Ok(format!("ae-{}-claim", &digest[..32]))
}

/// Lease holder binds the exact writer incarnation, not a reusable Pod name.
pub fn holder_identity(identity: &AuthorityIdentity) -> Result<String, AuthorityError> {
    contract_digest(&(&identity.eval_uid, identity.writer_epoch, &identity.pod_uid))
        .map(|digest| format!("ae-{digest}"))
        .map_err(|_| AuthorityError::Binding)
}

fn api_error(error: kube::Error) -> AuthorityError {
    match error {
        // Authenticated absence revokes local effects; it is never remote death proof.
        kube::Error::Api(response) if matches!(response.code, 404 | 410) => AuthorityError::Revoked,
        _ => AuthorityError::Unavailable,
    }
}

fn uid_matches(metadata: &kube::api::ObjectMeta, expected: &str) -> Result<(), AuthorityError> {
    if metadata.uid.as_deref() != Some(expected) {
        return Err(AuthorityError::Revoked);
    }
    Ok(())
}

/// Explicit-client source used only by an admitted in-cluster native role.
/// No kubeconfig inference, namespace creation, role creation, task effects,
/// Secret reads or protected-volume writes occur here.
pub struct KubernetesAuthority {
    client: Client,
    bootstrap: EvalBootstrap,
    expected: AuthorityIdentity,
    pod_name: String,
    clock: Rc<dyn Clock>,
    anchor: UtcMonotonicAnchor,
    confirmed_lease_uid: Option<String>,
    events: VecDeque<SupervisorEvent>,
}

impl KubernetesAuthority {
    /// Binds a validated bootstrap and downward Pod name/UID to an explicit client.
    pub fn new(
        client: Client,
        bootstrap: EvalBootstrap,
        pod_name: String,
        pod_uid: String,
        clock: Rc<dyn Clock>,
        anchor: UtcMonotonicAnchor,
    ) -> Result<Self, AuthorityError> {
        let expected = AuthorityIdentity::from_bootstrap(&bootstrap, pod_uid)?;
        if !crate::kube::deployment::contracts::is_dns_label(&pod_name) {
            return Err(AuthorityError::Binding);
        }
        Ok(Self {
            client,
            bootstrap,
            expected,
            pod_name,
            clock,
            anchor,
            confirmed_lease_uid: None,
            events: VecDeque::new(),
        })
    }

    /// Bounded local observation history; publication is not terminal authority.
    pub fn take_events(&mut self) -> Vec<SupervisorEvent> {
        self.events.drain(..).collect()
    }

    async fn observe_live(&mut self) -> Result<AuthorityObservation, AuthorityError> {
        let started_ns = self.clock.now_ns();
        let slot = &self.bootstrap.slot;
        let control = &slot.control_namespace.name;
        let namespaces: Api<Namespace> = Api::all(self.client.clone());
        for identity in [&slot.control_namespace, &slot.workload_namespace] {
            let live = namespaces.get(&identity.name).await.map_err(api_error)?;
            uid_matches(&live.metadata, &identity.uid)?;
            if live.metadata.deletion_timestamp.is_some() {
                return Err(AuthorityError::Revoked);
            }
        }
        let maps: Api<ConfigMap> = Api::namespaced(self.client.clone(), control);
        let descriptor = maps
            .get(&self.bootstrap.spec.runtime.slot.object.name)
            .await
            .map_err(api_error)?;
        uid_matches(
            &descriptor.metadata,
            &self.bootstrap.spec.runtime.slot.object.uid,
        )?;
        if descriptor.immutable != Some(true) || descriptor.metadata.deletion_timestamp.is_some() {
            return Err(AuthorityError::Binding);
        }
        let descriptor: AllocationSlot = serde_json::from_str(
            descriptor
                .data
                .as_ref()
                .and_then(|data| data.get("slot.json"))
                .ok_or(AuthorityError::Binding)?,
        )
        .map_err(|_| AuthorityError::Binding)?;
        if descriptor != *slot {
            return Err(AuthorityError::Revoked);
        }
        let claim = maps.get(&claim_name(slot)?).await.map_err(api_error)?;
        if claim.metadata.deletion_timestamp.is_some() {
            return Err(AuthorityError::Revoked);
        }
        let claim: AllocationClaim = serde_json::from_str(
            claim
                .data
                .as_ref()
                .and_then(|data| data.get("claim.json"))
                .ok_or(AuthorityError::Binding)?,
        )
        .map_err(|_| AuthorityError::Binding)?;
        claim.validate().map_err(|_| AuthorityError::Binding)?;
        if claim.owner_uid.as_deref() != Some(&self.expected.eval_uid)
            || claim.writer_epoch != self.expected.writer_epoch
            || claim.slot_sha256 != self.expected.slot_sha256
        {
            return Err(AuthorityError::Revoked);
        }
        let pvcs: Api<PersistentVolumeClaim> = Api::namespaced(self.client.clone(), control);
        let pvc = pvcs.get(&slot.pvc.name).await.map_err(api_error)?;
        uid_matches(&pvc.metadata, &slot.pvc.uid)?;
        if pvc.metadata.deletion_timestamp.is_some()
            || pvc
                .status
                .as_ref()
                .and_then(|status| status.phase.as_deref())
                != Some("Bound")
        {
            return Err(AuthorityError::Unavailable);
        }
        let pods: Api<Pod> = Api::namespaced(self.client.clone(), control);
        let pod = pods.get(&self.pod_name).await.map_err(api_error)?;
        uid_matches(&pod.metadata, &self.expected.pod_uid)?;
        let account = &slot.controller_service_account;
        let pod_spec = pod.spec.as_ref().ok_or(AuthorityError::Binding)?;
        if pod_spec.service_account_name.as_ref() != Some(account)
            || pod_spec.restart_policy.as_deref() != Some("Never")
        {
            return Err(AuthorityError::Binding);
        }
        let resource = ApiResource::from_gvk(&GroupVersionKind::gvk(
            "aiperf.nvidia.com",
            "v1alpha1",
            "AIPerfEval",
        ));
        let resources: Api<DynamicObject> = Api::namespaced_with(
            self.client.clone(),
            &self.bootstrap.submission_namespace,
            &resource,
        );
        let live = resources
            .get(&self.bootstrap.eval.name)
            .await
            .map_err(api_error)?;
        uid_matches(&live.metadata, &self.expected.eval_uid)?;
        let deleting =
            live.metadata.deletion_timestamp.is_some() || pod.metadata.deletion_timestamp.is_some();
        let bytes = serde_json::to_vec(&live).map_err(|_| AuthorityError::Binding)?;
        let live = AIPerfEval::decode(&bytes).map_err(|_| AuthorityError::Binding)?;
        if live
            .spec
            .semantic_digest()
            .map_err(|_| AuthorityError::Binding)?
            != self.expected.spec_sha256
            || live.spec.resume_epoch != self.expected.resume_epoch
        {
            return Err(AuthorityError::Revoked);
        }
        live.spec
            .validate_update(&self.bootstrap.spec)
            .map_err(|_| AuthorityError::Binding)?;
        // Lease custody is acknowledged before role dispatch. Even first
        // acquisition must not adopt a replacement under the same slot name.
        let status = live.status.as_ref().ok_or(AuthorityError::Binding)?;
        let lease = status
            .pointer("/controlCustody/lease")
            .ok_or(AuthorityError::Binding)?;
        let lease_uid = lease
            .get("uid")
            .and_then(serde_json::Value::as_str)
            .ok_or(AuthorityError::Binding)?;
        if status
            .get("writerEpoch")
            .and_then(serde_json::Value::as_u64)
            != Some(self.expected.writer_epoch)
            || status
                .pointer("/allocation/writerEpoch")
                .and_then(serde_json::Value::as_u64)
                != Some(self.expected.writer_epoch)
            || status
                .pointer("/allocation/evalUid")
                .and_then(serde_json::Value::as_str)
                != Some(self.expected.eval_uid.as_str())
            || lease.get("name").and_then(serde_json::Value::as_str)
                != Some(self.bootstrap.slot.lease_name.as_str())
            || lease.get("namespace").and_then(serde_json::Value::as_str)
                != Some(self.bootstrap.slot.control_namespace.name.as_str())
            || !crate::kube::deployment::contracts::is_uid(lease_uid)
        {
            return Err(AuthorityError::Binding);
        }
        self.renew_lease(started_ns, lease_uid).await?;
        Ok(AuthorityObservation {
            identity: self.expected.clone(),
            // Request-start bound, never response-time plus a fresh lease window.
            valid_until_ns: started_ns.saturating_add(SAFE_HORIZON_NS),
            cancel: live.spec.cancel,
            deleting,
        })
    }

    async fn persist_pause(&self, interval: PauseInterval) -> Result<(), AuthorityError> {
        let writer = WriterIdentity {
            epoch: self.expected.writer_epoch,
            pod_uid: self.expected.pod_uid.clone(),
        };
        let receipt = PauseReceipt {
            schema: PAUSE_RECEIPT_SCHEMA.into(),
            binding: ReceiptBinding {
                eval_uid: self.expected.eval_uid.clone(),
                spec_sha256: self.expected.spec_sha256.clone(),
                slot_sha256: self.expected.slot_sha256.clone(),
                sealing_writer: writer.clone(),
                publishing_writer: writer,
            },
            sequence: interval.sequence,
            stopped_at_utc_ns: self
                .anchor
                .utc_ns_at(interval.stopped_at_ns)
                .map_err(|_| AuthorityError::Clock)?,
            excluded_ns: interval.excluded_ns,
        };
        let name = receipt.object_name().map_err(|_| AuthorityError::Binding)?;
        let bytes = serde_json::to_string(&receipt).map_err(|_| AuthorityError::Binding)?;
        let namespace = &self.bootstrap.slot.control_namespace.name;
        let maps: Api<ConfigMap> = Api::namespaced(self.client.clone(), namespace);
        let body = ConfigMap {
            metadata: kube::api::ObjectMeta {
                name: Some(name.clone()),
                namespace: Some(namespace.clone()),
                ..Default::default()
            },
            immutable: Some(true),
            data: Some(std::collections::BTreeMap::from([(
                "pause.json".into(),
                bytes.clone(),
            )])),
            ..Default::default()
        };
        let observed = match maps.create(&PostParams::default(), &body).await {
            Ok(observed) => observed,
            Err(kube::Error::Api(response)) if response.code == 409 => {
                maps.get(&name).await.map_err(api_error)?
            }
            Err(error) => return Err(api_error(error)),
        };
        if observed.metadata.name.as_deref() != Some(&name)
            || observed.metadata.namespace.as_deref() != Some(namespace)
            || observed.metadata.uid.as_deref().is_none_or(str::is_empty)
            || observed.metadata.deletion_timestamp.is_some()
            || observed.immutable != Some(true)
            || observed
                .data
                .as_ref()
                .and_then(|data| data.get("pause.json"))
                != Some(&bytes)
        {
            return Err(AuthorityError::Binding);
        }
        Ok(())
    }

    async fn renew_lease(
        &mut self,
        started_ns: i64,
        expected_uid: &str,
    ) -> Result<(), AuthorityError> {
        let leases: Api<Lease> = Api::namespaced(
            self.client.clone(),
            &self.bootstrap.slot.control_namespace.name,
        );
        let mut lease = leases
            .get(&self.bootstrap.slot.lease_name)
            .await
            .map_err(api_error)?;
        if lease.metadata.deletion_timestamp.is_some()
            || lease.metadata.resource_version.is_none()
            || lease.metadata.uid.as_deref() != Some(expected_uid)
        {
            return Err(AuthorityError::Revoked);
        }
        let holder = holder_identity(&self.expected)?;
        let spec = lease.spec.as_mut().ok_or(AuthorityError::Binding)?;
        if let Some(uid) = &self.confirmed_lease_uid
            && (lease.metadata.uid.as_ref() != Some(uid)
                || spec.holder_identity.as_deref() != Some(holder.as_str()))
        {
            // Only initial acquisition may accept an empty holder. A recreated
            // or cleared Lease cannot revive this already-confirmed incarnation.
            return Err(AuthorityError::Revoked);
        }
        if spec
            .holder_identity
            .as_deref()
            .is_some_and(|current| current != holder)
        {
            // Expiry never permits stealing a different writer's Lease.
            return Err(AuthorityError::Revoked);
        }
        let utc_ns = self
            .anchor
            .utc_ns_at(started_ns)
            .map_err(|_| AuthorityError::Clock)?;
        let timestamp = chrono::DateTime::from_timestamp(
            utc_ns.div_euclid(1_000_000_000),
            utc_ns.rem_euclid(1_000_000_000) as u32,
        )
        .ok_or(AuthorityError::Clock)?;
        if spec.holder_identity.is_none() {
            spec.acquire_time = Some(MicroTime(timestamp));
        }
        spec.holder_identity = Some(holder.clone());
        spec.renew_time = Some(MicroTime(timestamp));
        spec.lease_duration_seconds = Some(LEASE_SECONDS);
        let confirmed = leases
            .replace(
                &self.bootstrap.slot.lease_name,
                &PostParams::default(),
                &lease,
            )
            .await
            .map_err(api_error)?;
        if confirmed.metadata.uid.as_deref() != Some(expected_uid)
            || confirmed.metadata.uid != lease.metadata.uid
            || confirmed
                .spec
                .as_ref()
                .and_then(|spec| spec.holder_identity.as_deref())
                != Some(&holder)
        {
            return Err(AuthorityError::Revoked);
        }
        self.confirmed_lease_uid = confirmed.metadata.uid;
        Ok(())
    }
}

#[cfg(test)]
#[path = "authority_client_tests.rs"]
mod tests;

impl AuthoritySource for KubernetesAuthority {
    fn observe(
        &mut self,
    ) -> Pin<Box<dyn Future<Output = Result<AuthorityObservation, AuthorityError>> + '_>> {
        Box::pin(self.observe_live())
    }

    fn prepare_resume(
        &mut self,
        interval: PauseInterval,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthorityError>> + '_>> {
        Box::pin(self.persist_pause(interval))
    }

    fn record(&mut self, event: SupervisorEvent) {
        if self.events.len() == 64 {
            self.events.pop_front();
        }
        self.events.push_back(event);
    }
}
