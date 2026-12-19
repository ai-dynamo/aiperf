// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Control for the Kubernetes sweep `status.apiUrl` self-heal.
//!
//! The Python operator re-stamped `AIPerfSweep.status.apiUrl` on every child
//! rollup tick (`operator/handlers/sweep/child_rollup.py`,
//! `_build_rollup_status_patch`) so an in-flight sweep created under an older
//! chart, with a stale results-service URL, healed after an operator upgrade.
//! The native operator stamps `apiUrl` in `sweep::on_create` and re-stamps a
//! stale value on resume through `sweep::heal_api_url`.
//!
//! This control drives the real engine through the production registration
//! (`registration::register_all`), the way an operator restart does after a
//! chart upgrade: the stale sweep is first seen in the initial listing (a
//! resume cause), and then receives an ordinary watch event. Every registered
//! resume, field, event and (when the engine yields to them) timer handler
//! therefore gets its chance to correct the URL. The control only inspects the
//! apiserver store afterwards, so it is independent of which handler heals it.

use std::rc::Rc;

use aiperf_core::kubernetes_contracts::vocabulary::{cr, finalizers};
use aiperf_kube::operator::engine::client::{KubeLeaseStore, KubeResourceApi};
use aiperf_kube::operator::engine::essence;
use aiperf_kube::operator::engine::events::EventSink;
use aiperf_kube::operator::engine::namespace_claim::NamespaceClaim;
use aiperf_kube::operator::engine::reconcile::{
    self, ReconcileSettings, ResourceMemory, process_resource_event,
};
use aiperf_kube::operator::engine::registry::{HandlerRegistry, ResourceSelector};
use aiperf_kube::operator::engine::runtime::Shutdown;
use aiperf_kube::operator::engine::timers::TimerHost;
use aiperf_kube::operator::engine::watch::{RawEvent, WatchEventType};
use aiperf_kube::operator::handlers::registration;
use serde_json::{Value, json};

use crate::operator_handlers_integration::{fake_kube::FakeKube, harness};

const NAMESPACE: &str = "bench";
const NAME: &str = "stale-api-url";
const STALE_API_URL: &str =
    "http://aiperf-operator.aiperf-system.svc:8080/api/v1/sweeps/bench/stale-api-url";

fn sweep_key() -> (String, String, String, String, String) {
    (
        cr::GROUP.to_owned(),
        cr::VERSION.to_owned(),
        cr::SWEEP_PLURAL.to_owned(),
        NAMESPACE.to_owned(),
        NAME.to_owned(),
    )
}

/// A non-terminal sweep whose engine diff-base already matches it, so the first
/// sighting is a resume (not a create, which would need the native validator).
fn handled_running_sweep(registry: &HandlerRegistry, settings: &ReconcileSettings) -> Value {
    let mut body = json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfSweep",
        "metadata": {
            "name": NAME,
            "namespace": NAMESPACE,
            "uid": "sweep-uid-stale-api-url",
            "generation": 1,
            "resourceVersion": "1",
            "finalizers": [finalizers::CR],
        },
        "spec": {"sweep": {"axes": []}, "benchmark": {}},
        "status": {"phase": "Running", "apiUrl": STALE_API_URL},
    });
    let extra_fields = registry.extra_fields(&ResourceSelector::aiperf_sweeps());
    let mut base = essence::build_essence(&body, &extra_fields, &settings.ignored_fields);
    essence::clear_progress_state(&mut base);
    let encoded = essence::encode_essence(&base);
    let keys = essence::make_storage_keys(essence::LAST_HANDLED_KEY, &body);
    body["metadata"]["annotations"] = json!({});
    for key in keys {
        body["metadata"]["annotations"][key] = Value::String(encoded.clone());
    }
    body
}

#[tokio::test(flavor = "current_thread")]
async fn a_stale_api_url_on_a_live_sweep_is_corrected_after_an_operator_restart() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let root = tempfile::tempdir().expect("results root");
        let ctx = harness::context(fake.client(), root.path());
        let claims = Rc::new(NamespaceClaim::new(
            String::new(),
            30,
            Rc::new(KubeLeaseStore::new(ctx.client().clone())),
            ctx.clock().clone(),
        ));
        // The ownership gate fails closed until its first cluster-wide list.
        claims.refresh_all().await;

        let mut registry = HandlerRegistry::new();
        registration::register_all(&mut registry, &ctx, &claims);
        let settings = ReconcileSettings::default();
        let body = handled_running_sweep(&registry, &settings);
        fake.insert(
            cr::GROUP,
            cr::VERSION,
            cr::SWEEP_PLURAL,
            NAMESPACE,
            NAME,
            body.clone(),
        );

        let sweeps = ResourceSelector::aiperf_sweeps();
        let api: Rc<dyn reconcile::ResourceApi> =
            Rc::new(KubeResourceApi::new(fake.client(), &sweeps));
        let mut memory = ResourceMemory::new(Value::Null, true, ctx.clock().now_ns());

        // Cycle 1: the initial listing after the restart (a resume cause).
        // Cycle 2: the next ordinary watch event for the unchanged object.
        let mut event = RawEvent {
            event_type: None,
            body,
        };
        for _ in 0..2 {
            process_resource_event(
                &registry,
                &settings,
                &sweeps,
                true,
                &api,
                &EventSink::detached(),
                ctx.clock(),
                &mut memory,
                event,
                &TimerHost {
                    status_subresource: true,
                },
                &Shutdown::default(),
            )
            .await
            .expect("a handler failure is not a framework error");
            harness::settle().await;
            event = RawEvent {
                event_type: Some(WatchEventType::Modified),
                body: fake.get(&sweep_key()).expect("the sweep is stored"),
            };
        }

        let stored = fake.get(&sweep_key()).expect("the sweep is stored");
        let expected = format!(
            "{}/api/v1/sweeps/{NAMESPACE}/{NAME}",
            ctx.config().service.base_url.trim_end_matches('/')
        );
        assert_ne!(expected, STALE_API_URL, "the fixture must start stale");
        assert_eq!(
            stored.pointer("/status/apiUrl"),
            Some(&json!(expected)),
            "a non-terminal sweep created under an older chart kept its stale \
             status.apiUrl through a resume and a watch event; the Python operator \
             re-stamped it on every rollup tick: {stored}"
        );
    })
    .await;
}
