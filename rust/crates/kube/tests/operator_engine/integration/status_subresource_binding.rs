// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The engine's `status_subresource` binding flag.
//!
//! `ResourceBinding::status_subresource` declares whether the bound CRD has a
//! `status` subresource. When it is `false`, the apiserver persists `.status`
//! on the MAIN resource endpoint; the status subresource the engine would
//! otherwise address does not exist.
//!
//! A status write on a `false` binding must never be dropped silently. These
//! tests pin the routing: an unfenced status
//! overlay travels with the body merge, and a UID-fenced status write becomes
//! the guarded JSON patch on the main resource.

use std::rc::Rc;

use aiperf_kube::operator::engine::clock::EngineClock;
use aiperf_kube::operator::engine::events::EventSink;
use aiperf_kube::operator::engine::handler::{HandlerArgs, handler_fn};
use aiperf_kube::operator::engine::reconcile::{
    self, ReconcileSettings, ResourceMemory, process_resource_event,
};
use aiperf_kube::operator::engine::registry::{Filters, HandlerRegistry, ResourceSelector};
use aiperf_kube::operator::engine::runtime::Shutdown;
use aiperf_kube::operator::engine::timers::TimerHost;
use aiperf_kube::operator::engine::watch::{RawEvent, WatchEventType};
use serde_json::{Value, json};

use crate::operator_engine_integration::fake_apiserver::{FakeApiserver, PatchKind};
use crate::operator_engine_integration::sim;

const NS: &str = "bench-ns";
const NAME: &str = "bench-1";

fn cr_body() -> Value {
    json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {"name": NAME, "namespace": NS, "uid": "uid-1", "resourceVersion": "1"},
        "spec": {"benchmark": {"endpoint": {"urls": ["http://x"]}}},
    })
}

fn added(body: Value) -> RawEvent {
    RawEvent {
        event_type: Some(WatchEventType::Added),
        body,
    }
}

/// One cycle for a binding that declares NO status subresource.
async fn process_without_status_subresource(
    registry: &HandlerRegistry,
    fake: &Rc<FakeApiserver>,
    clock: &EngineClock,
    memory: &mut ResourceMemory,
    event: RawEvent,
) -> reconcile::ProcessOutcome {
    let api: Rc<dyn reconcile::ResourceApi> = fake.clone();
    process_resource_event(
        registry,
        &ReconcileSettings::default(),
        &ResourceSelector::aiperf_jobs(),
        // The CRD under test declares no status subresource.
        false,
        &api,
        &EventSink::detached(),
        clock,
        memory,
        event,
        &TimerHost {
            status_subresource: false,
        },
        &Shutdown::default(),
    )
    .await
    .expect("cycle")
}

#[test]
fn an_unfenced_status_write_lands_on_a_resource_without_a_status_subresource() {
    sim::run_local(async {
        let (_sim, clock) = sim::sim_clock();
        let fake = FakeApiserver::new("aiperfjobs");
        fake.add_cr(NS, NAME, cr_body());
        let mut registry = HandlerRegistry::new();
        registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(|args: HandlerArgs| {
                Box::pin(async move {
                    args.patch
                        .borrow_mut()
                        .set_status("phase", json!("Running"));
                    Ok(None)
                })
            }),
        );

        let mut memory = ResourceMemory::new(Value::Null, false, clock.now_ns());
        let outcome = process_without_status_subresource(
            &registry,
            &fake,
            &clock,
            &mut memory,
            added(cr_body()),
        )
        .await;
        assert!(
            outcome.patched_body.is_some(),
            "the status write must produce an applied patch"
        );
        assert_eq!(
            fake.get_cr(NS, NAME).expect("cr exists")["status"]["phase"],
            json!("Running"),
            "a status write must land on the main resource when the CRD has no \
             status subresource, not be silently dropped"
        );
        assert!(
            !fake.patch_kinds(NAME).contains(&PatchKind::JsonStatus),
            "no status-subresource write may be issued for a CRD that has none"
        );
    });
}

#[test]
fn a_uid_fenced_status_write_lands_on_a_resource_without_a_status_subresource() {
    sim::run_local(async {
        let (_sim, clock) = sim::sim_clock();
        let fake = FakeApiserver::new("aiperfjobs");
        fake.add_cr(NS, NAME, cr_body());
        let mut registry = HandlerRegistry::new();
        registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(|args: HandlerArgs| {
                Box::pin(async move {
                    let mut patch = args.patch.borrow_mut();
                    patch.set_status("phase", json!("Cancelled"));
                    patch.fence_on_uid("uid-1");
                    Ok(None)
                })
            }),
        );

        let mut memory = ResourceMemory::new(Value::Null, false, clock.now_ns());
        process_without_status_subresource(&registry, &fake, &clock, &mut memory, added(cr_body()))
            .await;
        assert_eq!(
            fake.get_cr(NS, NAME).expect("cr exists")["status"]["phase"],
            json!("Cancelled"),
            "a UID-fenced status write must become the guarded JSON patch on the \
             main resource when the CRD has no status subresource"
        );
        // The fence must survive the routing change: the main-resource JSON
        // patch carries the `test /metadata/uid` guard.
        let json_calls = fake.patch_calls_for(NAME, PatchKind::Json);
        assert!(
            json_calls.iter().any(|ops| {
                ops.as_array().is_some_and(|ops| {
                    ops.iter()
                        .any(|op| op["op"] == json!("test") && op["path"] == json!("/metadata/uid"))
                })
            }),
            "the fenced write keeps its UID guard: {json_calls:?}"
        );
        assert!(
            !fake.patch_kinds(NAME).contains(&PatchKind::JsonStatus),
            "no status-subresource JSON patch may be issued for a CRD that has none"
        );
    });
}

/// The `true` binding must keep its existing routing: the status overlay goes
/// to the status subresource and never into the main-resource merge.
#[test]
fn a_status_subresource_binding_still_routes_status_to_the_subresource() {
    sim::run_local(async {
        let (_sim, clock) = sim::sim_clock();
        let fake = FakeApiserver::new("aiperfjobs");
        fake.add_cr(NS, NAME, cr_body());
        let mut registry = HandlerRegistry::new();
        registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(|args: HandlerArgs| {
                Box::pin(async move {
                    args.patch
                        .borrow_mut()
                        .set_status("phase", json!("Running"));
                    Ok(None)
                })
            }),
        );

        let api: Rc<dyn reconcile::ResourceApi> = fake.clone();
        let mut memory = ResourceMemory::new(Value::Null, false, clock.now_ns());
        let _ = process_resource_event(
            &registry,
            &ReconcileSettings::default(),
            &ResourceSelector::aiperf_jobs(),
            true,
            &api,
            &EventSink::detached(),
            &clock,
            &mut memory,
            added(cr_body()),
            &TimerHost {
                status_subresource: true,
            },
            &Shutdown::default(),
        )
        .await
        .expect("cycle");
        // The body merge carries the diff-base annotation; the status overlay
        // goes to the subresource and never into that body merge.
        let kinds = fake.patch_kinds(NAME);
        assert!(
            kinds.contains(&PatchKind::JsonStatus),
            "a status-subresource binding routes the status overlay to the subresource: {kinds:?}"
        );
        for body in fake.patch_calls_for(NAME, PatchKind::Json) {
            assert!(
                !body.as_array().unwrap().iter().any(|op| op["path"]
                    .as_str()
                    .is_some_and(|path| path == "/status" || path.starts_with("/status/"))),
                "the main-resource merge must not carry the status overlay: {body}"
            );
        }
    });
}
