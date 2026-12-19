// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The live informer matrix: `TopologyChange::Add` spawns a supervised
//! informer mid-run and `Remove` stops it — kopf's `spawn_missing_watchers`
//! / `terminate_redundancies` (`adjust_tasks`), driven by
//! the composition layer's observers. Starting from an EMPTY matrix also
//! pins kopf's idle-with-zero-watchers state (its watcher set starts
//! empty until the observers resolve it): the run must not end when no
//! informer holds an event sender.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use aiperf_kube::operator::engine::events::{self, PostingSettings};
use aiperf_kube::operator::engine::handler::handler_fn;
use aiperf_kube::operator::engine::reconcile::{ReconcileSettings, ResourceApi};
use aiperf_kube::operator::engine::registry::{Filters, HandlerRegistry, ResourceSelector};
use aiperf_kube::operator::engine::runtime::{OperatorEngine, ResourceBinding, TopologyChange};
use aiperf_kube::operator::engine::watch::{
    EventSource, InformerEvent, InformerEventKind, RawEvent, WatchEventType,
};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::operator_engine_integration::channel_source::ChannelEventSource;
use crate::operator_engine_integration::fake_apiserver::FakeApiserver;
use crate::operator_engine_integration::sim::{self, sim_clock};

const NS: &str = "bench-ns";

fn cr_body(name: &str) -> Value {
    json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {"name": name, "namespace": NS, "uid": format!("uid-{name}"), "resourceVersion": "1"},
        "spec": {"benchmark": {"endpoint": {"urls": ["http://x"]}}},
    })
}

#[test]
fn first_sightings_use_full_selectors_and_topology_removal_is_scope_local() {
    sim::run_local(async {
        let (_sim, clock) = sim_clock();
        let a = ResourceSelector::aiperf_jobs();
        let mut b = a.clone();
        b.group = "other.example.com".to_owned();
        let seen = Rc::new(RefCell::new(Vec::new()));
        let mut registry = HandlerRegistry::new();
        for resource in [&a, &b] {
            let recorded = seen.clone();
            let group = resource.group.clone();
            registry.on_event(
                resource.clone(),
                "raw",
                Filters::default(),
                handler_fn(move |args| {
                    recorded.borrow_mut().push((
                        group.clone(),
                        args.body["metadata"]["namespace"]
                            .as_str()
                            .unwrap()
                            .to_owned(),
                        args.event_type.as_deref().map(str::to_owned),
                    ));
                    Box::pin(async { Ok(None) })
                }),
            );
        }
        let fake = FakeApiserver::new("aiperfjobs");
        let poster = events::spawn_poster(fake.clone(), PostingSettings::default(), clock.clone());
        let mut engine = OperatorEngine::new(registry, ReconcileSettings::default(), clock, poster);
        for resource in [&a, &b] {
            engine.bind(ResourceBinding {
                selector: resource.clone(),
                api: fake.clone(),
                status_subresource: true,
            });
        }
        let engine = engine.shared();
        let (topology_tx, topology_rx) = mpsc::unbounded_channel();
        let running = engine.clone();
        let run = tokio::task::spawn_local(async move { running.run(vec![], topology_rx).await });
        let add = |resource: &ResourceSelector, ns: &str| {
            let (tx, rx) = mpsc::unbounded_channel();
            topology_tx
                .send(TopologyChange::Add {
                    key: (resource.clone(), Some(ns.to_owned())),
                    source: ChannelEventSource::new(rx),
                })
                .unwrap();
            tx
        };
        let send = |tx: &mpsc::UnboundedSender<InformerEvent>,
                    resource: &ResourceSelector,
                    ns: &str,
                    uid: &str,
                    rv: &str| {
            let mut body = cr_body("bench-1");
            body["metadata"]["namespace"] = json!(ns);
            body["metadata"]["uid"] = json!(uid);
            body["metadata"]["resourceVersion"] = json!(rv);
            tx.send(InformerEvent {
                resource: resource.clone(),
                scope: Some(ns.to_owned()),
                kind: InformerEventKind::Object(RawEvent {
                    event_type: Some(WatchEventType::Added),
                    body,
                }),
            })
            .unwrap();
        };
        let a_tx = add(&a, NS);
        let b_tx = add(&b, NS);
        let other_tx = add(&a, "other-ns");
        sim::settle().await;
        // Same plural/name/namespace, different group and UID: A/B/A must not
        // cause A's second Apply to be misclassified as a new incarnation.
        send(&a_tx, &a, NS, "uid-a", "1");
        sim::settle().await;
        send(&b_tx, &b, NS, "uid-b", "1");
        sim::settle().await;
        send(&a_tx, &a, NS, "uid-a", "2");
        sim::settle().await;
        send(&other_tx, &a, "other-ns", "uid-other", "1");
        sim::settle().await;
        assert_eq!(engine.seen_count(), 3);
        assert_eq!(seen.borrow()[2].2.as_deref(), Some("MODIFIED"));
        topology_tx
            .send(TopologyChange::Remove {
                key: (a.clone(), None),
            })
            .unwrap();
        sim::settle().await;
        assert_eq!(
            engine.worker_count(),
            3,
            "removing an unwatched key is a no-op"
        );
        assert_eq!(engine.seen_count(), 3);
        topology_tx
            .send(TopologyChange::Remove {
                key: (a.clone(), Some(NS.to_owned())),
            })
            .unwrap();
        sim::settle().await;
        assert_eq!(
            engine.seen_count(),
            2,
            "only the exact resource/scope is forgotten"
        );
        let a_tx = add(&a, NS);
        sim::settle().await;
        send(&a_tx, &a, NS, "uid-a", "3");
        sim::settle().await;
        send(&b_tx, &b, NS, "uid-b", "2");
        sim::settle().await;
        send(&other_tx, &a, "other-ns", "uid-other", "2");
        sim::settle().await;
        let types: Vec<_> = seen.borrow().iter().map(|entry| entry.2.clone()).collect();
        assert_eq!(
            types,
            [
                "ADDED", "ADDED", "MODIFIED", "ADDED", "ADDED", "MODIFIED", "MODIFIED"
            ]
            .map(|kind| Some(kind.to_owned()))
        );
        assert_eq!(engine.seen_count(), 3);
        engine.shutdown().trigger();
        run.await
            .expect("engine task joins")
            .expect("engine shuts down successfully");
    });
}

#[test]
fn topology_changes_add_and_remove_informers() {
    sim::run_local(async {
        let (_sim, clock) = sim_clock();
        let creates = Rc::new(Cell::new(0_u32));
        let mut registry = HandlerRegistry::new();
        registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn({
                let creates = creates.clone();
                move |_| {
                    let creates = creates.clone();
                    Box::pin(async move {
                        creates.set(creates.get() + 1);
                        Ok(None)
                    })
                }
            }),
        );
        let fake = FakeApiserver::new("aiperfjobs");
        let poster = events::spawn_poster(fake.clone(), PostingSettings::default(), clock.clone());
        let mut engine = OperatorEngine::new(
            registry,
            ReconcileSettings::default(),
            clock.clone(),
            poster,
        );
        let api: Rc<dyn ResourceApi> = fake.clone();
        engine.bind(ResourceBinding {
            selector: ResourceSelector::aiperf_jobs(),
            api,
            status_subresource: true,
        });
        let engine = engine.shared();
        let (topology_tx, topology_rx) = mpsc::unbounded_channel();
        let run = {
            let engine = engine.clone();
            // kopf idles with zero watchers until its observers resolve one:
            // the matrix starts EMPTY and the run must not end.
            tokio::task::spawn_local(async move {
                engine.run(vec![], topology_rx).await.expect("engine run");
            })
        };
        sim::settle().await;
        assert!(
            !run.is_finished(),
            "an empty matrix idles — kopf's zero-watcher state"
        );

        // Add: the informer starts dispatching its stream.
        let (events_tx, events_rx) = mpsc::unbounded_channel();
        let source: Rc<dyn EventSource> = ChannelEventSource::new(events_rx);
        topology_tx
            .send(TopologyChange::Add {
                key: (ResourceSelector::aiperf_jobs(), Some(NS.to_owned())),
                source,
            })
            .expect("topology channel");
        sim::settle().await;
        let send_event = |tx: &mpsc::UnboundedSender<InformerEvent>, name: &str| {
            tx.send(InformerEvent {
                resource: ResourceSelector::aiperf_jobs(),
                scope: Some(NS.to_owned()),
                kind: InformerEventKind::Object(RawEvent {
                    event_type: Some(WatchEventType::Added),
                    body: cr_body(name),
                }),
            })
            .expect("event channel");
        };
        send_event(&events_tx, "bench-1");
        sim::settle().await;
        assert_eq!(creates.get(), 1, "the added informer's events dispatch");

        // A duplicate Add is a no-op (kopf's `if dkey not in
        // ensemble.watcher_tasks`).
        let (_duplicate_tx, duplicate_rx) = mpsc::unbounded_channel();
        let duplicate: Rc<dyn EventSource> = ChannelEventSource::new(duplicate_rx);
        topology_tx
            .send(TopologyChange::Add {
                key: (ResourceSelector::aiperf_jobs(), Some(NS.to_owned())),
                source: duplicate,
            })
            .expect("topology channel");
        sim::settle().await;
        send_event(&events_tx, "bench-2");
        sim::settle().await;
        assert_eq!(creates.get(), 2, "the original informer still runs alone");

        // Remove: the informer stops; later events on its stream go
        // nowhere (the aborted task drops the stream's receiver, so the
        // send itself may fail — either way nothing dispatches).
        topology_tx
            .send(TopologyChange::Remove {
                key: (ResourceSelector::aiperf_jobs(), Some(NS.to_owned())),
            })
            .expect("topology channel");
        sim::settle().await;
        let event = InformerEvent {
            resource: ResourceSelector::aiperf_jobs(),
            scope: Some(NS.to_owned()),
            kind: InformerEventKind::Object(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: cr_body("bench-3"),
            }),
        };
        let _ = events_tx.send(event);
        sim::settle().await;
        assert_eq!(creates.get(), 2, "the removed informer is gone");

        engine.shutdown().trigger();
        run.await.expect("engine stops");
    });
}
