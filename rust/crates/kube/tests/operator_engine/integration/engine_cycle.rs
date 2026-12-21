// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end engine cycles: informer events dispatched to per-object
//! workers, timers driven by the simulated clock (initial delay, interval,
//! idle gating, deletion stop), and event posting through the poster.

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::time::Duration;

use aiperf_kube::operator::engine::events::{self, PostingSettings};
use aiperf_kube::operator::engine::handler::handler_fn;
use aiperf_kube::operator::engine::namespace_claim::{NamespaceClaim, NamespaceOwnershipStatus};
use aiperf_kube::operator::engine::reconcile::{ReconcileSettings, ResourceApi};
use aiperf_kube::operator::engine::registry::{
    Filters, HandlerRegistry, ResourceSelector, TimerTiming,
};
use aiperf_kube::operator::engine::runtime::{
    OperatorEngine, ResourceBinding, WORKER_QUEUE_CAPACITY,
};
use aiperf_kube::operator::engine::watch::{
    EventSource, InformerEvent, InformerEventKind, RawEvent, SourceEnd, WatchEventType,
};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::operator_engine_integration::channel_source::ChannelEventSource;
use crate::operator_engine_integration::fake_apiserver::{FakeApiserver, PatchKind};
use crate::operator_engine_integration::sim::{self, sim_clock};

#[allow(dead_code)]
#[path = "../../operator_handlers/support/fixture.rs"]
mod preflight_fixture;
#[allow(dead_code)]
#[path = "../../operator_handlers/support/mock_apiserver.rs"]
mod preflight_mock;

const NS: &str = "bench-ns";
const NAME: &str = "bench-1";

fn cr_body() -> Value {
    cr_body_named(NAME, "uid-1")
}

fn cr_body_named(name: &str, uid: &str) -> Value {
    json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {"name": name, "namespace": NS, "uid": uid, "resourceVersion": "1"},
        "spec": {"benchmark": {"endpoint": {"urls": ["http://x"]}}},
    })
}

/// A body whose stored essence equals its current essence. Timer birth tests
/// use this to prevent the first cycle's essential diff from moving the idle
/// epoch and concealing the memory's actual birth time.
fn cr_body_with_stable_essence(uid: &str) -> Value {
    let mut body = cr_body_named(NAME, uid);
    body["metadata"]["annotations"] = json!({
        "kopf.zalando.org/last-handled-configuration":
            "{\"spec\":{\"benchmark\":{\"endpoint\":{\"urls\":[\"http://x\"]}}}}\n"
    });
    body
}

fn informer_event(event: RawEvent) -> InformerEvent {
    InformerEvent {
        resource: ResourceSelector::aiperf_jobs(),
        scope: Some(NS.to_owned()),
        kind: InformerEventKind::Object(event),
    }
}

/// A listing boundary for the rig's single informer (`kube::runtime::watcher`'s
/// `Init` / `InitDone`).
fn listing_boundary(kind: InformerEventKind) -> InformerEvent {
    InformerEvent {
        resource: ResourceSelector::aiperf_jobs(),
        scope: Some(NS.to_owned()),
        kind,
    }
}

struct Rig {
    fake: Rc<FakeApiserver>,
    engine: Rc<OperatorEngine>,
    tx: mpsc::UnboundedSender<InformerEvent>,
    run: tokio::task::JoinHandle<()>,
}

fn start(
    registry: HandlerRegistry,
    clock: &aiperf_kube::operator::engine::clock::EngineClock,
) -> Rig {
    start_with_fake(registry, clock, FakeApiserver::new("aiperfjobs"))
}

fn start_with_fake(
    registry: HandlerRegistry,
    clock: &aiperf_kube::operator::engine::clock::EngineClock,
    fake: Rc<FakeApiserver>,
) -> Rig {
    fake.add_cr(NS, NAME, cr_body());
    start_bound(registry, clock, fake.clone(), fake)
}

fn start_bound(
    registry: HandlerRegistry,
    clock: &aiperf_kube::operator::engine::clock::EngineClock,
    fake: Rc<FakeApiserver>,
    api: Rc<dyn ResourceApi>,
) -> Rig {
    let poster = events::spawn_poster(fake.clone(), PostingSettings::default(), clock.clone());
    let mut engine = OperatorEngine::new(
        registry,
        ReconcileSettings::default(),
        clock.clone(),
        poster,
    );
    engine.bind(ResourceBinding {
        selector: ResourceSelector::aiperf_jobs(),
        api,
        status_subresource: true,
    });
    let engine = engine.shared();
    let (tx, rx) = mpsc::unbounded_channel();
    let source: Rc<dyn aiperf_kube::operator::engine::watch::EventSource> =
        ChannelEventSource::new(rx);
    // No topology observer in this rig: the matrix is the initial set.
    let (_topology_tx, topology_rx) = mpsc::unbounded_channel();
    let run = {
        let engine = engine.clone();
        tokio::task::spawn_local(async move {
            engine
                .run(
                    vec![(
                        (ResourceSelector::aiperf_jobs(), Some(NS.to_owned())),
                        source,
                    )],
                    topology_rx,
                )
                .await
                .expect("engine run");
        })
    };
    Rig {
        fake,
        engine,
        tx,
        run,
    }
}

#[test]
fn engine_dispatches_create_and_fires_the_timer_on_the_simulated_clock() {
    sim::run_local(async {
        let (sim, clock) = sim_clock();
        let creates = Rc::new(Cell::new(0_u32));
        let ticks = Rc::new(Cell::new(0_u32));
        let mut registry = HandlerRegistry::new();
        let creates_clone = creates.clone();
        registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(move |_| {
                let creates = creates_clone.clone();
                Box::pin(async move {
                    creates.set(creates.get() + 1);
                    Ok(None)
                })
            }),
        );
        let ticks_clone = ticks.clone();
        registry.on_timer(
            ResourceSelector::aiperf_jobs(),
            "heartbeat_watchdog",
            TimerTiming {
                interval: Some(Duration::from_secs(10)),
                initial_delay: Some(Duration::from_secs(5)),
                idle: None,
            },
            Filters::default(),
            handler_fn(move |_| {
                let ticks = ticks_clone.clone();
                Box::pin(async move {
                    ticks.set(ticks.get() + 1);
                    Ok(None)
                })
            }),
        );
        let rig = start(registry, &clock);

        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: cr_body(),
            }))
            .expect("send");
        sim::settle().await;
        assert_eq!(creates.get(), 1, "create handler ran exactly once");
        assert_eq!(ticks.get(), 0, "the timer respects its initial delay");
        assert!(
            rig.fake.get_cr(NS, NAME).is_none_or(|cr| cr["metadata"]
                .get("finalizers")
                .and_then(Value::as_array)
                .is_some_and(|f| f.contains(&json!("aiperf.nvidia.com/finalizer")))),
            "the finalizer was installed (the create patched the object)"
        );

        sim.advance_to(5_000_000_000);
        sim::settle().await;
        assert_eq!(ticks.get(), 1, "first tick after initial_delay");

        sim.advance_to(15_000_000_000);
        sim::settle().await;
        assert_eq!(ticks.get(), 2, "interval ticks follow");

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}

#[test]
fn an_idle_timer_waits_from_the_objects_memory_birth() {
    sim::run_local(async {
        let (sim, clock) = sim_clock();
        // Operator uptime is already beyond idle when this object appears.
        // kopf nevertheless waits one full idle period from the appearance.
        sim.advance_to(60_000_000_000);
        let ticks = Rc::new(Cell::new(0_u32));
        let mut registry = HandlerRegistry::new();
        let ticks_clone = ticks.clone();
        registry.on_timer(
            ResourceSelector::aiperf_jobs(),
            "idle_watchdog",
            TimerTiming {
                interval: Some(Duration::from_secs(30)),
                initial_delay: None,
                idle: Some(Duration::from_secs(5)),
            },
            Filters::default(),
            handler_fn(move |_| {
                let ticks = ticks_clone.clone();
                Box::pin(async move {
                    ticks.set(ticks.get() + 1);
                    Ok(None)
                })
            }),
        );
        let rig = start(registry, &clock);
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: cr_body_with_stable_essence("uid-1"),
            }))
            .expect("send");
        sim::settle().await;
        assert_eq!(
            ticks.get(),
            0,
            "operator uptime must not bypass the new object's idle gate"
        );

        sim.advance_to(64_999_999_999);
        sim::settle().await;
        assert_eq!(ticks.get(), 0, "the full idle period has not elapsed");
        sim.advance_to(65_000_000_000);
        sim::settle().await;
        assert_eq!(ticks.get(), 1, "the first tick fires after object-idle");

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}

#[test]
fn a_new_incarnation_restarts_its_idle_timer_from_its_own_memory_birth() {
    sim::run_local(async {
        let (sim, clock) = sim_clock();
        sim.advance_to(60_000_000_000);
        let ticks = Rc::new(RefCell::new(Vec::<String>::new()));
        let mut registry = HandlerRegistry::new();
        let ticks_handler = ticks.clone();
        registry.on_timer(
            ResourceSelector::aiperf_jobs(),
            "idle_watchdog",
            TimerTiming {
                interval: Some(Duration::from_secs(30)),
                initial_delay: None,
                idle: Some(Duration::from_secs(5)),
            },
            Filters::default(),
            handler_fn(move |args| {
                let ticks = ticks_handler.clone();
                Box::pin(async move {
                    ticks
                        .borrow_mut()
                        .push(args.uid().expect("timer object uid").to_owned());
                    Ok(None)
                })
            }),
        );
        let rig = start(registry, &clock);
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: cr_body_with_stable_essence("uid-1"),
            }))
            .expect("send first incarnation");
        sim::settle().await;
        sim.advance_to(65_000_000_000);
        sim::settle().await;
        assert_eq!(*ticks.borrow(), ["uid-1"], "the first incarnation ticked");

        // Replace the UID without a DELETED event: worker-retirement cleanup
        // cannot explain the restart. The stable essence also prevents the
        // replacement's ADDED diff from resetting the old idle epoch in place.
        sim.advance_to(70_000_000_000);
        let mut recreated = cr_body_with_stable_essence("uid-2");
        recreated["metadata"]["resourceVersion"] = json!("10");
        rig.fake.add_cr(NS, NAME, recreated.clone());
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: recreated,
            }))
            .expect("send new incarnation");
        sim::settle().await;
        assert_eq!(
            *ticks.borrow(),
            ["uid-1"],
            "the replacement waits for its own idle period"
        );

        sim.advance_to(74_999_999_999);
        sim::settle().await;
        assert_eq!(*ticks.borrow(), ["uid-1"], "the new idle period is intact");
        sim.advance_to(75_000_000_000);
        sim::settle().await;
        assert_eq!(
            *ticks.borrow(),
            ["uid-1", "uid-2"],
            "a fresh daemon ticks for the replacement at its own birth plus idle"
        );

        // The old incarnation's next interval would have been t=95. It must
        // stay stopped while the replacement follows its own t=105 interval.
        sim.advance_to(95_000_000_000);
        sim::settle().await;
        assert_eq!(
            *ticks.borrow(),
            ["uid-1", "uid-2"],
            "the replaced daemon did not survive memory cleanup"
        );
        sim.advance_to(105_000_000_000);
        sim::settle().await;
        assert_eq!(
            *ticks.borrow(),
            ["uid-1", "uid-2", "uid-2"],
            "the replacement daemon remains on its restarted schedule"
        );

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}

#[test]
fn engine_stops_the_timer_on_deletion() {
    sim::run_local(async {
        let (sim, clock) = sim_clock();
        let ticks = Rc::new(Cell::new(0_u32));
        let mut registry = HandlerRegistry::new();
        registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(|_| Box::pin(async { Ok(None) })),
        );
        registry.on_delete(
            ResourceSelector::aiperf_jobs(),
            "on_delete",
            false,
            Filters::default(),
            handler_fn(|_| Box::pin(async { Ok(None) })),
        );
        let ticks_clone = ticks.clone();
        registry.on_timer(
            ResourceSelector::aiperf_jobs(),
            "heartbeat_watchdog",
            TimerTiming {
                interval: Some(Duration::from_secs(10)),
                initial_delay: Some(Duration::from_secs(5)),
                idle: None,
            },
            Filters::default(),
            handler_fn(move |_| {
                let ticks = ticks_clone.clone();
                Box::pin(async move {
                    ticks.set(ticks.get() + 1);
                    Ok(None)
                })
            }),
        );
        let rig = start(registry, &clock);
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: cr_body(),
            }))
            .expect("send");
        sim::settle().await;
        sim.advance_to(5_000_000_000);
        sim::settle().await;
        assert_eq!(ticks.get(), 1);

        // The object starts deleting: the timer stops and the finalizer is
        // released once the delete handler has run. The apiserver sets the
        // deletionTimestamp on the stored object; the event mirrors it —
        // with the bumped resourceVersion, since the write is an apiserver
        // write (the worker drops events whose version is not newer than
        // the freshest body it processed).
        let mut body = rig.fake.get_cr(NS, NAME).expect("cr");
        body["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:01:00Z");
        let rv = body["metadata"]["resourceVersion"]
            .as_str()
            .and_then(|rv| rv.parse::<u64>().ok())
            .expect("numeric resourceVersion");
        body["metadata"]["resourceVersion"] = json!((rv + 1).to_string());
        rig.fake.add_cr(NS, NAME, body.clone());
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Modified),
                body,
            }))
            .expect("send");
        sim::settle().await;
        // In-cycle drain assertion: the stopped daemon wakes on its Notify
        // and drains within the stop cycle's own zero-time re-checks, so the
        // finalizer is already released HERE, with no time advanced past the
        // stop event. A regression that drops the drain loop in
        // `stop_timers` (deferring release to the CANCELLATION_POLLING
        // re-check) fails this assert. The 8s
        // advance below also covers the 1s polling path, so this check is what
        // pins the same-cycle drain here; the unit test
        // `stop_timers_drains_a_sleeping_daemon_within_the_same_cycle` pins it too.
        assert!(
            rig.fake
                .get_cr(NS, NAME)
                .is_none_or(|cr| cr["metadata"].get("finalizers").is_none()),
            "finalizer released within the stop cycle itself, before any \
             CANCELLATION_POLLING re-check could run (no time advanced)"
        );
        // Even a daemon caught mid-handler would only hold the finalizer for
        // one 1s CANCELLATION_POLLING re-check — a kopf-default 60s
        // re-check would still hold it here.
        sim.advance_to(8_000_000_000);
        sim::settle().await;
        sim::settle().await;
        assert_eq!(ticks.get(), 1, "no ticks after deletion began");
        assert!(
            rig.fake
                .get_cr(NS, NAME)
                .is_none_or(|cr| cr["metadata"].get("finalizers").is_none()),
            "finalizer released after delete handling (and the object finalized away)"
        );

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}

#[test]
fn ownership_loss_stops_timer_status_writes_on_the_next_watch_event() {
    sim::run_local(async {
        let (sim, clock) = sim_clock();
        let leases = FakeApiserver::new("aiperfjobs");
        leases.namespaces.borrow_mut().push(NS.to_owned());
        let claims = Rc::new(NamespaceClaim::new(
            "our-operator".to_owned(),
            300,
            leases.clone(),
            clock.clone(),
        ));
        claims.acquire(NS).await.expect("claim namespace");
        assert!(claims.owns(NS));
        let ticks = Rc::new(Cell::new(0));
        let calls = ticks.clone();
        let mut registry = HandlerRegistry::new();
        registry.on_timer(
            ResourceSelector::aiperf_jobs(),
            "owned_monitor",
            TimerTiming {
                initial_delay: Some(Duration::from_secs(5)),
                interval: Some(Duration::from_secs(10)),
                idle: None,
            },
            Filters {
                when: Some(claims.owns_namespace_filter()),
                ..Filters::default()
            },
            handler_fn(move |args| {
                let calls = calls.clone();
                Box::pin(async move {
                    calls.set(calls.get() + 1);
                    args.patch
                        .borrow_mut()
                        .set_status("ticks", json!(calls.get()));
                    Ok(None)
                })
            }),
        );
        let rig = start(registry, &clock);
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: cr_body(),
            }))
            .expect("send");
        sim::settle().await;
        sim.advance_to(5_000_000_000);
        sim::settle().await;
        assert_eq!(ticks.get(), 1);
        assert_eq!(
            rig.fake.get_cr(NS, NAME).expect("cr")["status"]["ticks"],
            json!(1)
        );

        leases.leases.borrow_mut().get_mut(NS).expect("lease")["spec"]["holderIdentity"] =
            json!("rival-operator");
        claims.renew().await;
        assert!(!claims.owns(NS), "rival claim revokes namespace ownership");
        let mut body = rig.fake.get_cr(NS, NAME).expect("cr");
        let rv = body["metadata"]["resourceVersion"]
            .as_str()
            .expect("rv")
            .parse::<u64>()
            .expect("numeric rv");
        body["metadata"]["resourceVersion"] = json!((rv + 1).to_string());
        rig.fake.add_cr(NS, NAME, body.clone());
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Modified),
                body,
            }))
            .expect("send");
        sim::settle().await;
        sim::settle().await;
        let patches_after_release = rig.fake.patch_calls.borrow().len();
        sim.advance_to(75_000_000_000);
        sim::settle().await;
        sim::settle().await;
        assert_eq!(ticks.get(), 1, "no timer invocation after ownership loss");
        assert_eq!(
            rig.fake.patch_calls.borrow().len(),
            patches_after_release,
            "no later merge-patch into the released namespace"
        );
        assert_eq!(
            rig.fake.get_cr(NS, NAME).expect("cr")["status"]["ticks"],
            json!(1)
        );
        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}

/// A registry wired like the operator's: the create handler is gated on the
/// namespace claim, which is also the authority and authority-retry gate.
fn claim_gated_create_registry(
    claims: &Rc<NamespaceClaim>,
    creates: &Rc<Cell<u32>>,
) -> HandlerRegistry {
    let owns = claims.owns_namespace_filter();
    let mut registry = HandlerRegistry::new();
    registry.set_authority(owns.clone(), claims.namespace_authority_retry());
    let creates = creates.clone();
    registry.on_create(
        ResourceSelector::aiperf_jobs(),
        "on_create",
        Filters {
            when: Some(owns),
            ..Filters::default()
        },
        handler_fn(move |_| {
            let creates = creates.clone();
            Box::pin(async move {
                creates.set(creates.get() + 1);
                Ok(None)
            })
        }),
    );
    registry
}

fn lease_claims(
    identity: &str,
    clock: &aiperf_kube::operator::engine::clock::EngineClock,
) -> (Rc<FakeApiserver>, Rc<NamespaceClaim>) {
    let leases = FakeApiserver::new("aiperfjobs");
    leases.namespaces.borrow_mut().push(NS.to_owned());
    let claims = Rc::new(NamespaceClaim::new(
        identity.to_owned(),
        300,
        leases.clone(),
        clock.clone(),
    ));
    (leases, claims)
}

#[test]
fn a_global_operator_runs_the_first_create_in_an_uncached_unleased_namespace() {
    sim::run_local(async {
        let (sim, clock) = sim_clock();
        let (leases, claims) = lease_claims("", &clock);
        // An uncontended successful inventory supplies the global fallback,
        // even before the background point read resolves this absent key.
        claims.refresh_all().await;
        let (read_open, read_gate) = tokio::sync::oneshot::channel();
        *leases.lease_read_gate.borrow_mut() = Some(read_gate);
        let creates = Rc::new(Cell::new(0_u32));
        let rig = start(claim_gated_create_registry(&claims, &creates), &clock);
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: cr_body(),
            }))
            .expect("send");
        sim::settle().await;
        assert_eq!(
            creates.get(),
            1,
            "a listed cache miss does not lose the first create"
        );
        assert!(
            leases.lease_read_gate.borrow().is_none(),
            "the point read is pending"
        );
        read_open
            .send(())
            .expect("release the absent Lease response");
        sim::settle().await;
        assert!(claims.owns(NS));
        assert!(
            leases.leases.borrow().is_empty() && leases.patch_calls.borrow().is_empty(),
            "the global operator writes no Lease"
        );

        // Once handled, later retries do not re-run the create.
        sim.advance_to(10_000_000_000);
        sim::settle().await;
        assert_eq!(creates.get(), 1, "the create ran exactly once");
        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}

#[test]
fn a_scoped_operator_without_the_lease_never_runs_the_create() {
    sim::run_local(async {
        for rival in [Some("rival-operator"), None] {
            let (sim, clock) = sim_clock();
            let (leases, claims) = lease_claims("op-1", &clock);
            if let Some(rival) = rival {
                // Live at the sim epoch (2026-10-26T00:00:00Z).
                leases.leases.borrow_mut().insert(
                    NS.to_owned(),
                    json!({
                        "metadata": {"name": "aiperf-operator", "namespace": NS,
                                     "resourceVersion": "7"},
                        "spec": {
                            "holderIdentity": rival,
                            "leaseDurationSeconds": 300,
                            "acquireTime": "2026-10-26T00:00:00.000000Z",
                            "renewTime": "2026-10-26T00:00:00.000000Z",
                            "leaseTransitions": 0,
                        },
                    }),
                );
            }
            let creates = Rc::new(Cell::new(0_u32));
            let rig = start(claim_gated_create_registry(&claims, &creates), &clock);
            rig.tx
                .send(informer_event(RawEvent {
                    event_type: Some(WatchEventType::Added),
                    body: cr_body(),
                }))
                .expect("send");
            sim::settle().await;
            for second in 1..=5_i64 {
                sim.advance_to(second * 1_000_000_000);
                sim::settle().await;
                sim::settle().await;
            }
            assert!(
                !claims.owns(NS),
                "{rival:?}: the scoped operator holds no Lease"
            );
            assert_eq!(creates.get(), 0, "{rival:?}: no create without the Lease");
            assert!(
                rig.fake.patch_calls.borrow().is_empty(),
                "{rival:?}: no write into an unclaimed namespace"
            );
            assert!(
                leases.patch_calls.borrow().is_empty(),
                "{rival:?}: resolving ownership writes no Lease"
            );
            rig.engine.shutdown().trigger();
            rig.run.await.expect("engine stops");
        }
    });
}

#[test]
fn events_post_with_the_kopf_body_shape() {
    sim::run_local(async {
        let (_sim, clock) = sim_clock();
        let mut registry = HandlerRegistry::new();
        registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(|args| {
                Box::pin(async move {
                    args.events.post(
                        &args.body,
                        aiperf_kube::operator::engine::events::EventType::Normal,
                        "Created",
                        "Created benchmark job bench-1 with 2 workers",
                    );
                    Ok(None)
                })
            }),
        );
        let rig = start(registry, &clock);
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: cr_body(),
            }))
            .expect("send");
        sim::settle().await;
        let posted = rig.fake.posted_events.borrow().clone();
        assert_eq!(posted.len(), 1, "one event posted");
        let (namespace, body) = &posted[0];
        assert_eq!(namespace, NS);
        assert_eq!(body["reason"], json!("Created"));
        assert_eq!(body["type"], json!("Normal"));
        assert_eq!(body["reportingComponent"], json!("kopf"));
        assert_eq!(body["metadata"]["generateName"], json!("kopf-event-"));
        assert_eq!(body["involvedObject"]["uid"], json!("uid-1"));

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}

#[test]
fn framework_errors_suppress_the_cycle_until_the_throttle_window_elapses() {
    // kopf's throttler suppresses the cycle while the window is active:
    // events wake the sleep but `should_run=False` skips the processing, and
    // the Fibonacci position advances only per activated throttle — not per
    // event. The engine's scheduled wake re-runs the cycle when the window
    // ends even if no event ever arrives: a deliberate improvement over kopf,
    // whose post-error sleep only wakes early on stream pressure, so a
    // permanently quiet object self-heals here and not there.
    sim::run_local(async {
        let (sim, clock) = sim_clock();
        let calls = Rc::new(Cell::new(0_u32));
        let seen_rvs = Rc::new(RefCell::new(Vec::<String>::new()));
        let mut registry = HandlerRegistry::new();
        let calls_clone = calls.clone();
        let rvs_clone = seen_rvs.clone();
        registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(move |args| {
                let calls = calls_clone.clone();
                let rvs = rvs_clone.clone();
                Box::pin(async move {
                    calls.set(calls.get() + 1);
                    rvs.borrow_mut().push(
                        args.body["metadata"]["resourceVersion"]
                            .as_str()
                            .unwrap_or("?")
                            .to_owned(),
                    );
                    Ok(None)
                })
            }),
        );
        let rig = start(registry, &clock);
        // The create cycle's guarded checkpoint (progress store + diff-base) is
        // rejected: a framework error, throttled at the first
        // error_delays step (1s). The 400 is permanent — kopf's per-request
        // retry loop covers only connection errors,
        // timeouts, 403, 429, and 5xx — so the write fails on the first
        // attempt and the throttle owns the failure. (A transient code would
        // now be absorbed in place; see the test below.)
        rig.fake.cr_patch_failures.borrow_mut().push_back(400);
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: cr_body(),
            }))
            .expect("send");
        sim::settle().await;
        assert_eq!(calls.get(), 1, "the handler ran before the patch failed");
        let writes_before_throttle = rig.fake.patch_calls.borrow().len();
        assert_eq!(writes_before_throttle, 1);

        // Events arriving inside the window are consumed without re-running
        // the failing cycle (kopf's should_run=False).
        for rv in 2..=4_u32 {
            let mut body = cr_body();
            body["metadata"]["resourceVersion"] = json!(rv.to_string());
            rig.fake.add_cr(NS, NAME, body.clone());
            rig.tx
                .send(informer_event(RawEvent {
                    event_type: Some(WatchEventType::Modified),
                    body,
                }))
                .expect("send");
            sim::settle().await;
        }
        assert_eq!(
            calls.get(),
            1,
            "events inside the throttle window must not re-run the cycle"
        );

        sim.advance_to(999_999_999);
        sim::settle().await;
        assert_eq!(
            rig.fake.patch_calls.borrow().len(),
            writes_before_throttle,
            "neither events nor time inside the window may retry publication"
        );

        // The wake replays the retained checkpoint on the freshest body,
        // rather than repeating the handler's already-completed effects.
        sim.advance_to(1_000_000_000);
        sim::settle().await;
        assert_eq!(
            calls.get(),
            1,
            "publication replay must not repeat the handler"
        );
        assert_eq!(*seen_rvs.borrow(), vec!["1".to_owned()]);
        let patches = rig.fake.patch_calls_for(NAME, PatchKind::Json);
        assert_eq!(patches.len(), 2, "the scheduled wake retried publication");
        assert!(
            patches[1].as_array().unwrap().contains(&json!({
                "op": "test", "path": "/metadata/resourceVersion", "value": "4"
            })),
            "replay is fenced by the freshest suppressed event"
        );
        let stored = rig.fake.get_cr(NS, NAME).unwrap();
        assert_eq!(stored["metadata"]["resourceVersion"], json!("5"));
        assert!(
            stored["metadata"]["annotations"]
                .get("kopf.zalando.org/last-handled-configuration")
                .is_some(),
            "the checkpoint completed after the throttle elapsed"
        );

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}

fn finalizer_present(fake: &Rc<FakeApiserver>) -> bool {
    fake.get_cr(NS, NAME).is_some_and(|cr| {
        cr["metadata"]
            .get("finalizers")
            .and_then(Value::as_array)
            .is_some_and(|finalizers| finalizers.contains(&json!("aiperf.nvidia.com/finalizer")))
    })
}

fn claim_lease_body(holder: &str) -> Value {
    json!({
        "metadata": {"name": "aiperf-operator", "namespace": NS, "resourceVersion": "7"},
        "spec": {
            "holderIdentity": holder,
            "leaseDurationSeconds": 300,
            "acquireTime": "2026-10-26T00:00:00.000000Z",
            "renewTime": "2026-10-26T00:00:00.000000Z",
            "leaseTransitions": 0,
        }
    })
}

async fn defer_claim_authority(
    claim: &Rc<NamespaceClaim>,
    fake: &Rc<FakeApiserver>,
    retained_live: bool,
) {
    // Restore a listed cache with no per-namespace entry so this authority
    // check starts a fresh point read for both the create and deletion passes.
    fake.lease_list_failures.borrow_mut().push_back(500);
    claim.refresh_all().await;
    claim.refresh_all().await;
    let (point_open, point_gate) = tokio::sync::oneshot::channel();
    let (list_open, list_gate) = tokio::sync::oneshot::channel();
    *fake.lease_read_gate.borrow_mut() = Some(point_gate);
    *fake.lease_list_gate.borrow_mut() = Some(list_gate);
    if retained_live {
        fake.leases
            .borrow_mut()
            .insert(NS.to_owned(), claim_lease_body("op-2"));
    }
    assert!(
        claim.owns(NS),
        "the uncontended cache initially authorizes the free namespace"
    );
    sim::settle().await;
    assert!(fake.lease_read_gate.borrow().is_none());
    if retained_live {
        fake.leases.borrow_mut().remove(NS);
    }

    let listing = tokio::task::spawn_local({
        let claim = claim.clone();
        async move { claim.refresh_all().await }
    });
    sim::settle().await;
    assert!(fake.lease_list_gate.borrow().is_none());
    list_open.send(()).expect("LIST is pending");
    listing.await.expect("LIST completes");
    point_open.send(()).expect("GET is pending");
    sim::settle().await;
    assert_eq!(
        claim.ownership_status(NS),
        if retained_live {
            NamespaceOwnershipStatus::NotOwned
        } else {
            NamespaceOwnershipStatus::Unresolved
        }
    );
}

fn authority_recovery_requeues_a_quiet_object(retained_live: bool) {
    sim::run_local(async move {
        let (sim, clock) = sim_clock();
        let fake = FakeApiserver::new("aiperfjobs");
        fake.namespaces.borrow_mut().push(NS.to_owned());
        let claim = Rc::new(NamespaceClaim::new(
            String::new(),
            300,
            fake.clone(),
            clock.clone(),
        ));
        claim.refresh_all().await;
        defer_claim_authority(&claim, &fake, retained_live).await;

        let creates = Rc::new(Cell::new(0_u32));
        let deletes = Rc::new(Cell::new(0_u32));
        let owns = claim.owns_namespace_filter();
        let mut registry = HandlerRegistry::new();
        registry.set_authority(owns.clone(), claim.namespace_authority_retry());
        let creates_clone = creates.clone();
        registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters {
                when: Some(owns.clone()),
                ..Filters::default()
            },
            handler_fn(move |_| {
                let creates = creates_clone.clone();
                Box::pin(async move {
                    creates.set(creates.get() + 1);
                    Ok(None)
                })
            }),
        );
        let deletes_clone = deletes.clone();
        registry.on_delete(
            ResourceSelector::aiperf_jobs(),
            "on_delete",
            false,
            Filters {
                when: Some(owns),
                ..Filters::default()
            },
            handler_fn(move |_| {
                let deletes = deletes_clone.clone();
                Box::pin(async move {
                    deletes.set(deletes.get() + 1);
                    Ok(None)
                })
            }),
        );
        let rig = start_with_fake(registry, &clock, fake.clone());

        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: cr_body(),
            }))
            .expect("send quiet create exactly once");
        sim::settle().await;
        assert_eq!(creates.get(), 0, "the deferral filters create");
        assert!(!finalizer_present(&fake));

        claim.refresh_all().await;
        assert!(claim.owns(NS), "an uncontended LIST restores authority");
        sim::settle().await;
        assert_eq!(creates.get(), 0, "map-only recovery emits no object event");
        sim.advance_to(100_000_000_000);
        sim::settle().await;
        assert_eq!(creates.get(), 1, "the authority wake processes create");
        assert!(finalizer_present(&fake));

        defer_claim_authority(&claim, &fake, retained_live).await;
        let mut deleting = rig.fake.get_cr(NS, NAME).expect("created CR");
        deleting["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:00:00Z");
        deleting["metadata"]["resourceVersion"] = json!("100");
        fake.add_cr(NS, NAME, deleting.clone());
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Modified),
                body: deleting,
            }))
            .expect("send quiet deletion exactly once");
        sim::settle().await;
        assert_eq!(deletes.get(), 0, "the deferral filters deletion");
        assert!(
            finalizer_present(&fake),
            "the finalizer remains while authority is unavailable"
        );

        claim.refresh_all().await;
        assert!(claim.owns(NS));
        sim.advance_to(200_000_000_000);
        sim::settle().await;
        assert_eq!(deletes.get(), 1, "the authority wake processes deletion");
        assert!(
            fake.get_cr(NS, NAME).is_none(),
            "the fake apiserver finalizes the deleting CR after the recovered handler releases its finalizer"
        );

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
        claim.stop().await;
    });
}

#[test]
fn unresolved_namespace_authority_requeues_quiet_create_and_delete_after_recovery() {
    authority_recovery_requeues_a_quiet_object(false);
}

#[test]
fn globally_deferred_namespace_requeues_quiet_create_and_delete_after_rival_recovery() {
    authority_recovery_requeues_a_quiet_object(true);
}

#[test]
fn a_multi_handler_authority_loss_recovers_on_a_positive_wake_without_a_new_event() {
    sim::run_local(async {
        let (sim, clock) = sim_clock();
        let fake = FakeApiserver::new("aiperfjobs");
        fake.namespaces.borrow_mut().push(NS.to_owned());
        let claim = Rc::new(NamespaceClaim::new(
            String::new(),
            300,
            fake.clone(),
            clock.clone(),
        ));
        claim.refresh_all().await;
        defer_claim_authority(&claim, &fake, false).await;

        let first_calls = Rc::new(Cell::new(0_u32));
        let second_calls = Rc::new(Cell::new(0_u32));
        let lose_once = Rc::new(Cell::new(true));
        let owns = claim.owns_namespace_filter();
        let mut registry = HandlerRegistry::new();
        registry.set_authority(owns.clone(), claim.namespace_authority_retry());
        let first_clone = first_calls.clone();
        registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "first",
            Filters {
                when: Some(owns.clone()),
                ..Filters::default()
            },
            handler_fn({
                let claim = claim.clone();
                let fake = fake.clone();
                let lose_once = lose_once.clone();
                move |_| {
                    let claim = claim.clone();
                    let fake = fake.clone();
                    let lose_once = lose_once.clone();
                    let first_calls = first_clone.clone();
                    Box::pin(async move {
                        first_calls.set(first_calls.get() + 1);
                        if lose_once.replace(false) {
                            fake.leases
                                .borrow_mut()
                                .insert(NS.to_owned(), claim_lease_body("op-2"));
                            claim.refresh_all().await;
                        }
                        Ok(None)
                    })
                }
            }),
        );
        let second_clone = second_calls.clone();
        registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "second",
            Filters {
                when: Some(owns),
                ..Filters::default()
            },
            handler_fn(move |_| {
                let second_calls = second_clone.clone();
                Box::pin(async move {
                    second_calls.set(second_calls.get() + 1);
                    Ok(None)
                })
            }),
        );
        let rig = start_with_fake(registry, &clock, fake.clone());
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: cr_body(),
            }))
            .expect("the only object event");
        sim::settle().await;
        assert_eq!(first_calls.get(), 0);
        assert_eq!(second_calls.get(), 0);

        claim.refresh_all().await;
        sim.advance_to(100_000_000_000);
        sim::settle().await;
        assert_eq!(first_calls.get(), 1, "the first handler began");
        assert_eq!(second_calls.get(), 0, "the second handler is still owed");
        assert!(!claim.owns(NS), "the first handler revoked authority");

        fake.leases.borrow_mut().remove(NS);
        claim.refresh_all().await;
        assert!(claim.owns(NS));
        sim.advance_to(200_000_000_000);
        sim::settle().await;
        assert_eq!(first_calls.get(), 2, "the first handler recovered");
        assert_eq!(
            second_calls.get(),
            1,
            "the positive authority wake preserves the zero-delay continuation"
        );

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
        claim.stop().await;
    });
}

#[test]
fn a_transient_diffbase_failure_recovers_through_the_throttle_wake_and_spawns_timers() {
    // The `?` on `fetch_essence` precedes the timers section, so a cycle
    // whose stored diff-base annotation is not valid JSON spawns no timers.
    // This is the engine-level proof that the failure is per-body, not
    // per-object: the throttle suppresses the failing cycle, the scheduled
    // wake re-runs it on the freshest body when the window ends (no further
    // event needed — the self-heal kopf does not have), and the recovered
    // cycle spawns and runs the timer. The reconcile-level companion
    // (`a_failed_diffbase_fetch_does_not_permanently_disable_timers`) pins
    // the same recovery driven by a direct follow-up event instead of the
    // wake.
    sim::run_local(async {
        let (sim, clock) = sim_clock();
        let ticks = Rc::new(Cell::new(0_u32));
        let mut registry = HandlerRegistry::new();
        registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(|_| Box::pin(async { Ok(None) })),
        );
        let ticks_clone = ticks.clone();
        registry.on_timer(
            ResourceSelector::aiperf_jobs(),
            "watchdog",
            TimerTiming {
                interval: Some(Duration::from_secs(10)),
                initial_delay: None,
                idle: None,
            },
            Filters::default(),
            handler_fn(move |_| {
                let ticks = ticks_clone.clone();
                Box::pin(async move {
                    ticks.set(ticks.get() + 1);
                    Ok(None)
                })
            }),
        );
        let rig = start(registry, &clock);

        // Cycle 1: the stored diff-base annotation is not valid JSON — a
        // framework error at `fetch_essence`, before the timers section; the
        // throttle window opens at the first error_delays step (1s).
        let mut bad = cr_body();
        bad["metadata"]["annotations"] = json!({
            "kopf.zalando.org/last-handled-configuration": "not json",
        });
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: bad,
            }))
            .expect("send");
        sim::settle().await;
        assert_eq!(ticks.get(), 0, "the failed cycle spawned no timers");

        // The repaired body arrives inside the window: consumed (tracked as
        // the freshest body) without re-running the failing cycle.
        let mut good = cr_body();
        good["metadata"]["resourceVersion"] = json!("2");
        good["metadata"]["annotations"] = json!({
            "kopf.zalando.org/last-handled-configuration": "{\"spec\":{\"benchmark\":{\"endpoint\":{\"urls\":[\"http://x\"]}}}}\n",
        });
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Modified),
                body: good,
            }))
            .expect("send");
        sim::settle().await;
        assert_eq!(
            ticks.get(),
            0,
            "the throttle window suppresses the mid-window event"
        );

        // When the window ends, the scheduled wake re-runs the cycle on the
        // repaired body: the timer spawns and ticks with no further event.
        sim.advance_to(1_000_000_000);
        sim::settle().await;
        assert_eq!(
            ticks.get(),
            1,
            "the throttle wake ran the recovered cycle and its timer"
        );

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}

#[test]
fn a_transient_patch_rejection_is_absorbed_in_place_without_throttling_the_cycle() {
    // kopf's per-request retry loop (`networking.error_backoffs`)
    // absorbs a transient apiserver rejection INSIDE the write: a 403 — e.g.
    // RBAC still propagating during an upgrade — sleeps the first backoff
    // (1 s) and re-issues the same merge patch. The handler does NOT re-run
    // and the object's error throttle never engages, so the next event's
    // cycle runs as soon as it arrives.
    sim::run_local(async {
        let (sim, clock) = sim_clock();
        let reasons = Rc::new(RefCell::new(Vec::<&'static str>::new()));
        let mut registry = HandlerRegistry::new();
        let reasons_create = reasons.clone();
        registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(move |_| {
                let reasons = reasons_create.clone();
                Box::pin(async move {
                    reasons.borrow_mut().push("create");
                    Ok(None)
                })
            }),
        );
        let reasons_update = reasons.clone();
        registry.on_update(
            ResourceSelector::aiperf_jobs(),
            "on_update",
            None,
            Filters::default(),
            handler_fn(move |_| {
                let reasons = reasons_update.clone();
                Box::pin(async move {
                    reasons.borrow_mut().push("update");
                    Ok(None)
                })
            }),
        );
        let rig = start(registry, &clock);
        // One transient 403 on the create cycle's merge patch.
        rig.fake.cr_patch_failures.borrow_mut().push_back(403);
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: cr_body(),
            }))
            .expect("send");
        sim::settle().await;
        assert_eq!(*reasons.borrow(), ["create"], "the handler ran once");
        assert_eq!(
            rig.fake.patch_calls_for(NAME, PatchKind::Json).len(),
            1,
            "the first merge attempt failed and the retry is sleeping"
        );

        // The first error_backoffs delay is 1 s: no retry before it elapses.
        sim.advance_to(999_999_999);
        sim::settle().await;
        assert_eq!(rig.fake.patch_calls_for(NAME, PatchKind::Json).len(), 1);

        // At t=1s the same merge patch is re-issued and lands: the cycle
        // completes WITHOUT re-running the handler (the retry was inside the
        // request, not the cycle). The handler returned no result, so the
        // patch is body-only; its application shows in the stored diff-base.
        sim.advance_to(1_000_000_000);
        sim::settle().await;
        assert_eq!(rig.fake.patch_calls_for(NAME, PatchKind::Json).len(), 2);
        let stored = rig.fake.get_cr(NS, NAME).expect("the CR exists");
        assert!(
            stored["metadata"]["annotations"]
                .get("kopf.zalando.org/last-handled-configuration")
                .is_some(),
            "the retried merge patch applied the diff-base"
        );
        assert_eq!(
            *reasons.borrow(),
            ["create"],
            "the handler did not re-run for the absorbed failure"
        );

        // No throttle window ever engaged: the next event's cycle runs
        // immediately, against the stored diff-base (an update, not a second
        // create). The event body is the stored CR — it carries the
        // finalizer and diff-base annotations the retried patch applied.
        let mut body = rig.fake.get_cr(NS, NAME).expect("the CR exists");
        body["metadata"]["resourceVersion"] = json!("10");
        body["spec"]["benchmark"]["endpoint"]["urls"] = json!(["http://y"]);
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Modified),
                body,
            }))
            .expect("send");
        sim::settle().await;
        assert_eq!(
            *reasons.borrow(),
            ["create", "update"],
            "the update cycle ran at once — no throttle suppression"
        );

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}

#[test]
fn a_deleted_object_forgets_its_worker() {
    sim::run_local(async {
        let (_sim, clock) = sim_clock();
        let mut registry = HandlerRegistry::new();
        registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(|_| Box::pin(async { Ok(None) })),
        );
        let rig = start(registry, &clock);
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: cr_body(),
            }))
            .expect("send");
        sim::settle().await;
        assert_eq!(rig.engine.worker_count(), 1);

        let mut body = rig.fake.get_cr(NS, NAME).expect("cr");
        body["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:02:00Z");
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Deleted),
                body,
            }))
            .expect("send");
        sim::settle().await;
        assert_eq!(rig.engine.worker_count(), 0, "the worker is forgotten");

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}

/// A burst deeper than the worker inbox's capacity is neither dropped nor
/// reordered: the bounded inbox backpressures the dispatcher (and, through
/// the shared channel, the informer) while the worker is busy, and every
/// queued event still runs its cycle in stream order once the worker
/// drains. kopf's backlogs are unbounded asyncio queues; the bound is this
/// engine's native overload policy, and pacing — never loss — is its only
/// effect.
#[test]
fn a_burst_beyond_the_inbox_capacity_is_delivered_in_full_and_in_order() {
    sim::run_local(async {
        let (_sim, clock) = sim_clock();
        let seen = Rc::new(RefCell::new(Vec::new()));
        let entered = Rc::new(Cell::new(false));
        let gate = Rc::new(tokio::sync::Notify::new());
        let mut registry = HandlerRegistry::new();
        let seen_clone = seen.clone();
        let entered_clone = entered.clone();
        let gate_clone = gate.clone();
        let first = Rc::new(Cell::new(true));
        registry.on_event(
            ResourceSelector::aiperf_jobs(),
            "recorder",
            Filters::default(),
            handler_fn(move |args| {
                let seen = seen_clone.clone();
                let entered = entered_clone.clone();
                let gate = gate_clone.clone();
                let first = first.clone();
                Box::pin(async move {
                    // Park the first cycle so the burst backs up behind it.
                    if first.replace(false) {
                        entered.set(true);
                        gate.notified().await;
                    }
                    let rv = args.body["metadata"]["resourceVersion"]
                        .as_str()
                        .expect("resourceVersion")
                        .to_owned();
                    seen.borrow_mut().push(rv);
                    Ok(None)
                })
            }),
        );
        let rig = start(registry, &clock);
        let burst = WORKER_QUEUE_CAPACITY as u64 + 44;
        // Stream rvs live far above the fake apiserver's own counter (its
        // stored CR starts at "1" and bumps once per applied patch), so the
        // per-cycle patch re-entries the worker queues — small fake rvs —
        // are always stale against the freshest streamed body and drop, and
        // the recorder sees exactly the streamed rvs.
        for rv in 1001..=1000 + burst {
            let mut body = cr_body();
            body["metadata"]["resourceVersion"] = json!(rv.to_string());
            rig.tx
                .send(informer_event(RawEvent {
                    event_type: Some(WatchEventType::Added),
                    body,
                }))
                .expect("send");
        }
        sim::settle().await;
        assert!(entered.get(), "the worker is parked inside the first cycle");
        assert!(
            seen.borrow().is_empty(),
            "a busy worker paces the stream instead of draining it out from under the backlog"
        );
        gate.notify_one();
        // The drain ping-pongs between the worker, the backpressured
        // dispatcher, and the channel source; settle until it finishes.
        for _ in 0..64 {
            sim::settle().await;
            if seen.borrow().len() == burst as usize {
                break;
            }
        }
        let expected: Vec<String> = (1001..=1000 + burst).map(|rv| rv.to_string()).collect();
        assert_eq!(
            *seen.borrow(),
            expected,
            "every event beyond the inbox capacity ran its cycle, in stream order"
        );

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}

#[test]
fn a_recreated_object_is_a_new_incarnation_with_a_fresh_added_event() {
    // kopf keys an object's identity on its uid (`_build_key`)
    // and forgets the memory on DELETED; the apiserver
    // types events per incarnation, so a deleted-then-recreated object — e.g.
    // a JobSet recreating a same-named worker pod with a
    // fresh uid — arrives as ADDED, not MODIFIED. The engine's first-sighting
    // record must match: keyed on the incarnation, forgotten with the object.
    sim::run_local(async {
        let (_sim, clock) = sim_clock();
        let seen = Rc::new(RefCell::new(Vec::<(Option<String>, String, String)>::new()));
        let mut registry = HandlerRegistry::new();
        let seen_events = seen.clone();
        registry.on_event(
            ResourceSelector::aiperf_jobs(),
            "raw_events",
            Filters::default(),
            handler_fn(move |args| {
                let seen = seen_events.clone();
                Box::pin(async move {
                    seen.borrow_mut().push((
                        args.event_type.as_deref().map(str::to_owned),
                        args.uid().unwrap_or("?").to_owned(),
                        args.body["metadata"]["resourceVersion"]
                            .as_str()
                            .unwrap_or("?")
                            .to_owned(),
                    ));
                    Ok(None)
                })
            }),
        );
        let rig = start(registry, &clock);

        // First sighting of the first incarnation: ADDED. A repeat Apply of
        // the SAME incarnation (uid-1, rv 7) is MODIFIED. The resourceVersion
        // pins each assertion to the event this test sent, distinct from the
        // engine's internal patch re-entries.
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: cr_body(),
            }))
            .expect("send");
        sim::settle().await;
        let mut body = rig.fake.get_cr(NS, NAME).expect("cr");
        body["metadata"]["resourceVersion"] = json!("7");
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body,
            }))
            .expect("send");
        sim::settle().await;

        // The object is deleted: the worker is forgotten — and the
        // first-sighting record must go with it (kopf's `memories.forget`).
        let mut body = rig.fake.get_cr(NS, NAME).expect("cr");
        body["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:02:00Z");
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Deleted),
                body,
            }))
            .expect("send");
        sim::settle().await;
        assert_eq!(rig.engine.worker_count(), 0, "the worker is forgotten");
        assert_eq!(
            rig.engine.seen_count(),
            0,
            "the first-sighting record is forgotten with the object"
        );

        // The recreation under the same name carries a FRESH uid: a new
        // incarnation, whose first Apply is ADDED again.
        let mut recreated = cr_body();
        recreated["metadata"]["uid"] = json!("uid-2");
        recreated["metadata"]["resourceVersion"] = json!("10");
        rig.fake.add_cr(NS, NAME, recreated.clone());
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: recreated,
            }))
            .expect("send");
        sim::settle().await;
        assert_eq!(rig.engine.worker_count(), 1, "the recreation got a worker");
        assert_eq!(
            rig.engine.seen_count(),
            1,
            "the recreation records exactly its own sighting"
        );

        // Clone out of the RefCell: the borrow must not live across the
        // engine-shutdown await below.
        let seen = seen.borrow().clone();
        let classified = |uid: &str, rv: &str| {
            seen.iter()
                .find(|(_, u, r)| u == uid && r == rv)
                .map(|(t, _, _)| t.as_deref())
        };
        assert_eq!(
            classified("uid-1", "1"),
            Some(Some("ADDED")),
            "the first incarnation's first Apply is ADDED: {seen:?}"
        );
        assert_eq!(
            classified("uid-1", "7"),
            Some(Some("MODIFIED")),
            "a repeat Apply of the same incarnation is MODIFIED: {seen:?}"
        );
        assert_eq!(
            classified("uid-2", "10"),
            Some(Some("ADDED")),
            "a same-name recreation with a fresh uid is a new incarnation — ADDED: {seen:?}"
        );

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}

#[test]
fn a_delete_recreate_burst_behind_a_busy_worker_still_reconciles_the_replacement() {
    // Retiring a deleted object's worker must not discard the events already
    // accepted into its inbox: the dispatcher retries only FAILED sends, so
    // an ADDED for the recreation that queued behind the DELETED would be
    // lost with the dropped receiver and the replacement would stay
    // unreconciled until the next relist. Retirement drains the inbox into a
    // fresh worker instead.
    sim::run_local(async {
        let (_sim, clock) = sim_clock();
        let seen = Rc::new(RefCell::new(Vec::<(Option<String>, String, String)>::new()));
        let entered = Rc::new(Cell::new(false));
        let gate = Rc::new(tokio::sync::Notify::new());
        let first = Rc::new(Cell::new(true));
        let mut registry = HandlerRegistry::new();
        let seen_events = seen.clone();
        let entered_event = entered.clone();
        let gate_event = gate.clone();
        let first_event = first.clone();
        registry.on_event(
            ResourceSelector::aiperf_jobs(),
            "raw_events",
            Filters::default(),
            handler_fn(move |args| {
                let seen = seen_events.clone();
                let entered = entered_event.clone();
                let gate = gate_event.clone();
                let first = first_event.clone();
                Box::pin(async move {
                    // Park the first incarnation's cycle so the burst queues
                    // behind it rather than being drained one event at a time.
                    if first.replace(false) {
                        entered.set(true);
                        gate.notified().await;
                    }
                    seen.borrow_mut().push((
                        args.event_type.as_deref().map(str::to_owned),
                        args.uid().unwrap_or("?").to_owned(),
                        args.body["metadata"]["resourceVersion"]
                            .as_str()
                            .unwrap_or("?")
                            .to_owned(),
                    ));
                    Ok(None)
                })
            }),
        );
        let rig = start(registry, &clock);
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: cr_body(),
            }))
            .expect("send");
        sim::settle().await;
        assert!(entered.get(), "the first incarnation's cycle is parked");

        // DELETED of the old incarnation, then ADDED of the recreation —
        // both accepted into the busy worker's inbox, so they are queued when
        // the DELETED retires the worker.
        let mut deleted = rig.fake.get_cr(NS, NAME).expect("cr");
        deleted["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:02:00Z");
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Deleted),
                body: deleted,
            }))
            .expect("send");
        let mut recreated = cr_body();
        recreated["metadata"]["uid"] = json!("uid-2");
        recreated["metadata"]["resourceVersion"] = json!("10");
        rig.fake.add_cr(NS, NAME, recreated.clone());
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: recreated,
            }))
            .expect("send");
        for _ in 0..8 {
            sim::settle().await;
        }

        gate.notify_one();
        for _ in 0..64 {
            sim::settle().await;
            if seen
                .borrow()
                .iter()
                .any(|(_, uid, rv)| uid == "uid-2" && rv == "10")
            {
                break;
            }
        }

        let seen = seen.borrow().clone();
        assert!(
            seen.iter()
                .any(|(t, uid, rv)| t.as_deref() == Some("ADDED") && uid == "uid-2" && rv == "10"),
            "the recreation was reconciled after the old incarnation's retirement: {seen:?}"
        );
        assert_eq!(
            rig.engine.worker_count(),
            1,
            "the replacement incarnation owns the worker"
        );

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}

#[test]
fn a_superseded_watch_event_does_not_rerun_the_create_handler() {
    sim::run_local(async {
        let (_sim, clock) = sim_clock();
        let creates = Rc::new(Cell::new(0_u32));
        let mut registry = HandlerRegistry::new();
        let creates_clone = creates.clone();
        registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(move |_| {
                let creates = creates_clone.clone();
                Box::pin(async move {
                    creates.set(creates.get() + 1);
                    Ok(None)
                })
            }),
        );
        // A non-optional delete handler makes the finalizer required, so the
        // first cycle installs it INSTEAD of running handlers — and the real
        // informer then delivers that patch's own watch event, a body that
        // predates the diff-base essence the create run stores.
        registry.on_delete(
            ResourceSelector::aiperf_jobs(),
            "on_delete",
            false,
            Filters::default(),
            handler_fn(|_| Box::pin(async { Ok(None) })),
        );
        let rig = start(registry, &clock);
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: cr_body(),
            }))
            .expect("send");
        sim::settle().await;
        assert_eq!(creates.get(), 1, "the create handler ran exactly once");
        let stored = rig.fake.get_cr(NS, NAME).expect("cr");
        assert!(
            stored["metadata"]["annotations"]
                .get("kopf.zalando.org/last-handled-configuration")
                .is_some_and(Value::is_string),
            "the first run stored the diff-base essence: {stored:?}"
        );

        // The watch event for the operator's own finalizer patch arrives
        // after the engine already re-entered on the patch response: the
        // delivery carries a superseded state (no essence yet), and it must
        // not drive another cause detection. kopf suppresses exactly this
        // with its consistency gate (`expected_version`): the
        // worker runs no state-dependent cause until its own patch's
        // resourceVersion arrives.
        let mut stale = cr_body();
        stale["metadata"]["resourceVersion"] = json!("2");
        stale["metadata"]["finalizers"] = json!(["aiperf.nvidia.com/finalizer"]);
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Modified),
                body: stale,
            }))
            .expect("send");
        sim::settle().await;
        assert_eq!(
            creates.get(),
            1,
            "a superseded state must not re-run the create handler"
        );

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}

/// Replayed ADDED/stale-version controls cover real restart accounting, not
/// merely a counting stub: the admitted create executes the HTTP/UID quota
/// path once and a superseded replay cannot rerun it.
#[test]
fn replayed_added_and_stale_versions_do_not_rerun_restart_quota_accounting() {
    use aiperf_kube::operator::handlers::preflight::CheckStatus;
    use aiperf_kube::operator::objects::environment::ManifestEnvironment;
    use aiperf_kube::operator::objects::jobset::{AIPerfJobSetSpec, ResourceMode};
    use preflight_fixture::Fixture;
    use preflight_mock::{Mock, Response};

    const QUOTAS: &str = "/api/v1/namespaces/test-ns/resourcequotas";
    const JOBSET: &str =
        "/apis/jobset.x-k8s.io/v1alpha2/namespaces/test-ns/jobsets/aiperf-test-job";
    const JOBS: &str = "/apis/batch/v1/namespaces/test-ns/jobs";
    const PODS: &str = "/api/v1/namespaces/test-ns/pods";
    const REPLAY_DRAIN_YIELDS: usize = 256;

    fn owner(api_version: &str, kind: &str, name: &str, uid: &str) -> Value {
        json!({
            "apiVersion": api_version,
            "kind": kind,
            "name": name,
            "uid": uid,
            "controller": true,
        })
    }

    fn job(role: &str) -> Value {
        json!({
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {
                "name": format!("{role}-0"),
                "uid": format!("{role}-0-uid"),
                "labels": {
                    "jobset.sigs.k8s.io/replicatedjob-name": role,
                    "jobset.sigs.k8s.io/job-index": "0",
                },
                "ownerReferences": [owner(
                    "jobset.x-k8s.io/v1alpha2", "JobSet", "aiperf-test-job", "jobset-uid"
                )],
            },
        })
    }

    fn pod(role: &str, cpu: &str, memory: &str) -> Value {
        json!({
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {
                "name": format!("{role}-0-pod"),
                "uid": format!("{role}-0-pod-uid"),
                "ownerReferences": [owner(
                    "batch/v1", "Job", &format!("{role}-0"), &format!("{role}-0-uid")
                )],
            },
            "spec": {"containers": [{
                "name": role,
                "resources": {
                    "requests": {"cpu": cpu, "memory": memory},
                    "limits": {"cpu": cpu, "memory": memory},
                },
            }]},
            "status": {"phase": "Running"},
        })
    }

    fn persisted_quota_pass(cr: &Value) -> bool {
        cr["status"]["real_restart_quota_accounting"]["resourceQuota"] == json!("pass")
    }

    sim::run_local(async {
        let (_sim, clock) = sim_clock();
        let mut spec = AIPerfJobSetSpec::for_job(
            "test-job",
            "test-ns",
            "parent-uid",
            "nvcr.io/nvidia/aiperf:latest",
            ManifestEnvironment::default(),
        );
        spec.resource_mode = ResourceMode::Guaranteed;
        let mut rendered = spec.to_k8s_manifest().unwrap();
        rendered["metadata"]["ownerReferences"] = json!([owner(
            "aiperf.nvidia.com/v1alpha1",
            "AIPerfJob",
            "test-job",
            "parent-uid"
        )]);
        let mut live = rendered.clone();
        live["metadata"]["uid"] = json!("jobset-uid");
        let hard = json!({
            "requests.cpu": "3450m",
            "requests.memory": "6528Mi",
            "limits.cpu": "3450m",
            "limits.memory": "6528Mi",
            "pods": "2",
        });
        let list = |api_version: &str, kind: &str, items: Vec<Value>| {
            json!({
                "apiVersion": api_version,
                "kind": kind,
                "metadata": {"resourceVersion": "1"},
                "items": items,
            })
        };
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(list(
                    "v1",
                    "ResourceQuotaList",
                    vec![json!({
                        "metadata": {"name": "q"},
                        "spec": {"hard": hard.clone()},
                        "status": {"used": hard.clone()},
                    })],
                )),
            ),
            ("GET", JOBSET, Response::Json(live)),
            (
                "GET",
                JOBS,
                Response::Json(list(
                    "batch/v1",
                    "JobList",
                    vec![job("controller"), job("workers")],
                )),
            ),
            (
                "GET",
                PODS,
                Response::Json(list(
                    "v1",
                    "PodList",
                    vec![
                        pod("controller", "100m", "384Mi"),
                        pod("workers", "3350m", "6Gi"),
                    ],
                )),
            ),
        ]);
        let client = mock.client();
        let fixture = Rc::new(Fixture {
            jobset: rendered,
            resource_mode: ResourceMode::Guaranteed,
            ..Fixture::default()
        });
        let calls = Rc::new(Cell::new(0_u32));
        let outcomes = Rc::new(RefCell::new(Vec::new()));
        let mut registry = HandlerRegistry::new();
        let calls_handler = calls.clone();
        let outcomes_handler = outcomes.clone();
        registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "real_restart_quota_accounting",
            Filters::default(),
            handler_fn(move |_| {
                let client = client.clone();
                let fixture = fixture.clone();
                let calls = calls_handler.clone();
                let outcomes = outcomes_handler.clone();
                Box::pin(async move {
                    let result = fixture
                        .checker(&client)
                        .check_resource_quotas()
                        .await
                        .expect("restart quota check");
                    outcomes.borrow_mut().push(result.status);
                    calls.set(calls.get() + 1);
                    Ok(Some(json!({"resourceQuota": result.status.as_str()})))
                })
            }),
        );
        let rig = start(registry, &clock);
        let original = cr_body();
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: original.clone(),
            }))
            .expect("send");
        for _ in 0..REPLAY_DRAIN_YIELDS {
            let quota_persisted = rig
                .fake
                .get_cr(NS, NAME)
                .is_some_and(|cr| persisted_quota_pass(&cr));
            if quota_persisted {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert_eq!(calls.get(), 1, "the real restart check ran once");
        assert_eq!(*outcomes.borrow(), [CheckStatus::Pass]);
        assert_eq!(
            rig.fake.get_cr(NS, NAME).expect("stored CR")["status"]["real_restart_quota_accounting"]
                ["resourceQuota"],
            json!("pass"),
            "the real quota result reached CR status"
        );
        let requests = mock.recorded.lock().unwrap().len();
        assert_eq!(requests, 8, "both inventory/quota brackets executed");
        for path in [QUOTAS, JOBSET, JOBS, PODS] {
            assert_eq!(
                mock.recorded
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|request| request.path == path)
                    .count(),
                2,
                "{path} must be read once per bracket"
            );
        }

        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: original.clone(),
            }))
            .expect("send ADDED replay");
        let mut stale = original;
        let latest_rv =
            rig.fake.get_cr(NS, NAME).expect("stored CR")["metadata"]["resourceVersion"]
                .as_str()
                .and_then(|version| version.parse::<u64>().ok())
                .expect("numeric resourceVersion");
        stale["metadata"]["resourceVersion"] = json!((latest_rv - 1).to_string());
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Modified),
                body: stale,
            }))
            .expect("send stale resourceVersion");
        for _ in 0..REPLAY_DRAIN_YIELDS {
            tokio::task::yield_now().await;
        }
        assert_eq!(calls.get(), 1, "neither replay re-ran the quota check");
        assert_eq!(mock.recorded.lock().unwrap().len(), requests);
        assert_eq!(*outcomes.borrow(), [CheckStatus::Pass]);
        assert_eq!(
            rig.fake.get_cr(NS, NAME).expect("stored CR")["status"]["real_restart_quota_accounting"]
                ["resourceQuota"],
            json!("pass")
        );

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}

/// A cycle's OWN intermediate write — the diff-base body merge that lands
/// at rv 2 on the way to the status merge at rv 3 — must not drive another
/// cycle when the watch stream delivers it. The freshest-body record is
/// advanced to the APPLIED body (rv 3) as soon as the cycle's writes land,
/// so the intermediate delivery is stale against it; judging it against the
/// cycle's input (rv 1) would admit it and re-run a state-dependent cause on a
/// body that predates the cycle's own status write.
#[test]
fn an_intermediate_write_of_the_cycles_own_patch_does_not_drive_another_cycle() {
    sim::run_local(async {
        let (_sim, clock) = sim_clock();
        let seen = Rc::new(RefCell::new(Vec::<String>::new()));
        let entered = Rc::new(Cell::new(false));
        let gate = Rc::new(tokio::sync::Notify::new());
        let first = Rc::new(Cell::new(true));
        let mut registry = HandlerRegistry::new();
        // The create handler returns a status result, so the cycle applies
        // TWO writes: the diff-base body merge (rv 1 -> 2) and the status
        // merge (rv 2 -> 3). The applied body lands at rv 3, and rv 2 is one
        // of the cycle's OWN intermediate writes.
        let entered_create = entered.clone();
        let gate_create = gate.clone();
        let first_create = first.clone();
        registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(move |_| {
                let entered = entered_create.clone();
                let gate = gate_create.clone();
                let first = first_create.clone();
                Box::pin(async move {
                    if first.replace(false) {
                        entered.set(true);
                        gate.notified().await;
                    }
                    Ok(Some(json!({"done": true})))
                })
            }),
        );
        let seen_events = seen.clone();
        registry.on_event(
            ResourceSelector::aiperf_jobs(),
            "recorder",
            Filters::default(),
            handler_fn(move |args| {
                let seen = seen_events.clone();
                Box::pin(async move {
                    seen.borrow_mut().push(
                        args.body["metadata"]["resourceVersion"]
                            .as_str()
                            .unwrap_or("?")
                            .to_owned(),
                    );
                    Ok(None)
                })
            }),
        );
        let rig = start(registry, &clock);
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: cr_body(),
            }))
            .expect("send");
        sim::settle().await;
        assert!(entered.get(), "the create cycle is parked mid-flight");

        // The intermediate write's watch delivery, enqueued while the cycle
        // is still in flight: it sits in the worker's inbox AHEAD of the
        // cycle's own re-entry, so the worker meets it before the re-entry
        // advances the freshest-body record. That ordering is what makes the
        // gate the only thing standing between this event and a full cycle.
        let mut intermediate = cr_body();
        intermediate["metadata"]["resourceVersion"] = json!("2");
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Modified),
                body: intermediate,
            }))
            .expect("send");
        // Let the dispatcher enqueue it behind the parked cycle.
        for _ in 0..8 {
            sim::settle().await;
        }
        gate.notify_one();
        for _ in 0..32 {
            sim::settle().await;
        }

        // The cycle applied two writes, so the applied body — and the
        // freshest-body record — is at rv 3, with rv 2 strictly between the
        // input (1) and it.
        assert_eq!(
            rig.fake.get_cr(NS, NAME).expect("cr")["metadata"]["resourceVersion"],
            json!("3"),
            "the cycle's body merge and status merge landed at rv 3"
        );
        assert_eq!(
            *seen.borrow(),
            ["1", "3"],
            "only the input and the applied-body re-entry ran; the cycle's own \
             intermediate write (rv 2) did not"
        );

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}

/// An event source that ends immediately on every run, counting attempts:
/// the supervised informer that always fails, for the restart backoff test.
struct FailingSource {
    attempts: Rc<Cell<u32>>,
}

impl EventSource for FailingSource {
    fn run(
        self: Rc<Self>,
        _out: mpsc::Sender<InformerEvent>,
        _shutdown: Pin<Box<dyn Future<Output = ()>>>,
    ) -> Pin<Box<dyn Future<Output = SourceEnd>>> {
        let attempts = self.attempts.clone();
        Box::pin(async move {
            attempts.set(attempts.get() + 1);
            SourceEnd::Ended
        })
    }
}

#[test]
fn an_ended_informer_restarts_on_the_injected_clock_backoff() {
    // The supervisor restarts an informer that ends before shutdown, pacing
    // the retries 1s, 2s, ... on the engine's injected clock — never on
    // `tokio::time` (this harness runs without Tokio's time driver, so a
    // wall-clock sleep would panic and the restart would never come).
    sim::run_local(async {
        let (sim, clock) = sim_clock();
        let attempts = Rc::new(Cell::new(0_u32));
        let registry = HandlerRegistry::new();
        let fake = FakeApiserver::new("aiperfjobs");
        let poster = events::spawn_poster(fake, PostingSettings::default(), clock.clone());
        let engine = OperatorEngine::new(
            registry,
            ReconcileSettings::default(),
            clock.clone(),
            poster,
        )
        .shared();
        let source: Rc<dyn EventSource> = Rc::new(FailingSource {
            attempts: attempts.clone(),
        });
        // No topology observer in this rig: the matrix is the initial set.
        let (_topology_tx, topology_rx) = mpsc::unbounded_channel();
        let run = {
            let engine = engine.clone();
            tokio::task::spawn_local(async move {
                engine
                    .run(
                        vec![(
                            (ResourceSelector::aiperf_jobs(), Some(NS.to_owned())),
                            source,
                        )],
                        topology_rx,
                    )
                    .await
                    .expect("engine run");
            })
        };

        sim::settle().await;
        assert_eq!(attempts.get(), 1, "the first informer run ended at once");
        sim::settle().await;
        assert_eq!(
            attempts.get(),
            1,
            "no restart before the first backoff elapses"
        );

        sim.advance_to(1_000_000_000);
        sim::settle().await;
        assert_eq!(
            attempts.get(),
            2,
            "the restart ran when the first 1s backoff elapsed"
        );

        sim.advance_to(2_999_999_999);
        sim::settle().await;
        assert_eq!(attempts.get(), 2, "the doubled backoff is still running");
        sim.advance_to(3_000_000_000);
        sim::settle().await;
        assert_eq!(
            attempts.get(),
            3,
            "the second restart ran when the 2s backoff elapsed"
        );

        engine.shutdown().trigger();
        run.await.expect("engine stops");
    });
}

#[test]
fn a_relist_retires_a_worker_whose_object_vanished_while_the_watch_was_down() {
    // kube's watcher re-lists on `410 Gone` and emits `Init`, one `InitApply`
    // per listed object, then `InitDone` — with NO `Delete` for an object that
    // vanished while the watch was down (kube-runtime's watcher docs: objects
    // previously `Applied` but absent from the `InitApply` events "should be
    // assumed to have been `Deleted`"). Without the listing reconciliation the
    // vanished object's worker — and its timer daemons — would live for the
    // process lifetime, because `retire_worker` only runs on a `DELETED` that
    // never arrives.
    sim::run_local(async {
        let (_sim, clock) = sim_clock();
        let deletes = Rc::new(Cell::new(0_u32));
        let mut registry = HandlerRegistry::new();
        let deletes_clone = deletes.clone();
        registry.on_delete(
            ResourceSelector::aiperf_jobs(),
            "on_delete",
            false,
            Filters::default(),
            handler_fn(move |_| {
                let deletes = deletes_clone.clone();
                Box::pin(async move {
                    deletes.set(deletes.get() + 1);
                    Ok(None)
                })
            }),
        );
        let rig = start(registry, &clock);

        // Both objects are first seen on the watch stream, so each has a
        // worker and a first-sighting record.
        for (name, uid) in [("bench-1", "uid-1"), ("bench-2", "uid-2")] {
            rig.tx
                .send(informer_event(RawEvent {
                    event_type: Some(WatchEventType::Added),
                    body: cr_body_named(name, uid),
                }))
                .expect("send");
        }
        sim::settle().await;
        assert_eq!(rig.engine.worker_count(), 2, "each object has a worker");
        assert_eq!(rig.engine.seen_count(), 2, "each object is recorded");

        // The watch drops and kube re-lists on reconnect. bench-2 vanished
        // while the watch was down, so the relist contains only bench-1 and no
        // `Delete` for bench-2 ever arrives.
        rig.tx
            .send(listing_boundary(InformerEventKind::ListingStart))
            .expect("send");
        rig.tx
            .send(informer_event(RawEvent {
                event_type: None,
                body: cr_body_named("bench-1", "uid-1"),
            }))
            .expect("send");
        rig.tx
            .send(listing_boundary(InformerEventKind::ListingDone))
            .expect("send");
        sim::settle().await;
        assert_eq!(
            rig.engine.worker_count(),
            1,
            "the vanished object's worker is retired at the listing boundary"
        );
        assert_eq!(
            rig.engine.seen_count(),
            1,
            "the vanished object's first-sighting record is dropped too"
        );
        assert_eq!(
            deletes.get(),
            0,
            "the teardown is silent: kopf never fires a delete handler for an event it never saw"
        );

        // A later recreation under the same name is a fresh incarnation, so
        // its first `Apply` is ADDED again — the dropped record does not
        // misclassify it as a modification of the vanished object.
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: cr_body_named("bench-2", "uid-3"),
            }))
            .expect("send");
        sim::settle().await;
        assert_eq!(
            rig.engine.worker_count(),
            2,
            "the recreation gets its own worker"
        );

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}

#[test]
fn real_delete_preserves_a_later_retire_marker_and_full_channel_retry() {
    sim::run_local(async {
        // The short case transfers an accepted Retire through the old
        // DELETED's drain. The full case parks the Retire send on the old
        // channel and exercises its same-channel retry against the replacement.
        for transient_count in [1, WORKER_QUEUE_CAPACITY - 1] {
            let (_sim, clock) = sim_clock();
            let seen = Rc::new(RefCell::new(Vec::new()));
            let entered = Rc::new(Cell::new(false));
            let gate = Rc::new(tokio::sync::Notify::new());
            let mut registry = HandlerRegistry::new();
            let recorded = seen.clone();
            let first = entered.clone();
            let release = gate.clone();
            registry.on_event(
                ResourceSelector::aiperf_jobs(),
                "raw",
                Filters::default(),
                handler_fn(move |args| {
                    let recorded = recorded.clone();
                    let first = first.clone();
                    let release = release.clone();
                    Box::pin(async move {
                        if !first.replace(true) {
                            release.notified().await;
                        }
                        recorded.borrow_mut().push((
                            args.event_type.as_deref().map(str::to_owned),
                            args.uid().unwrap().to_owned(),
                        ));
                        Ok(None)
                    })
                }),
            );
            let rig = start(registry, &clock);
            rig.tx
                .send(informer_event(RawEvent {
                    event_type: Some(WatchEventType::Added),
                    body: cr_body(),
                }))
                .unwrap();
            sim::settle().await;
            assert!(entered.get());
            rig.tx
                .send(informer_event(RawEvent {
                    event_type: Some(WatchEventType::Deleted),
                    body: cr_body(),
                }))
                .unwrap();
            for revision in 0..transient_count {
                let mut transient = cr_body_named(NAME, "uid-transient");
                transient["metadata"]["resourceVersion"] = json!((10 + revision).to_string());
                rig.tx
                    .send(informer_event(RawEvent {
                        event_type: Some(WatchEventType::Added),
                        body: transient,
                    }))
                    .unwrap();
            }
            rig.fake.crs.borrow_mut().clear();
            rig.tx
                .send(listing_boundary(InformerEventKind::ListingStart))
                .unwrap();
            rig.tx
                .send(listing_boundary(InformerEventKind::ListingDone))
                .unwrap();
            for _ in 0..32 {
                sim::settle().await;
            }
            assert!(seen.borrow().is_empty());
            gate.notify_one();
            for _ in 0..64 {
                sim::settle().await;
            }
            assert_eq!(
                rig.engine.worker_count(),
                0,
                "transient pre-marker incarnation must retire too (backlog={transient_count})"
            );
            assert_eq!(rig.engine.seen_count(), 0);
            {
                let recorded = seen.borrow();
                assert_eq!(recorded.len(), transient_count + 2);
                assert_eq!(recorded[0], (Some("ADDED".to_owned()), "uid-1".to_owned()));
                assert_eq!(
                    recorded[1],
                    (Some("DELETED".to_owned()), "uid-1".to_owned())
                );
                assert_eq!(
                    recorded[2],
                    (Some("ADDED".to_owned()), "uid-transient".to_owned())
                );
                assert!(
                    recorded[3..]
                        .iter()
                        .all(|entry| entry
                            == &(Some("MODIFIED".to_owned()), "uid-transient".to_owned())),
                    "no synthetic transient DELETED"
                );
            }
            rig.engine.shutdown().trigger();
            rig.run.await.unwrap();
        }
    });
}

#[test]
fn absent_relist_finishes_an_observed_on_delete_and_its_finalizer_patch() {
    sim::run_local(async {
        let (_sim, clock) = sim_clock();
        let deletes = Rc::new(Cell::new(0));
        let gate = Rc::new(tokio::sync::Notify::new());
        let seen = Rc::new(RefCell::new(Vec::new()));
        let mut registry = HandlerRegistry::new();
        let recorded = seen.clone();
        registry.on_event(
            ResourceSelector::aiperf_jobs(),
            "raw",
            Filters::default(),
            handler_fn(move |args| {
                recorded
                    .borrow_mut()
                    .push(args.event_type.as_deref().map(str::to_owned));
                Box::pin(async { Ok(None) })
            }),
        );
        let called = deletes.clone();
        let release = gate.clone();
        registry.on_delete(
            ResourceSelector::aiperf_jobs(),
            "delete",
            false,
            Filters::default(),
            handler_fn(move |_| {
                called.set(called.get() + 1);
                let release = release.clone();
                Box::pin(async move {
                    release.notified().await;
                    Ok(None)
                })
            }),
        );
        let rig = start(registry, &clock);
        let mut body = cr_body();
        body["metadata"]["finalizers"] = json!(["aiperf.nvidia.com/finalizer"]);
        body["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:00:00Z");
        rig.fake.add_cr(NS, NAME, body.clone());
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Modified),
                body,
            }))
            .unwrap();
        sim::settle().await;
        assert_eq!(deletes.get(), 1, "the observed deletion invokes on_delete");
        rig.tx
            .send(listing_boundary(InformerEventKind::ListingStart))
            .unwrap();
        rig.tx
            .send(listing_boundary(InformerEventKind::ListingDone))
            .unwrap();
        sim::settle().await;
        assert_eq!(rig.engine.worker_count(), 1);
        gate.notify_one();
        sim::settle().await;
        assert_eq!(rig.engine.worker_count(), 0);
        assert_eq!(
            deletes.get(),
            1,
            "silent retirement does not invoke another delete"
        );
        assert_eq!(*seen.borrow(), vec![Some("MODIFIED".to_owned())]);
        assert!(
            rig.fake.get_cr(NS, NAME).is_none(),
            "the observed handler's finalizer write reaped the deleting object before retirement"
        );
        let patches = rig.fake.patch_calls_for(NAME, PatchKind::Json);
        assert!(
            patches
                .last()
                .unwrap()
                .as_array()
                .unwrap()
                .contains(&json!({
                    "op": "remove", "path": "/metadata/finalizers"
                })),
            "finalizer removal is the last completed main-resource write"
        );
        rig.engine.shutdown().trigger();
        rig.run.await.unwrap();
    });
}

type PatchFuture<'a> = Pin<
    Box<dyn Future<Output = Result<Value, aiperf_kube::operator::engine::error::EngineError>> + 'a>,
>;

struct GatedPatchApi {
    fake: Rc<FakeApiserver>,
    entered: Cell<bool>,
    completed: Cell<bool>,
    release: tokio::sync::Notify,
    rejection: Option<u16>,
}

impl ResourceApi for GatedPatchApi {
    fn patch_merge<'a>(
        &'a self,
        ns: Option<&'a str>,
        name: &'a str,
        patch: &'a Value,
    ) -> PatchFuture<'a> {
        self.fake.patch_merge(ns, name, patch)
    }
    fn patch_merge_status<'a>(
        &'a self,
        ns: Option<&'a str>,
        name: &'a str,
        patch: &'a Value,
    ) -> PatchFuture<'a> {
        self.fake.patch_merge_status(ns, name, patch)
    }
    fn patch_json_status<'a>(
        &'a self,
        ns: Option<&'a str>,
        name: &'a str,
        ops: &'a [Value],
    ) -> PatchFuture<'a> {
        self.fake.patch_json_status(ns, name, ops)
    }
    fn patch_json<'a>(
        &'a self,
        ns: Option<&'a str>,
        name: &'a str,
        ops: &'a [Value],
    ) -> PatchFuture<'a> {
        Box::pin(async move {
            if !self.entered.replace(true) {
                self.release.notified().await;
            }
            self.completed.set(true);
            if let Some(code) = self.rejection {
                return Err(aiperf_kube::operator::engine::error::EngineError::Api(
                    aiperf_kube::operator::engine::error::ApiRejection {
                        code,
                        reason: "scripted patch outcome".to_owned(),
                    },
                ));
            }
            self.fake.patch_json(ns, name, ops).await
        })
    }
}

#[test]
fn readiness_recovers_after_http_429_on_a_quiet_retained_watch() {
    sim::run_local(async {
        use std::sync::{Arc, Mutex};

        use aiperf_kube::operator::engine::watch::KubeEventSource;
        use http_body_util::{BodyExt, Full, StreamBody};

        let (sim, clock) = sim_clock();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = requests.clone();
        let (live_tx, live_rx) = futures::channel::mpsc::unbounded::<
            Result<http_body::Frame<bytes::Bytes>, std::convert::Infallible>,
        >();
        let mut live_rx = Some(live_rx);
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let mut requests = recorded.lock().unwrap();
            requests.push(request.uri().to_string());
            let (status, body) = match requests.len() {
                1 => (
                    200,
                    Full::new(bytes::Bytes::from(
                        json!({"apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfJobList",
                            "metadata":{"resourceVersion":"10"}, "items":[]})
                        .to_string(),
                    ))
                    .boxed_unsync(),
                ),
                2 => (
                    429,
                    Full::new(bytes::Bytes::from(
                        json!({"apiVersion":"v1", "kind":"Status", "status":"Failure",
                            "code":429, "reason":"TooManyRequests", "message":"storage is (re)initializing"})
                        .to_string(),
                    ))
                    .boxed_unsync(),
                ),
                3 => (
                    200,
                    StreamBody::new(live_rx.take().expect("one retained watch")).boxed_unsync(),
                ),
                _ => panic!("unexpected request: {requests:?}"),
            };
            async move {
                Ok::<_, std::convert::Infallible>(
                    http::Response::builder().status(status).body(body).unwrap(),
                )
            }
        });
        let source = Rc::new(KubeEventSource::new(
            kube::Client::new(service, NS),
            ResourceSelector::aiperf_jobs(),
            Some(NS.to_owned()),
        ));
        let fake = FakeApiserver::new("aiperfjobs");
        let poster = events::spawn_poster(fake.clone(), PostingSettings::default(), clock.clone());
        let mut engine = OperatorEngine::new(
            HandlerRegistry::new(),
            ReconcileSettings::default(),
            clock,
            poster,
        );
        engine.bind(ResourceBinding {
            selector: ResourceSelector::aiperf_jobs(),
            api: fake,
            status_subresource: true,
        });
        let engine = engine.shared();
        let (_topology_tx, topology_rx) = mpsc::unbounded_channel();
        let runner = engine.clone();
        let run = tokio::task::spawn_local(async move {
            runner
                .run(
                    vec![(
                        (ResourceSelector::aiperf_jobs(), Some(NS.to_owned())),
                        source,
                    )],
                    topology_rx,
                )
                .await
                .unwrap();
        });
        for _ in 0..8 {
            sim::settle().await;
        }
        assert_eq!(requests.lock().unwrap().len(), 2);
        assert!(
            !engine.is_ready(),
            "HTTP 429 revokes initial-list readiness"
        );
        sim.advance_to(999_999_999);
        sim::settle().await;
        assert_eq!(requests.lock().unwrap().len(), 2, "backoff is not bypassed");
        sim.advance_to(1_000_000_000);
        for _ in 0..8 {
            sim::settle().await;
        }
        assert_eq!(requests.lock().unwrap().len(), 3, "one-second retry ran");
        let quiet_ready = engine.is_ready();
        // Advancing beyond the failing CI rollout deadline cannot manufacture
        // proof of a connection: only actual watch acceptance can restore it.
        sim.advance_to(600_000_000_000);
        sim::settle().await;
        assert_eq!(engine.is_ready(), quiet_ready);
        let mut body = cr_body();
        body["metadata"]["resourceVersion"] = json!("11");
        live_tx
            .unbounded_send(Ok(http_body::Frame::data(bytes::Bytes::from(format!(
                "{}\n",
                json!({"type":"ADDED", "object":body})
            )))))
            .unwrap();
        for _ in 0..8 {
            sim::settle().await;
        }
        assert!(
            engine.is_ready(),
            "a live event independently proves recovery"
        );
        engine.shutdown().trigger();
        run.await.unwrap();
        let requests = requests.lock().unwrap();
        assert!(!requests[0].contains("watch=true"));
        for request in &requests[1..] {
            assert!(request.contains("watch=true"));
            assert!(
                request.contains("resourceVersion=10"),
                "cursor retained: {request}"
            );
        }
        assert!(
            quiet_ready,
            "accepted quiet retry must restore readiness without relisting"
        );
    });
}

#[test]
fn readiness_tracks_listing_source_failure_and_shutdown() {
    sim::run_local(async {
        let (_sim, clock) = sim_clock();
        let rig = start(HandlerRegistry::new(), &clock);
        sim::settle().await;
        assert!(!rig.engine.is_ready(), "no initial listing proof");
        rig.tx
            .send(listing_boundary(InformerEventKind::WatchConnected))
            .unwrap();
        sim::settle().await;
        assert!(!rig.engine.is_ready(), "watch acceptance is not a snapshot");
        rig.tx
            .send(listing_boundary(InformerEventKind::ListingStart))
            .unwrap();
        rig.tx
            .send(listing_boundary(InformerEventKind::WatchConnected))
            .unwrap();
        sim::settle().await;
        assert!(
            !rig.engine.is_ready(),
            "an incomplete initial list is not ready"
        );
        rig.tx
            .send(listing_boundary(InformerEventKind::ListingDone))
            .unwrap();
        sim::settle().await;
        assert!(rig.engine.is_ready());
        rig.tx
            .send(listing_boundary(InformerEventKind::ListingStart))
            .unwrap();
        rig.tx
            .send(listing_boundary(InformerEventKind::WatchConnected))
            .unwrap();
        sim::settle().await;
        assert!(
            !rig.engine.is_ready(),
            "a new relist invalidates the old snapshot"
        );
        rig.tx
            .send(listing_boundary(InformerEventKind::ListingDone))
            .unwrap();
        sim::settle().await;
        assert!(rig.engine.is_ready());
        drop(rig.tx);
        sim::settle().await;
        assert!(
            !rig.engine.is_ready(),
            "an ended informer is not healthy during restart backoff"
        );
        rig.engine.shutdown().trigger();
        assert!(!rig.engine.is_ready());
        rig.run.await.unwrap();
    });
}

#[test]
fn shutdown_drains_inflight_writes_but_bounds_a_stuck_write() {
    sim::run_local(async {
        for release in [true, false] {
            let (sim, clock) = sim_clock();
            let mut registry = HandlerRegistry::new();
            registry.on_create(
                ResourceSelector::aiperf_jobs(),
                "create",
                Filters::default(),
                handler_fn(|_| Box::pin(async { Ok(Some(json!({"done": true}))) })),
            );
            let fake = FakeApiserver::new("aiperfjobs");
            fake.add_cr(NS, NAME, cr_body());
            let api = Rc::new(GatedPatchApi {
                fake: fake.clone(),
                entered: Cell::new(false),
                completed: Cell::new(false),
                release: tokio::sync::Notify::new(),
                rejection: None,
            });
            let rig = start_bound(registry, &clock, fake, api.clone());
            rig.tx
                .send(informer_event(RawEvent {
                    event_type: Some(WatchEventType::Added),
                    body: cr_body(),
                }))
                .unwrap();
            sim::settle().await;
            assert!(api.entered.get());
            rig.engine.shutdown().trigger();
            sim::settle().await;
            assert!(
                !rig.run.is_finished(),
                "SIGTERM must not abort an in-flight write"
            );
            assert!(!rig.engine.is_ready());
            if release {
                api.release.notify_one();
                sim::settle().await;
                assert!(
                    api.completed.get(),
                    "observe the write outcome before stopping"
                );
            } else {
                sim.advance_to(
                    i64::try_from(
                        aiperf_kube::operator::engine::runtime::WORKER_DRAIN_TIMEOUT.as_nanos(),
                    )
                    .unwrap(),
                );
                sim::settle().await;
                assert!(!api.completed.get(), "the stuck write was forced to stop");
            }
            assert!(
                rig.run.is_finished(),
                "drain finishes or reaches its shared deadline"
            );
            rig.run.await.unwrap();
        }
    });
}

#[test]
fn shutdown_uses_one_budget_for_multiple_active_workers() {
    sim::run_local(async {
        let (sim, clock) = sim_clock();
        let entered = Rc::new(Cell::new(0));
        let mut registry = HandlerRegistry::new();
        let active = entered.clone();
        registry.on_event(
            ResourceSelector::aiperf_jobs(),
            "blocked",
            Filters::default(),
            handler_fn(move |_| {
                let active = active.clone();
                Box::pin(async move {
                    active.set(active.get() + 1);
                    std::future::pending().await
                })
            }),
        );
        let rig = start(registry, &clock);
        let second = cr_body_named("bench-2", "uid-2");
        rig.fake.add_cr(NS, "bench-2", second.clone());
        for body in [cr_body(), second] {
            rig.tx
                .send(informer_event(RawEvent {
                    event_type: Some(WatchEventType::Added),
                    body,
                }))
                .unwrap();
        }
        sim::settle().await;
        assert_eq!(
            entered.get(),
            2,
            "both workers must be active before shutdown"
        );
        rig.engine.shutdown().trigger();
        sim::settle().await;
        assert!(!rig.run.is_finished());
        let budget_ns =
            i64::try_from(aiperf_kube::operator::engine::runtime::WORKER_DRAIN_TIMEOUT.as_nanos())
                .unwrap();
        sim.advance_to(budget_ns - 1);
        sim::settle().await;
        assert!(
            !rig.run.is_finished(),
            "neither worker has reached the shared deadline"
        );
        sim.advance_to(budget_ns);
        sim::settle().await;
        assert!(
            rig.run.is_finished(),
            "two blocked workers must not consume two drain budgets"
        );
        assert_eq!(clock.now_ns(), budget_ns);
        rig.run.await.unwrap();
    });
}

#[test]
fn absent_relist_waits_for_inflight_patch_outcomes_without_synthetic_events() {
    sim::run_local(async {
        for rejection in [None, Some(404), Some(409)] {
            let (_sim, clock) = sim_clock();
            let seen = Rc::new(RefCell::new(Vec::new()));
            let deletes = Rc::new(Cell::new(0));
            let mut registry = HandlerRegistry::new();
            registry.on_create(
                ResourceSelector::aiperf_jobs(),
                "create",
                Filters::default(),
                handler_fn(|_| Box::pin(async { Ok(Some(json!({"done":true}))) })),
            );
            let recorded = seen.clone();
            registry.on_event(
                ResourceSelector::aiperf_jobs(),
                "raw",
                Filters::default(),
                handler_fn(move |args| {
                    recorded
                        .borrow_mut()
                        .push(args.event_type.as_deref().map(str::to_owned));
                    Box::pin(async { Ok(None) })
                }),
            );
            let deleted = deletes.clone();
            registry.on_delete(
                ResourceSelector::aiperf_jobs(),
                "delete",
                false,
                Filters::default(),
                handler_fn(move |_| {
                    deleted.set(deleted.get() + 1);
                    Box::pin(async { Ok(None) })
                }),
            );
            let fake = FakeApiserver::new("aiperfjobs");
            let mut body = cr_body();
            body["metadata"]["finalizers"] = json!(["aiperf.nvidia.com/finalizer"]);
            fake.add_cr(NS, NAME, body.clone());
            let api = Rc::new(GatedPatchApi {
                fake: fake.clone(),
                entered: Cell::new(false),
                completed: Cell::new(false),
                release: tokio::sync::Notify::new(),
                rejection,
            });
            let rig = start_bound(registry, &clock, fake, api.clone());
            rig.tx
                .send(informer_event(RawEvent {
                    event_type: Some(WatchEventType::Added),
                    body,
                }))
                .unwrap();
            sim::settle().await;
            assert!(api.entered.get(), "the patch request is in flight");
            rig.tx
                .send(listing_boundary(InformerEventKind::ListingStart))
                .unwrap();
            rig.tx
                .send(listing_boundary(InformerEventKind::ListingDone))
                .unwrap();
            sim::settle().await;
            assert!(!api.completed.get());
            assert_eq!(
                rig.engine.worker_count(),
                1,
                "do not abort a write with ambiguous effects"
            );
            api.release.notify_one();
            sim::settle().await;
            assert!(
                api.completed.get(),
                "the patch outcome must be observed: {rejection:?}"
            );
            assert_eq!(
                rig.engine.worker_count(),
                0,
                "retire after outcome: {rejection:?}"
            );
            assert_eq!(rig.engine.seen_count(), 0);
            assert_eq!(
                *seen.borrow(),
                vec![Some("ADDED".to_owned())],
                "no synthetic callback"
            );
            assert_eq!(deletes.get(), 0);
            let stored = rig.fake.get_cr(NS, NAME).unwrap();
            assert_eq!(
                stored["status"]["create"]["done"],
                json!(true),
                "status published before the gated main-resource checkpoint"
            );
            assert_eq!(
                rig.fake.patch_calls_for(NAME, PatchKind::JsonStatus).len(),
                1,
                "retirement must not repeat already-published status"
            );
            if rejection.is_none() {
                assert!(
                    stored["metadata"]["annotations"]
                        .get("kopf.zalando.org/last-handled-configuration")
                        .is_some()
                );
            } else {
                assert_eq!(
                    stored["metadata"]["resourceVersion"],
                    json!("2"),
                    "only the status write bumped the version before rejection"
                );
                assert!(
                    stored["metadata"].get("annotations").is_none(),
                    "the rejected checkpoint was not applied"
                );
            }
            rig.engine.shutdown().trigger();
            rig.run.await.unwrap();
        }
    });
}

#[test]
fn listing_seeds_modified_classification_and_none_obeys_the_stale_gate() {
    sim::run_local(async {
        let (_sim, clock) = sim_clock();
        let seen = Rc::new(RefCell::new(Vec::new()));
        let mut registry = HandlerRegistry::new();
        let recorded = seen.clone();
        registry.on_event(
            ResourceSelector::aiperf_jobs(),
            "raw",
            Filters::default(),
            handler_fn(move |args| {
                recorded.borrow_mut().push((
                    args.event_type.as_deref().map(str::to_owned),
                    args.body["metadata"]["resourceVersion"].clone(),
                ));
                Box::pin(async { Ok(None) })
            }),
        );
        let rig = start(registry, &clock);
        for (kind, rv) in [
            (None, "1"),
            (Some(WatchEventType::Added), "2"),
            (None, "2"),
            (None, "3"),
        ] {
            let mut body = cr_body();
            body["metadata"]["resourceVersion"] = json!(rv);
            rig.tx
                .send(informer_event(RawEvent {
                    event_type: kind,
                    body,
                }))
                .unwrap();
            sim::settle().await;
        }
        assert_eq!(
            *seen.borrow(),
            vec![
                (None, json!("1")),
                (Some("MODIFIED".to_owned()), json!("2")),
                (None, json!("3"))
            ]
        );
        assert_eq!(rig.engine.seen_count(), 1);
        rig.engine.shutdown().trigger();
        rig.run.await.unwrap();
    });
}

#[test]
fn absent_relist_preserves_a_busy_workers_observed_delete_before_replacement() {
    sim::run_local(async {
        let (_sim, clock) = sim_clock();
        let seen = Rc::new(RefCell::new(Vec::new()));
        let entered = Rc::new(Cell::new(false));
        let gate = Rc::new(tokio::sync::Notify::new());
        let deletes = Rc::new(Cell::new(0));
        let mut registry = HandlerRegistry::new();
        let recorded = seen.clone();
        let blocked = entered.clone();
        let release = gate.clone();
        registry.on_event(
            ResourceSelector::aiperf_jobs(),
            "raw",
            Filters::default(),
            handler_fn(move |args| {
                let recorded = recorded.clone();
                let blocked = blocked.clone();
                let release = release.clone();
                Box::pin(async move {
                    if !blocked.replace(true) {
                        release.notified().await;
                    }
                    recorded.borrow_mut().push((
                        args.event_type.as_deref().map(str::to_owned),
                        args.uid().unwrap().to_owned(),
                    ));
                    Ok(None)
                })
            }),
        );
        let deleted = deletes.clone();
        registry.on_delete(
            ResourceSelector::aiperf_jobs(),
            "delete",
            false,
            Filters::default(),
            handler_fn(move |_| {
                deleted.set(deleted.get() + 1);
                Box::pin(async { Ok(None) })
            }),
        );
        let rig = start(registry, &clock);
        // Preinstall the finalizer so this test is only about accepted raw
        // event ordering, not a finalizer patch's synthetic re-entry.
        let mut body = cr_body();
        body["metadata"]["finalizers"] = json!(["aiperf.nvidia.com/finalizer"]);
        rig.fake.add_cr(NS, NAME, body.clone());
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: body.clone(),
            }))
            .unwrap();
        sim::settle().await;
        assert!(entered.get());
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Deleted),
                body,
            }))
            .unwrap();
        rig.tx
            .send(listing_boundary(InformerEventKind::ListingStart))
            .unwrap();
        rig.tx
            .send(listing_boundary(InformerEventKind::ListingDone))
            .unwrap();
        sim::settle().await;
        assert!(
            seen.borrow().is_empty(),
            "the in-flight callback was not aborted"
        );
        assert_eq!(
            rig.engine.worker_count(),
            1,
            "retirement is queued, not an abort"
        );
        // A checkpointed replacement needs no patch re-entry: every callback
        // below must therefore come from an accepted informer event.
        let mut replacement = cr_body_with_stable_essence("uid-2");
        replacement["metadata"]["resourceVersion"] = json!("10");
        replacement["metadata"]["finalizers"] = json!(["aiperf.nvidia.com/finalizer"]);
        rig.fake.add_cr(NS, NAME, replacement.clone());
        rig.tx
            .send(informer_event(RawEvent {
                event_type: Some(WatchEventType::Added),
                body: replacement,
            }))
            .unwrap();
        sim::settle().await;
        gate.notify_one();
        sim::settle().await;
        assert_eq!(
            *seen.borrow(),
            vec![
                (Some("ADDED".to_owned()), "uid-1".to_owned()),
                (Some("DELETED".to_owned()), "uid-1".to_owned()),
                (Some("ADDED".to_owned()), "uid-2".to_owned()),
            ],
            "real DELETED precedes retirement; replacement follows; no synthetic delete"
        );
        assert_eq!(
            deletes.get(),
            0,
            "Gone/Retire are not deletion-finalizer callbacks"
        );
        assert_eq!(rig.engine.worker_count(), 1);
        assert_eq!(rig.engine.seen_count(), 1);
        rig.engine.shutdown().trigger();
        rig.run.await.unwrap();
    });
}

#[test]
fn a_relist_keeps_the_workers_of_the_objects_it_contains() {
    // The listing reconciliation must not over-retire: a worker whose object
    // the listing DID contain survives the boundary untouched.
    sim::run_local(async {
        let (_sim, clock) = sim_clock();
        let registry = HandlerRegistry::new();
        let rig = start(registry, &clock);

        rig.tx
            .send(listing_boundary(InformerEventKind::ListingStart))
            .expect("send");
        rig.tx
            .send(informer_event(RawEvent {
                event_type: None,
                body: cr_body_named("bench-1", "uid-1"),
            }))
            .expect("send");
        rig.tx
            .send(listing_boundary(InformerEventKind::ListingDone))
            .expect("send");
        sim::settle().await;
        assert_eq!(rig.engine.worker_count(), 1);

        rig.tx
            .send(listing_boundary(InformerEventKind::ListingStart))
            .expect("send");
        rig.tx
            .send(informer_event(RawEvent {
                event_type: None,
                body: cr_body_named("bench-1", "uid-1"),
            }))
            .expect("send");
        rig.tx
            .send(listing_boundary(InformerEventKind::ListingDone))
            .expect("send");
        sim::settle().await;
        assert_eq!(
            rig.engine.worker_count(),
            1,
            "the still-listed object keeps its worker"
        );

        rig.engine.shutdown().trigger();
        rig.run.await.expect("engine stops");
    });
}
