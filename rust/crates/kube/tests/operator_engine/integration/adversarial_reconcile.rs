// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adversarial reconcile scenarios for the in-cluster
//! operator's engine.
//!
//! Each test drives `process_resource_event` directly against the fake
//! apiserver (real RFC patch semantics, optimistic resource versions, and
//! scripted rejections) with a simulated clock. The scenarios are the ones a
//! hostile or merely unlucky cluster produces: a CR deleted while a handler is
//! mid-flight, the same create cause delivered twice, and the finalizer's
//! release contract when a handler or a patch fails.
//!
//! The finalizer is the load-bearing invariant: successful cleanup releases it,
//! while pending or failed cleanup retains it and its durable progress.

use std::cell::Cell;
use std::rc::Rc;
use std::time::Duration;

use aiperf_kube::operator::engine::clock::EngineClock;
use aiperf_kube::operator::engine::error::{EngineError, HandlerError};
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
use crate::operator_engine_integration::sim::{self, sim_clock};

const NS: &str = "bench-ns";
const NAME: &str = "bench-1";
const FINALIZER: &str = "aiperf.nvidia.com/finalizer";

fn cr_body() -> Value {
    json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {"name": NAME, "namespace": NS, "uid": "uid-1", "resourceVersion": "1"},
        "spec": {"benchmark": {"endpoint": {"urls": ["http://x"]}}, "inlineRecords": {"a": 1}},
    })
}

/// The body of an object that has been handled once and is now deleting with
/// the operator's finalizer attached.
fn deleting_body() -> Value {
    let mut body = cr_body();
    body["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:00:00Z");
    body["metadata"]["finalizers"] = json!([FINALIZER]);
    body["metadata"]["annotations"] = json!({
        "kopf.zalando.org/last-handled-configuration":
            "{\"spec\":{\"benchmark\":{\"endpoint\":{\"urls\":[\"http://x\"]}}}}\n",
    });
    body
}

fn added(body: Value) -> RawEvent {
    RawEvent {
        event_type: Some(WatchEventType::Added),
        body,
    }
}

fn modified(body: Value) -> RawEvent {
    RawEvent {
        event_type: Some(WatchEventType::Modified),
        body,
    }
}

struct Fixture {
    fake: Rc<FakeApiserver>,
    registry: HandlerRegistry,
    settings: ReconcileSettings,
    clock: EngineClock,
    sim: Rc<aiperf_core::clock::SimClock>,
    sink: EventSink,
    resource: ResourceSelector,
}

impl Fixture {
    fn new(body: Value) -> Self {
        let (sim, clock) = sim_clock();
        let fake = FakeApiserver::new("aiperfjobs");
        fake.add_cr(NS, NAME, body);
        Self {
            fake,
            registry: HandlerRegistry::new(),
            settings: ReconcileSettings::default(),
            clock,
            sim,
            sink: EventSink::detached(),
            resource: ResourceSelector::aiperf_jobs(),
        }
    }

    fn memory(&self) -> ResourceMemory {
        ResourceMemory::new(Value::Null, false, self.clock.now_ns())
    }

    async fn try_process(
        &self,
        memory: &mut ResourceMemory,
        event: RawEvent,
    ) -> Result<reconcile::ProcessOutcome, EngineError> {
        let api: Rc<dyn reconcile::ResourceApi> = self.fake.clone();
        process_resource_event(
            &self.registry,
            &self.settings,
            &self.resource,
            true,
            &api,
            &self.sink,
            &self.clock,
            memory,
            event,
            &TimerHost {
                status_subresource: true,
            },
            &Shutdown::default(),
        )
        .await
    }

    async fn process(
        &self,
        memory: &mut ResourceMemory,
        event: RawEvent,
    ) -> reconcile::ProcessOutcome {
        self.try_process(memory, event).await.expect("cycle")
    }

    fn cr(&self) -> Value {
        self.fake.get_cr(NS, NAME).expect("cr exists")
    }

    fn finalizers(&self) -> Vec<Value> {
        self.cr()
            .pointer("/metadata/finalizers")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
    }
}

/// A create handler that counts its invocations and succeeds.
fn counting_create(calls: Rc<Cell<u32>>) -> Rc<dyn aiperf_kube::operator::engine::handler::Handle> {
    handler_fn(move |_args: HandlerArgs| {
        let calls = calls.clone();
        Box::pin(async move {
            calls.set(calls.get() + 1);
            Ok(Some(json!({"created": true})))
        })
    })
}

// ---------------------------------------------------------------------------
// Handler idempotency
// ---------------------------------------------------------------------------

/// A duplicate sighting of an already-handled object must NOT re-run the
/// create handler. The engine stores the diff-base essence at the end of the
/// create cause, so the relisting's empty diff makes the cause a Noop.
///
/// This is the engine-level half of "run the same reconcile twice — does it
/// create two JobSets?": the handler runs once, so the JobSet create (which is
/// itself 409-idempotent) is issued once.
#[test]
fn a_duplicate_relisting_does_not_rerun_the_create_handler() {
    sim::run_local(async {
        let mut fixture = Fixture::new(cr_body());
        let calls = Rc::new(Cell::new(0_u32));
        fixture.registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            counting_create(calls.clone()),
        );

        let mut memory = fixture.memory();
        fixture.process(&mut memory, added(cr_body())).await;
        assert_eq!(calls.get(), 1, "the create cause runs the handler once");
        let stored = fixture.cr();
        assert!(
            stored
                .pointer("/metadata/annotations/kopf.zalando.org~1last-handled-configuration")
                .is_some(),
            "the create cause stored the diff-base: {stored}"
        );

        // A relist (event_type: None) of the stored object: same essence, so
        // the cause is a Noop and no handler runs.
        let relist = RawEvent {
            event_type: None,
            body: stored.clone(),
        };
        fixture.process(&mut memory, relist).await;
        assert_eq!(
            calls.get(),
            1,
            "a duplicate sighting must not re-run the create handler"
        );

        // A MODIFIED with the same content is equally a Noop.
        fixture.process(&mut memory, modified(stored)).await;
        assert_eq!(
            calls.get(),
            1,
            "an unchanged MODIFIED must not re-run the create handler"
        );
    });
}

// ---------------------------------------------------------------------------
// Deletion mid-reconcile
// ---------------------------------------------------------------------------

/// A delete that lands while the create handler is still retrying must not be
/// blocked by the create cause's leftover retry state: the delete cause
/// supersedes it, runs the delete handler, and releases the finalizer.
#[test]
fn a_delete_supersedes_an_in_flight_create_retry_and_releases_the_finalizer() {
    sim::run_local(async {
        let mut fixture = Fixture::new(cr_body());
        let creates = Rc::new(Cell::new(0_u32));
        let creates_clone = creates.clone();
        fixture.registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(move |_args: HandlerArgs| {
                let creates = creates_clone.clone();
                Box::pin(async move {
                    creates.set(creates.get() + 1);
                    Err(HandlerError::temporary(
                        "materializer busy",
                        Duration::from_secs(5),
                    ))
                })
            }),
        );
        let deletes = Rc::new(Cell::new(0_u32));
        let deletes_clone = deletes.clone();
        fixture.registry.on_delete(
            ResourceSelector::aiperf_jobs(),
            "on_delete",
            false,
            Filters::default(),
            handler_fn(move |_args: HandlerArgs| {
                let deletes = deletes_clone.clone();
                Box::pin(async move {
                    deletes.set(deletes.get() + 1);
                    Ok(None)
                })
            }),
        );

        let mut memory = fixture.memory();
        // Cycle 1: the finalizer is installed INSTEAD of running handlers.
        fixture.process(&mut memory, added(cr_body())).await;
        assert_eq!(fixture.finalizers(), vec![json!(FINALIZER)]);
        // Cycle 2: the create handler runs and fails temporarily.
        let outcome = fixture.process(&mut memory, modified(fixture.cr())).await;
        assert_eq!(creates.get(), 1);
        assert_eq!(outcome.delays, vec![Duration::from_secs(5)]);

        // The CR is deleted while the create retry is still pending.
        let mut deleting = fixture.cr();
        deleting["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:00:05Z");
        fixture.fake.add_cr(NS, NAME, deleting.clone());
        let outcome = fixture.process(&mut memory, modified(deleting)).await;

        assert_eq!(deletes.get(), 1, "the delete handler ran");
        assert_eq!(
            creates.get(),
            1,
            "the superseded create cause must not re-run its handler"
        );
        assert!(outcome.delays.is_empty(), "nothing is left to retry");
        assert!(
            fixture.fake.get_cr(NS, NAME).is_none(),
            "the finalizer was released and the object finalized away"
        );
    });
}

// ---------------------------------------------------------------------------
// The finalizer release contract
// ---------------------------------------------------------------------------

/// A permanent delete-handler failure schedules no retry, but does not prove
/// cleanup succeeded. Retain the finalizer and durable failure across duplicate
/// events and operator restarts rather than silently abandoning cleanup.
#[test]
fn a_permanent_delete_handler_failure_keeps_the_finalizer_and_failure_record() {
    sim::run_local(async {
        let mut fixture = Fixture::new(deleting_body());
        let calls = Rc::new(Cell::new(0_u32));
        let calls_clone = calls.clone();
        fixture.registry.on_delete(
            ResourceSelector::aiperf_jobs(),
            "on_delete",
            false,
            Filters::default(),
            handler_fn(move |_args: HandlerArgs| {
                let calls = calls_clone.clone();
                Box::pin(async move {
                    calls.set(calls.get() + 1);
                    Err(HandlerError::permanent("cleanup refused"))
                })
            }),
        );

        let mut memory = fixture.memory();
        let outcome = fixture
            .process(&mut memory, modified(deleting_body()))
            .await;
        assert_eq!(calls.get(), 1);
        assert!(
            outcome.delays.is_empty(),
            "a permanent failure schedules no retry: {:?}",
            outcome.delays
        );
        assert_eq!(
            fixture.finalizers(),
            vec![json!(FINALIZER)],
            "failed cleanup cannot release the finalizer"
        );
        let progress_key = "/metadata/annotations/kopf.zalando.org~1on_delete";
        let stored = fixture.cr();
        let failure: Value = serde_json::from_str(
            stored
                .pointer(progress_key)
                .and_then(Value::as_str)
                .expect("the cleanup failure is durably published"),
        )
        .expect("stored handler progress JSON");
        assert_eq!(failure["failure"], json!(true));
        assert_eq!(failure["success"], json!(false));
        assert_eq!(failure["message"], json!("cleanup refused"));
        assert_eq!(failure["purpose"], json!("delete"));

        // A duplicate event and a fresh in-memory state both load the failure
        // from the API object: neither retries terminal cleanup nor finalizes it.
        for restart in [false, true] {
            if restart {
                memory = fixture.memory();
            }
            let outcome = fixture.process(&mut memory, modified(fixture.cr())).await;
            assert_eq!(calls.get(), 1, "a permanent failure is not retried");
            assert!(outcome.delays.is_empty());
            assert_eq!(fixture.finalizers(), vec![json!(FINALIZER)]);
            assert_eq!(
                fixture.cr().pointer(progress_key),
                stored.pointer(progress_key)
            );
        }
    });
}

/// An UNEXPECTED delete-handler error is retried with backoff (kopf's default
/// `errors=Temporary` for changing handlers), so the finalizer is deliberately
/// held until the retry succeeds. This pins the kopf-parity behavior: the
/// engine must not release the finalizer while cleanup is still owed.
#[test]
fn an_unexpected_delete_handler_error_retries_and_holds_the_finalizer() {
    sim::run_local(async {
        let mut fixture = Fixture::new(deleting_body());
        let calls = Rc::new(Cell::new(0_u32));
        let calls_clone = calls.clone();
        fixture.registry.on_delete(
            ResourceSelector::aiperf_jobs(),
            "on_delete",
            false,
            Filters::default(),
            handler_fn(move |_args: HandlerArgs| {
                let calls = calls_clone.clone();
                Box::pin(async move {
                    calls.set(calls.get() + 1);
                    if calls.get() == 1 {
                        return Err(HandlerError::unexpected("transient apiserver blip"));
                    }
                    Ok(None)
                })
            }),
        );

        let mut memory = fixture.memory();
        let outcome = fixture
            .process(&mut memory, modified(deleting_body()))
            .await;
        assert_eq!(calls.get(), 1);
        assert!(
            !outcome.delays.is_empty(),
            "an unexpected error is retried, not swallowed"
        );
        assert_eq!(
            fixture.finalizers(),
            vec![json!(FINALIZER)],
            "the finalizer is held while cleanup is still owed"
        );

        fixture.sim.advance_to(outcome.delays[0].as_nanos() as i64);
        let outcome = fixture.process(&mut memory, modified(fixture.cr())).await;
        assert_eq!(calls.get(), 2);
        assert!(
            outcome
                .delays
                .iter()
                .all(|delay| *delay <= Duration::from_secs(30))
        );
        assert!(
            fixture.fake.get_cr(NS, NAME).is_none(),
            "the retry succeeded and the finalizer was released"
        );
    });
}

/// A permanently rejected status write during a delete cycle surfaces as a
/// framework error and the finalizer is NOT released on that cycle — the
/// engine re-stages it on the next cycle rather than dropping it. This is the
/// kopf-parity shape: a failed patch must not be mistaken for a completed
/// delete.
#[test]
fn a_rejected_status_write_defers_the_finalizer_release_to_the_next_cycle() {
    sim::run_local(async {
        let mut fixture = Fixture::new(deleting_body());
        fixture.registry.on_delete(
            ResourceSelector::aiperf_jobs(),
            "on_delete",
            false,
            Filters::default(),
            handler_fn(move |args: HandlerArgs| {
                Box::pin(async move {
                    args.patch
                        .borrow_mut()
                        .set_status("phase", json!("Cancelled"));
                    Ok(None)
                })
            }),
        );

        // The STATUS merge is rejected once, then accepted. The rejection is
        // aimed at the status subresource specifically: this cycle also emits
        // a main-resource merge (the diff-base/progress bookkeeping survives
        // as an emptied parent object after the pending annotation is purged),
        // and that body merge is sent FIRST. A shared rejection queue would
        // let the body merge consume the 400, so the cycle would stop at the
        // wrong request and this test would pass even if status-write errors
        // were swallowed.
        fixture
            .fake
            .cr_status_patch_failures
            .borrow_mut()
            .push_back(400);
        let mut memory = fixture.memory();
        let error = match fixture
            .try_process(&mut memory, modified(deleting_body()))
            .await
        {
            Ok(_) => panic!("the rejected status write must escalate as a framework error"),
            Err(error) => error,
        };
        assert!(
            matches!(error, EngineError::Api(ref rejection) if rejection.code == 400),
            "the rejection surfaces: {error:?}"
        );
        // The fake records every patch call before applying it, so the last
        // recorded call is the request that was rejected. Pin its endpoint and
        // payload: this must be the status-subresource write, not the body
        // merge that precedes it.
        assert_eq!(
            fixture.fake.patch_kinds(NAME).last(),
            Some(&PatchKind::JsonStatus),
            "the rejected request targets the status subresource"
        );
        let status_writes = fixture.fake.patch_calls_for(NAME, PatchKind::JsonStatus);
        assert_eq!(
            status_writes.len(),
            1,
            "only the rejected status attempt was issued before the cycle aborted"
        );
        assert!(
            status_writes[0]
                .as_array()
                .unwrap()
                .iter()
                .any(
                    |op| (op["path"] == "/status" && op["value"]["phase"] == "Cancelled")
                        || (op["path"] == "/status/phase" && op["value"] == "Cancelled")
                )
        );
        assert_eq!(
            fixture.finalizers(),
            vec![json!(FINALIZER)],
            "a failed apply must not release the finalizer"
        );

        // The next cycle re-stages the release and completes the delete.
        let outcome = fixture.process(&mut memory, modified(fixture.cr())).await;
        assert!(
            outcome
                .delays
                .iter()
                .all(|delay| *delay <= Duration::from_secs(30))
        );
        assert!(
            fixture.fake.get_cr(NS, NAME).is_none(),
            "the deferred finalizer release completes on the retry"
        );
    });
}

/// Corrupt diff-base data must not bypass cleanup or strand a deleting CR.
#[test]
fn a_corrupt_diffbase_annotation_does_not_strand_a_deleted_cr() {
    sim::run_local(async {
        let mut body = deleting_body();
        body["metadata"]["annotations"] = json!({
            "kopf.zalando.org/last-handled-configuration": "not json",
        });
        let mut fixture = Fixture::new(body.clone());
        let deletes = Rc::new(Cell::new(0_u32));
        let deletes_clone = deletes.clone();
        fixture.registry.on_delete(
            ResourceSelector::aiperf_jobs(),
            "on_delete",
            false,
            Filters::default(),
            handler_fn(move |_args: HandlerArgs| {
                let deletes = deletes_clone.clone();
                Box::pin(async move {
                    deletes.set(deletes.get() + 1);
                    Ok(None)
                })
            }),
        );

        let mut memory = fixture.memory();
        fixture
            .try_process(&mut memory, modified(body))
            .await
            .expect("deletion recovers");
        assert_eq!(deletes.get(), 1, "cleanup still runs before finalization");
        assert!(fixture.fake.get_cr(NS, NAME).is_none());
    });
}
