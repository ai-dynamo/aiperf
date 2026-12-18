// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reconcile-cycle integration: finalizer ordering, handler dispatch,
//! diff-base persistence, retry timing, and patch application order —
//! driven through `process_resource_event` against the fake apiserver with
//! a simulated clock.

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::rc::Rc;
use std::time::Duration;

use aiperf_kube::operator::engine::clock::EngineClock;
use aiperf_kube::operator::engine::error::{EngineError, HandlerError};
use aiperf_kube::operator::engine::events::EventSink;
use aiperf_kube::operator::engine::handler::{HandlerArgs, handler_fn};
use aiperf_kube::operator::engine::json_paths;
use aiperf_kube::operator::engine::namespace_claim::NamespaceClaim;
use aiperf_kube::operator::engine::reconcile::{
    self, ReconcileSettings, ResourceMemory, process_resource_event,
};
use aiperf_kube::operator::engine::registry::{
    FieldWatch, Filters, HandlerRegistry, ResourceSelector, TimerTiming,
};
use aiperf_kube::operator::engine::runtime::Shutdown;
use aiperf_kube::operator::engine::timers::{CANCELLATION_POLLING, TimerHost};
use aiperf_kube::operator::engine::watch::{RawEvent, WatchEventType};
use serde_json::{Value, json};

use crate::operator_engine_integration::fake_apiserver::{FakeApiserver, PatchKind};
use crate::operator_engine_integration::sim::{self, sim_clock};

const NS: &str = "bench-ns";
const NAME: &str = "bench-1";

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

fn cr_body() -> Value {
    json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {"name": NAME, "namespace": NS, "uid": "uid-1", "resourceVersion": "1"},
        "spec": {"benchmark": {"endpoint": {"urls": ["http://x"]}}, "inlineRecords": {"a": 1}},
    })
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
    fn new() -> Self {
        let (sim, clock) = sim_clock();
        let fake = FakeApiserver::new("aiperfjobs");
        fake.add_cr(NS, NAME, cr_body());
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
        // These tests drive `process_resource_event` directly, so each one
        // plays the dispatcher's role: the flag is the first event's kind.
        // Most fixtures here first see the object via `added(...)`.
        ResourceMemory::new(Value::Null, false, self.clock.now_ns())
    }

    async fn process(
        &self,
        memory: &mut ResourceMemory,
        event: RawEvent,
    ) -> reconcile::ProcessOutcome {
        self.try_process(memory, event).await.expect("cycle")
    }

    /// [`Self::process`] without the expect: the framework-error path is the
    /// point of the diff-base corruption tests.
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

    fn cr(&self) -> Value {
        self.fake.get_cr(NS, NAME).expect("cr exists")
    }

    fn annotations(&self) -> serde_json::Map<String, Value> {
        self.cr()["metadata"]["annotations"]
            .as_object()
            .cloned()
            .unwrap_or_default()
    }
}

#[test]
fn deleted_event_observes_the_departed_uid_without_replaying_a_pending_batch() {
    sim::run_local(async {
        for publish_status in [false, true] {
            let mut fixture = Fixture::new();
            let observed = Rc::new(RefCell::new(Vec::new()));
            let recorded = observed.clone();
            fixture.registry.on_event(
                fixture.resource.clone(),
                "raw",
                Filters::default(),
                handler_fn(move |args| {
                    recorded.borrow_mut().push(args.event_type.clone());
                    Box::pin(async { Ok(None) })
                }),
            );
            fixture.registry.on_create(
                fixture.resource.clone(),
                "create",
                Filters::default(),
                handler_fn(move |args| {
                    args.patch
                        .borrow_mut()
                        .set_annotation("pending", json!("true"));
                    Box::pin(async move { Ok(publish_status.then(|| json!({"done": true}))) })
                }),
            );
            let mut memory = fixture.memory();
            fixture.fake.cr_patch_failures.borrow_mut().push_back(400);
            assert!(
                fixture
                    .try_process(&mut memory, added(cr_body()))
                    .await
                    .is_err()
            );
            assert!(
                memory.remaining_patch.is_some(),
                "the failed batch is retained"
            );
            let departed = fixture.cr();
            let mut successor = cr_body();
            successor["metadata"]["uid"] = json!("uid-2");
            successor["metadata"]["resourceVersion"] = json!("10");
            fixture.fake.add_cr(NS, NAME, successor.clone());
            let writes = fixture.fake.patch_calls.borrow().len();

            fixture
                .process(
                    &mut memory,
                    RawEvent {
                        event_type: Some(WatchEventType::Deleted),
                        body: departed,
                    },
                )
                .await;

            assert_eq!(
                observed
                    .borrow()
                    .iter()
                    .map(|kind| kind.as_deref())
                    .collect::<Vec<_>>(),
                [Some("ADDED"), Some("DELETED")],
                "an observed Gone must not disappear behind retained publication"
            );
            assert!(
                memory.remaining_patch.is_none(),
                "a departed UID has no batch to publish"
            );
            assert_eq!(
                fixture.fake.patch_calls.borrow().len(),
                writes,
                "Gone must not replay a predecessor write against the replacement"
            );
            assert_eq!(fixture.cr(), successor);
        }
    });
}

/// Revoke authority after one successful write at a selected publication seam.
/// JSON status and body writes are distinct: either can complete while the next
/// phase must remain unissued until namespace authority recovers.
struct RevokeAfterWrite {
    fake: Rc<FakeApiserver>,
    claim: Rc<NamespaceClaim>,
    after: Cell<Option<PatchKind>>,
}

impl RevokeAfterWrite {
    fn new(fake: Rc<FakeApiserver>, claim: Rc<NamespaceClaim>, after: Option<PatchKind>) -> Self {
        Self {
            fake,
            claim,
            after: Cell::new(after),
        }
    }

    fn lease_body() -> Value {
        json!({
            "metadata": {"name": "aiperf-operator", "namespace": NS, "resourceVersion": "7"},
            "spec": {
                "holderIdentity": "op-2",
                "leaseDurationSeconds": 300,
                "acquireTime": "2026-10-26T00:00:00.000000Z",
                "renewTime": "2026-10-26T00:00:00.000000Z",
                "leaseTransitions": 0,
            }
        })
    }

    fn complete<'a>(
        &'a self,
        kind: PatchKind,
        request: std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>>,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
        Box::pin(async move {
            let outcome = request.await;
            if outcome.is_ok() && self.after.get() == Some(kind) {
                self.after.set(None);
                self.fake
                    .leases
                    .borrow_mut()
                    .insert(NS.to_owned(), Self::lease_body());
                self.claim.refresh_all().await;
            }
            outcome
        })
    }
}

impl reconcile::ResourceApi for RevokeAfterWrite {
    fn patch_merge<'a>(
        &'a self,
        namespace: Option<&'a str>,
        name: &'a str,
        patch: &'a Value,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
        self.complete(
            PatchKind::Merge,
            self.fake.patch_merge(namespace, name, patch),
        )
    }

    fn patch_merge_status<'a>(
        &'a self,
        namespace: Option<&'a str>,
        name: &'a str,
        patch: &'a Value,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
        self.complete(
            PatchKind::MergeStatus,
            self.fake.patch_merge_status(namespace, name, patch),
        )
    }

    fn patch_json<'a>(
        &'a self,
        namespace: Option<&'a str>,
        name: &'a str,
        ops: &'a [Value],
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
        self.complete(PatchKind::Json, self.fake.patch_json(namespace, name, ops))
    }

    fn patch_json_status<'a>(
        &'a self,
        namespace: Option<&'a str>,
        name: &'a str,
        ops: &'a [Value],
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
        self.complete(
            PatchKind::JsonStatus,
            self.fake.patch_json_status(namespace, name, ops),
        )
    }
}

async fn split_status_fixture() -> (
    Fixture,
    Rc<NamespaceClaim>,
    Rc<dyn reconcile::ResourceApi>,
    ResourceMemory,
    Rc<Cell<u32>>,
    Rc<Cell<bool>>,
) {
    let mut fixture = Fixture::new();
    let claim = Rc::new(NamespaceClaim::new(
        String::new(),
        300,
        fixture.fake.clone(),
        fixture.clock.clone(),
    ));
    claim.refresh_all().await;
    let owns = claim.owns_namespace_filter();
    fixture
        .registry
        .set_authority(owns.clone(), claim.namespace_authority_retry());
    let calls = Rc::new(Cell::new(0_u32));
    let handler_revoke = Rc::new(Cell::new(false));
    fixture.registry.on_update(
        fixture.resource.clone(),
        "on_timeout_update/spec.timeoutSeconds",
        Some(json_paths::parse_field("spec.timeoutSeconds")),
        Filters {
            when: Some(owns),
            ..Filters::default()
        },
        handler_fn({
            let calls = calls.clone();
            let claim = claim.clone();
            let fake = fixture.fake.clone();
            let handler_revoke = handler_revoke.clone();
            move |args| {
                let calls = calls.clone();
                let claim = claim.clone();
                let fake = fake.clone();
                let handler_revoke = handler_revoke.clone();
                Box::pin(async move {
                    calls.set(calls.get() + 1);
                    if handler_revoke.replace(false) {
                        fake.leases
                            .borrow_mut()
                            .insert(NS.to_owned(), RevokeAfterWrite::lease_body());
                        claim.refresh_all().await;
                    }
                    let generation = args.body["metadata"]["generation"].clone();
                    let mut patch = args.patch.borrow_mut();
                    patch.set_annotation("aiperf.nvidia.com/result", json!("ok"));
                    patch.set_status("observedGeneration", generation);
                    Ok(None)
                })
            }
        }),
    );
    let mut body = cr_body();
    body["metadata"]["generation"] = json!(1);
    body["spec"]["timeoutSeconds"] = json!(30);
    body["status"] = json!({"phase": "Completed"});
    let stored = aiperf_kube::operator::engine::essence::build_essence(
        &body,
        &fixture.registry.extra_fields(&fixture.resource),
        &fixture.settings.ignored_fields,
    );
    body["metadata"]["annotations"] = json!({
        "kopf.zalando.org/last-handled-configuration":
            aiperf_kube::operator::engine::essence::encode_essence(&stored),
    });
    body["metadata"]["resourceVersion"] = json!("2");
    body["metadata"]["generation"] = json!(2);
    body["spec"]["timeoutSeconds"] = json!(60);
    fixture.fake.add_cr(NS, NAME, body);
    let api: Rc<dyn reconcile::ResourceApi> = Rc::new(RevokeAfterWrite::new(
        fixture.fake.clone(),
        claim.clone(),
        None,
    ));
    let memory = ResourceMemory::new(Value::Null, true, fixture.clock.now_ns());
    (fixture, claim, api, memory, calls, handler_revoke)
}

async fn try_process_split(
    fixture: &Fixture,
    api: &Rc<dyn reconcile::ResourceApi>,
    memory: &mut ResourceMemory,
) -> Result<reconcile::ProcessOutcome, EngineError> {
    let body = fixture.cr();
    try_process_split_body(fixture, api, memory, body).await
}

async fn try_process_split_body(
    fixture: &Fixture,
    api: &Rc<dyn reconcile::ResourceApi>,
    memory: &mut ResourceMemory,
    body: Value,
) -> Result<reconcile::ProcessOutcome, EngineError> {
    process_resource_event(
        &fixture.registry,
        &fixture.settings,
        &fixture.resource,
        true,
        api,
        &fixture.sink,
        &fixture.clock,
        memory,
        modified(body),
        &TimerHost {
            status_subresource: true,
        },
        &Shutdown::default(),
    )
    .await
}

fn sync_split_essence(fixture: &Fixture, body: &mut Value) {
    let stored = aiperf_kube::operator::engine::essence::build_essence(
        body,
        &fixture.registry.extra_fields(&fixture.resource),
        &fixture.settings.ignored_fields,
    );
    body["metadata"]["annotations"]["kopf.zalando.org/last-handled-configuration"] = json!(
        aiperf_kube::operator::engine::essence::encode_essence(&stored)
    );
}

async fn process_split(
    fixture: &Fixture,
    api: &Rc<dyn reconcile::ResourceApi>,
    memory: &mut ResourceMemory,
) -> reconcile::ProcessOutcome {
    try_process_split(fixture, api, memory)
        .await
        .expect("split-status cycle")
}

fn advance_publication_retry(fixture: &Fixture, outcome: &reconcile::ProcessOutcome) {
    let delay = *outcome
        .delays
        .iter()
        .min()
        .expect("publication retry delay");
    assert!(delay > Duration::ZERO, "a rejected publication must yield");
    let delay_ns = i64::try_from(delay.as_nanos()).expect("retry duration fits the clock");
    fixture
        .sim
        .advance_to(fixture.clock.now_ns().saturating_add(delay_ns));
}

fn assert_write_guards(ops: &Value, uid: &str, resource_version: &str) {
    assert_eq!(
        ops[0],
        json!({"op": "test", "path": "/metadata/uid", "value": uid})
    );
    assert_eq!(
        ops[1],
        json!({
            "op": "test", "path": "/metadata/resourceVersion", "value": resource_version,
        })
    );
}

fn has_mutation_at(ops: &Value, path: &str) -> bool {
    ops.as_array()
        .expect("JSON operations")
        .iter()
        .any(|op| op["op"] != "test" && op["path"] == path)
}

/// Drive a cycle and every re-entry it provokes, the way the engine does:
/// each applied patch's returned body is the next cycle's event (kopf waits
/// for the patch's own MODIFIED watch event; same effect without the round
/// trip). Bounded so a handler that provokes a patch on every cycle fails
/// the test instead of hanging it.
async fn drain(fixture: &Fixture, memory: &mut ResourceMemory, event: RawEvent) {
    let mut event = event;
    for _ in 0..20 {
        let outcome = fixture.process(memory, event).await;
        match outcome.patched_body {
            Some(body) => event = modified(body),
            None => return,
        }
    }
    panic!("the re-entry chain did not settle within 20 cycles");
}

#[test]
fn create_installs_the_finalizer_before_any_handler_runs() {
    sim::run_local(async {
        let mut fixture = Fixture::new();
        let calls = Rc::new(Cell::new(0_u32));
        let seen = Rc::new(RefCell::new(Vec::new()));
        let seen_clone = seen.clone();
        fixture.registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(move |args: HandlerArgs| {
                let seen = seen_clone.clone();
                Box::pin(async move {
                    seen.borrow_mut().push(args.body.clone());
                    Ok(None)
                })
            }),
        );
        let calls_clone = calls.clone();
        fixture.registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create_2",
            Filters::default(),
            handler_fn(move |_args| {
                let calls = calls_clone.clone();
                Box::pin(async move {
                    calls.set(calls.get() + 1);
                    Ok(None)
                })
            }),
        );
        // kopf installs the finalizer only when a non-optional delete
        // handler (or a timer) requires it — register one, as the operator
        // does for every kind.
        fixture.registry.on_delete(
            ResourceSelector::aiperf_jobs(),
            "on_delete",
            false,
            Filters::default(),
            handler_fn(|_| Box::pin(async { Ok(None) })),
        );

        let mut memory = fixture.memory();
        // Cycle 1: the finalizer is installed INSTEAD of running handlers.
        let outcome = fixture.process(&mut memory, added(cr_body())).await;
        assert!(
            seen.borrow().is_empty(),
            "no handler runs on the finalizer cycle"
        );
        assert_eq!(calls.get(), 0);
        assert_eq!(
            fixture.fake.patch_kinds(NAME),
            vec![PatchKind::Json],
            "the finalizer install is a guarded JSON patch"
        );
        let ops = &fixture.fake.patch_calls_for(NAME, PatchKind::Json)[0];
        assert_eq!(ops[0]["op"], json!("test"));
        assert_eq!(ops[0]["path"], json!("/metadata/uid"));
        assert_eq!(ops[1]["op"], json!("test"));
        assert_eq!(ops[1]["path"], json!("/metadata/resourceVersion"));
        assert_eq!(ops[2]["path"], json!("/metadata/finalizers"));
        assert!(
            outcome
                .patched_body
                .as_ref()
                .expect("finalizer patch applied")["metadata"]["finalizers"]
                .as_array()
                .expect("finalizers")
                .contains(&json!("aiperf.nvidia.com/finalizer"))
        );

        // Cycle 2 (the finalizer patch's own event): kopf's default `asap`
        // lifecycle runs ONE handler per cycle — the first registered — and
        // the stored progress records' patch re-enters for the rest.
        let patched = outcome.patched_body.expect("patched");
        let outcome = fixture.process(&mut memory, modified(patched)).await;
        assert_eq!(
            seen.borrow().len(),
            1,
            "only the first registered handler runs in a cycle"
        );
        assert_eq!(calls.get(), 0, "the second handler waits for the re-entry");
        assert!(
            fixture
                .annotations()
                .contains_key("kopf.zalando.org/on_create"),
            "the cause is not done: progress records are stored"
        );
        assert_eq!(
            outcome.delays,
            vec![Duration::ZERO],
            "the unrun handler is immediately due"
        );
        // Cycle 3: the second handler runs against the patched body; the
        // cause completes, the records purge, the diff-base stores.
        let patched = outcome.patched_body.expect("records stored");
        let outcome = fixture.process(&mut memory, modified(patched)).await;
        assert_eq!(calls.get(), 1);
        assert!(outcome.delays.is_empty());
        let annotations = fixture.annotations();
        let essence = annotations
            .get("kopf.zalando.org/last-handled-configuration")
            .and_then(Value::as_str)
            .expect("diff-base stored");
        assert!(essence.ends_with('\n'));
        let decoded: Value = serde_json::from_str(essence).expect("essence parses");
        // System fields, status, and spec.inlineRecords are absent; with no
        // labels/annotations the metadata stanza drops out of the essence.
        assert!(decoded.get("metadata").is_none());
        assert!(decoded.get("status").is_none());
        assert!(decoded["spec"].get("inlineRecords").is_none());
        assert!(decoded["spec"]["benchmark"].is_object());
        // No kopf progress annotation survives a fully-succeeded cycle.
        assert!(
            annotations
                .keys()
                .all(|key| !key.starts_with("kopf.zalando.org/on_create")),
            "progress records purge on completion: {annotations:?}"
        );
        // Cycle 3: no essential change → no handler re-run.
        fixture.process(&mut memory, modified(fixture.cr())).await;
        assert_eq!(calls.get(), 1);
    });
}

#[test]
fn create_result_delivers_into_status_by_handler_id() {
    sim::run_local(async {
        let mut fixture = Fixture::new();
        fixture.registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(|_args| {
                Box::pin(async move { Ok(Some(json!({"jobSetName": "js", "workers": 2}))) })
            }),
        );
        let mut memory = fixture.memory();
        let outcome = fixture.process(&mut memory, added(cr_body())).await;
        let patched = outcome.patched_body.expect("finalizer applied");
        fixture.process(&mut memory, modified(patched)).await;
        assert_eq!(
            fixture.cr()["status"]["on_create"],
            json!({"jobSetName": "js", "workers": 2}),
            "kopf's deliver_results: handler result merges into status.<id>"
        );
    });
}

#[test]
fn temporary_error_retries_after_the_exact_delay_and_recovers() {
    sim::run_local(async {
        let mut fixture = Fixture::new();
        let attempts = Rc::new(Cell::new(0_u32));
        let attempts_clone = attempts.clone();
        fixture.registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(move |_args| {
                let attempts = attempts_clone.clone();
                Box::pin(async move {
                    attempts.set(attempts.get() + 1);
                    if attempts.get() == 1 {
                        return Err(HandlerError::temporary(
                            "not ready",
                            Duration::from_secs(30),
                        ));
                    }
                    Ok(None)
                })
            }),
        );

        let mut memory = fixture.memory();
        let outcome = fixture.process(&mut memory, added(cr_body())).await;
        let patched = outcome.patched_body.expect("finalizer applied");
        let outcome = fixture.process(&mut memory, modified(patched)).await;
        assert_eq!(attempts.get(), 1);
        // The retry is scheduled exactly at the handler's delay.
        assert_eq!(outcome.delays, vec![Duration::from_secs(30)]);
        // The retry state is observable on the object.
        let annotations = fixture.annotations();
        let record = annotations
            .get("kopf.zalando.org/on_create")
            .and_then(Value::as_str)
            .expect("progress record stored");
        let record: Value = serde_json::from_str(record).expect("record parses");
        assert_eq!(record["retries"], json!(1));
        assert_eq!(record["success"], json!(false));
        assert_eq!(record["failure"], json!(false));
        assert_eq!(record["message"], json!("not ready"));
        assert_eq!(record["purpose"], json!("create"));
        // The diff-base is NOT stored while the cause is incomplete.
        assert!(!annotations.contains_key("kopf.zalando.org/last-handled-configuration"));

        // Re-entering before the delay keeps the handler asleep.
        let outcome = fixture.process(&mut memory, modified(fixture.cr())).await;
        assert_eq!(attempts.get(), 1, "still sleeping");
        assert_eq!(outcome.delays, vec![Duration::from_secs(30)]);

        // After the delay, the handler re-runs and the state purges.
        fixture.sim.advance_to(30_000_000_000);
        let outcome = fixture.process(&mut memory, modified(fixture.cr())).await;
        assert_eq!(attempts.get(), 2);
        assert!(outcome.delays.is_empty());
        let annotations = fixture.annotations();
        assert!(!annotations.contains_key("kopf.zalando.org/on_create"));
        assert!(annotations.contains_key("kopf.zalando.org/last-handled-configuration"));
    });
}

#[test]
fn permanent_error_is_not_retried_and_stores_the_diffbase() {
    sim::run_local(async {
        let mut fixture = Fixture::new();
        let attempts = Rc::new(Cell::new(0_u32));
        let attempts_clone = attempts.clone();
        fixture.registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(move |_args| {
                let attempts = attempts_clone.clone();
                Box::pin(async move {
                    attempts.set(attempts.get() + 1);
                    Err(HandlerError::permanent("bad spec"))
                })
            }),
        );
        let mut memory = fixture.memory();
        let outcome = fixture.process(&mut memory, added(cr_body())).await;
        let patched = outcome.patched_body.expect("finalizer applied");
        let outcome = fixture.process(&mut memory, modified(patched)).await;
        assert_eq!(attempts.get(), 1);
        assert!(outcome.delays.is_empty(), "no retry for a permanent error");
        let annotations = fixture.annotations();
        assert!(
            annotations.contains_key("kopf.zalando.org/last-handled-configuration"),
            "a permanently failed cause is done and stores the diff-base"
        );
        // No re-run on the next event either (the cause is finished).
        fixture.process(&mut memory, modified(fixture.cr())).await;
        assert_eq!(attempts.get(), 1);
    });
}

#[test]
fn field_handler_fires_on_change_with_old_and_new() {
    sim::run_local(async {
        let mut fixture = Fixture::new();
        let seen = Rc::new(RefCell::new(Vec::new()));
        let seen_clone = seen.clone();
        fixture.registry.on_field(
            ResourceSelector::aiperf_jobs(),
            "on_phase/status.phase",
            FieldWatch {
                field: json_paths::parse_field("status.phase"),
                old: None,
                new: Some(aiperf_kube::operator::engine::registry::ValueFilter::Eq(
                    json!("Running"),
                )),
            },
            Filters::default(),
            handler_fn(move |args| {
                let seen = seen_clone.clone();
                Box::pin(async move {
                    seen.borrow_mut()
                        .push(((*args.old).clone(), (*args.new).clone()));
                    Ok(None)
                })
            }),
        );
        // Establish the diff-base first (no handlers registered for create,
        // so the first cycle only stores state... but the finalizer is not
        // required by field watchers alone).
        let mut memory = fixture.memory();
        fixture.process(&mut memory, added(cr_body())).await;
        assert!(seen.borrow().is_empty(), "no field, no fire");

        // An unrelated change does not fire the field watcher.
        let mut body = fixture.cr();
        body["spec"]["cancel"] = json!(false);
        fixture.process(&mut memory, modified(body)).await;
        assert!(seen.borrow().is_empty());

        // The watched change fires with reduced old/new.
        let mut body = fixture.cr();
        body["status"] = json!({"phase": "Running"});
        fixture.process(&mut memory, modified(body)).await;
        let seen = seen.borrow();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].0, None, "old absent (field was not in the essence)");
        assert_eq!(seen[0].1, Some(json!("Running")));
    });
}

#[test]
fn delete_runs_handlers_then_releases_the_finalizer_in_one_apply() {
    sim::run_local(async {
        let mut fixture = Fixture::new();
        let deleted = Rc::new(Cell::new(false));
        let deleted_clone = deleted.clone();
        fixture.registry.on_delete(
            ResourceSelector::aiperf_jobs(),
            "on_delete",
            false,
            Filters::default(),
            handler_fn(move |_args| {
                let deleted = deleted_clone.clone();
                Box::pin(async move {
                    deleted.set(true);
                    Ok(None)
                })
            }),
        );
        // The object was handled before (diff-base present) and is now
        // deleting with the finalizer attached.
        let mut body = cr_body();
        body["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:00:00Z");
        body["metadata"]["finalizers"] = json!(["aiperf.nvidia.com/finalizer"]);
        body["metadata"]["annotations"] = json!({
            "kopf.zalando.org/last-handled-configuration": "{\"spec\":{\"benchmark\":{\"endpoint\":{\"urls\":[\"http://x\"]}}}}\n",
        });
        fixture.fake.add_cr(NS, NAME, body.clone());
        let mut memory = fixture.memory();
        let outcome = fixture.process(&mut memory, modified(body)).await;
        assert!(deleted.get(), "delete handler ran");
        assert!(outcome.delays.is_empty());
        // The clean checkpoint is a no-op. The sole request removes the
        // finalizer under both incarnation and snapshot guards.
        assert_eq!(fixture.fake.patch_kinds(NAME), vec![PatchKind::Json]);
        assert_eq!(
            fixture.fake.patch_calls_for(NAME, PatchKind::Json),
            vec![json!([
                {"op":"test", "path":"/metadata/uid", "value":"uid-1"},
                {"op":"test", "path":"/metadata/resourceVersion", "value":"1"},
                {"op":"remove", "path":"/metadata/finalizers"}
            ])]
        );
        assert!(
            fixture.fake.get_cr(NS, NAME).is_none(),
            "the last finalizer's removal deletes the object (as the apiserver would)"
        );
    });
}

#[test]
fn delete_with_a_failing_handler_keeps_the_finalizer_until_done() {
    sim::run_local(async {
        let mut fixture = Fixture::new();
        let attempts = Rc::new(Cell::new(0_u32));
        let attempts_clone = attempts.clone();
        fixture.registry.on_delete(
            ResourceSelector::aiperf_jobs(),
            "on_delete",
            false,
            Filters::default(),
            handler_fn(move |_args| {
                let attempts = attempts_clone.clone();
                Box::pin(async move {
                    attempts.set(attempts.get() + 1);
                    if attempts.get() == 1 {
                        return Err(HandlerError::temporary(
                            "cleanup busy",
                            Duration::from_secs(5),
                        ));
                    }
                    Ok(None)
                })
            }),
        );
        let mut body = cr_body();
        body["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:00:00Z");
        body["metadata"]["finalizers"] = json!(["aiperf.nvidia.com/finalizer"]);
        fixture.fake.add_cr(NS, NAME, body.clone());
        let mut memory = fixture.memory();
        let outcome = fixture.process(&mut memory, modified(body.clone())).await;
        assert_eq!(attempts.get(), 1);
        assert_eq!(outcome.delays, vec![Duration::from_secs(5)]);
        assert!(
            !fixture
                .fake
                .patch_calls_for(NAME, PatchKind::Json)
                .iter()
                .any(|ops| ops
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|op| op["op"] != "test" && op["path"] == "/metadata/finalizers")),
            "the finalizer is NOT released while the delete handler retries"
        );
        assert!(
            fixture.cr()["metadata"]["finalizers"]
                .as_array()
                .expect("finalizers")
                .contains(&json!("aiperf.nvidia.com/finalizer"))
        );

        fixture.sim.advance_to(5_000_000_000);
        let outcome = fixture.process(&mut memory, modified(fixture.cr())).await;
        assert_eq!(attempts.get(), 2);
        assert!(outcome.delays.is_empty());
        // Merge (retry state), merge (purge + diffbase store), then the
        // guarded finalizer release.
        assert_eq!(
            fixture.fake.patch_kinds(NAME),
            vec![PatchKind::Json, PatchKind::Json, PatchKind::Json]
        );
    });
}

#[test]
fn patch_application_order_is_status_then_checkpoint_then_finalizers() {
    sim::run_local(async {
        let mut fixture = Fixture::new();
        // A delete handler that also writes status: the same apply carries
        // guarded status, checkpoint and finalizer writes in publication order.
        fixture.registry.on_delete(
            ResourceSelector::aiperf_jobs(),
            "on_delete",
            false,
            Filters::default(),
            handler_fn(|args| {
                Box::pin(async move {
                    args.patch
                        .borrow_mut()
                        .set_status("phase", json!("Cancelled"));
                    Ok(None)
                })
            }),
        );
        let mut body = cr_body();
        body["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:00:00Z");
        body["metadata"]["finalizers"] = json!(["aiperf.nvidia.com/finalizer"]);
        fixture.fake.add_cr(NS, NAME, body.clone());
        let mut memory = fixture.memory();
        fixture.process(&mut memory, modified(body)).await;
        assert_eq!(
            fixture.fake.patch_kinds(NAME),
            vec![PatchKind::JsonStatus, PatchKind::Json, PatchKind::Json],
            "guarded status, then the progress checkpoint, then finalizer release"
        );
        // The guarded status-subresource write landed before the
        // object finalized away.
        let status_calls = fixture.fake.patch_calls_for(NAME, PatchKind::JsonStatus);
        assert!(
            status_calls[0]
                .as_array()
                .unwrap()
                .iter()
                .any(
                    |op| (op["path"] == "/status" && op["value"]["phase"] == "Cancelled")
                        || (op["path"] == "/status/phase" && op["value"] == "Cancelled")
                )
        );
    });
}

// A terminal job has no unconditional monitor tick to repair a lost
// observedGeneration, so recovery must replay the pending status itself.
#[test]
fn denied_status_replays_once_after_same_incarnation_authority_recovery() {
    sim::run_local(async {
        let (fixture, claim, api, mut memory, calls, handler_revoke) = split_status_fixture().await;
        handler_revoke.set(true);
        let outcome = process_split(&fixture, &api, &mut memory).await;
        assert_eq!(calls.get(), 1);
        assert_eq!(outcome.delays, vec![claim.renew_interval()]);
        assert!(!memory.fully_handled_once);
        let body = fixture.cr();
        assert!(
            body["metadata"]["annotations"]
                .get("aiperf.nvidia.com/result")
                .is_none()
        );
        assert!(body["status"].get("observedGeneration").is_none());
        let remaining = memory.remaining_patch.as_ref().expect("pending status");
        assert!(remaining.overlay.get("status").is_some());
        assert_eq!(remaining.incarnation_uid.as_deref(), Some("uid-1"));
        assert_eq!(remaining.fence_uid, None);
        assert!(
            fixture.fake.patch_calls.borrow().is_empty(),
            "status denial also withholds the checkpoint"
        );

        fixture.fake.leases.borrow_mut().remove(NS);
        claim.refresh_all().await;
        let cached = fixture.cr();
        *fixture.fake.json_status_patch_conflicts.borrow_mut() = 1;
        let rejected = try_process_split_body(&fixture, &api, &mut memory, cached.clone())
            .await
            .expect("an optimistic conflict receives a bounded publication retry");
        assert!(
            memory.remaining_patch.is_some(),
            "the rejected replay retains both overlays"
        );
        assert!(!memory.fully_handled_once);
        assert_eq!(
            memory.latest_body.borrow()["metadata"]["resourceVersion"],
            json!("2")
        );
        assert_eq!(
            fixture.cr(),
            cached,
            "the rejected status is atomic and publishes no checkpoint"
        );
        assert_eq!(
            fixture
                .fake
                .patch_calls_for(NAME, PatchKind::JsonStatus)
                .len(),
            1
        );
        assert!(
            fixture
                .fake
                .patch_calls_for(NAME, PatchKind::Json)
                .is_empty()
        );
        let waiting = process_split(&fixture, &api, &mut memory).await;
        assert!(!waiting.delays.is_empty());
        assert_eq!(
            fixture.fake.patch_calls.borrow().len(),
            1,
            "watch pressure cannot bypass the retry deadline"
        );

        advance_publication_retry(&fixture, &rejected);
        let recovered = memory.latest_body.borrow().clone();
        let _ = try_process_split_body(&fixture, &api, &mut memory, recovered)
            .await
            .expect("guarded replay");
        assert_eq!(calls.get(), 1, "the completed handler does not rerun");
        assert_eq!(fixture.cr()["status"]["observedGeneration"], json!(2));
        assert_eq!(
            fixture.cr()["metadata"]["annotations"]["aiperf.nvidia.com/result"],
            json!("ok")
        );
        assert_eq!(
            fixture.fake.patch_kinds(NAME),
            vec![
                PatchKind::JsonStatus,
                PatchKind::JsonStatus,
                PatchKind::Json
            ]
        );
        let checkpoint = fixture.fake.patch_calls_for(NAME, PatchKind::Json);
        assert_write_guards(&checkpoint[0], "uid-1", "3");
        assert!(has_mutation_at(
            &checkpoint[0],
            "/metadata/annotations/aiperf.nvidia.com~1result"
        ));
        assert!(has_mutation_at(
            &checkpoint[0],
            "/metadata/annotations/kopf.zalando.org~1last-handled-configuration"
        ));
        let status_writes = fixture.fake.patch_calls_for(NAME, PatchKind::JsonStatus);
        assert_eq!(
            status_writes.len(),
            2,
            "one rejected replay and one success"
        );
        for patch in &status_writes {
            assert_write_guards(patch, "uid-1", "2");
            for operation in patch.as_array().expect("status operations") {
                let path = operation["path"].as_str().expect("operation path");
                assert!(
                    path.starts_with("/metadata/") || path.starts_with("/status/"),
                    "operation targets the wrong object level: {path}"
                );
            }
        }
        assert!(
            status_writes
                .iter()
                .any(|ops| has_mutation_at(ops, "/status/observedGeneration"))
        );
        assert!(memory.remaining_patch.is_none());
        assert!(memory.fully_handled_once);
        assert_eq!(
            memory.latest_body.borrow()["metadata"]["resourceVersion"],
            json!("4")
        );
        // The newly published result annotation can require one essence-only
        // checkpoint. It must not repeat either the result mutation or status.
        drain(&fixture, &mut memory, modified(fixture.cr())).await;
        assert_eq!(calls.get(), 1);
        assert_eq!(
            fixture
                .fake
                .patch_calls_for(NAME, PatchKind::JsonStatus)
                .len(),
            2
        );
        let checkpoints = fixture.fake.patch_calls_for(NAME, PatchKind::Json);
        assert!(
            checkpoints[1..].iter().all(|ops| {
                !has_mutation_at(ops, "/metadata/annotations/aiperf.nvidia.com~1result")
            }),
            "later essence bookkeeping does not replay the result"
        );
    });
}

#[test]
fn ordinary_status_success_preserves_latest_body_for_finalizer_retry() {
    for already_observed in [false, true] {
        sim::run_local(async move {
            let (mut fixture, claim, api, mut memory, calls, ..) = split_status_fixture().await;
            fixture.registry.on_delete(
                fixture.resource.clone(),
                "delete_status",
                false,
                Filters {
                    when: Some(claim.owns_namespace_filter()),
                    ..Filters::default()
                },
                handler_fn({
                    let calls = calls.clone();
                    move |args| {
                        let calls = calls.clone();
                        Box::pin(async move {
                            calls.set(calls.get() + 1);
                            let generation = args.body["metadata"]["generation"].clone();
                            args.patch
                                .borrow_mut()
                                .set_status("observedGeneration", generation);
                            Ok(None)
                        })
                    }
                }),
            );
            let mut deleting = fixture.cr();
            deleting["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:00:00Z");
            deleting["metadata"]["resourceVersion"] = json!("5");
            deleting["metadata"]["finalizers"] = json!(["aiperf.nvidia.com/finalizer"]);
            if already_observed {
                deleting["status"]["observedGeneration"] = json!(2);
                // Any status request, including a test-only no-op, would fail.
                fixture
                    .fake
                    .cr_status_patch_failures
                    .borrow_mut()
                    .push_back(400);
            }
            fixture.fake.add_cr(NS, NAME, deleting);
            *fixture.fake.json_patch_conflicts.borrow_mut() = 1;
            let rejected = try_process_split(&fixture, &api, &mut memory)
                .await
                .expect("the finalizer conflict gets a bounded retry");
            assert_eq!(calls.get(), 1);
            let expected_status_calls = usize::from(!already_observed);
            assert_eq!(
                fixture
                    .fake
                    .patch_calls_for(NAME, PatchKind::JsonStatus)
                    .len(),
                expected_status_calls
            );
            let expected_rv = if already_observed { "6" } else { "7" };
            assert_eq!(
                memory.latest_body.borrow()["metadata"]["resourceVersion"],
                json!(expected_rv),
                "each successful status/checkpoint phase advances the replay guard before finalizer failure"
            );
            let durable = fixture.cr();
            assert_eq!(durable["status"]["observedGeneration"], json!(2));
            assert_eq!(
                durable["metadata"]["finalizers"],
                json!([fixture.settings.finalizer])
            );
            let remaining = memory.remaining_patch.as_ref().expect("pending finalizer");
            assert!(remaining.overlay.as_object().expect("overlay").is_empty());
            assert!(!remaining.fns.is_empty());
            let calls_before_wait = fixture.fake.patch_calls.borrow().len();
            let _ = process_split(&fixture, &api, &mut memory).await;
            assert_eq!(
                fixture.fake.patch_calls.borrow().len(),
                calls_before_wait,
                "a later watch event cannot bypass the finalizer retry deadline"
            );

            advance_publication_retry(&fixture, &rejected);
            let cached = memory.latest_body.borrow().clone();
            let _ = try_process_split_body(&fixture, &api, &mut memory, cached)
                .await
                .expect("cached finalizer retry");
            assert!(memory.remaining_patch.is_none());
            assert_eq!(
                fixture
                    .fake
                    .patch_calls_for(NAME, PatchKind::JsonStatus)
                    .len(),
                expected_status_calls,
                "neither successful nor identical status is requested again"
            );
            if already_observed {
                assert_eq!(
                    fixture.fake.cr_status_patch_failures.borrow().len(),
                    1,
                    "the status rejection stays unused: no test-only request was made"
                );
            }
            let body_writes = fixture.fake.patch_calls_for(NAME, PatchKind::Json);
            assert_eq!(
                body_writes.len(),
                3,
                "one checkpoint, one rejected release and one successful release"
            );
            assert_write_guards(&body_writes[1], "uid-1", expected_rv);
            assert_write_guards(&body_writes[2], "uid-1", expected_rv);
            assert!(fixture.fake.get_cr(NS, NAME).is_none());
            assert_eq!(
                calls.get(),
                1,
                "the retained publication completes before cleanup effects repeat"
            );
        });
    }
}

#[test]
fn authority_loss_after_status_or_checkpoint_withholds_the_next_publication_phase() {
    for after in [PatchKind::JsonStatus, PatchKind::Json] {
        sim::run_local(async move {
            let (mut fixture, claim, _api, mut memory, calls, ..) = split_status_fixture().await;
            fixture.registry.on_delete(
                fixture.resource.clone(),
                "delete_status",
                false,
                Filters {
                    when: Some(claim.owns_namespace_filter()),
                    ..Filters::default()
                },
                handler_fn({
                    let calls = calls.clone();
                    move |args| {
                        let calls = calls.clone();
                        Box::pin(async move {
                            calls.set(calls.get() + 1);
                            args.patch
                                .borrow_mut()
                                .set_status("observedGeneration", json!(2));
                            Ok(None)
                        })
                    }
                }),
            );
            let api: Rc<dyn reconcile::ResourceApi> = Rc::new(RevokeAfterWrite::new(
                fixture.fake.clone(),
                claim.clone(),
                Some(after),
            ));
            let mut deleting = fixture.cr();
            deleting["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:00:00Z");
            deleting["metadata"]["resourceVersion"] = json!("5");
            deleting["metadata"]["finalizers"] = json!([fixture.settings.finalizer]);
            fixture.fake.add_cr(NS, NAME, deleting);
            let outcome = process_split(&fixture, &api, &mut memory).await;
            assert_eq!(calls.get(), 1);
            assert!(!claim.owns(NS));
            assert_eq!(outcome.delays, vec![claim.renew_interval()]);
            assert!(!memory.fully_handled_once);
            assert_eq!(fixture.cr()["status"]["observedGeneration"], json!(2));
            assert_eq!(
                fixture.cr()["metadata"]["finalizers"],
                json!([fixture.settings.finalizer])
            );
            let body_writes = fixture.fake.patch_calls_for(NAME, PatchKind::Json);
            assert_eq!(body_writes.len(), usize::from(after == PatchKind::Json));
            assert!(
                !body_writes
                    .iter()
                    .any(|ops| has_mutation_at(ops, "/metadata/finalizers")),
                "authority loss prevents even issuing the finalizer request"
            );
            let expected_rv = if after == PatchKind::JsonStatus {
                "6"
            } else {
                "7"
            };
            assert_eq!(
                memory.latest_body.borrow()["metadata"]["resourceVersion"],
                json!(expected_rv)
            );
            assert!(memory.remaining_patch.is_some());

            fixture.fake.leases.borrow_mut().remove(NS);
            claim.refresh_all().await;
            let _ = process_split(&fixture, &api, &mut memory).await;
            if after == PatchKind::JsonStatus {
                assert_eq!(
                    calls.get(),
                    1,
                    "finish the status-published checkpoint first"
                );
                assert!(
                    fixture.fake.get_cr(NS, NAME).is_some(),
                    "the stale release was discarded"
                );
                let _ = process_split(&fixture, &api, &mut memory).await;
            }
            assert_eq!(
                calls.get(),
                2,
                "a new authority epoch recomputes deletion cleanup before release"
            );
            assert_eq!(
                fixture
                    .fake
                    .patch_calls_for(NAME, PatchKind::JsonStatus)
                    .len(),
                1,
                "fresh cleanup's identical status issues no request"
            );
            assert!(memory.remaining_patch.is_none());
            assert!(fixture.fake.get_cr(NS, NAME).is_none());
        });
    }
}

#[test]
fn pending_body_replay_is_guarded_for_a_successor_incarnation() {
    sim::run_local(async {
        let (fixture, claim, _api, mut memory, calls, ..) = split_status_fixture().await;
        let api: Rc<dyn reconcile::ResourceApi> = Rc::new(RevokeAfterWrite::new(
            fixture.fake.clone(),
            claim.clone(),
            Some(PatchKind::JsonStatus),
        ));
        let _ = process_split(&fixture, &api, &mut memory).await;
        assert_eq!(calls.get(), 1, "the handler stages pending body work");
        let mut cached = fixture.cr();
        assert_eq!(
            cached["status"]["observedGeneration"],
            json!(2),
            "status precedes the denied checkpoint"
        );
        assert!(
            cached["metadata"]["annotations"]
                .get("aiperf.nvidia.com/result")
                .is_none()
        );
        let remaining = memory.remaining_patch.as_ref().expect("pending body");
        assert_eq!(remaining.incarnation_uid.as_deref(), Some("uid-1"));
        // Isolate remainder replay from the producer's genuine Update cause.
        sync_split_essence(&fixture, &mut cached);
        let mut successor = cached.clone();
        successor["metadata"]["uid"] = json!("uid-2");
        successor["metadata"]["resourceVersion"] = json!("100");
        successor["status"]
            .as_object_mut()
            .expect("status")
            .remove("observedGeneration");
        fixture.fake.add_cr(NS, NAME, successor.clone());
        fixture.fake.leases.borrow_mut().remove(NS);
        claim.refresh_all().await;
        let rejected = try_process_split_body(&fixture, &api, &mut memory, cached)
            .await
            .expect("the successor rejects body replay and schedules a bounded retry");
        assert!(rejected.delays.iter().any(|delay| *delay > Duration::ZERO));
        assert!(memory.remaining_patch.is_some());
        assert_eq!(fixture.fake.patch_calls_for(NAME, PatchKind::Json).len(), 1);
        assert_eq!(
            fixture.cr(),
            successor,
            "the UID guard rejects all checkpoint mutations atomically"
        );
        let _ = process_split(&fixture, &api, &mut memory).await;
        assert_eq!(calls.get(), 1);
        assert!(
            memory.remaining_patch.is_none(),
            "observing the successor discards the old batch even during backoff"
        );
        assert_eq!(fixture.fake.patch_calls_for(NAME, PatchKind::Json).len(), 1);
        assert_eq!(
            fixture
                .fake
                .patch_calls_for(NAME, PatchKind::JsonStatus)
                .len(),
            1,
            "the old status was not replayed over the successor"
        );
        assert_eq!(fixture.cr(), successor);
    });
}

#[test]
fn pending_status_is_discarded_for_a_successor_incarnation() {
    sim::run_local(async {
        let (fixture, claim, api, mut memory, calls, handler_revoke) = split_status_fixture().await;
        handler_revoke.set(true);
        let _ = process_split(&fixture, &api, &mut memory).await;
        assert_eq!(calls.get(), 1);
        assert!(memory.remaining_patch.is_some());
        assert!(fixture.fake.patch_calls.borrow().is_empty());
        let mut cached = fixture.cr();
        sync_split_essence(&fixture, &mut cached);
        let mut successor = cached.clone();
        successor["metadata"]["uid"] = json!("uid-2");
        successor["metadata"]["resourceVersion"] = json!("100");
        fixture.fake.add_cr(NS, NAME, successor.clone());
        fixture.fake.leases.borrow_mut().remove(NS);
        claim.refresh_all().await;
        let rejected = try_process_split_body(&fixture, &api, &mut memory, cached)
            .await
            .expect("the successor rejects status replay and schedules a bounded retry");
        assert!(rejected.delays.iter().any(|delay| *delay > Duration::ZERO));
        assert!(memory.remaining_patch.is_some());
        assert_eq!(
            fixture.cr(),
            successor,
            "a status UID rejection cannot publish the body checkpoint either"
        );
        assert!(
            fixture
                .fake
                .patch_calls_for(NAME, PatchKind::Json)
                .is_empty()
        );
        let _ = process_split(&fixture, &api, &mut memory).await;
        assert_eq!(calls.get(), 1, "no stale handler or body phase replays");
        assert!(fixture.cr()["status"].get("observedGeneration").is_none());
        assert_eq!(
            fixture
                .fake
                .patch_calls_for(NAME, PatchKind::JsonStatus)
                .len(),
            1
        );
        assert!(memory.remaining_patch.is_none());
        assert_eq!(fixture.cr(), successor);
    });
}

#[test]
fn a_422_on_the_finalizer_patch_carries_the_transform_to_the_next_cycle() {
    sim::run_local(async {
        let mut fixture = Fixture::new();
        fixture.registry.on_delete(
            ResourceSelector::aiperf_jobs(),
            "on_delete",
            false,
            Filters::default(),
            handler_fn(|_| Box::pin(async { Ok(None) })),
        );
        let mut body = cr_body();
        body["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:00:00Z");
        body["metadata"]["finalizers"] = json!(["aiperf.nvidia.com/finalizer"]);
        fixture.fake.add_cr(NS, NAME, body.clone());
        // The rival won the race: the JSON patch's resourceVersion test fails.
        *fixture.fake.json_patch_conflicts.borrow_mut() = 1;
        let mut memory = fixture.memory();
        let outcome = fixture.process(&mut memory, modified(body)).await;
        assert!(!outcome.delays.is_empty());
        assert!(
            memory.remaining_patch.is_some(),
            "the finalizer transform carries over"
        );
        assert!(
            fixture.cr()["metadata"]["finalizers"]
                .as_array()
                .expect("finalizers")
                .contains(&json!("aiperf.nvidia.com/finalizer")),
            "still blocked"
        );
        // The next cycle retries the transform and releases.
        let current = fixture.fake.get_cr(NS, NAME).expect("still deleting");
        fixture.sim.advance_to(1_000_000_000);
        let outcome = fixture.process(&mut memory, modified(current)).await;
        assert!(!outcome.delays.is_empty());
        assert!(memory.remaining_patch.is_none());
        assert!(
            fixture.fake.get_cr(NS, NAME).is_none(),
            "finalized away after the retried release"
        );
    });
}

#[test]
fn an_unowned_namespace_is_blind_no_finalizer_no_state() {
    sim::run_local(async {
        let mut fixture = Fixture::new();
        // Register everything behind the ownership gate; the claim owns nothing.
        let claims = Rc::new(NamespaceClaim::new(
            "scoped-operator".to_owned(),
            300,
            fixture.fake.clone(),
            fixture.clock.clone(),
        ));
        let filter = claims.owns_namespace_filter();
        let filters = Filters {
            when: Some(filter),
            ..Filters::default()
        };
        let calls = Rc::new(Cell::new(0_u32));
        let calls_clone = calls.clone();
        fixture.registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            filters,
            handler_fn(move |_| {
                let calls = calls_clone.clone();
                Box::pin(async move {
                    calls.set(calls.get() + 1);
                    Ok(None)
                })
            }),
        );
        let mut memory = fixture.memory();
        let outcome = fixture.process(&mut memory, added(cr_body())).await;
        assert_eq!(calls.get(), 0, "unowned namespaces run no handlers");
        assert!(
            fixture.fake.patch_kinds(NAME).is_empty(),
            "blind objects store no state and get no finalizer"
        );
        assert!(outcome.patched_body.is_none());
        // The scoped operator's cache-miss default is "not owned".
        assert!(!claims.owns(NS));
    });
}

#[test]
fn timers_follow_current_filters_and_restart_only_after_exit() {
    sim::run_local(async {
        let mut fixture = Fixture::new();
        let ticks = Rc::new(Cell::new(0));
        let calls = ticks.clone();
        fixture.registry.on_timer(
            fixture.resource.clone(),
            "filtered_timer",
            TimerTiming {
                initial_delay: Some(Duration::from_secs(5)),
                interval: Some(Duration::from_secs(10)),
                idle: None,
            },
            Filters {
                when: Some(Rc::new(|ctx| ctx.body["spec"]["enabled"] == json!(true))),
                ..Filters::default()
            },
            handler_fn(move |_| {
                let calls = calls.clone();
                Box::pin(async move {
                    calls.set(calls.get() + 1);
                    Ok(None)
                })
            }),
        );
        let mut memory = fixture.memory();
        fixture.process(&mut memory, added(fixture.cr())).await;
        assert!(
            memory.timers.is_empty(),
            "never-matched timer is not started or stopped"
        );

        let mut body = fixture.cr();
        body["spec"]["enabled"] = json!(true);
        fixture.fake.add_cr(NS, NAME, body.clone());
        fixture.process(&mut memory, modified(body)).await;
        sim::settle().await;
        assert_eq!(memory.timers.len(), 1, "newly matching timer starts");
        fixture.sim.advance_to(3_000_000_000);
        fixture.process(&mut memory, modified(fixture.cr())).await;
        fixture.sim.advance_to(5_000_000_000);
        sim::settle().await;
        assert_eq!(
            ticks.get(),
            1,
            "still-matching timer keeps its original schedule"
        );

        let mut body = fixture.cr();
        body["spec"]["enabled"] = json!(false);
        fixture.fake.add_cr(NS, NAME, body.clone());
        let outcome = fixture.process(&mut memory, modified(body)).await;
        assert!(
            memory.timers.is_empty(),
            "mismatching sleeper exits on the next pass"
        );
        assert!(outcome.delays.is_empty(), "instant exit needs no polling");
        fixture.sim.advance_to(15_000_000_000);
        sim::settle().await;
        assert_eq!(ticks.get(), 1, "stopped timer does not tick");

        let mut body = fixture.cr();
        body["spec"]["enabled"] = json!(true);
        fixture.fake.add_cr(NS, NAME, body.clone());
        fixture.process(&mut memory, modified(body)).await;
        sim::settle().await;
        fixture.sim.advance_to(20_000_000_000);
        sim::settle().await;
        assert_eq!(ticks.get(), 2, "filter-stopped timer may start again");
        memory.timers["filtered_timer"].stop();
        sim::settle().await;
    });
}

#[test]
fn mismatching_timer_finishes_its_inflight_handler_before_restarting() {
    assert_inflight_timer_restarts(Some(Duration::from_secs(10)));
}

#[test]
fn mismatching_one_shot_finishes_its_inflight_handler_before_restarting() {
    assert_inflight_timer_restarts(None);
}

fn assert_inflight_timer_restarts(interval: Option<Duration>) {
    sim::run_local(async move {
        let mut fixture = Fixture::new();
        fixture.registry.on_timer(
            fixture.resource.clone(),
            "completed",
            TimerTiming {
                initial_delay: None,
                interval: None,
                idle: None,
            },
            Filters::default(),
            handler_fn(|_| Box::pin(async { Ok(None) })),
        );
        let enabled = Rc::new(Cell::new(true));
        let filter = enabled.clone();
        let release = Rc::new(tokio::sync::Notify::new());
        let gate = release.clone();
        let ticks = Rc::new(Cell::new(0));
        let calls = ticks.clone();
        fixture.registry.on_timer(
            fixture.resource.clone(),
            "inflight",
            TimerTiming {
                initial_delay: None,
                interval,
                idle: None,
            },
            Filters {
                when: Some(Rc::new(move |_| filter.get())),
                ..Filters::default()
            },
            handler_fn(move |_| {
                let calls = calls.clone();
                let gate = gate.clone();
                Box::pin(async move {
                    calls.set(calls.get() + 1);
                    gate.notified().await;
                    Ok(None)
                })
            }),
        );
        let mut memory = fixture.memory();
        fixture.process(&mut memory, added(fixture.cr())).await;
        sim::settle().await;
        assert_eq!(ticks.get(), 1);
        assert!(reconcile::is_deletion_blocked(
            &fixture.cr(),
            &fixture.settings.finalizer
        ));
        enabled.set(false);
        let outcome = fixture.process(&mut memory, modified(fixture.cr())).await;
        assert_eq!(outcome.delays, vec![CANCELLATION_POLLING]);
        assert!(memory.timers["completed"].forever_stopped());
        assert!(
            !reconcile::is_deletion_blocked(&fixture.cr(), &fixture.settings.finalizer),
            "an exiting mismatching timer cannot make a completed matching timer require a finalizer"
        );
        assert!(
            !memory.timers["inflight"].exited(),
            "handler is not forcibly cancelled"
        );
        enabled.set(true);
        fixture.process(&mut memory, modified(fixture.cr())).await;
        sim::settle().await;
        assert_eq!(
            ticks.get(),
            1,
            "no duplicate while previous invocation exits"
        );
        release.notify_one();
        sim::settle().await;
        assert!(memory.timers["inflight"].exited());
        fixture.process(&mut memory, modified(fixture.cr())).await;
        sim::settle().await;
        assert_eq!(
            ticks.get(),
            2,
            "exited filter-stopped timer is reaped and restarted"
        );
        memory.timers["inflight"].stop();
        release.notify_one();
        sim::settle().await;
    });
}

#[test]
fn completed_one_shot_timer_is_not_restarted_after_filter_changes() {
    sim::run_local(async {
        let mut fixture = Fixture::new();
        let enabled = Rc::new(Cell::new(true));
        let filter = enabled.clone();
        let ticks = Rc::new(Cell::new(0));
        let calls = ticks.clone();
        fixture.registry.on_timer(
            fixture.resource.clone(),
            "one_shot",
            TimerTiming {
                initial_delay: None,
                interval: None,
                idle: None,
            },
            Filters {
                when: Some(Rc::new(move |_| filter.get())),
                ..Filters::default()
            },
            handler_fn(move |_| {
                let calls = calls.clone();
                Box::pin(async move {
                    calls.set(calls.get() + 1);
                    Ok(None)
                })
            }),
        );
        let mut memory = fixture.memory();
        fixture.process(&mut memory, added(fixture.cr())).await;
        sim::settle().await;
        assert!(memory.timers["one_shot"].forever_stopped());
        enabled.set(false);
        fixture.process(&mut memory, modified(fixture.cr())).await;
        enabled.set(true);
        fixture.process(&mut memory, modified(fixture.cr())).await;
        sim::settle().await;
        assert_eq!(ticks.get(), 1, "natural exit stays forever stopped");
    });
}

#[test]
fn a_handlerless_resume_logs_the_initial_listing_cycle() {
    // The resume/initial-listing boundary is where an operator restart
    // becomes visible per object: kopf logs nothing for a handler-less
    // resume, which makes operator restarts invisible at INFO.
    sim::run_local(async {
        let logs = crate::operator_engine_integration::logs::LogCapture::default();
        let _guard = logs.install();
        let mut fixture = Fixture::new();
        // A registered create handler passes the prematch gate without
        // matching the resume cause, so the resume runs handler-less.
        fixture.registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(|_| Box::pin(async { Ok(None) })),
        );
        // Pre-existing object whose stored diff-base matches the body: the
        // first sighting (kopf's `type: None` listing event) is a Resume.
        let mut body = cr_body();
        body["metadata"]["annotations"] = json!({
            "kopf.zalando.org/last-handled-configuration": "{\"spec\":{\"benchmark\":{\"endpoint\":{\"urls\":[\"http://x\"]}}}}\n",
        });
        fixture.fake.add_cr(NS, NAME, body.clone());
        let mut memory = ResourceMemory::new(Value::Null, true, fixture.clock.now_ns());
        fixture
            .process(
                &mut memory,
                RawEvent {
                    event_type: None,
                    body,
                },
            )
            .await;
        assert_eq!(
            logs.count("resumed a pre-existing object"),
            1,
            "the initial-listing resume is visible at INFO"
        );

        // A completed resume flips `fully_handled_once`; the next identical
        // cycle is a Noop and must not re-log.
        fixture.process(&mut memory, modified(fixture.cr())).await;
        assert_eq!(
            logs.count("resumed a pre-existing object"),
            1,
            "a Noop cycle does not re-log the resume"
        );
    });
}

#[test]
fn a_failed_diffbase_fetch_does_not_permanently_disable_timers() {
    // The `?` on `fetch_essence` precedes the timers section, so a cycle
    // whose stored diff-base annotation is not valid JSON never reaches
    // timer spawning. This test pins the cycle-level half of the recovery:
    // driven directly (as the engine's re-dispatch does), the failed cycle
    // leaves no timers and the next valid body spawns and runs them. The
    // engine-level half — the throttle window and the scheduled wake that
    // re-runs the cycle when no further event arrives — is pinned by
    // `engine_cycle::a_transient_diffbase_failure_recovers_through_the_throttle_wake_and_spawns_timers`
    // (and the wake itself by `framework_errors_suppress_the_cycle_…`).
    // A permanently corrupt annotation bricks the whole object by design
    // (kopf lets json.loads raise rather than silently re-create); a
    // transient one must not.
    sim::run_local(async {
        let mut fixture = Fixture::new();
        let ticks = Rc::new(Cell::new(0_u32));
        let calls = ticks.clone();
        fixture.registry.on_timer(
            fixture.resource.clone(),
            "watchdog",
            TimerTiming {
                initial_delay: None,
                interval: Some(Duration::from_secs(10)),
                idle: None,
            },
            Filters::default(),
            handler_fn(move |_| {
                let calls = calls.clone();
                Box::pin(async move {
                    calls.set(calls.get() + 1);
                    Ok(None)
                })
            }),
        );
        let mut memory = fixture.memory();

        // Cycle 1: the stored diff-base annotation is not valid JSON, so the
        // cycle fails at `fetch_essence`, before the timers section.
        let mut body = cr_body();
        body["metadata"]["annotations"] = json!({
            "kopf.zalando.org/last-handled-configuration": "not json",
        });
        let result = fixture.try_process(&mut memory, modified(body)).await;
        assert!(
            result.is_err(),
            "the corrupt annotation is a framework error"
        );
        assert!(
            memory.timers.is_empty(),
            "the failed cycle spawned no timers"
        );

        // Cycle 2: the body is valid again (whatever wrote the garbage fixed
        // it), and the timers spawn and run — the transient failure did not
        // disable them.
        let mut body = cr_body();
        body["metadata"]["annotations"] = json!({
            "kopf.zalando.org/last-handled-configuration": "{\"spec\":{\"benchmark\":{\"endpoint\":{\"urls\":[\"http://x\"]}}}}\n",
        });
        fixture.fake.add_cr(NS, NAME, body.clone());
        fixture.process(&mut memory, modified(body)).await;
        sim::settle().await;
        assert_eq!(memory.timers.len(), 1, "the timer spawned on recovery");
        assert_eq!(ticks.get(), 1, "the recovered timer actually runs");
        memory.timers["watchdog"].stop();
        sim::settle().await;
    });
}

#[test]
fn noticed_by_listing_is_sticky_from_the_first_sighting() {
    // kopf sets `ResourceMemory.noticed_by_listing` only when the memory is
    // created (the flag is a constructor argument,
    // and a later `recall` for an existing key returns the memory as-is).
    // A MODIFIED event after an initial listing must NOT turn the flag off:
    // the flag drives `initial`, and a resume
    // registration that still owes a retry keeps matching only while the
    // cause stays initial.
    sim::run_local(async {
        let mut fixture = Fixture::new();
        // The object pre-exists with a stored diff-base, and its spec drifted
        // while the operator was down: the first sighting is the initial
        // listing (kopf's `type: None`), so the cause is an initial UPDATE
        // and the resume registration mixes in (kopf's "cuckoo" mix-in).
        let mut body = cr_body();
        body["spec"]["replicas"] = json!(2);
        body["metadata"]["annotations"] = json!({
            "kopf.zalando.org/last-handled-configuration": "{\"spec\":{\"benchmark\":{\"endpoint\":{\"urls\":[\"http://x\"]}},\"replicas\":1}}\n",
        });
        fixture.fake.add_cr(NS, NAME, body.clone());

        let update_calls = Rc::new(Cell::new(0_u32));
        let update_calls_clone = update_calls.clone();
        fixture.registry.on_update(
            ResourceSelector::aiperf_jobs(),
            "on_change",
            None,
            Filters::default(),
            handler_fn(move |_| {
                let calls = update_calls_clone.clone();
                Box::pin(async move {
                    calls.set(calls.get() + 1);
                    Ok(None)
                })
            }),
        );
        let resume_attempts = Rc::new(Cell::new(0_u32));
        let resume_attempts_clone = resume_attempts.clone();
        fixture.registry.on_resume(
            ResourceSelector::aiperf_jobs(),
            "on_resume",
            Filters::default(),
            handler_fn(move |_| {
                let attempts = resume_attempts_clone.clone();
                Box::pin(async move {
                    attempts.set(attempts.get() + 1);
                    if attempts.get() == 1 {
                        return Err(HandlerError::temporary(
                            "aggregation not ready",
                            Duration::from_secs(30),
                        ));
                    }
                    Ok(None)
                })
            }),
        );

        // First sighting is the initial listing, so the memory is created
        // with the flag on (the engine derives it from the spawning event).
        let mut memory = ResourceMemory::new(Value::Null, true, fixture.clock.now_ns());
        drain(
            &fixture,
            &mut memory,
            RawEvent {
                event_type: None,
                body,
            },
        )
        .await;
        assert_eq!(update_calls.get(), 1);
        assert_eq!(
            resume_attempts.get(),
            1,
            "the resume mix-in fired on the initial update"
        );
        assert!(memory.noticed_by_listing, "listed at first sight");
        assert!(
            !memory.fully_handled_once,
            "the resume handler still owes a retry"
        );
        assert!(
            fixture
                .annotations()
                .contains_key("kopf.zalando.org/on_resume"),
            "the sleeping resume record is stored"
        );

        // A MODIFIED event mid-cause. kopf keeps noticed_by_listing=true, so
        // the cause stays initial and the resume registration keeps matching;
        // overwriting the flag per event would drop the resume handler out of
        // the match set, complete the cause without it, and purge its record.
        drain(&fixture, &mut memory, modified(fixture.cr())).await;
        assert!(
            memory.noticed_by_listing,
            "sticky: a MODIFIED must not clear the first-sighting flag"
        );
        assert!(
            fixture
                .annotations()
                .contains_key("kopf.zalando.org/on_resume"),
            "the sleeping resume record is not purged by a mid-cause event"
        );
        assert!(
            !memory.fully_handled_once,
            "the cause is still waiting on the resume handler"
        );

        // After the delay, the resume handler retries to completion.
        fixture.sim.advance_to(30_000_000_000);
        drain(&fixture, &mut memory, modified(fixture.cr())).await;
        assert_eq!(
            resume_attempts.get(),
            2,
            "the resume registration kept matching until it completed"
        );
        assert!(memory.fully_handled_once);
    });
}

#[test]
fn a_relisting_does_not_remark_an_added_first_object_as_listed() {
    // The other direction of the same kopf rule:
    // an object first seen via ADDED keeps noticed_by_listing=false for the
    // memory's whole life — a later watch re-list (`event_type: None`, e.g.
    // the informer's 410 recovery) must not turn it on. Mechanism pin: the
    // matching-level effect is masked by `fully_handled_once` on every
    // reachable cause, so the flag itself is what this test pins.
    sim::run_local(async {
        let mut fixture = Fixture::new();
        fixture.registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters::default(),
            handler_fn(|_| Box::pin(async { Ok(None) })),
        );
        let mut memory = fixture.memory();
        drain(&fixture, &mut memory, added(cr_body())).await;
        assert!(!memory.noticed_by_listing, "first seen via ADDED");

        // A re-list delivers the object again with kopf's `type: None`.
        drain(
            &fixture,
            &mut memory,
            RawEvent {
                event_type: None,
                body: fixture.cr(),
            },
        )
        .await;
        assert!(
            !memory.noticed_by_listing,
            "a re-list must not overwrite the first-sighting flag"
        );
    });
}

#[test]
fn a_superseded_cause_purges_the_carried_records_up_front() {
    // kopf re-purposes only the current cause's MATCHED handlers
    // (`handlers=()` default): a stored record left over from another purpose makes
    // `state.extras` non-empty, which logs the supersede and purges every
    // owned record BEFORE the new cause's handlers run. Re-purposing every
    // owned record up front instead empties `extras` and keeps the stale
    // record alive under the new purpose — observable here as the cancel
    // record surviving (or not) into a delete that has not finished.
    sim::run_local(async {
        let mut fixture = Fixture::new();
        // A spec.cancel watcher that fails temporarily: its retry record is
        // stored under purpose="update".
        fixture.registry.on_update(
            ResourceSelector::aiperf_jobs(),
            "on_cancel/spec.cancel",
            Some(vec!["spec".to_owned(), "cancel".to_owned()]),
            Filters::default(),
            handler_fn(|_| {
                Box::pin(async {
                    Err(HandlerError::temporary(
                        "controller not stopping",
                        Duration::from_secs(300),
                    ))
                })
            }),
        );
        // A delete handler that stays busy: the deletion does not complete
        // within the test, so anything the delete cycle does to the carried
        // record is observable on the object.
        fixture.registry.on_delete(
            ResourceSelector::aiperf_jobs(),
            "on_delete",
            false,
            Filters::default(),
            handler_fn(|_| {
                Box::pin(async {
                    Err(HandlerError::temporary(
                        "jobset still reaping",
                        Duration::from_secs(60),
                    ))
                })
            }),
        );
        // A previously handled object (diff-base stored, finalizer attached)
        // whose spec.cancel just flipped.
        let mut body = cr_body();
        body["metadata"]["finalizers"] = json!(["aiperf.nvidia.com/finalizer"]);
        body["metadata"]["annotations"] = json!({
            "kopf.zalando.org/last-handled-configuration": "{\"spec\":{\"benchmark\":{\"endpoint\":{\"urls\":[\"http://x\"]}}}}\n",
        });
        body["spec"]["cancel"] = json!(true);
        fixture.fake.add_cr(NS, NAME, body.clone());
        let mut memory = fixture.memory();
        drain(&fixture, &mut memory, modified(body)).await;
        let record: Value = serde_json::from_str(
            fixture.annotations()["kopf.zalando.org/on_cancel.spec.cancel"]
                .as_str()
                .expect("the cancel retry record is stored"),
        )
        .expect("record parses");
        assert_eq!(record["purpose"], json!("update"));

        // Deletion begins: the DELETE cause supersedes the sleeping update.
        // The apiserver owns deletionTimestamp, so the stored object carries
        // it too — otherwise the patch response (which becomes the next
        // cycle's body) loses it and the re-entry re-detects an update.
        let mut deleting = fixture.cr();
        deleting["metadata"]["deletionTimestamp"] = json!("2026-10-26T00:05:00Z");
        fixture.fake.add_cr(NS, NAME, deleting.clone());
        drain(&fixture, &mut memory, modified(deleting)).await;
        let annotations = fixture.annotations();
        assert!(
            !annotations.contains_key("kopf.zalando.org/on_cancel.spec.cancel"),
            "kopf purges the superseded update record up front: {annotations:?}"
        );
        assert!(
            annotations.contains_key("kopf.zalando.org/on_delete"),
            "the delete handler's own retry record survives: {annotations:?}"
        );
        // The delete is not done: the finalizer stays.
        assert!(
            fixture.cr()["metadata"]["finalizers"]
                .as_array()
                .expect("finalizers")
                .contains(&json!("aiperf.nvidia.com/finalizer"))
        );
    });
}

#[test]
fn one_handler_runs_per_cycle_and_the_next_observes_the_applied_patch() {
    // kopf's default lifecycle is `asap`: of the matched, awakened handlers exactly
    // ONE runs per cycle, and the progress-record patch's own event re-enters
    // for the next (application skips the touch when a patch was
    // applied). The observable consequence: a later handler sees the earlier
    // handler's APPLIED writes in its body — they never share a pre-cycle
    // snapshot.
    sim::run_local(async {
        let mut fixture = Fixture::new();
        // No delete handler: no finalizer cycle, handlers run on the first
        // pass. handler_a is registered first and writes status; handler_b
        // records what it observes in its body.
        let runs = Rc::new(RefCell::new(Vec::new()));
        let observed = Rc::new(RefCell::new(Vec::new()));
        let runs_clone = runs.clone();
        fixture.registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "handler_a",
            Filters::default(),
            handler_fn(move |args| {
                let runs = runs_clone.clone();
                Box::pin(async move {
                    runs.borrow_mut().push("a");
                    args.patch.borrow_mut().set_status("writer", json!("a"));
                    Ok(None)
                })
            }),
        );
        let runs_clone = runs.clone();
        let observed_clone = observed.clone();
        fixture.registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "handler_b",
            Filters::default(),
            handler_fn(move |args| {
                let runs = runs_clone.clone();
                let observed = observed_clone.clone();
                Box::pin(async move {
                    runs.borrow_mut().push("b");
                    observed
                        .borrow_mut()
                        .push(args.body.pointer("/status/writer").cloned());
                    Ok(None)
                })
            }),
        );
        let mut memory = fixture.memory();

        // Cycle 1: only the first-registered handler runs.
        let outcome = fixture.process(&mut memory, added(cr_body())).await;
        assert_eq!(*runs.borrow(), vec!["a"], "exactly one handler per cycle");
        assert!(
            observed.borrow().is_empty(),
            "the second handler has not run yet"
        );
        // ...and its write is applied by the cycle's own patch.
        let patched = outcome
            .patched_body
            .expect("progress and status patch applied");
        assert_eq!(patched.pointer("/status/writer"), Some(&json!("a")));

        // Cycle 2 (the patch's re-entry): handler_b runs against the body
        // that already carries handler_a's applied write.
        let outcome = fixture.process(&mut memory, modified(patched)).await;
        assert_eq!(*runs.borrow(), vec!["a", "b"]);
        assert_eq!(
            *observed.borrow(),
            vec![Some(json!("a"))],
            "kopf: the second handler observes the first handler's applied patch"
        );
        // The cause is done: records purged, diff-base stored.
        let annotations = fixture.annotations();
        assert!(annotations.contains_key("kopf.zalando.org/last-handled-configuration"));
        assert!(
            !annotations
                .keys()
                .any(|key| key.starts_with("kopf.zalando.org/handler_")),
            "progress records purge on completion: {annotations:?}"
        );
        // The completion patch's re-entry settles to a noop.
        let outcome = fixture
            .process(
                &mut memory,
                modified(outcome.patched_body.expect("diff-base patch")),
            )
            .await;
        assert_eq!(runs.borrow().len(), 2, "no re-run once the cause is done");
        assert!(outcome.patched_body.is_none());
    });
}

#[test]
fn the_pass_loop_picks_the_awakened_handler_with_the_fewest_retries() {
    // kopf's `asap` key function: among the awakened
    // matched handlers, the one with the FEWEST retries so far runs next;
    // ties keep registration order (Python's sorted is stable). Registration
    // order alone does not decide later passes.
    sim::run_local(async {
        let mut fixture = Fixture::new();
        let runs = Rc::new(RefCell::new(Vec::new()));
        // handler_a (registered first) fails its first two attempts with a
        // 30s delay; handler_b fails its first with 60s.
        let runs_clone = runs.clone();
        let attempts_a = Rc::new(Cell::new(0_u32));
        let attempts_a_clone = attempts_a.clone();
        fixture.registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "handler_a",
            Filters::default(),
            handler_fn(move |_| {
                let runs = runs_clone.clone();
                let attempts = attempts_a_clone.clone();
                Box::pin(async move {
                    runs.borrow_mut().push("a");
                    attempts.set(attempts.get() + 1);
                    if attempts.get() <= 2 {
                        return Err(HandlerError::temporary("a busy", Duration::from_secs(30)));
                    }
                    Ok(None)
                })
            }),
        );
        let runs_clone = runs.clone();
        let attempts_b = Rc::new(Cell::new(0_u32));
        let attempts_b_clone = attempts_b.clone();
        fixture.registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "handler_b",
            Filters::default(),
            handler_fn(move |_| {
                let runs = runs_clone.clone();
                let attempts = attempts_b_clone.clone();
                Box::pin(async move {
                    runs.borrow_mut().push("b");
                    attempts.set(attempts.get() + 1);
                    if attempts.get() == 1 {
                        return Err(HandlerError::temporary("b busy", Duration::from_secs(60)));
                    }
                    Ok(None)
                })
            }),
        );
        let mut memory = fixture.memory();

        // t=0, cycle 1: both awake at 0 retries — registration order wins.
        let outcome = fixture.process(&mut memory, added(cr_body())).await;
        assert_eq!(*runs.borrow(), vec!["a"]);
        // t=0, cycle 2: handler_a sleeps (30s) — only handler_b is awake.
        fixture
            .process(
                &mut memory,
                modified(outcome.patched_body.expect("a's record")),
            )
            .await;
        assert_eq!(*runs.borrow(), vec!["a", "b"]);
        // Both sleep now; an idle re-entry runs nothing.
        let outcome = fixture.process(&mut memory, modified(fixture.cr())).await;
        assert_eq!(runs.borrow().len(), 2, "both handlers are asleep");
        assert!(outcome.patched_body.is_none(), "no change, no patch");

        // t=30: handler_a wakes (retries=1) while handler_b still sleeps.
        fixture.sim.advance_to(30_000_000_000);
        fixture.process(&mut memory, modified(fixture.cr())).await;
        assert_eq!(*runs.borrow(), vec!["a", "b", "a"]);

        // t=60: BOTH are awake — handler_a at retries=2, handler_b at
        // retries=1 — so handler_b runs first despite being registered second.
        fixture.sim.advance_to(60_000_000_000);
        let outcome = fixture.process(&mut memory, modified(fixture.cr())).await;
        assert_eq!(
            *runs.borrow(),
            vec!["a", "b", "a", "b"],
            "fewest retries first, not registration order"
        );
        // handler_b succeeded; the re-entry finishes handler_a.
        fixture
            .process(
                &mut memory,
                modified(outcome.patched_body.expect("b's record")),
            )
            .await;
        assert_eq!(*runs.borrow(), vec!["a", "b", "a", "b", "a"]);
        assert!(
            fixture
                .annotations()
                .contains_key("kopf.zalando.org/last-handled-configuration"),
            "the cause completed"
        );
    });
}

#[test]
fn watching_handlers_receive_events_and_never_write_state() {
    sim::run_local(async {
        let mut fixture = Fixture::new();
        let events_seen = Rc::new(RefCell::new(Vec::new()));
        let events_clone = events_seen.clone();
        fixture.registry.on_event(
            ResourceSelector::pods(),
            "on_pod_event",
            Filters {
                labels: vec![(
                    "jobset.sigs.k8s.io/jobset-name".to_owned(),
                    aiperf_kube::operator::engine::registry::ValueFilter::Present,
                )],
                ..Filters::default()
            },
            handler_fn(move |args| {
                let events = events_clone.clone();
                Box::pin(async move {
                    events
                        .borrow_mut()
                        .push(args.event_type.as_deref().unwrap_or("LISTED").to_owned());
                    // An error in an event handler is ignored, not retried.
                    Err(HandlerError::unexpected("boom"))
                })
            }),
        );
        let pod = json!({
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {
                "name": "worker-0", "namespace": NS, "resourceVersion": "1",
                "labels": {"jobset.sigs.k8s.io/jobset-name": "aiperf-bench"},
            },
        });
        let resource = ResourceSelector::pods();
        let fake = FakeApiserver::new("pods");
        let api: Rc<dyn reconcile::ResourceApi> = fake.clone();
        let mut memory = ResourceMemory::new(Value::Null, false, fixture.clock.now_ns());
        let settings = ReconcileSettings::default();
        process_resource_event(
            &fixture.registry,
            &settings,
            &resource,
            true,
            &api,
            &fixture.sink,
            &fixture.clock,
            &mut memory,
            RawEvent {
                event_type: Some(WatchEventType::Added),
                body: pod.clone(),
            },
            &TimerHost {
                status_subresource: true,
            },
            &Shutdown::default(),
        )
        .await
        .expect("cycle");
        assert_eq!(*events_seen.borrow(), vec!["ADDED".to_owned()]);
        // No diff-base, no finalizer, no patches for event-only resources.
        assert!(fake.patch_kinds("worker-0").is_empty());
    });
}

/// A status failure must not commit a diff-base-only checkpoint. A checkpoint
/// failure after status succeeds must retain both overlays, and retry neither
/// handler nor workload effects. This also covers status-less CR creation.
#[test]
fn partial_publication_replays_both_overlays_before_running_handlers() {
    for fail_status in [true, false] {
        sim::run_local(async move {
            let mut fixture = Fixture::new();
            let calls = Rc::new(Cell::new(0_u32));
            let invoked = calls.clone();
            fixture.registry.on_create(
                fixture.resource.clone(),
                "create",
                Filters::default(),
                handler_fn(move |args| {
                    invoked.set(invoked.get() + 1);
                    args.patch
                        .borrow_mut()
                        .set_annotation("intent", json!("created"));
                    args.patch
                        .borrow_mut()
                        .set_status("phase", json!("Pending"));
                    Box::pin(async { Ok(None) })
                }),
            );
            let queue = if fail_status {
                &fixture.fake.cr_status_patch_failures
            } else {
                &fixture.fake.cr_patch_failures
            };
            queue.borrow_mut().push_back(400);
            let mut memory = fixture.memory();
            assert!(
                fixture
                    .try_process(&mut memory, added(cr_body()))
                    .await
                    .is_err()
            );
            assert_eq!(calls.get(), 1);
            let pending = memory.remaining_patch.as_ref().unwrap();
            assert_eq!(pending.overlay["status"]["phase"], "Pending");
            assert_eq!(
                pending.overlay["metadata"]["annotations"]["intent"],
                "created"
            );
            assert!(
                fixture
                    .annotations()
                    .get("kopf.zalando.org/last-handled-configuration")
                    .is_none()
            );
            if fail_status {
                assert!(
                    fixture
                        .fake
                        .patch_calls_for(NAME, PatchKind::Json)
                        .is_empty()
                );
            } else {
                assert_eq!(fixture.cr()["status"]["phase"], "Pending");
            }
            let mut latest = memory.latest_body.borrow().clone();
            if !fail_status {
                latest["status"]["phase"] = json!("Running");
                latest["metadata"]["resourceVersion"] = json!("10");
                fixture.fake.add_cr(NS, NAME, latest.clone());
            }
            fixture.process(&mut memory, modified(latest)).await;
            assert_eq!(
                calls.get(),
                1,
                "publication retries without repeating effects"
            );
            assert!(memory.remaining_patch.is_none());
            assert_eq!(
                fixture.cr()["status"]["phase"],
                if fail_status { "Pending" } else { "Running" }
            );
            assert!(
                fixture
                    .annotations()
                    .contains_key("kopf.zalando.org/last-handled-configuration")
            );
        });
    }
}

#[test]
fn an_old_cancel_body_overlay_cannot_stamp_a_replacement_uid() {
    sim::run_local(async {
        let fixture = Fixture::new();
        let mut replacement = cr_body();
        replacement["metadata"]["uid"] = json!("replacement");
        fixture.fake.add_cr(NS, NAME, replacement.clone());
        let mut patch = aiperf_kube::operator::engine::patch::Patch::new();
        patch.set_annotation("cancel-intent", json!("old"));
        patch.fence_on_uid("uid-1");
        let mut memory = fixture.memory();
        memory.remaining_patch = Some(patch);
        fixture.process(&mut memory, modified(replacement)).await;
        assert!(fixture.fake.patch_calls.borrow().is_empty());
        assert!(fixture.annotations().get("cancel-intent").is_none());
    });
}

#[test]
fn corrupt_diffbase_is_state_decode_but_does_not_strand_deletion() {
    sim::run_local(async {
        let mut fixture = Fixture::new();
        fixture.registry.on_delete(
            fixture.resource.clone(),
            "delete",
            false,
            Filters::default(),
            handler_fn(|_| Box::pin(async { Ok(None) })),
        );
        let mut body = cr_body();
        body["metadata"]["annotations"] =
            json!({"kopf.zalando.org/last-handled-configuration": "{"});
        body["metadata"]["finalizers"] = json!([fixture.settings.finalizer]);
        fixture.fake.add_cr(NS, NAME, body.clone());
        let mut memory = fixture.memory();
        assert!(matches!(
            fixture
                .try_process(&mut memory, modified(body.clone()))
                .await,
            Err(aiperf_kube::operator::engine::error::EngineError::StateDecode(_))
        ));
        body["metadata"]["deletionTimestamp"] = json!("2026-11-14T00:00:00Z");
        fixture.fake.add_cr(NS, NAME, body.clone());
        fixture.process(&mut memory, modified(body)).await;
        assert!(fixture.fake.get_cr(NS, NAME).is_none());
    });
}

#[test]
fn permanent_delete_failure_keeps_the_finalizer() {
    sim::run_local(async {
        let mut fixture = Fixture::new();
        fixture.registry.on_delete(
            fixture.resource.clone(),
            "delete",
            false,
            Filters::default(),
            handler_fn(|_| Box::pin(async { Err(HandlerError::permanent("refused cleanup")) })),
        );
        let mut body = cr_body();
        body["metadata"]["deletionTimestamp"] = json!("2026-11-14T00:00:00Z");
        body["metadata"]["finalizers"] = json!([fixture.settings.finalizer]);
        fixture.fake.add_cr(NS, NAME, body.clone());
        let mut memory = fixture.memory();
        fixture.process(&mut memory, modified(body)).await;
        assert_eq!(
            fixture.cr()["metadata"]["finalizers"],
            json!([fixture.settings.finalizer])
        );
    });
}

#[test]
fn timer_publication_failure_does_not_repeat_handler_effects_or_emit_early_events() {
    sim::run_local(async {
        use aiperf_kube::operator::engine::events::{EventType, PostingSettings, spawn_poster};
        let mut fixture = Fixture::new();
        let poster = spawn_poster(
            fixture.fake.clone(),
            PostingSettings::default(),
            fixture.clock.clone(),
        );
        fixture.sink = poster.sink();
        let calls = Rc::new(Cell::new(0_u32));
        let observed = calls.clone();
        fixture.registry.on_timer(
            fixture.resource.clone(),
            "publish",
            TimerTiming {
                initial_delay: Some(Duration::from_secs(1)),
                interval: Some(Duration::from_secs(60)),
                ..TimerTiming::default()
            },
            Filters::default(),
            handler_fn(move |args| {
                observed.set(observed.get() + 1);
                args.patch
                    .borrow_mut()
                    .set_status("phase", json!("Cancelled"));
                args.patch
                    .borrow_mut()
                    .set_annotation("timer-published", json!("yes"));
                args.events
                    .post(&args.body, EventType::Warning, "Cancelled", "cancelled");
                Box::pin(async { Ok(None) })
            }),
        );
        let mut body = cr_body();
        body["metadata"]["finalizers"] = json!([fixture.settings.finalizer]);
        fixture.fake.add_cr(NS, NAME, body.clone());
        let mut memory = fixture.memory();
        fixture.process(&mut memory, added(body)).await;
        // Poll the spawned daemon so its initial sleep starts at time zero.
        sim::settle().await;
        let writes_before_tick = fixture.fake.patch_calls.borrow().len();
        let initial_rv = fixture.cr()["metadata"]["resourceVersion"].clone();
        fixture.fake.cr_patch_failures.borrow_mut().push_back(400);
        fixture.sim.advance_to(1_000_000_000);
        sim::settle().await;
        assert_eq!(calls.get(), 1);
        assert_eq!(fixture.cr()["status"]["phase"], "Cancelled");
        let published_rv = fixture.cr()["metadata"]["resourceVersion"].clone();
        assert!(!fixture.annotations().contains_key("timer-published"));
        {
            let writes = fixture.fake.patch_calls.borrow();
            let tick = &writes[writes_before_tick..];
            assert_eq!(
                tick.iter().map(|call| call.kind).collect::<Vec<_>>(),
                [PatchKind::JsonStatus, PatchKind::Json],
                "status publishes before the rejected annotation checkpoint"
            );
            assert!(tick[0].body.as_array().unwrap().contains(&json!({
                "op":"test", "path":"/metadata/resourceVersion", "value":initial_rv
            })));
            assert!(
                tick[1].body.as_array().unwrap().contains(&json!({
                    "op":"test", "path":"/metadata/resourceVersion", "value":published_rv
                })),
                "the main-resource write uses the status response's version"
            );
        }
        assert!(fixture.fake.posted_events.borrow().is_empty());
        fixture.sim.advance_to(1_250_000_000);
        sim::settle().await;
        assert_eq!(calls.get(), 1);
        assert_eq!(fixture.annotations()["timer-published"], "yes");
        {
            let writes = fixture.fake.patch_calls.borrow();
            let tick = &writes[writes_before_tick..];
            assert_eq!(
                tick.iter().map(|call| call.kind).collect::<Vec<_>>(),
                [PatchKind::JsonStatus, PatchKind::Json, PatchKind::Json],
                "recovery replays only the unpublished checkpoint, not status"
            );
            assert_eq!(
                tick[1].body, tick[2].body,
                "without an intervening write the retained checkpoint has the same guards"
            );
        }
        assert_eq!(fixture.fake.posted_events.borrow().len(), 1);
        poster.stop().await;
    });
}

#[test]
fn repeated_status_rejection_has_a_budget_and_deletion_supersedes_the_poisoned_create() {
    sim::run_local(async {
        let mut fixture = Fixture::new();
        fixture.registry.on_create(
            fixture.resource.clone(),
            "create",
            Filters::default(),
            handler_fn(|args| {
                args.patch
                    .borrow_mut()
                    .set_status("phase", json!("Pending"));
                Box::pin(async { Ok(None) })
            }),
        );
        let deletes = Rc::new(Cell::new(0));
        let called = deletes.clone();
        fixture.registry.on_delete(
            fixture.resource.clone(),
            "delete",
            false,
            Filters::default(),
            handler_fn(move |_| {
                called.set(called.get() + 1);
                Box::pin(async { Ok(None) })
            }),
        );
        let mut body = cr_body();
        body["metadata"]["finalizers"] = json!([fixture.settings.finalizer]);
        fixture.fake.add_cr(NS, NAME, body.clone());
        fixture
            .fake
            .cr_status_patch_failures
            .borrow_mut()
            .extend([422; 8]);
        let mut memory = fixture.memory();
        fixture.process(&mut memory, added(body.clone())).await;
        for _ in 0..4 {
            fixture.process(&mut memory, modified(body.clone())).await;
        }
        assert_eq!(
            fixture
                .fake
                .patch_calls_for(NAME, PatchKind::JsonStatus)
                .len(),
            1,
            "watch pressure must not bypass the conflict backoff"
        );
        for now in [1_000_000_000, 3_000_000_000] {
            fixture.sim.advance_to(now);
            fixture.process(&mut memory, modified(body.clone())).await;
        }
        fixture.sim.advance_to(7_000_000_000);
        assert!(
            fixture
                .try_process(&mut memory, modified(body.clone()))
                .await
                .is_err(),
            "repeated 422s must escalate to the loud framework throttle"
        );
        assert!(memory.remaining_patch.is_some());
        assert_eq!(
            fixture.cr()["metadata"]["finalizers"],
            json!([fixture.settings.finalizer])
        );
        body["metadata"]["deletionTimestamp"] = json!("2026-11-14T00:00:00Z");
        fixture.fake.add_cr(NS, NAME, body.clone());
        fixture.process(&mut memory, modified(body)).await;
        assert_eq!(deletes.get(), 1);
        assert!(fixture.fake.get_cr(NS, NAME).is_none());
    });
}

#[test]
fn a_recomputed_timer_observation_cannot_overwrite_cancelled_status() {
    sim::run_local(async {
        let mut fixture = Fixture::new();
        let calls = Rc::new(Cell::new(0));
        let observed = calls.clone();
        fixture.registry.on_timer(
            fixture.resource.clone(),
            "observe",
            TimerTiming {
                initial_delay: Some(Duration::from_secs(1)),
                interval: Some(Duration::from_secs(1)),
                ..TimerTiming::default()
            },
            Filters::default(),
            handler_fn(move |args| {
                observed.set(observed.get() + 1);
                args.patch
                    .borrow_mut()
                    .set_status("phase", json!("Running"));
                Box::pin(async { Ok(None) })
            }),
        );
        let mut body = cr_body();
        body["metadata"]["finalizers"] = json!([fixture.settings.finalizer]);
        fixture.fake.add_cr(NS, NAME, body.clone());
        let mut memory = fixture.memory();
        fixture.process(&mut memory, added(body)).await;
        // Register the timer's initial sleep before advancing virtual time.
        sim::settle().await;
        let writes_before_tick = fixture.fake.patch_calls.borrow().len();
        fixture
            .fake
            .cr_status_patch_failures
            .borrow_mut()
            .push_back(422);
        fixture.sim.advance_to(1_000_000_000);
        sim::settle().await;
        assert_eq!(calls.get(), 1);
        let mut terminal = fixture.cr();
        terminal["status"] = json!({"phase":"Cancelled"});
        terminal["metadata"]["resourceVersion"] = json!("100");
        fixture.fake.add_cr(NS, NAME, terminal.clone());
        *memory.latest_body.borrow_mut() = terminal.clone();
        fixture.sim.advance_to(2_000_000_000);
        sim::settle().await;
        assert_eq!(
            calls.get(),
            2,
            "a rejected observation must not stop the timer"
        );
        assert_eq!(fixture.cr(), terminal, "terminal authority is untouched");
        let writes = fixture.fake.patch_calls.borrow();
        let tick = &writes[writes_before_tick..];
        assert_eq!(
            tick.iter().map(|call| call.kind).collect::<Vec<_>>(),
            [PatchKind::JsonStatus],
            "only the initial rejected observation was sent; no checkpoint or terminal overwrite"
        );
        assert!(
            tick[0]
                .body
                .as_array()
                .unwrap()
                .iter()
                .any(|op| op["path"] == "/status" && op["value"]["phase"] == "Running")
        );
    });
}
