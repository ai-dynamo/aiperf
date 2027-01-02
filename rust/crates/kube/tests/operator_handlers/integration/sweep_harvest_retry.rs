// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The progress-aware sweep-harvest retry policy, exercised through the
//! registered handler and a real engine reconcile cycle.
//!
//! The harvest registrations carry kopf's default `retries=None` and
//! `timeout=None`, so nothing in the registry bounds them. The bound lives in
//! the handler, and it counts **stagnation**, not failures: an attempt that
//! lands additional result files resets the count, so a slow cluster that keeps
//! making progress is never terminalized. Each attempt is reserved durably,
//! identity-fenced, before the work starts, so a panic or an operator
//! termination cannot lose the charge, and the persisted exhaustion flag is
//! consulted before any work so a restarted operator cannot re-run a stalled
//! harvest.
//!
//! The registry here mirrors `registration::register_aiperf_sweep`'s two
//! harvest registrations. `register_all` is deliberately not used: it also
//! registers the sweep create handler, which needs a real native validator
//! binary and would fail this suite for an unrelated reason.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use aiperf_kube::operator::config::OperatorConfig;
use aiperf_kube::operator::engine::cancellation::CancellationRegistry;
use aiperf_kube::operator::engine::client::KubeLeaseStore;
use aiperf_kube::operator::engine::clock::EngineClock;
use aiperf_kube::operator::engine::events::EventSink;
use aiperf_kube::operator::engine::fetch_client::{
    FetchError, ResultsFetchClient, ResultsFetchClients, install_fetch_clients,
    uninstall_fetch_clients,
};
use aiperf_kube::operator::engine::handler::{Handle, handler_fn};
use aiperf_kube::operator::engine::namespace_claim::NamespaceClaim;
use aiperf_kube::operator::engine::reconcile::{
    self, ReconcileSettings, ResourceMemory, process_resource_event,
};
use aiperf_kube::operator::engine::registry::{
    FieldWatch, Filters, HandlerRegistry, ResourceSelector, ValueFilter,
};
use aiperf_kube::operator::engine::runtime::Shutdown;
use aiperf_kube::operator::engine::timers::TimerHost;
use aiperf_kube::operator::engine::watch::{RawEvent, WatchEventType};
use aiperf_kube::operator::handlers::{HandlerContext, sweep};
use aiperf_kube::operator::objects::environment::ManifestEnvironment;
use aiperf_kube::runs_index::RunsIndex;
use serde_json::{Value, json};

use crate::operator_handlers_integration::fake_kube::FakeKube;

const NAMESPACE: &str = "bench";
const NAME: &str = "sweep-retry";
const UID: &str = "sweep-uid-retry";
const EPOCH: &str = "1700000000";

/// The pinned default stagnation budget. Hard-coded rather than imported from
/// the handler so a behaviour regression fails on the assertion, not on a missing symbol.
const EXPECTED_MAX_STAGNANT_ATTEMPTS: u64 = 20;

/// How far one reconcile cycle advances the simulated clock.
///
/// Comfortably past every delay the engine can park a handler behind:
///
/// - the harvest's own `CREATE_HARVEST_RETRY_DELAY_SECONDS` (31 s),
/// - `DEFAULT_HANDLER_BACKOFF` (60 s), which is what a panic becomes
///   (`aiperf_kube::operator::engine::error`), and
/// - the framework-error throttle, whose last entry is 610 s
///   (`ERROR_THROTTLE_DELAYS`).
///
/// A cycle that lands inside a delay is skipped as "not yet due" and charges no
/// attempt, which reads exactly like a handler that stopped retrying. The tests
/// count attempts, not elapsed time, so the exact step does not matter — only
/// that it is past the delay.
fn cycle_advance() -> Duration {
    Duration::from_secs(3600)
}

type Key = (String, String, String, String, String);

fn sweep_key() -> Key {
    (
        aiperf_core::kubernetes_contracts::vocabulary::cr::GROUP.to_owned(),
        aiperf_core::kubernetes_contracts::vocabulary::cr::VERSION.to_owned(),
        aiperf_core::kubernetes_contracts::vocabulary::cr::SWEEP_PLURAL.to_owned(),
        NAMESPACE.to_owned(),
        NAME.to_owned(),
    )
}

/// The epoch directory the harvest reads and writes.
fn epoch_dir(results_root: &Path) -> PathBuf {
    aiperf_results::results_layout::sweep_epoch_dir(results_root, NAMESPACE, NAME, EPOCH)
}

/// A scripted listing: given the 1-based call index, what the sidecar returns.
type ListHandler = Box<dyn Fn(u64) -> Result<Option<Vec<Value>>, FetchError>>;

/// A scripted download: given the 1-based call index and the epoch directory,
/// which file names the sidecar landed.
type DownloadHandler = Box<dyn Fn(u64, &Path) -> Result<Vec<String>, FetchError>>;

/// A sidecar whose behaviour is scripted per call, with an observable call
/// count so a test can prove the harvest never ran.
struct ScriptedSidecar {
    list_calls: Cell<u64>,
    download_calls: Cell<u64>,
    on_list: ListHandler,
    on_download: DownloadHandler,
}

impl ScriptedSidecar {
    fn new(
        on_list: impl Fn(u64) -> Result<Option<Vec<Value>>, FetchError> + 'static,
        on_download: impl Fn(u64, &Path) -> Result<Vec<String>, FetchError> + 'static,
    ) -> Self {
        Self {
            list_calls: Cell::new(0),
            download_calls: Cell::new(0),
            on_list: Box::new(on_list),
            on_download: Box::new(on_download),
        }
    }

    /// A sidecar that is permanently gone: every listing is `Unavailable`.
    fn dead() -> Self {
        Self::new(
            |_| Err(FetchError::unavailable("sidecar is gone")),
            |_, _| Err(FetchError::unavailable("sidecar is gone")),
        )
    }
}

impl ResultsFetchClient for ScriptedSidecar {
    fn get_metrics<'a>(
        &'a self,
        _host: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Value>, FetchError>> + 'a>> {
        Box::pin(async { Ok(None) })
    }

    fn get_results_list<'a>(
        &'a self,
        _host: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Vec<Value>>, FetchError>> + 'a>> {
        let call = self.list_calls.get();
        self.list_calls.set(call + 1);
        let result = (self.on_list)(call);
        Box::pin(async move { result })
    }

    fn download_all_results<'a>(
        &'a self,
        _host: &'a str,
        dest_dir: &'a Path,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, FetchError>> + 'a>> {
        let call = self.download_calls.get();
        self.download_calls.set(call + 1);
        let result = (self.on_download)(call, dest_dir);
        Box::pin(async move { result })
    }

    fn get_progress<'a>(
        &'a self,
        _host: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Value, FetchError>> + 'a>> {
        Box::pin(async { Ok(json!({"phases": {}})) })
    }

    fn send_shutdown<'a>(
        &'a self,
        _host: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<bool, FetchError>> + 'a>> {
        Box::pin(async { Ok(true) })
    }
}

/// A cache whose primary and sidecar are the same scripted sidecar.
struct ScriptedCaches(Rc<ScriptedSidecar>);

impl ResultsFetchClients for ScriptedCaches {
    fn acquire<'a>(
        &'a self,
        _key: &'a str,
    ) -> Pin<Box<dyn Future<Output = Rc<dyn ResultsFetchClient>> + 'a>> {
        let client: Rc<dyn ResultsFetchClient> = self.0.clone();
        Box::pin(async move { client })
    }

    fn release<'a>(&'a self, _key: &'a str) -> Pin<Box<dyn Future<Output = ()> + 'a>> {
        Box::pin(async {})
    }

    fn sidecar_client(&self) -> Rc<dyn ResultsFetchClient> {
        self.0.clone()
    }

    fn close<'a>(&'a self, _key: &'a str) -> Pin<Box<dyn Future<Output = ()> + 'a>> {
        Box::pin(async {})
    }
}

fn sweep_body(phase: &str) -> Value {
    json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfSweep",
        "metadata": {
            "name": NAME,
            "namespace": NAMESPACE,
            "uid": UID,
            "generation": 1,
            "resourceVersion": "1",
        },
        "spec": {"sweep": {"axes": []}, "benchmark": {}},
        "status": {"aggregation": {"phase": phase}, "runEpoch": EPOCH},
    })
}

#[allow(clippy::arc_with_non_send_sync)] // HandlerContext is deliberately LocalSet-bound.
fn context(
    fake: &FakeKube,
    results_dir: &Path,
    sim: &Rc<aiperf_core::clock::SimClock>,
) -> HandlerContext {
    let index = RunsIndex::open(&results_dir.join("index.sqlite")).unwrap();
    let clock =
        EngineClock::simulated(sim.clone(), 1_700_000_000_000_000_000).expect("clock anchors");
    HandlerContext::new(
        fake.client(),
        clock,
        Arc::new(OperatorConfig::from_map(&BTreeMap::new()).unwrap()),
        Arc::new(ManifestEnvironment::default()),
        results_dir.to_path_buf(),
        Arc::new(index),
        Rc::new(CancellationRegistry::new(200)),
        Some(PathBuf::from("/unused/native-aiperf")),
    )
}

fn claims(ctx: &HandlerContext) -> Rc<NamespaceClaim> {
    Rc::new(NamespaceClaim::new(
        String::new(),
        30,
        Rc::new(KubeLeaseStore::new(ctx.client().clone())),
        ctx.clock().clone(),
    ))
}

fn bind(ctx: &HandlerContext) -> Rc<dyn Handle> {
    let ctx = ctx.clone();
    handler_fn(move |args| {
        let ctx = ctx.clone();
        Box::pin(async move { sweep::on_aggregation_complete(&ctx, args).await })
    })
}

/// The two harvest registrations, mirroring `registration::register_aiperf_sweep`.
fn harvest_registry(ctx: &HandlerContext, claims: &Rc<NamespaceClaim>) -> HandlerRegistry {
    let mut registry = HandlerRegistry::new();
    let sweeps = ResourceSelector::aiperf_sweeps();
    let gated = || Filters {
        labels: Vec::new(),
        annotations: Vec::new(),
        when: Some(claims.owns_namespace_filter()),
    };
    registry.on_resume(
        sweeps.clone(),
        "on_aiperfsweep_aggregation_complete",
        gated(),
        bind(ctx),
    );
    registry.on_field(
        sweeps,
        &HandlerRegistry::field_handler_id(
            "on_aiperfsweep_aggregation_complete",
            &["status", "aggregation", "phase"]
                .iter()
                .map(|segment| (*segment).to_owned())
                .collect::<Vec<_>>(),
        ),
        FieldWatch {
            field: ["status", "aggregation", "phase"]
                .iter()
                .map(|segment| (*segment).to_owned())
                .collect(),
            old: None,
            new: Some(ValueFilter::Eq(json!("Complete"))),
        },
        gated(),
        bind(ctx),
    );
    registry
}

fn harvest_stalled(body: &Value) -> bool {
    body.pointer("/status/conditions")
        .and_then(Value::as_array)
        .is_some_and(|conditions| {
            conditions.iter().any(|condition| {
                condition.get("type").and_then(Value::as_str) == Some("HarvestStalled")
                    && condition.get("status").and_then(Value::as_str) == Some("True")
            })
        })
}

fn exhausted(body: &Value) -> bool {
    body.pointer("/status/harvestExhausted")
        .and_then(Value::as_bool)
        == Some(true)
}

/// Landing partial files is progress, never evidence of a complete archive.
fn assert_progressing_attempt(body: &Value, attempt: u64, failing_attempts: u64) {
    assert_eq!(
        body.pointer("/status/resultsAvailable")
            .and_then(Value::as_bool)
            == Some(true),
        attempt > failing_attempts,
        "only the successful download may publish availability: {body}"
    );
    if attempt <= failing_attempts {
        assert_eq!(
            body.pointer("/status/harvestAttempts"),
            Some(&json!(attempt)),
            "every partial or panicking attempt must remain charged: {body}"
        );
        assert_eq!(
            body.pointer("/status/aggregateRef"),
            None,
            "partial files must not publish an aggregate reference: {body}"
        );
    }
}

/// Seed the CR while aggregation is still running, so the engine stores a
/// diff-base and the next cycle is an UPDATE rather than a create.
async fn seed(fake: &FakeKube, registry: &HandlerRegistry, ctx: &HandlerContext) -> Value {
    let body = sweep_body("Aggregating");
    fake.insert(
        aiperf_core::kubernetes_contracts::vocabulary::cr::GROUP,
        aiperf_core::kubernetes_contracts::vocabulary::cr::VERSION,
        aiperf_core::kubernetes_contracts::vocabulary::cr::SWEEP_PLURAL,
        NAMESPACE,
        NAME,
        body.clone(),
    );
    let api: Rc<dyn reconcile::ResourceApi> =
        Rc::new(aiperf_kube::operator::engine::client::KubeResourceApi::new(
            fake.client(),
            &ResourceSelector::aiperf_sweeps(),
        ));
    let mut memory = ResourceMemory::new(Value::Null, false, ctx.clock().now_ns());
    let outcome = process_resource_event(
        registry,
        &ReconcileSettings::default(),
        &ResourceSelector::aiperf_sweeps(),
        true,
        &api,
        &EventSink::detached(),
        ctx.clock(),
        &mut memory,
        RawEvent {
            event_type: Some(WatchEventType::Added),
            body: body.clone(),
        },
        &TimerHost {
            status_subresource: true,
        },
        &Shutdown::default(),
    )
    .await
    .expect("the seeding cycle must succeed");
    outcome.patched_body.unwrap_or(body)
}

/// Drive one handler cycle and finish its pending publication before returning.
///
/// The handler's direct retry-state write advances the resource version, so the
/// engine's snapshot-fenced progress patch can conflict. Its next reconcile
/// pass only publishes that retained patch; it must not count as another harvest
/// attempt. Keep the original dispatch outcome and the latest apiserver body.
async fn cycle(
    fake: &FakeKube,
    registry: &HandlerRegistry,
    ctx: &HandlerContext,
    memory: &mut ResourceMemory,
    sim: &Rc<aiperf_core::clock::SimClock>,
    event_type: WatchEventType,
) -> (reconcile::ProcessOutcome, Value) {
    let uid = fake
        .get(&sweep_key())
        .expect("the CR is stored")
        .pointer("/metadata/uid")
        .cloned();
    let (outcome, mut body) = reconcile_cycle(fake, registry, ctx, memory, sim, event_type).await;
    let attempts = body.pointer("/status/harvestAttempts").cloned();
    for _ in 0..3 {
        // A replacement's next event can dispatch its own handler after the
        // engine abandons the predecessor's batch. It is not publication for
        // this attempt, so do not drive that separate incarnation here.
        if memory.remaining_patch.is_none() || body.pointer("/metadata/uid") != uid.as_ref() {
            return (outcome, body);
        }
        let (publication, next) =
            reconcile_cycle(fake, registry, ctx, memory, sim, event_type).await;
        body = next;
        assert!(
            !publication.matched,
            "publication must not dispatch a handler"
        );
        assert_eq!(
            body.pointer("/status/harvestAttempts").cloned(),
            attempts,
            "publication-only passes must preserve the attempt reservation: {body}"
        );
    }
    assert!(
        memory.remaining_patch.is_none(),
        "publication did not settle"
    );
    (outcome, body)
}

/// Drive one raw reconcile pass; the apiserver, not `patched_body`, is the
/// authority after a handler's direct identity-fenced status writes.
async fn reconcile_cycle(
    fake: &FakeKube,
    registry: &HandlerRegistry,
    ctx: &HandlerContext,
    memory: &mut ResourceMemory,
    sim: &Rc<aiperf_core::clock::SimClock>,
    event_type: WatchEventType,
) -> (reconcile::ProcessOutcome, Value) {
    sim.advance_to(sim.now_ns() + i64::try_from(cycle_advance().as_nanos()).unwrap());
    let api: Rc<dyn reconcile::ResourceApi> =
        Rc::new(aiperf_kube::operator::engine::client::KubeResourceApi::new(
            fake.client(),
            &ResourceSelector::aiperf_sweeps(),
        ));
    let body = fake.get(&sweep_key()).expect("the CR is stored");
    let outcome = process_resource_event(
        registry,
        &ReconcileSettings::default(),
        &ResourceSelector::aiperf_sweeps(),
        true,
        &api,
        &EventSink::detached(),
        ctx.clock(),
        memory,
        RawEvent {
            event_type: Some(event_type),
            body,
        },
        &TimerHost {
            status_subresource: true,
        },
        &Shutdown::default(),
    )
    .await
    .expect("a handler failure is not a framework error");
    let body = fake.get(&sweep_key()).expect("the CR is stored");
    (outcome, body)
}

/// Publish the phase transition to the apiserver.
///
/// The engine re-enters each cycle with the APPLIED body, so a local-only phase
/// edit would be replaced by the stored `Aggregating` status on the first patch
/// and the field watch would stop matching.
fn mark_complete(fake: &FakeKube) {
    let mut body = fake.get(&sweep_key()).expect("the CR is stored");
    body["status"]["aggregation"]["phase"] = json!("Complete");
    fake.insert(
        aiperf_core::kubernetes_contracts::vocabulary::cr::GROUP,
        aiperf_core::kubernetes_contracts::vocabulary::cr::VERSION,
        aiperf_core::kubernetes_contracts::vocabulary::cr::SWEEP_PLURAL,
        NAMESPACE,
        NAME,
        body,
    );
}

#[tokio::test(flavor = "current_thread")]
async fn a_dead_sidecar_stops_retrying_at_the_budget_and_records_a_terminal_failure() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeKube::start().await;
            let root = tempfile::tempdir().unwrap();
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let ctx = context(&fake, root.path(), &sim);
            let claims = claims(&ctx);
            // The global claim's `when=` gate fails closed on a cache miss
            // until its first authoritative cluster-wide list completes
            // (`listed`). Resolve that list up front — as the production
            // startup path does via `claim_namespaces` → `start` — so the
            // first reconcile cycle is not blinded.
            claims.refresh_all().await;
            let registry = harvest_registry(&ctx, &claims);

            seed(&fake, &registry, &ctx).await;
            let sidecar = Rc::new(ScriptedSidecar::dead());
            install_fetch_clients(Rc::new(ScriptedCaches(sidecar.clone())));
            mark_complete(&fake);

            let mut memory = ResourceMemory::new(Value::Null, false, ctx.clock().now_ns());
            let mut cycles = 0_u64;
            let mut body;
            loop {
                cycles += 1;
                assert!(
                    cycles <= EXPECTED_MAX_STAGNANT_ATTEMPTS + 40,
                    "the harvest never stopped retrying: {cycles} cycles against a \
                     dead sidecar, and the stagnation budget was never enforced"
                );
                let (outcome, next) = cycle(
                    &fake,
                    &registry,
                    &ctx,
                    &mut memory,
                    &sim,
                    WatchEventType::Modified,
                )
                .await;
                body = next;
                assert!(
                    outcome.matched,
                    "cycle {cycles}: the harvest field watch stopped matching: {body}"
                );
                assert_eq!(
                    body.pointer("/status/harvestAttempts"),
                    Some(&json!(cycles)),
                    "cycle {cycles}: the attempt reservation did not accumulate: {body}"
                );
                if harvest_stalled(&body) {
                    break;
                }
            }
            uninstall_fetch_clients();

            assert_eq!(
                cycles, EXPECTED_MAX_STAGNANT_ATTEMPTS,
                "the budget is charged once per attempt, so the terminal condition \
                 lands on attempt {EXPECTED_MAX_STAGNANT_ATTEMPTS}"
            );
            assert_eq!(
                body.pointer("/status/harvestAttempts"),
                Some(&json!(EXPECTED_MAX_STAGNANT_ATTEMPTS)),
                "the persisted attempt counter is the durable record: {body}"
            );
            assert_eq!(
                sidecar.list_calls.get(),
                EXPECTED_MAX_STAGNANT_ATTEMPTS,
                "the terminal attempt must not fetch again"
            );
            assert!(
                exhausted(&body),
                "the admission guard must be persisted with the terminal condition: {body}"
            );
            assert_eq!(
                body.pointer("/status/resultsAvailable"),
                None,
                "a failed harvest must never publish completeness: {body}"
            );
            assert_eq!(
                body.pointer("/status/aggregateRef"),
                None,
                "a failed harvest must never publish an aggregate ref: {body}"
            );

            // Once terminal, the handler is done for this cause: the engine
            // stores the diff-base and further cycles are no-ops, so the
            // attempt counter cannot keep growing.
            let attempts = body.pointer("/status/harvestAttempts").cloned();
            for _ in 0..3 {
                let (_, next) = cycle(
                    &fake,
                    &registry,
                    &ctx,
                    &mut memory,
                    &sim,
                    WatchEventType::Modified,
                )
                .await;
                body = next;
            }
            assert_eq!(
                body.pointer("/status/harvestAttempts").cloned(),
                attempts,
                "the terminal failure must stop the retry loop: {body}"
            );
        })
        .await;
}

/// The persisted exhaustion flag is an admission guard, not a diagnostic: a
/// restarted operator re-enters through the resume registration and must not
/// execute the harvest again.
#[tokio::test(flavor = "current_thread")]
async fn a_restarted_operator_does_not_rerun_a_stalled_harvest() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeKube::start().await;
            let root = tempfile::tempdir().unwrap();
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let ctx = context(&fake, root.path(), &sim);
            let claims = claims(&ctx);
            // The global claim's `when=` gate fails closed on a cache miss
            // until its first authoritative cluster-wide list completes
            // (`listed`). Resolve that list up front — as the production
            // startup path does via `claim_namespaces` → `start` — so the
            // first reconcile cycle is not blinded.
            claims.refresh_all().await;
            let registry = harvest_registry(&ctx, &claims);

            seed(&fake, &registry, &ctx).await;
            let sidecar = Rc::new(ScriptedSidecar::dead());
            install_fetch_clients(Rc::new(ScriptedCaches(sidecar.clone())));
            mark_complete(&fake);

            let mut memory = ResourceMemory::new(Value::Null, false, ctx.clock().now_ns());
            let mut cycles = 0_u64;
            let mut body;
            loop {
                cycles += 1;
                assert!(
                    cycles <= EXPECTED_MAX_STAGNANT_ATTEMPTS + 40,
                    "never stalled"
                );
                let (_, next) = cycle(
                    &fake,
                    &registry,
                    &ctx,
                    &mut memory,
                    &sim,
                    WatchEventType::Modified,
                )
                .await;
                body = next;
                if harvest_stalled(&body) {
                    break;
                }
            }
            let attempts = body.pointer("/status/harvestAttempts").cloned();
            let calls_before = sidecar.list_calls.get() + sidecar.download_calls.get();
            assert!(calls_before > 0, "the harvest ran before the terminal");

            // A fresh operator: no diff-base, and the object is seen via the
            // initial listing, which is what builds the Resume cause.
            let mut restarted = ResourceMemory::new(Value::Null, true, ctx.clock().now_ns());
            for _ in 0..3 {
                let (_, next) = cycle(
                    &fake,
                    &registry,
                    &ctx,
                    &mut restarted,
                    &sim,
                    WatchEventType::Added,
                )
                .await;
                body = next;
            }
            uninstall_fetch_clients();

            assert_eq!(
                sidecar.list_calls.get() + sidecar.download_calls.get(),
                calls_before,
                "a restarted operator executed the harvest of a stalled sweep"
            );
            assert_eq!(
                body.pointer("/status/harvestAttempts").cloned(),
                attempts,
                "a restarted operator charged further attempts after the terminal: {body}"
            );
            assert!(exhausted(&body), "the guard must stay persisted: {body}");
        })
        .await;
}

/// A panic during the harvest bypasses any post-work accounting, so the charge
/// must already be durable when the work starts.
#[tokio::test(flavor = "current_thread")]
async fn a_panicking_harvest_still_charges_every_attempt() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeKube::start().await;
            let root = tempfile::tempdir().unwrap();
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let ctx = context(&fake, root.path(), &sim);
            let claims = claims(&ctx);
            // The global claim's `when=` gate fails closed on a cache miss
            // until its first authoritative cluster-wide list completes
            // (`listed`). Resolve that list up front — as the production
            // startup path does via `claim_namespaces` → `start` — so the
            // first reconcile cycle is not blinded.
            claims.refresh_all().await;
            let registry = harvest_registry(&ctx, &claims);

            seed(&fake, &registry, &ctx).await;
            let sidecar = Rc::new(ScriptedSidecar::new(
                |_| Ok(Some(vec![json!({"name": "aggregate.json"})])),
                |_, _| panic!("scripted harvest panic"),
            ));
            install_fetch_clients(Rc::new(ScriptedCaches(sidecar.clone())));
            mark_complete(&fake);

            let mut memory = ResourceMemory::new(Value::Null, false, ctx.clock().now_ns());
            let mut cycles = 0_u64;
            let mut body;
            loop {
                cycles += 1;
                assert!(
                    cycles <= EXPECTED_MAX_STAGNANT_ATTEMPTS + 40,
                    "a panicking harvest never stopped retrying"
                );
                let (_, next) = cycle(
                    &fake,
                    &registry,
                    &ctx,
                    &mut memory,
                    &sim,
                    WatchEventType::Modified,
                )
                .await;
                body = next;
                assert_eq!(
                    body.pointer("/status/harvestAttempts"),
                    Some(&json!(cycles)),
                    "cycle {cycles}: a panicking harvest did not charge its attempt: {body}"
                );
                if exhausted(&body) {
                    break;
                }
            }
            uninstall_fetch_clients();

            assert_eq!(
                cycles,
                EXPECTED_MAX_STAGNANT_ATTEMPTS + 1,
                "the reservation denies the attempt that would exceed the budget"
            );
            assert!(
                harvest_stalled(&body),
                "a panicking harvest must still terminalize: {body}"
            );
            assert_eq!(
                sidecar.download_calls.get(),
                EXPECTED_MAX_STAGNANT_ATTEMPTS,
                "the over-budget reservation must deny work, not run another download"
            );
            assert_eq!(body.pointer("/status/resultsAvailable"), None);
            assert_eq!(body.pointer("/status/aggregateRef"), None);
        })
        .await;
}

/// A reservation that cannot be persisted must not start the work: the attempt
/// is not charged, so running it would be unbounded.
#[tokio::test(flavor = "current_thread")]
async fn a_failed_retry_state_write_does_not_start_the_harvest() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeKube::start().await;
            let root = tempfile::tempdir().unwrap();
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let ctx = context(&fake, root.path(), &sim);
            let claims = claims(&ctx);
            // The global claim's `when=` gate fails closed on a cache miss
            // until its first authoritative cluster-wide list completes
            // (`listed`). Resolve that list up front — as the production
            // startup path does via `claim_namespaces` → `start` — so the
            // first reconcile cycle is not blinded.
            claims.refresh_all().await;
            let registry = harvest_registry(&ctx, &claims);

            seed(&fake, &registry, &ctx).await;
            let sidecar = Rc::new(ScriptedSidecar::dead());
            install_fetch_clients(Rc::new(ScriptedCaches(sidecar.clone())));
            mark_complete(&fake);

            // Reject the next status patch: the reservation cannot be charged.
            fake.reply(
                Some("PATCH"),
                Some(&format!(
                    "/apis/aiperf.nvidia.com/v1alpha1/namespaces/{NAMESPACE}/aiperfsweeps/{NAME}/status"
                )),
                500,
                json!({"kind": "Status", "code": 500, "message": "apiserver is unavailable"}),
            );

            let mut memory = ResourceMemory::new(Value::Null, false, ctx.clock().now_ns());
            let (_, body) = cycle(
                &fake,
                &registry,
                &ctx,
                &mut memory,
                &sim,
                WatchEventType::Modified,
            )
            .await;
            uninstall_fetch_clients();

            assert_eq!(
                sidecar.list_calls.get() + sidecar.download_calls.get(),
                0,
                "the harvest ran although its attempt reservation could not be persisted"
            );
            assert_eq!(
                body.pointer("/status/harvestAttempts"),
                None,
                "a failed reservation must not leave a charge behind: {body}"
            );
        })
        .await;
}

/// The budget counts stagnation, not failures: a harvest that keeps landing
/// additional files must keep going past the total-attempt count and finish.
#[tokio::test(flavor = "current_thread")]
async fn a_progressing_harvest_succeeds_beyond_the_total_attempt_budget() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeKube::start().await;
            let root = tempfile::tempdir().unwrap();
            let results_root = root.path().to_path_buf();
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let ctx = context(&fake, root.path(), &sim);
            let claims = claims(&ctx);
            // The global claim's `when=` gate fails closed on a cache miss
            // until its first authoritative cluster-wide list completes
            // (`listed`). Resolve that list up front — as the production
            // startup path does via `claim_namespaces` → `start` — so the
            // first reconcile cycle is not blinded.
            claims.refresh_all().await;
            let registry = harvest_registry(&ctx, &claims);

            seed(&fake, &registry, &ctx).await;
            // The archive commit needs the child manifest; the harvest itself
            // does not write it.
            std::fs::create_dir_all(epoch_dir(&results_root)).unwrap();
            std::fs::write(
                epoch_dir(&results_root)
                    .join(aiperf_results::results_layout::SWEEP_CHILDREN_MANIFEST_NAME),
                br#"{"children": []}"#,
            )
            .unwrap();

            // Every attempt lands one more file and then fails; the harvest
            // only completes on attempt 26, well past the 20-attempt budget.
            let failing_attempts = 25_u64;
            let dir = epoch_dir(&results_root);
            let sidecar = Rc::new(ScriptedSidecar::new(
                |_| Ok(Some(vec![json!({"name": "aggregate.json"})])),
                move |call, _dest| {
                    if call < failing_attempts {
                        std::fs::write(dir.join(format!("partial-{call}.json")), b"{}").unwrap();
                        return Err(FetchError::unavailable(format!(
                            "download interrupted on attempt {call}"
                        )));
                    }
                    std::fs::write(dir.join("aggregate.json"), b"{}").unwrap();
                    Ok(vec!["aggregate.json".to_owned()])
                },
            ));
            install_fetch_clients(Rc::new(ScriptedCaches(sidecar.clone())));
            mark_complete(&fake);

            let mut memory = ResourceMemory::new(Value::Null, false, ctx.clock().now_ns());
            let mut cycles = 0_u64;
            // Initialized so the loop's first-iteration diagnostic can name the
            // body it has not read yet; `cycle` replaces it before any
            // behavioural assertion runs.
            let mut body = Value::Null;
            loop {
                cycles += 1;
                assert!(
                    cycles <= failing_attempts + 10,
                    "a progressing harvest stalled after {cycles} attempts: {body}"
                );
                let (_, next) = cycle(
                    &fake,
                    &registry,
                    &ctx,
                    &mut memory,
                    &sim,
                    WatchEventType::Modified,
                )
                .await;
                body = next;
                assert!(
                    !exhausted(&body),
                    "cycle {cycles}: a harvest that keeps landing files was terminalized: {body}"
                );
                assert_progressing_attempt(&body, cycles, failing_attempts);
                if body
                    .pointer("/status/resultsAvailable")
                    .and_then(Value::as_bool)
                    == Some(true)
                {
                    break;
                }
            }
            uninstall_fetch_clients();

            assert_eq!(cycles, failing_attempts + 1, "all partial attempts ran");
            assert_eq!(
                sidecar.download_calls.get(),
                cycles,
                "one download per attempt"
            );
            assert!(
                cycles > EXPECTED_MAX_STAGNANT_ATTEMPTS,
                "the proof must run past the total-attempt budget, ran {cycles}"
            );
            assert_eq!(
                body.pointer("/status/resultsAvailable")
                    .and_then(Value::as_bool),
                Some(true),
                "the progressing harvest never published its results: {body}"
            );
            assert_eq!(
                body.pointer("/status/harvestAttempts"),
                Some(&json!(0)),
                "a successful attempt clears the accounting: {body}"
            );
            assert!(
                !harvest_stalled(&body),
                "a successful harvest must not carry a terminal condition: {body}"
            );
        })
        .await;
}

/// A retry-state write is identity-fenced: a CR deleted and recreated during an
/// awaited harvest must not have its retry state charged by the old
/// incarnation.
#[tokio::test(flavor = "current_thread")]
async fn a_replaced_cr_is_not_charged_by_a_delayed_retry_state_write() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeKube::start().await;
            let root = tempfile::tempdir().unwrap();
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let ctx = context(&fake, root.path(), &sim);
            let claims = claims(&ctx);
            // The global claim's `when=` gate fails closed on a cache miss
            // until its first authoritative cluster-wide list completes
            // (`listed`). Resolve that list up front — as the production
            // startup path does via `claim_namespaces` → `start` — so the
            // first reconcile cycle is not blinded.
            claims.refresh_all().await;
            let registry = harvest_registry(&ctx, &claims);

            seed(&fake, &registry, &ctx).await;
            let handle = fake.handle();
            let sidecar = Rc::new(ScriptedSidecar::new(
                move |_| {
                    // The CR is deleted and recreated while the harvest awaits
                    // its listing.
                    let mut replacement = sweep_body("Complete");
                    replacement["metadata"]["uid"] = json!("sweep-uid-replacement");
                    replacement["metadata"]["resourceVersion"] = json!("99");
                    handle.insert(
                        aiperf_core::kubernetes_contracts::vocabulary::cr::GROUP,
                        aiperf_core::kubernetes_contracts::vocabulary::cr::VERSION,
                        aiperf_core::kubernetes_contracts::vocabulary::cr::SWEEP_PLURAL,
                        NAMESPACE,
                        NAME,
                        replacement,
                    );
                    Err(FetchError::unavailable("sidecar is gone"))
                },
                |_, _| Err(FetchError::unavailable("sidecar is gone")),
            ));
            install_fetch_clients(Rc::new(ScriptedCaches(sidecar.clone())));
            mark_complete(&fake);

            let mut memory = ResourceMemory::new(Value::Null, false, ctx.clock().now_ns());
            let (_, body) = cycle(
                &fake,
                &registry,
                &ctx,
                &mut memory,
                &sim,
                WatchEventType::Modified,
            )
            .await;
            uninstall_fetch_clients();

            assert_eq!(
                body.pointer("/metadata/uid"),
                Some(&json!("sweep-uid-replacement")),
                "the replacement CR is the live object: {body}"
            );
            assert_eq!(
                body.pointer("/status/harvestAttempts"),
                None,
                "the old incarnation's retry state landed on the replacement CR: {body}"
            );
            assert_eq!(
                body.pointer("/status/harvestExhausted"),
                None,
                "the old incarnation's exhaustion flag landed on the replacement CR: {body}"
            );
        })
        .await;
}

/// Progress is recognised from the disk, not only from a returned failure.
///
/// An attempt can land result files and then panic: the reservation it made is
/// durable, but the post-work accounting that would have recognised the
/// progress never runs. A run of those must not be mistaken for stagnation —
/// otherwise a sweep that is demonstrably landing files every attempt is
/// terminalized by a bound that is supposed to bound *no progress*.
#[tokio::test(flavor = "current_thread")]
async fn a_panicking_harvest_that_lands_files_is_never_terminalized() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeKube::start().await;
            let root = tempfile::tempdir().unwrap();
            let results_root = root.path().to_path_buf();
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let ctx = context(&fake, root.path(), &sim);
            let claims = claims(&ctx);
            // The global claim's `when=` gate fails closed on a cache miss
            // until its first authoritative cluster-wide list completes
            // (`listed`). Resolve that list up front — as the production
            // startup path does via `claim_namespaces` → `start` — so the
            // first reconcile cycle is not blinded.
            claims.refresh_all().await;
            let registry = harvest_registry(&ctx, &claims);

            seed(&fake, &registry, &ctx).await;
            // The archive commit needs the child manifest; the harvest itself
            // does not write it.
            std::fs::create_dir_all(epoch_dir(&results_root)).unwrap();
            std::fs::write(
                epoch_dir(&results_root)
                    .join(aiperf_results::results_layout::SWEEP_CHILDREN_MANIFEST_NAME),
                br#"{"children": []}"#,
            )
            .unwrap();

            // Every attempt lands one more file and then panics; the harvest
            // only completes on attempt 26, well past the 20-attempt budget.
            let failing_attempts = 25_u64;
            let dir = epoch_dir(&results_root);
            let sidecar = Rc::new(ScriptedSidecar::new(
                |_| Ok(Some(vec![json!({"name": "aggregate.json"})])),
                move |call, _dest| {
                    if call < failing_attempts {
                        std::fs::write(dir.join(format!("partial-{call}.json")), b"{}").unwrap();
                        panic!("scripted harvest panic after landing a file");
                    }
                    std::fs::write(dir.join("aggregate.json"), b"{}").unwrap();
                    Ok(vec!["aggregate.json".to_owned()])
                },
            ));
            install_fetch_clients(Rc::new(ScriptedCaches(sidecar.clone())));
            mark_complete(&fake);

            let mut memory = ResourceMemory::new(Value::Null, false, ctx.clock().now_ns());
            let mut cycles = 0_u64;
            let mut body = Value::Null;
            loop {
                cycles += 1;
                assert!(
                    cycles <= failing_attempts + 10,
                    "a panicking harvest that keeps landing files never finished: {body}"
                );
                let (_, next) = cycle(
                    &fake,
                    &registry,
                    &ctx,
                    &mut memory,
                    &sim,
                    WatchEventType::Modified,
                )
                .await;
                body = next;
                assert!(
                    !exhausted(&body),
                    "cycle {cycles}: a harvest that keeps landing files was terminalized: {body}"
                );
                assert_progressing_attempt(&body, cycles, failing_attempts);
                if body
                    .pointer("/status/resultsAvailable")
                    .and_then(Value::as_bool)
                    == Some(true)
                {
                    break;
                }
            }
            uninstall_fetch_clients();

            assert_eq!(cycles, failing_attempts + 1, "all partial attempts ran");
            assert_eq!(
                sidecar.download_calls.get(),
                cycles,
                "one download per attempt"
            );
            assert!(
                cycles > EXPECTED_MAX_STAGNANT_ATTEMPTS,
                "the proof must run past the stagnation budget, ran {cycles}"
            );
            assert_eq!(
                body.pointer("/status/resultsAvailable")
                    .and_then(Value::as_bool),
                Some(true),
                "the progressing harvest never published its results: {body}"
            );
            assert!(
                !harvest_stalled(&body),
                "a progressing harvest must not carry a terminal condition: {body}"
            );
        })
        .await;
}

/// A post-work accounting write that fails must not turn progress into
/// stagnation.
///
/// A rejected accounting write leaves the reservation behind: the attempt is
/// charged, the persisted progress token stays at the pre-work snapshot, and
/// the disk keeps advancing. Twenty of those leave exactly the CR state built
/// here — twenty charged attempts, a token that says nothing landed, and files
/// that did. The next invocation must decide from the disk.
#[tokio::test(flavor = "current_thread")]
async fn a_lost_accounting_write_does_not_turn_progress_into_stagnation() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeKube::start().await;
            let root = tempfile::tempdir().unwrap();
            let results_root = root.path().to_path_buf();
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let ctx = context(&fake, root.path(), &sim);
            let claims = claims(&ctx);
            // The global claim's `when=` gate fails closed on a cache miss
            // until its first authoritative cluster-wide list completes
            // (`listed`). Resolve that list up front — as the production
            // startup path does via `claim_namespaces` → `start` — so the
            // first reconcile cycle is not blinded.
            claims.refresh_all().await;
            let registry = harvest_registry(&ctx, &claims);

            seed(&fake, &registry, &ctx).await;
            mark_complete(&fake);

            // Three attempts landed a file each; none of their accounting
            // writes reached the apiserver, so the persisted token still says
            // the epoch directory is empty.
            let dir = epoch_dir(&results_root);
            std::fs::create_dir_all(&dir).unwrap();
            for index in 0..3 {
                std::fs::write(dir.join(format!("partial-{index}.json")), b"{}").unwrap();
            }
            let mut body = fake.get(&sweep_key()).expect("the CR is stored");
            body["status"]["harvestAttempts"] = json!(EXPECTED_MAX_STAGNANT_ATTEMPTS);
            body["status"]["harvestStagnantAttempts"] = json!(EXPECTED_MAX_STAGNANT_ATTEMPTS);
            body["status"]["harvestProgress"] = json!("files=0;aggregate=false;sentinel=false");
            body["status"]["harvestExhausted"] = json!(false);
            fake.insert(
                aiperf_core::kubernetes_contracts::vocabulary::cr::GROUP,
                aiperf_core::kubernetes_contracts::vocabulary::cr::VERSION,
                aiperf_core::kubernetes_contracts::vocabulary::cr::SWEEP_PLURAL,
                NAMESPACE,
                NAME,
                body,
            );

            install_fetch_clients(Rc::new(ScriptedCaches(Rc::new(ScriptedSidecar::dead()))));

            let mut memory = ResourceMemory::new(Value::Null, false, ctx.clock().now_ns());
            let (_, body) = cycle(
                &fake,
                &registry,
                &ctx,
                &mut memory,
                &sim,
                WatchEventType::Modified,
            )
            .await;
            uninstall_fetch_clients();

            assert!(
                !exhausted(&body),
                "a harvest whose disk advanced past its stale token was terminalized: {body}"
            );
            assert_eq!(
                body.pointer("/status/harvestStagnantAttempts"),
                Some(&json!(1)),
                "the reconciliation must reset the counter and charge this attempt: {body}"
            );
            assert_eq!(
                body.pointer("/status/harvestAttempts"),
                Some(&json!(EXPECTED_MAX_STAGNANT_ATTEMPTS + 1)),
                "the attempt must still be reserved: {body}"
            );
            assert!(
                body.pointer("/status/harvestProgress")
                    .and_then(Value::as_str)
                    .is_some_and(|token| token.starts_with("files=3;")),
                "the persisted token must advance to what is on disk: {body}"
            );
        })
        .await;
}

/// Clearing `status.harvestExhausted` is a complete recovery.
///
/// The terminal write closes the counting window in the same patch that opens
/// the admission gate, so a repaired sweep is re-admitted with a fresh budget
/// instead of exhausting again on its very next invocation.
#[tokio::test(flavor = "current_thread")]
async fn clearing_the_exhaustion_flag_re_admits_the_harvest() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeKube::start().await;
            let root = tempfile::tempdir().unwrap();
            let results_root = root.path().to_path_buf();
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let ctx = context(&fake, root.path(), &sim);
            let claims = claims(&ctx);
            // The global claim's `when=` gate fails closed on a cache miss
            // until its first authoritative cluster-wide list completes
            // (`listed`). Resolve that list up front — as the production
            // startup path does via `claim_namespaces` → `start` — so the
            // first reconcile cycle is not blinded.
            claims.refresh_all().await;
            let registry = harvest_registry(&ctx, &claims);

            seed(&fake, &registry, &ctx).await;
            std::fs::create_dir_all(epoch_dir(&results_root)).unwrap();
            std::fs::write(
                epoch_dir(&results_root)
                    .join(aiperf_results::results_layout::SWEEP_CHILDREN_MANIFEST_NAME),
                br#"{"children": []}"#,
            )
            .unwrap();

            // 1. A dead sidecar drives the harvest to its terminal state.
            install_fetch_clients(Rc::new(ScriptedCaches(Rc::new(ScriptedSidecar::dead()))));
            mark_complete(&fake);

            let mut memory = ResourceMemory::new(Value::Null, false, ctx.clock().now_ns());
            let mut cycles = 0_u64;
            let mut body;
            loop {
                cycles += 1;
                assert!(
                    cycles <= EXPECTED_MAX_STAGNANT_ATTEMPTS + 40,
                    "the dead-sidecar harvest never stalled"
                );
                let (_, next) = cycle(
                    &fake,
                    &registry,
                    &ctx,
                    &mut memory,
                    &sim,
                    WatchEventType::Modified,
                )
                .await;
                body = next;
                if harvest_stalled(&body) {
                    break;
                }
            }
            assert!(exhausted(&body), "the admission guard must be set: {body}");
            assert_eq!(
                body.pointer("/status/harvestStagnantAttempts"),
                Some(&json!(0)),
                "the terminal write must close the counting window so that clearing \
                 harvestExhausted alone re-admits the harvest: {body}"
            );

            // 2. The cause is repaired and the operator clears the admission
            //    flag, which is the documented recovery.
            let dir = epoch_dir(&results_root);
            let healthy = Rc::new(ScriptedSidecar::new(
                |_| Ok(Some(vec![json!({"name": "aggregate.json"})])),
                move |_call, _dest| {
                    std::fs::write(dir.join("aggregate.json"), b"{}").unwrap();
                    Ok(vec!["aggregate.json".to_owned()])
                },
            ));
            install_fetch_clients(Rc::new(ScriptedCaches(healthy)));

            let mut cleared = fake.get(&sweep_key()).expect("the CR is stored");
            cleared["status"]
                .as_object_mut()
                .expect("status object")
                .remove("harvestExhausted");
            fake.insert(
                aiperf_core::kubernetes_contracts::vocabulary::cr::GROUP,
                aiperf_core::kubernetes_contracts::vocabulary::cr::VERSION,
                aiperf_core::kubernetes_contracts::vocabulary::cr::SWEEP_PLURAL,
                NAMESPACE,
                NAME,
                cleared,
            );

            // 3. The documented scheduling step: a restarted operator re-enters
            //    through the resume registration.
            let mut restarted = ResourceMemory::new(Value::Null, true, ctx.clock().now_ns());
            let mut recycles = 0_u64;
            loop {
                recycles += 1;
                assert!(
                    recycles <= 5,
                    "the re-admitted harvest did not finish in {recycles} cycles: {body}"
                );
                let (_, next) = cycle(
                    &fake,
                    &registry,
                    &ctx,
                    &mut restarted,
                    &sim,
                    WatchEventType::Added,
                )
                .await;
                body = next;
                if body
                    .pointer("/status/resultsAvailable")
                    .and_then(Value::as_bool)
                    == Some(true)
                {
                    break;
                }
                assert!(
                    !exhausted(&body),
                    "the re-admitted harvest exhausted again on cycle {recycles}: {body}"
                );
            }
            uninstall_fetch_clients();

            assert_eq!(
                body.pointer("/status/resultsAvailable")
                    .and_then(Value::as_bool),
                Some(true),
                "the repaired harvest never published its results: {body}"
            );
            assert!(
                !harvest_stalled(&body),
                "the terminal condition must be cleared by the successful attempt: {body}"
            );
            assert!(
                !exhausted(&body),
                "the admission guard must be cleared by the successful attempt: {body}"
            );
        })
        .await;
}
