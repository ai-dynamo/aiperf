// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The operator engine: informers feeding a per-object dispatch loop.
//!
//! The engine mirrors kopf's queueing model: one worker per object key
//! processes its events sequentially; different objects process
//! concurrently (cooperatively, on one `LocalSet`); a framework error
//! throttles the object's cycle with kopf's `error_delays` sequence — while
//! the window is active, events are consumed but the cycle is suppressed
//! (kopf's `should_run=False`), and the Fibonacci position advances only
//! per activated throttle; a handler delay re-enters the cycle on the
//! injected clock.
//!
//! One deliberate divergence from kopf is recorded here: when a throttle
//! window ends, this engine's scheduled wake re-runs the cycle even if no
//! new event arrived (kopf's post-error sleep wakes early only on stream
//! pressure, so there the next attempt waits for the next event). A
//! permanently failing object therefore self-heals here on the backoff
//! schedule alone, instead of staying broken until something else touches
//! it.
//!
//! A second divergence closes a gap kopf has but does not leak through: a
//! re-list (kube's `410 Gone` recovery) emits `Init`, one `InitApply` per
//! listed object, then `InitDone`, and emits NO `Delete` for an object that
//! vanished while the watch was down. kopf re-lists the same way and also
//! synthesizes no delete — but it keys workers on the object's uid and GCs
//! idle ones, so it never leaks; this engine keys workers by name, so the
//! dispatcher reconciles them against each listing: a live worker whose key
//! the completed listing did not contain is retired silently, with no
//! `DELETED` synthesized and no `on_delete` handler fired (kopf never fires
//! a delete handler for an event it never saw).
//!
//! The queues are bounded; kopf's are not (its watcher feeds unbounded
//! asyncio queues). Each informer's forwarding queue, the shared informer
//! channel and every per-object worker inbox have fixed capacities. Total
//! buffered bodies therefore scale with the active informer/worker matrix,
//! not just the shared channel's capacity. Full queues apply backpressure:
//! a full worker inbox paces the dispatcher, a full shared channel paces the
//! per-informer forwarders, and full forwarding queues pace watch reads (the
//! apiserver's flow control holds the rest). Delivery stays ordered and lossless —
//! kopf's backlog semantics — only the pacing under overload changes; a
//! slow handler delays later events instead of OOMing the operator. This
//! cannot deadlock: the worker is its inbox's only consumer and never
//! blocks on it (its patch re-entry and its timer wakes block only their
//! detached tasks), and the dispatcher's send selects shutdown so a
//! hung-above cycle can still be stopped. The re-entry cannot degrade to
//! the watch stream the way kopf's patch event does: the stale gate drops
//! the stream's redelivery of the applied body, so the re-entry rides a
//! detached send a full inbox cannot refuse.
//!
//! Composition contract (what the operator binary owns instead): the
//! registry is filled by the domain lanes, every object handler registered
//! with the namespace-ownership gate
//! ([`NamespaceClaim::owns_namespace_filter`](crate::operator::engine::namespace_claim::NamespaceClaim::owns_namespace_filter)); the namespace claim starts
//! (and conflicts fail startup) BEFORE [`OperatorEngine::run`] is called,
//! exactly as kopf runs startup handlers before any object handler; the
//! informers are created per (resource the apiserver serves, watched
//! namespace) — kopf's resource observer never spawns a watcher for a
//! selector matching no existing resource — and handed to `run` as
//! [`EventSource`]s. The composition's namespace and CRD observers then
//! keep the matrix current through [`TopologyChange`], as kopf's
//! orchestrator respawns the watcher matrix on every `insights.revised`
//! notification.

use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::hash_map::Entry;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::time::Duration;

use tokio::sync::mpsc;
use tracing::{debug, warn};

use crate::operator::engine::clock::EngineClock;
use crate::operator::engine::error::EngineError;
use crate::operator::engine::events::EventPoster;
use crate::operator::engine::reconcile::{
    self, ProcessOutcome, ReconcileSettings, ResourceApi, ResourceMemory, Throttle,
};
use crate::operator::engine::registry::HandlerRegistry;
use crate::operator::engine::registry::ResourceSelector;
use crate::operator::engine::timers::TimerHost;
use crate::operator::engine::watch::{
    EventSource, InformerEvent, InformerEventKind, RawEvent, SourceEnd, WatchEventType,
};

/// kopf's `watching.reconnect_backoff` (pause between watch reconnects).
pub const RECONNECT_BACKOFF: Duration = Duration::from_millis(100);

/// Capacity of the shared informer channel and each informer's forwarding
/// queue — native bounds (kopf's streams are unbounded; see the module docs).
/// A burst that outruns dispatch eventually paces watch reads. Bodies buffered
/// here scale with informer count; per-object worker inboxes add their own
/// separate capacity. This is not a process-wide object-count ceiling.
pub const INFORMER_CHANNEL_CAPACITY: usize = 1024;

/// A per-object worker inbox's capacity — a native bound, same rationale.
/// Deep enough that a healthy worker (cycle time far below the event rate
/// of one object) never backpressures in practice; shallow enough to cap
/// what a stuck object's backlog can retain.
pub const WORKER_QUEUE_CAPACITY: usize = 256;

/// Shared shutdown budget, leaving five seconds of the chart's 30 s grace
/// period for cleanup. In-flight cycles finish; queued cycles are not started.
pub const WORKER_DRAIN_TIMEOUT: Duration = Duration::from_secs(25);

/// One (resource, namespace, name) object key.
pub type ObjectKey = (ResourceSelector, String, String);

/// The identity of one informer: the resource it watches and the namespace
/// scope it watches it in (`None` = cluster-wide). kopf's
/// `EnsembleKey(resource, namespace)`.
pub type TopologyKey = (ResourceSelector, Option<String>);

/// A change to the informer matrix, emitted by the composition layer's
/// kopf-equivalent namespace and resource observers: a namespace newly
/// matching a watch pattern or a CRD
/// installed after startup joins the matrix; a deleted namespace or a
/// removed CRD leaves it.
pub enum TopologyChange {
    /// Begin watching this source; a no-op when its key is already watched
    /// (kopf's `spawn_missing_watchers`: `if dkey not in
    /// ensemble.watcher_tasks`).
    Add {
        /// The informer's identity.
        key: TopologyKey,
        /// The source driving it.
        source: Rc<dyn EventSource>,
    },
    /// Stop watching this informer; a no-op when it is not watched (kopf's
    /// `terminate_redundancies` stops exactly the keys that left the set).
    /// Already accepted shared-channel events drain before ordered silent
    /// retirement of this scope's workers; no in-flight cycle is aborted.
    Remove {
        /// The informer's identity.
        key: TopologyKey,
    },
}

/// The per-resource runtime binding.
pub struct ResourceBinding {
    /// The watched resource.
    pub selector: ResourceSelector,
    /// Its patch surface.
    pub api: Rc<dyn ResourceApi>,
    /// Whether the CRD declares a `status` subresource (AIPerf CRDs do).
    pub status_subresource: bool,
}

/// The reconcile engine.
pub struct OperatorEngine {
    registry: HandlerRegistry,
    settings: ReconcileSettings,
    clock: EngineClock,
    poster: EventPoster,
    bindings: HashMap<ResourceSelector, ResourceRuntime>,
    /// First-sighting record per object key: the current incarnation's uid.
    /// kopf keys the object's memory on its uid (see `classify_apply`), and
    /// forgets it on DELETED — so does this record.
    seen_keys: RefCell<HashMap<ObjectKey, String>>,
    workers: RefCell<HashMap<ObjectKey, WorkerHandle>>,
    /// The listing set of every informer whose listing is currently open:
    /// the `(resource, namespace, name)` keys delivered between kube's `Init`
    /// and its `InitDone`. kube's watcher re-lists on `410 Gone` and emits no
    /// `Delete` for an object that vanished while the watch was down, so this
    /// set is what lets the engine retire such an object's worker instead of
    /// leaking it for the process lifetime (see `finish_listing`).
    listings: RefCell<HashMap<TopologyKey, HashSet<ObjectKey>>>,
    shutdown: Shutdown,
    informer_health: Rc<RefCell<HashMap<TopologyKey, bool>>>,
    fatal: Rc<RefCell<Option<EngineError>>>,
}

struct ResourceRuntime {
    api: Rc<dyn ResourceApi>,
    status_subresource: bool,
}

struct WorkerHandle {
    inbox: mpsc::Sender<WorkerMessage>,
    task: tokio::task::JoinHandle<()>,
}

struct InformerHandle {
    task: tokio::task::JoinHandle<()>,
    stop: Shutdown,
}

enum WorkerMessage {
    Event(RawEvent),
    /// The cycle's own re-entry carrying the applied patch body (kopf's
    /// progress-patch MODIFIED event). Distinct from a stream event: it is
    /// trusted, so the stale gate's `<=` — which the record advanced to
    /// this exact body would otherwise trip — does not apply; only a
    /// strictly newer processed body supersedes it. Distinct from a wake:
    /// it is dropped when superseded instead of re-evaluating whatever the
    /// freshest body happens to be by then.
    Reentry(RawEvent),
    Wake,
    /// A completed listing found the object absent. Finish accepted events
    /// and in-flight writes first; retire silently at this ordered marker.
    Retire,
}

/// The cooperative shutdown signal shared by informers, workers, and timers.
///
/// The engine owns one instance; `run` drives it. Trigger it from the
/// composition's signal handling.
#[derive(Clone, Default)]
pub struct Shutdown {
    triggered: Rc<std::sync::atomic::AtomicBool>,
    notify: Rc<tokio::sync::Notify>,
}

impl Shutdown {
    /// Resolve when shutdown is requested.
    pub fn wait(&self) -> Pin<Box<dyn Future<Output = ()>>> {
        let triggered = self.triggered.clone();
        let notify = self.notify.clone();
        Box::pin(async move {
            // Register the waiter BEFORE loading the flag. The other order has
            // a lost-wakeup window: a `trigger()` landing between the load and
            // the registration calls `notify_waiters()`, which wakes zero
            // waiters and stores no permit, and this future then sleeps
            // forever despite the flag being set. `enable` reserves the slot so
            // a notification arriving after it is not lost.
            let notified = notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if triggered.load(std::sync::atomic::Ordering::SeqCst) {
                return;
            }
            notified.await;
        })
    }

    /// Whether shutdown was requested.
    #[must_use]
    pub fn is_triggered(&self) -> bool {
        self.triggered.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Request shutdown.
    pub fn trigger(&self) {
        self.triggered
            .store(true, std::sync::atomic::Ordering::SeqCst);
        self.notify.notify_waiters();
    }
}

impl OperatorEngine {
    /// An engine over the registry and the event poster. Bind resources
    /// with [`OperatorEngine::bind`], then share with
    /// [`OperatorEngine::shared`].
    #[must_use]
    pub fn new(
        registry: HandlerRegistry,
        settings: ReconcileSettings,
        clock: EngineClock,
        poster: EventPoster,
    ) -> Self {
        Self {
            registry,
            settings,
            clock,
            poster,
            bindings: HashMap::new(),
            seen_keys: RefCell::new(HashMap::new()),
            workers: RefCell::new(HashMap::new()),
            listings: RefCell::new(HashMap::new()),
            shutdown: Shutdown::default(),
            informer_health: Rc::default(),
            fatal: Rc::new(RefCell::new(None)),
        }
    }

    /// Share the engine for `run`.
    #[must_use]
    pub fn shared(self) -> Rc<Self> {
        Rc::new(self)
    }

    /// Bind a resource kind to its patch surface. Every resource the
    /// registry serves must be bound before `run`.
    pub fn bind(&mut self, binding: ResourceBinding) {
        self.bindings.insert(
            binding.selector.clone(),
            ResourceRuntime {
                api: binding.api,
                status_subresource: binding.status_subresource,
            },
        );
    }

    /// Run until `shutdown` resolves: spawn informers, dispatch events to
    /// per-object workers, then stop timers, workers, and the poster.
    ///
    /// The informer matrix is live: `topology` carries the composition
    /// layer's observer revisions — kopf's orchestrator respawns the
    /// watcher matrix on every `insights.revised` notification
    /// (`adjust_tasks`), which is how a
    /// namespace created after startup that matches a watch pattern, or a
    /// CRD installed after startup, begins reconciling without a restart.
    /// An empty matrix is not an exit condition: kopf idles with zero
    /// watchers until its observers resolve a watchable pair, so the loop
    /// waits on the topology channel instead of ending when no informer
    /// holds an event sender.
    ///
    /// A terminal credential-provider failure stops all informers and workers
    /// and is returned after cleanup, rather than restarting a refused provider.
    ///
    /// Must be called inside a `tokio::task::LocalSet` (the engine is
    /// single-threaded by design, matching kopf's one-loop semantics).
    pub async fn run(
        self: Rc<Self>,
        sources: Vec<(TopologyKey, Rc<dyn EventSource>)>,
        topology: mpsc::UnboundedReceiver<TopologyChange>,
    ) -> Result<(), EngineError> {
        let shutdown = self.shutdown.clone();
        let fatal = Rc::clone(&self.fatal);
        // The channel is BOUNDED, and the engine sizes it: a relist or update
        // burst that outruns the dispatcher paces the watch read instead of
        // accumulating object bodies. See `INFORMER_CHANNEL_CAPACITY`.
        //
        // Each informer is supervised, not merely started — `EventSource::run`
        // can surface an error and end (an auth failure, an HTTP error, a
        // decode failure), and an unsupervised informer would leave the
        // operator running and looking healthy while permanently blind to that
        // resource kind, because the shared channel stays open as long as any
        // other informer holds a sender. `spawn_informer` owns that restart
        // loop, with a bounded backoff so a hard failure does not spin; it is
        // also what keys the matrix by `TopologyKey` so `TopologyChange::Remove`
        // can stop its producer and flush accepted records before retirement.
        let (tx, mut rx) = mpsc::channel::<InformerEvent>(INFORMER_CHANNEL_CAPACITY);
        let mut informers = HashMap::new();
        for (key, source) in sources {
            spawn_informer(&self, &mut informers, key, source, &tx);
        }
        // The engine's own sender stays alive for the whole run: with zero
        // informers, `rx` must PEND on later topology additions instead of
        // closing the loop (see the doc above).

        let mut topology = Some(topology);
        loop {
            tokio::select! {
                () = shutdown.wait() => break,
                error = self.poster.failed() => {
                    let _ = fatal.borrow_mut().get_or_insert(error);
                    shutdown.trigger();
                    break;
                }
                change = async {
                    match &mut topology {
                        Some(receiver) => receiver.recv().await,
                        // The observers are gone; only shutdown and informer
                        // events can still arrive.
                        None => std::future::pending().await,
                    }
                } => {
                    match change {
                        Some(TopologyChange::Add { key, source }) => {
                            spawn_informer(&self, &mut informers, key, source, &tx);
                        }
                        Some(TopologyChange::Remove { key }) => {
                            let Some(mut informer) = informers.remove(&key) else { continue };
                            // Cancel only the producer, then keep dispatching
                            // while its forwarder flushes accepted source-local
                            // records. Awaiting it without pumping the shared
                            // inbox could deadlock on that inbox's backpressure.
                            informer.stop.trigger();
                            loop {
                                tokio::select! {
                                    biased;
                                    () = shutdown.wait() => { informer.task.abort(); break; }
                                    _ = &mut informer.task => break,
                                    event = rx.recv() => {
                                        if let Some(event) = event { self.dispatch(event).await; }
                                    }
                                }
                            }
                            self.informer_health.borrow_mut().remove(&key);
                            self.finish_topology_removal(&key, &mut rx).await;
                        }
                        // Every observer ended (kopf's permission fallbacks
                        // park forever instead): the matrix is final.
                        None => topology = None,
                    }
                }
                event = rx.recv() => {
                    let Some(event) = event else { break };
                    self.dispatch(event).await;
                }
            }
        }

        for informer in informers.into_values() {
            informer.task.abort();
        }
        shutdown.trigger();
        let mut workers: Vec<_> = self.workers.borrow_mut().drain().map(|(_, w)| w).collect();
        // Never cancel a healthy cycle between its durable writes merely
        // because SIGTERM arrived. All workers drain concurrently, under ONE
        // budget rather than a per-worker deadline that grows with object count.
        let drained = aiperf_core::clock::timeout(
            &self.clock.inner(),
            crate::operator::engine::clock::duration_ns(WORKER_DRAIN_TIMEOUT),
            async {
                for worker in &mut workers {
                    let _ = (&mut worker.task).await;
                }
            },
        )
        .await;
        if drained.is_err() {
            warn!(
                timeout_secs = WORKER_DRAIN_TIMEOUT.as_secs(),
                unfinished = workers
                    .iter()
                    .filter(|worker| !worker.task.is_finished())
                    .count(),
                "operator drain deadline expired; aborting unfinished workers; pending writes may be incomplete"
            );
            for worker in &workers {
                worker.task.abort();
            }
            for worker in workers {
                if !worker.task.is_finished() {
                    let _ = worker.task.await;
                }
            }
        }
        self.poster.stop().await;
        let error = fatal.borrow_mut().take();
        error.map_or(Ok(()), Err)
    }

    /// Route one informer event to its object's worker, or reconcile the
    /// worker set when the event is a listing boundary.
    ///
    /// A full worker inbox BACKPRESSURES the dispatcher — kopf's backlog
    /// semantics are ordered and lossless, so the event waits for queue
    /// space rather than dropping — and through the shared channel paces
    /// the informers (see the module docs). Shutdown still wins while the
    /// send waits: queued work is abandoned at shutdown either way (kopf
    /// drops its backlogs there too).
    async fn dispatch(self: &Rc<Self>, event: InformerEvent) {
        let InformerEvent {
            resource,
            scope,
            kind,
        } = event;
        let raw = match kind {
            // kube's `Init`: open this informer's listing set, replacing any
            // earlier one (a re-list supersedes the set it replaces).
            InformerEventKind::ListingStart => {
                self.listings
                    .borrow_mut()
                    .insert((resource, scope), HashSet::new());
                return;
            }
            // kube's `InitDone`: the listing is complete, so every live worker
            // for this informer that the listing did not contain belongs to an
            // object that vanished while the watch was down.
            InformerEventKind::ListingDone => {
                self.finish_listing(&resource, scope.as_deref()).await;
                return;
            }
            InformerEventKind::WatchConnected => return,
            InformerEventKind::Object(raw) => raw,
        };
        // A `watcher::Event::Apply` carries no ADDED/MODIFIED distinction —
        // kube's watcher reports "the object is now this" — so the engine makes
        // it the way the apiserver does: the first sighting of an object
        // incarnation (its uid) is ADDED, every later one is MODIFIED, and a
        // recreation after a DELETED is ADDED again. `@kopf.on.event` handlers
        // see the difference, and a handler that branches on it would otherwise
        // be told ADDED forever.
        let raw = self.classify_apply(&resource, scope.as_deref(), raw);
        let Some(namespace) = raw
            .body
            .get("metadata")
            .and_then(|m| m.get("namespace"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
            .or_else(|| scope.clone())
        else {
            warn!(resource = %resource.plural, "event without a namespace; dropped");
            return;
        };
        let Some(name) = raw
            .body
            .get("metadata")
            .and_then(|m| m.get("name"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
        else {
            warn!(resource = %resource.plural, "event without a name; dropped");
            return;
        };
        let key: ObjectKey = (resource.clone(), namespace, name);
        // A listed object (kopf's `type: None`) is a member of the listing
        // currently open for this informer; `finish_listing` retires the
        // workers whose keys are absent from that set.
        if raw.event_type.is_none()
            && let Some(listed) = self.listings.borrow_mut().get_mut(&(resource, scope))
        {
            listed.insert(key.clone());
        }
        let noticed_by_listing = raw.event_type.is_none();
        self.send_to_worker(key, WorkerMessage::Event(raw), noticed_by_listing)
            .await;
    }

    async fn send_to_worker(
        self: &Rc<Self>,
        key: ObjectKey,
        mut message: WorkerMessage,
        noticed_by_listing: bool,
    ) {
        loop {
            let sender = {
                let mut workers = self.workers.borrow_mut();
                match workers.get(&key) {
                    Some(worker) if !worker.task.is_finished() => worker.inbox.clone(),
                    _ if matches!(message, WorkerMessage::Retire) => {
                        // A real DELETED may already have retired this worker.
                        // Never create memory just to forget it.
                        workers.remove(&key);
                        return;
                    }
                    _ => {
                        // kopf's `ResourceMemories.recall`:
                        // `noticed_by_listing` is set
                        // from the sighting that CREATES the memory and is
                        // never overwritten by later events. The memory is
                        // born with the worker, so the spawning event's kind
                        // is the first sighting.
                        let worker = self.spawn_worker(key.clone(), noticed_by_listing);
                        let inbox = worker.inbox.clone();
                        workers.insert(key.clone(), worker);
                        inbox
                    }
                }
            };
            // No `workers` borrow is held across this await.
            let sent = tokio::select! {
                // Deterministic under a simultaneous readiness race:
                // shutdown is always observed first.
                biased;
                () = self.shutdown.wait() => return,
                result = sender.send(message) => result,
            };
            match sent {
                Ok(()) => return,
                Err(mpsc::error::SendError(unsent)) => {
                    // The worker exited between the lookup and the send
                    // (its object was deleted). Drop the stale handle and
                    // respawn, exactly as the lookup above does for an
                    // already-finished worker — but only when the map still
                    // names the channel that failed. A retirement can drain
                    // this inbox and install a replacement at the same key
                    // while this send is parked on a full queue; removing
                    // that entry would leave the replacement running
                    // untracked, and the next event for the key would spawn
                    // a second worker alongside it.
                    let mut workers = self.workers.borrow_mut();
                    let stale = workers
                        .get(&key)
                        .is_some_and(|worker| worker.inbox.same_channel(&sender));
                    if stale {
                        workers.remove(&key);
                    }
                    drop(workers);
                    message = unsent;
                }
            }
        }
    }

    fn spawn_worker(self: &Rc<Self>, key: ObjectKey, noticed_by_listing: bool) -> WorkerHandle {
        let (tx, mut rx) = mpsc::channel::<WorkerMessage>(WORKER_QUEUE_CAPACITY);
        let self_tx = tx.clone();
        let engine = self.clone();
        let engine_shutdown = engine.shutdown.clone();
        let task = tokio::task::spawn_local(async move {
            let tx = self_tx;
            let (resource, namespace, name) = key.clone();
            let Some(runtime) = engine
                .bindings
                .get(&resource)
                .map(|b| (b.api.clone(), b.status_subresource))
            else {
                warn!(resource = %resource.plural, "no API binding for a watched resource");
                return;
            };
            let (api, status_subresource) = runtime;
            // The worker owns the object's memory outright; the cells shared
            // with timer daemons (latest body, idle reset) are `Rc` inside.
            let mut memory = ResourceMemory::new(
                serde_json::Value::Null,
                noticed_by_listing,
                engine.clock.now_ns(),
            );
            let timer_host = TimerHost { status_subresource };
            let mut pending_delay_task: Option<tokio::task::JoinHandle<()>> = None;
            let mut pending_reentry_task: Option<tokio::task::JoinHandle<()>> = None;
            loop {
                let message = tokio::select! {
                    biased;
                    () = engine_shutdown.wait() => break,
                    message = rx.recv() => message,
                };
                let Some(message) = message else { break };
                let is_wake = matches!(message, WorkerMessage::Wake);
                let event = match message {
                    WorkerMessage::Retire => {
                        retire_worker(&engine, &key, &mut rx);
                        break;
                    }
                    WorkerMessage::Event(event) => {
                        // kopf's consistency guarantee, adapted to the
                        // re-entry design: kopf's worker runs no
                        // state-dependent cause until the watch stream
                        // delivers its own patch's resourceVersion
                        // (kopf's `expected_version`,
                        // `settings.persistence.consistency_timeout`). This
                        // engine re-enters on the patch response instead, so
                        // the stream's later delivery of that state — or of
                        // any older state, including the intermediate writes
                        // of the cycle's own multi-write patch sequence,
                        // which the stream can deliver after the cycle
                        // already re-entered on the final applied body —
                        // must not drive another cycle: the superseded body
                        // predates the stored diff-base essence, and
                        // re-detecting creation on it re-runs create
                        // handlers against children the earlier run already
                        // created.
                        if is_stale_event(&event, &memory.latest_body.borrow()) {
                            debug!(
                                namespace = %namespace,
                                name = %name,
                                "dropping a superseded watch event"
                            );
                            continue;
                        }
                        event
                    }
                    WorkerMessage::Reentry(event) => {
                        // The re-entry carries exactly the applied body the
                        // freshest-body record was advanced to, so the stale
                        // gate's `<=` would discard it; it is dropped only
                        // when a strictly newer body was processed since it
                        // was queued — the same supersession rule, from the
                        // trusted side.
                        let superseded = match (
                            resource_version(&event.body),
                            resource_version(&memory.latest_body.borrow()),
                        ) {
                            (Some(event_rv), Some(latest_rv)) => event_rv < latest_rv,
                            _ => false,
                        };
                        if superseded {
                            debug!(
                                namespace = %namespace,
                                name = %name,
                                "dropping a superseded patch re-entry"
                            );
                            continue;
                        }
                        event
                    }
                    WorkerMessage::Wake => RawEvent {
                        // A scheduled re-entry is a no-op re-evaluation of
                        // the freshest body (kopf re-enters via its own
                        // patch's MODIFIED watch event).
                        event_type: Some(WatchEventType::Modified),
                        body: memory.latest_body.borrow().clone(),
                    },
                };
                let is_deleted = event.event_type == Some(WatchEventType::Deleted);
                // kopf's identity rule for the memory (see
                // `reset_memory_for_new_incarnation`): a same-name recreation
                // is a different object, so a worker that outlived its
                // incarnation must not hand the new object the old one's
                // throttle window, timers, or carried patch.
                if reset_memory_for_new_incarnation(&mut memory, &event, engine.clock.now_ns()) {
                    debug!(
                        namespace = %namespace,
                        name = %name,
                        "a new incarnation; the object's memory was reset"
                    );
                    // The old incarnation's pending wake and re-entry carry
                    // its body; neither may drive a cycle against the new
                    // memory.
                    if let Some(task) = pending_delay_task.take() {
                        task.abort();
                    }
                    if let Some(task) = pending_reentry_task.take() {
                        task.abort();
                    }
                }
                // kopf's `throttled` gate: while a framework-error window is
                // active the cycle is suppressed — events are consumed (and
                // the freshest body tracked, as kopf's recall/live-body
                // update runs before the gate) but no
                // cycle runs and the Fibonacci position does not advance.
                // The wake scheduled at activation re-enters when the window
                // ends; kopf instead idles until the next event arrives, so
                // the wake is this engine's deliberate self-heal for a
                // permanently quiet object (see the module docs).
                match memory.throttle_gate(engine.clock.now_ns()) {
                    Throttle::Wait(remaining) => {
                        if is_wake {
                            // A wake that fired inside the window waits out
                            // the remainder instead of running early.
                            schedule_wake(&engine.clock, &tx, &mut pending_delay_task, remaining);
                        } else {
                            *memory.latest_body.borrow_mut() = event.body.clone();
                        }
                        if is_deleted {
                            // kopf forgets the object's memory once it is
                            // gone, throttled or not.
                            retire_worker(&engine, &key, &mut rx);
                            break;
                        }
                        continue;
                    }
                    Throttle::Run => {
                        if memory.throttled_until_ns.take().is_some() {
                            debug!(
                                namespace = %namespace,
                                name = %name,
                                "throttling is over; resuming normal operation"
                            );
                        }
                    }
                }
                let result = reconcile::process_resource_event(
                    &engine.registry,
                    &engine.settings,
                    &resource,
                    status_subresource,
                    &api,
                    &engine.poster.sink(),
                    &engine.clock,
                    &mut memory,
                    event,
                    &timer_host,
                    &engine_shutdown,
                )
                .await;
                match result {
                    Ok(ProcessOutcome {
                        delays,
                        patched_body,
                        ..
                    }) => {
                        memory.clear_throttle();
                        let patched = patched_body.is_some();
                        if let Some(body) = patched_body {
                            // Advance the freshest-body record to the APPLIED
                            // body before re-entering: each write of the
                            // patch sequence (body merge, status merge)
                            // bumped the resourceVersion and generates a
                            // watch event, and with the record still at the
                            // cycle's input the stale gate would admit those
                            // deliveries — re-running a state-dependent cause
                            // on a state that predates the cycle's own
                            // writes, which kopf's consistency wait exists to
                            // forbid. The record never moves backwards: a
                            // strictly newer streamed body processed in
                            // between stays the freshest.
                            advance_latest_body(&memory.latest_body, &body);
                            // Re-enter with the applied body (kopf waits for
                            // its own patch's watch event; same effect
                            // without the round trip) as a trusted message:
                            // the gate now drops the stream's redelivery of
                            // this state, so the re-entry must not depend on
                            // it — nor on a `try_send` a full inbox could
                            // refuse. The detached send blocks only its own
                            // task, never the inbox's only consumer.
                            schedule_reentry(&tx, &mut pending_reentry_task, body);
                        }
                        if let Some(delay) = delays.into_iter().min()
                            && (patched || delay > Duration::ZERO)
                        {
                            // A mid-cause zero delay (unrun handlers remain)
                            // re-enters via the applied patch above — kopf's
                            // progress-patch MODIFIED event. With NO applied
                            // patch a zero-delay wake would hot-loop against
                            // an object the cycle could not change (e.g. the
                            // patch was 404-swallowed because the object is
                            // gone), where kopf throttles on the patch error
                            // instead. Positive delays always get their wake.
                            schedule_wake(&engine.clock, &tx, &mut pending_delay_task, delay);
                        }
                    }
                    Err(error @ EngineError::CredentialProvider(_)) => {
                        let _ = engine.fatal.borrow_mut().get_or_insert(error);
                        engine_shutdown.trigger();
                        break;
                    }
                    Err(error) => {
                        // Framework error: open the throttle window with the
                        // next `error_delays` step. The gate above suppresses
                        // every cycle until the window ends (kopf's
                        // `should_run=False`); the scheduled wake then
                        // re-evaluates the freshest body — which kopf does
                        // NOT do (its post-error sleep only wakes early on
                        // stream pressure), so a
                        // permanently quiet object self-heals here.
                        let delay = memory.activate_throttle(engine.clock.now_ns());
                        warn!(%error, namespace = %namespace, name = %name, "reconcile cycle failed; throttled");
                        schedule_wake(&engine.clock, &tx, &mut pending_delay_task, delay);
                    }
                }
                if is_deleted {
                    // kopf forgets the object's memory once it is gone.
                    retire_worker(&engine, &key, &mut rx);
                    break;
                }
            }
            // Timer daemons share the stop signal but may still be publishing
            // a result. Keep their memory alive until they exit, within run's
            // shared drain deadline, instead of tearing down the runtime early.
            if engine_shutdown.is_triggered() {
                loop {
                    let delays =
                        crate::operator::engine::timers::stop_timers(&mut memory.timers).await;
                    let Some(delay) = delays.into_iter().min() else {
                        break;
                    };
                    engine.clock.sleep(delay).await;
                }
            }
            if let Some(task) = pending_delay_task {
                task.abort();
            }
            if let Some(task) = pending_reentry_task {
                task.abort();
            }
        });
        WorkerHandle { inbox: tx, task }
    }
}

/// An object body's `metadata.uid` — the identity kopf keys an object's
/// memory on (`_build_key`). An absent uid is `None`, which
/// the callers treat as "no identity to compare".
fn body_uid(body: &serde_json::Value) -> Option<&str> {
    body.get("metadata")
        .and_then(|m| m.get("uid"))
        .and_then(serde_json::Value::as_str)
}

/// A body's resourceVersion as a comparable revision. The consistency gate
/// targets Kubernetes' ordered etcd-backed watch: decimal revisions are ordered
/// across writes, including same-name UID replacements, not per-object counters.
/// Kubernetes' general API contract treats RVs as opaque; custom sources with
/// unordered numeric RVs are outside this optimization's contract. Missing or
/// nonnumeric RVs compare as unknown and fail open.
fn resource_version(body: &serde_json::Value) -> Option<u64> {
    body.get("metadata")
        .and_then(|m| m.get("resourceVersion"))
        .and_then(serde_json::Value::as_str)
        .and_then(|rv| rv.parse::<u64>().ok())
}

/// Whether an informer event carries a state the worker has already
/// processed or superseded, making another cycle on it a duplicate.
///
/// An event whose version is not newer than the freshest known body — the
/// applied-write high-water mark, not only the last cycle's input — can
/// only restate what a later cycle already saw. DELETED is exempt: it is
/// the object's final sighting and the worker's cleanup depends on seeing
/// it (and the apiserver does not bump the version when the last
/// finalizer's removal deletes the object, so a final DELETED can carry a
/// version the engine has already seen).
///
/// Listing `None` is a body observation, not an unconditional callback: an
/// equal/older relisted body is suppressed too. A fresh worker still receives
/// `None` for its first listing and remembers that origin for resume semantics.
fn is_stale_event(event: &RawEvent, latest_body: &serde_json::Value) -> bool {
    if event.event_type == Some(WatchEventType::Deleted) {
        return false;
    }
    match (resource_version(&event.body), resource_version(latest_body)) {
        (Some(event_rv), Some(latest_rv)) => event_rv <= latest_rv,
        _ => false,
    }
}

/// Advance the freshest-body record to an applied patch's body when its
/// version is newer. Fails open toward the applied body when either version
/// is unparseable — the apiserver returned it in response to the cycle's
/// own write — but never moves the record backwards: a strictly newer
/// streamed body processed in between stays the freshest.
pub(crate) fn advance_latest_body(
    latest_body: &RefCell<serde_json::Value>,
    body: &serde_json::Value,
) {
    let replace = match (
        resource_version(body),
        resource_version(&latest_body.borrow()),
    ) {
        (Some(new_rv), Some(latest_rv)) => new_rv > latest_rv,
        _ => true,
    };
    if replace {
        *latest_body.borrow_mut() = body.clone();
    }
}

/// Reset the object's memory when an event belongs to a new incarnation,
/// returning whether the memory was replaced.
///
/// kopf keys an object's memory on its uid (`_build_key`),
/// so a same-name recreation is a different object with fresh memory. This
/// engine keys workers by name (`retire_worker`) and a DELETED can be missed
/// while the watch is down, so a worker can outlive its incarnation — and
/// would otherwise hand the new object the old one's throttle window, timer
/// daemons, freshest body, and carried patch. The dispatcher classifies the
/// same uid change as ADDED (`classify_apply`); this is the memory half of
/// that identity.
///
/// A DELETED is never a reincarnation: it is the current object's final
/// sighting, and the worker's cleanup path depends on seeing it.
fn reset_memory_for_new_incarnation(
    memory: &mut ResourceMemory,
    event: &RawEvent,
    born_at_ns: i64,
) -> bool {
    if event.event_type == Some(WatchEventType::Deleted) {
        return false;
    }
    let Some(uid) = body_uid(&event.body) else {
        return false;
    };
    let is_new = {
        let latest = memory.latest_body.borrow();
        body_uid(&latest).is_some_and(|known| known != uid)
    };
    if !is_new {
        return false;
    }
    // The new memory is born with the new incarnation's first sighting, so
    // `noticed_by_listing` comes from this event — the dispatcher's rule for
    // the event that creates a worker's memory. Dropping the old memory stops
    // its timer daemons (`TimerDaemon`'s `Drop`).
    *memory = ResourceMemory::new(event.body.clone(), event.event_type.is_none(), born_at_ns);
    true
}

/// Forget a deleted object's worker and hand its still-queued events to a
/// fresh worker.
///
/// kopf forgets the object's memory once it is gone,
/// but its per-key queue outlives any one cycle, so a delete/recreate burst
/// keeps its ordering: the new incarnation's events run after the old
/// incarnation's teardown. This engine keys workers by (resource,
/// namespace, name) — both incarnations share the key — and the
/// dispatcher's retry only covers sends that FAIL, not events already
/// accepted into the inbox, so a queued new-incarnation ADDED would die
/// with the deleted incarnation's worker and the replacement would stay
/// unreconciled until the next relist. Drain the inbox into a replacement
/// worker first. Everything here is synchronous, so the removal, drain, and
/// respawn are atomic against the dispatcher on this single-threaded
/// `LocalSet`: a send that raced the removal fails and the dispatcher's
/// retry finds the replacement behind the drained backlog, preserving
/// stream order.
///
/// Queued wakes and re-entries are dropped, not forwarded: both re-evaluate
/// or carry the deleted incarnation's body, which a fresh memory must never
/// see. Retire controls after a real event survive: a queued recreation may
/// itself be absent from the completed listing. Leading Retires are satisfied
/// by the current teardown and need no replacement worker.
fn retire_worker(
    engine: &Rc<OperatorEngine>,
    key: &ObjectKey,
    rx: &mut mpsc::Receiver<WorkerMessage>,
) {
    engine.workers.borrow_mut().remove(key);
    if engine.shutdown.is_triggered() {
        return; // Shutdown never starts replacement cycles from the backlog.
    }
    let mut queued = Vec::new();
    while let Ok(message) = rx.try_recv() {
        match message {
            WorkerMessage::Event(_) => queued.push(message),
            WorkerMessage::Retire if !queued.is_empty() => queued.push(message),
            _ => {}
        }
    }
    let Some(WorkerMessage::Event(first)) = queued.first() else {
        return;
    };
    // The replacement's memory is born with the first queued event, so its
    // `noticed_by_listing` comes from that sighting — the dispatcher's rule.
    let noticed_by_listing = first.event_type.is_none();
    let worker = engine.spawn_worker(key.clone(), noticed_by_listing);
    let inbox = worker.inbox.clone();
    engine.workers.borrow_mut().insert(key.clone(), worker);
    for message in queued {
        // The backlog came out of a same-capacity inbox, so it fits, and
        // the replacement cannot have exited during this synchronous
        // teardown.
        let _ = inbox.try_send(message);
    }
}

/// The first backoff before restarting an informer that ended early.
const INFORMER_RESTART_BACKOFF: Duration = Duration::from_secs(1);

/// Spawn one supervised informer for `key`, unless it already runs.
///
/// Each informer is supervised, not merely started. `EventSource::run` can
/// surface an error and end — an auth failure, an HTTP error, a decode
/// failure — and an unsupervised informer would leave the operator running
/// and looking healthy while permanently blind to that resource kind,
/// because the shared channel stays open as long as any other informer
/// holds a sender. Terminal credential-provider refusals stop the operator;
/// otherwise the supervisor restarts a source that ends before shutdown,
/// with a bounded backoff so a hard failure does not spin.
fn spawn_informer(
    engine: &OperatorEngine,
    informers: &mut HashMap<TopologyKey, InformerHandle>,
    key: TopologyKey,
    source: Rc<dyn EventSource>,
    tx: &mpsc::Sender<InformerEvent>,
) {
    // kopf's spawn_missing_watchers: `if dkey not in ensemble.watcher_tasks`.
    let std::collections::hash_map::Entry::Vacant(slot) = informers.entry(key.clone()) else {
        return;
    };
    let tx = tx.clone();
    let shutdown = engine.shutdown.clone();
    let clock = engine.clock.clone();
    let fatal = Rc::clone(&engine.fatal);
    let health = engine.informer_health.clone();
    health.borrow_mut().insert(key.clone(), false);
    struct HealthGuard {
        key: TopologyKey,
        health: Rc<RefCell<HashMap<TopologyKey, bool>>>,
    }
    impl Drop for HealthGuard {
        fn drop(&mut self) {
            if let Some(ready) = self.health.borrow_mut().get_mut(&self.key) {
                *ready = false;
            }
        }
    }
    let stop = Shutdown::default();
    let stopped = stop.clone();
    let task = tokio::task::spawn_local(async move {
        let _health_guard = HealthGuard {
            key: key.clone(),
            health: health.clone(),
        };
        let mut backoff = INFORMER_RESTART_BACKOFF;
        // Keep listing state across retained-stream retries. Connection proof
        // cannot replace an initial snapshot or finish an interrupted relist.
        let mut listing = false;
        let mut has_complete_listing = false;
        while !shutdown.is_triggered() && !stopped.is_triggered() {
            // `run` takes `self: Rc<Self>`, so each attempt gets its
            // own handle to the same source.
            let started_ns = clock.now_ns();
            let (source_tx, mut source_rx) =
                mpsc::channel::<InformerEvent>(INFORMER_CHANNEL_CAPACITY);
            let running = std::cell::Cell::new(true);
            let forward = async {
                while let Some(event) = source_rx.recv().await {
                    let healthy = match &event.kind {
                        InformerEventKind::ListingStart => {
                            listing = true;
                            has_complete_listing = false;
                            Some(false)
                        }
                        InformerEventKind::ListingDone => {
                            listing = false;
                            has_complete_listing = true;
                            Some(true)
                        }
                        InformerEventKind::WatchConnected => Some(has_complete_listing && !listing),
                        InformerEventKind::Object(raw) if !listing && raw.event_type.is_some() => {
                            Some(true)
                        }
                        _ => None,
                    };
                    if let Some(healthy) = healthy {
                        health
                            .borrow_mut()
                            .insert(key.clone(), healthy && running.get());
                    }
                    tokio::select! {
                        () = shutdown.wait() => return,
                        result = tx.send(event) => if result.is_err() { return },
                    }
                }
            };
            tokio::pin!(forward);
            let (end, forwarded) = {
                let run = source.clone().run(source_tx, shutdown.wait());
                tokio::pin!(run);
                tokio::select! {
                    biased;
                    () = stopped.wait() => (SourceEnd::Shutdown, false),
                    end = &mut run => (end, false),
                    () = &mut forward => {
                        let end = tokio::select! {
                            () = shutdown.wait() => SourceEnd::Shutdown,
                            () = stopped.wait() => SourceEnd::Shutdown,
                            end = &mut run => end,
                        };
                        (end, true)
                    },
                }
                // Drop the producer future (and its sender) before draining
                // the forwarder, including when it was blocked on send.
            };
            running.set(false);
            health.borrow_mut().insert(key.clone(), false);
            // Preserve every accepted event on failure, but never let an old
            // queued ListingDone resurrect readiness after the source failed.
            if !forwarded && !shutdown.is_triggered() {
                forward.await;
            }
            // A run that outlived the base backoff was healthy: whatever
            // ended it is an isolated failure, not a restart spin, so the
            // pacing restarts from the base instead of letting unrelated
            // failures accumulate toward the cap. Only back-to-back fast
            // failures escalate.
            if clock.now_ns().saturating_sub(started_ns)
                >= crate::operator::engine::clock::duration_ns(INFORMER_RESTART_BACKOFF)
            {
                backoff = INFORMER_RESTART_BACKOFF;
            }
            match end {
                SourceEnd::Shutdown => return,
                SourceEnd::Ended => {
                    if shutdown.is_triggered() {
                        return;
                    }
                    tracing::warn!(
                        backoff_secs = backoff.as_secs(),
                        "informer ended before shutdown; restarting it"
                    );
                }
                SourceEnd::Failed(error @ EngineError::CredentialProvider(_))
                | SourceEnd::WatchError(error @ EngineError::CredentialProvider(_)) => {
                    tracing::error!(%error, "informer credentials failed; stopping the operator");
                    let _ = fatal.borrow_mut().get_or_insert(error);
                    shutdown.trigger();
                    return;
                }
                SourceEnd::Failed(error) | SourceEnd::WatchError(error) => {
                    if shutdown.is_triggered() {
                        return;
                    }
                    tracing::warn!(
                        %error,
                        backoff_secs = backoff.as_secs(),
                        "informer failed; restarting it"
                    );
                }
            }
            let cancelled = tokio::select! {
                () = shutdown.wait() => true,
                () = stopped.wait() => true,
                () = source_backoff(&clock, backoff) => false,
            };
            if cancelled {
                return;
            }
            backoff = (backoff * 2).min(INFORMER_RESTART_BACKOFF_MAX);
        }
    });
    slot.insert(InformerHandle { task, stop });
}

/// The cap on that backoff, so a permanently failing source retries steadily
/// rather than spinning or giving up.
const INFORMER_RESTART_BACKOFF_MAX: Duration = Duration::from_secs(60);

/// Wait out an informer restart backoff on the engine's injected clock.
///
/// Restart pacing is engine scheduling like any other wait here: the injected
/// clock keeps the whole engine on one time domain, so a simulated-clock test
/// drives informer recovery deterministically (the crate's contract is that
/// nothing calls `tokio::time` directly — and this harness panics if it does).
async fn source_backoff(clock: &EngineClock, duration: Duration) {
    clock.sleep(duration).await;
}

/// Enqueue the cycle's patch re-entry from a detached task, replacing any
/// older pending re-entry (its body is strictly older and the gate would
/// drop it anyway). A blocking send is safe in this detached task for the
/// same reason as the timer wakes (`schedule_wake`): it is not the inbox's
/// consumer, a full inbox drains as the worker runs, and a dead worker
/// errors the send. The send must not be a `try_send`: with the stale gate
/// dropping the watch stream's redelivery of the applied body, a refused
/// re-entry would stall the handler chain until an unrelated event arrives.
fn schedule_reentry(
    tx: &mpsc::Sender<WorkerMessage>,
    pending: &mut Option<tokio::task::JoinHandle<()>>,
    body: serde_json::Value,
) {
    if let Some(task) = pending.take() {
        task.abort();
    }
    let tx = tx.clone();
    *pending = Some(tokio::task::spawn_local(async move {
        let _ = tx
            .send(WorkerMessage::Reentry(RawEvent {
                event_type: Some(WatchEventType::Modified),
                body,
            }))
            .await;
    }));
}

/// Schedule a wake after `delay`, replacing any older pending wake.
fn schedule_wake(
    clock: &EngineClock,
    tx: &mpsc::Sender<WorkerMessage>,
    pending: &mut Option<tokio::task::JoinHandle<()>>,
    delay: Duration,
) {
    if let Some(task) = pending.take() {
        task.abort();
    }
    let clock = clock.clone();
    let tx = tx.clone();
    *pending = Some(tokio::task::spawn_local(async move {
        clock.sleep(delay).await;
        // A blocking send is safe in this detached task: it is not the
        // inbox's consumer, a full inbox drains as the worker runs, and a
        // dead worker errors the send. A newer wake aborts this task.
        let _ = tx.send(WorkerMessage::Wake).await;
    }));
}

impl OperatorEngine {
    /// Maintain the per-object first-sighting record and give an `Apply` its
    /// ADDED-or-MODIFIED type from it.
    ///
    /// kopf keys an object's identity on its uid (`_build_key`) and forgets
    /// the memory once the object is gone;
    /// the apiserver types its watch events per incarnation, so a
    /// deleted-then-recreated object under the same name is ADDED again.
    /// This record mirrors that identity: an `Apply` whose key was never seen
    /// — or whose uid differs from the recorded one, i.e. a new incarnation —
    /// is ADDED; a DELETED drops the record, so it neither grows unboundedly
    /// over a churning name nor misclassifies the next incarnation's first
    /// `Apply`. Listings seed this record too, but pass through with their
    /// `None` type intact: the next Apply of that UID is MODIFIED, not ADDED.
    fn classify_apply(
        self: &Rc<Self>,
        resource: &ResourceSelector,
        scope: Option<&str>,
        event: RawEvent,
    ) -> RawEvent {
        let event_type = event.event_type;
        if event_type == Some(WatchEventType::Modified) {
            return event;
        }
        let Some(namespace) = event
            .body
            .get("metadata")
            .and_then(|m| m.get("namespace"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
            .or_else(|| scope.map(str::to_owned))
        else {
            return event;
        };
        let Some(name) = event
            .body
            .get("metadata")
            .and_then(|m| m.get("name"))
            .and_then(serde_json::Value::as_str)
        else {
            return event;
        };
        let key = (resource.clone(), namespace, name.to_owned());
        if event_type == Some(WatchEventType::Deleted) {
            self.seen_keys.borrow_mut().remove(&key);
            return event;
        }
        // An apiserver object always carries a uid; a body without one keeps
        // the presence-only classification.
        let uid = body_uid(&event.body).unwrap_or("");
        let seen = match self.seen_keys.borrow_mut().entry(key) {
            Entry::Vacant(entry) => {
                entry.insert(uid.to_owned());
                false
            }
            Entry::Occupied(mut entry) => {
                if !uid.is_empty() && entry.get() != uid {
                    entry.insert(uid.to_owned());
                    false
                } else {
                    true
                }
            }
        };
        if event_type.is_none() {
            return event;
        }
        RawEvent {
            event_type: Some(if seen {
                WatchEventType::Modified
            } else {
                WatchEventType::Added
            }),
            body: event.body,
        }
    }

    /// Retire the workers whose objects a completed listing did not contain.
    ///
    /// kube's watcher re-lists on `410 Gone` and emits no `Delete` for an
    /// object that vanished while the watch was down (kube-runtime's watcher
    /// docs: objects previously `Applied` but absent from the `InitApply`
    /// events "should be assumed to have been `Deleted`"). Without this, such
    /// an object's worker — and its timer daemons — would live for the process
    /// lifetime, because `retire_worker` only runs on a `DELETED` event that
    /// never arrives.
    ///
    /// The teardown is SILENT: kopf never fires a delete handler for an event
    /// it never saw, so no `DELETED` is synthesized and no `on_delete` handler
    /// runs. An ordered inbox marker retires the worker only after its accepted
    /// backlog and in-flight writes finish. In particular an observed DELETED
    /// queued before the marker still runs. Events after the marker transfer to
    /// fresh memory; internal wakes/re-entries never do. Drop first-sighting
    /// records at the listing boundary, before later events can seed them again.
    async fn finish_listing(self: &Rc<Self>, resource: &ResourceSelector, scope: Option<&str>) {
        let Some(listed) = self
            .listings
            .borrow_mut()
            .remove(&(resource.clone(), scope.map(str::to_owned)))
        else {
            // No open listing for this informer (e.g. an `InitDone` with no
            // matching `Init`): nothing to reconcile.
            return;
        };
        self.retire_absent(resource, scope, &listed).await;
    }

    /// The stopped informer can no longer append records. Consume the fixed
    /// shared-channel prefix already accepted before retiring its scope: a
    /// straggling listing/object must neither be dropped nor recreate state
    /// after cleanup. Other informers may append while dispatch backpressures,
    /// but those records are after this barrier and cannot extend the drain.
    async fn finish_topology_removal(
        self: &Rc<Self>,
        key: &TopologyKey,
        rx: &mut mpsc::Receiver<InformerEvent>,
    ) {
        let pending = rx.len();
        for _ in 0..pending {
            let Ok(event) = rx.try_recv() else { break };
            self.dispatch(event).await;
        }
        self.listings.borrow_mut().remove(key);
        self.retire_absent(&key.0, key.1.as_deref(), &HashSet::new())
            .await;
    }

    async fn retire_absent(
        self: &Rc<Self>,
        resource: &ResourceSelector,
        scope: Option<&str>,
        listed: &HashSet<ObjectKey>,
    ) {
        let absent: Vec<ObjectKey> = self
            .workers
            .borrow()
            .keys()
            .filter(|key| key.0 == *resource && scope.is_none_or(|ns| key.1 == ns))
            .filter(|key| !listed.contains(*key))
            .cloned()
            .collect();
        self.seen_keys.borrow_mut().retain(|key, _| {
            key.0 != *resource || scope.is_some_and(|ns| key.1 != ns) || listed.contains(key)
        });
        for key in absent {
            self.send_to_worker(key, WorkerMessage::Retire, false).await;
        }
    }

    /// The number of live per-object workers (test introspection).
    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.workers.borrow().len()
    }

    /// The number of recorded first sightings (test introspection).
    #[must_use]
    pub fn seen_count(&self) -> usize {
        self.seen_keys.borrow().len()
    }

    /// Whether every active informer has fresh listing/live-event evidence,
    /// or an accepted watch connection over its retained complete snapshot,
    /// since its most recent failure. Incomplete listings remain unready.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        let health = self.informer_health.borrow();
        !self.shutdown.is_triggered() && !health.is_empty() && health.values().all(|ready| *ready)
    }

    /// The engine's shutdown handle (trigger from the composition layer).
    #[must_use]
    pub fn shutdown(&self) -> Shutdown {
        self.shutdown.clone()
    }
}

impl std::fmt::Debug for OperatorEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OperatorEngine")
            .field("resources", &self.bindings.keys().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn body(uid: &str, resource_version: &str) -> serde_json::Value {
        json!({
            "metadata": {
                "name": "bench-1",
                "namespace": "bench-ns",
                "uid": uid,
                "resourceVersion": resource_version,
            },
        })
    }

    fn event(event_type: Option<WatchEventType>, body: serde_json::Value) -> RawEvent {
        RawEvent { event_type, body }
    }

    struct NoWrites;
    type TestApiFuture<'a> = Pin<
        Box<
            dyn Future<
                    Output = Result<serde_json::Value, crate::operator::engine::error::EngineError>,
                > + 'a,
        >,
    >;
    impl ResourceApi for NoWrites {
        fn patch_merge<'a>(
            &'a self,
            _: Option<&'a str>,
            _: &'a str,
            _: &'a serde_json::Value,
        ) -> TestApiFuture<'a> {
            panic!("unexpected patch")
        }
        fn patch_merge_status<'a>(
            &'a self,
            _: Option<&'a str>,
            _: &'a str,
            _: &'a serde_json::Value,
        ) -> TestApiFuture<'a> {
            panic!("unexpected status patch")
        }
        fn patch_json<'a>(
            &'a self,
            _: Option<&'a str>,
            _: &'a str,
            _: &'a [serde_json::Value],
        ) -> TestApiFuture<'a> {
            panic!("unexpected JSON patch")
        }
        fn patch_json_status<'a>(
            &'a self,
            _: Option<&'a str>,
            _: &'a str,
            _: &'a [serde_json::Value],
        ) -> TestApiFuture<'a> {
            panic!("unexpected status JSON patch")
        }
    }
    impl crate::operator::engine::events::EventApi for NoWrites {
        fn post_event<'a>(
            &'a self,
            _: &'a str,
            _: &'a serde_json::Value,
        ) -> Pin<
            Box<dyn Future<Output = Result<(), crate::operator::engine::error::EngineError>> + 'a>,
        > {
            panic!("unexpected Event")
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stopping_informer_flushes_source_backlog_before_shared_barrier() {
        tokio::task::LocalSet::new()
            .run_until(async {
                use crate::operator::engine::{
                    events, handler::handler_fn, registry::Filters, watch::ScriptedEventSource,
                };
                let clock = EngineClock::simulated(Rc::new(aiperf_core::clock::SimClock::new()), 0)
                    .unwrap();
                let resource = ResourceSelector::aiperf_jobs();
                let seen = Rc::new(RefCell::new(Vec::new()));
                let recorded = seen.clone();
                let mut registry = HandlerRegistry::new();
                registry.on_event(
                    resource.clone(),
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
                let api = Rc::new(NoWrites);
                let poster = events::spawn_poster(
                    api.clone(),
                    events::PostingSettings::default(),
                    clock.clone(),
                );
                let mut engine = OperatorEngine::new(
                    registry,
                    ReconcileSettings::default(),
                    clock.clone(),
                    poster,
                );
                engine.bind(ResourceBinding {
                    selector: resource.clone(),
                    api,
                    status_subresource: true,
                });
                let engine = engine.shared();
                let key = (resource.clone(), Some("bench-ns".to_owned()));
                let informer = |kind| InformerEvent {
                    resource: resource.clone(),
                    scope: key.1.clone(),
                    kind,
                };
                let source = Rc::new(ScriptedEventSource {
                    events: Rc::new(RefCell::new(vec![
                        informer(InformerEventKind::ListingStart),
                        informer(InformerEventKind::Object(event(None, body("uid-1", "1")))),
                        informer(InformerEventKind::Object(event(
                            Some(WatchEventType::Added),
                            body("uid-1", "2"),
                        ))),
                        informer(InformerEventKind::Object(event(
                            Some(WatchEventType::Deleted),
                            body("uid-1", "3"),
                        ))),
                        informer(InformerEventKind::ListingStart),
                    ])),
                });
                // Force the forwarder to park mid-send with further records still
                // in its source-local inbox before the topology stop is requested.
                let (tx, mut rx) = mpsc::channel(1);
                let mut informers = HashMap::new();
                spawn_informer(&engine, &mut informers, key.clone(), source, &tx);
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                }
                assert_eq!(rx.len(), 1);
                let mut informer = informers.remove(&key).unwrap();
                informer.stop.trigger();
                loop {
                    tokio::select! {
                        biased;
                        result = &mut informer.task => { result.unwrap(); break; },
                        event = rx.recv() => { engine.dispatch(event.unwrap()).await; },
                    }
                }
                engine.finish_topology_removal(&key, &mut rx).await;
                for _ in 0..32 {
                    tokio::task::yield_now().await;
                }
                assert_eq!(
                    *seen.borrow(),
                    vec![
                        (None, json!("1")),
                        (Some("MODIFIED".to_owned()), json!("2")),
                        (Some("DELETED".to_owned()), json!("3"))
                    ]
                );
                assert_eq!(engine.worker_count(), 0);
                assert_eq!(engine.seen_count(), 0);
                assert!(engine.listings.borrow().is_empty());
                engine.shutdown.trigger();
                engine.poster.stop().await;
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn topology_removal_drains_shared_stragglers_before_retire_and_purge() {
        tokio::task::LocalSet::new()
            .run_until(async {
                use crate::operator::engine::{events, handler::handler_fn, registry::Filters};
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim, 0).unwrap();
                let a = ResourceSelector::aiperf_jobs();
                let b = ResourceSelector::new("other.example", "v1", "aiperfjobs", "AIPerfJob");
                let seen = Rc::new(RefCell::new(Vec::new()));
                let gate = Rc::new(tokio::sync::Notify::new());
                let first = Rc::new(std::cell::Cell::new(true));
                let mut registry = HandlerRegistry::new();
                for resource in [&a, &b] {
                    let recorded = seen.clone();
                    let release = gate.clone();
                    let first = first.clone();
                    let group = resource.group.clone();
                    registry.on_event(
                        resource.clone(),
                        "raw",
                        Filters::default(),
                        handler_fn(move |args| {
                            let recorded = recorded.clone();
                            let release = release.clone();
                            let first = first.clone();
                            let group = group.clone();
                            Box::pin(async move {
                                if first.replace(false) {
                                    release.notified().await;
                                }
                                recorded.borrow_mut().push((
                                    group,
                                    args.event_type.as_deref().map(str::to_owned),
                                    args.body["metadata"]["resourceVersion"].clone(),
                                ));
                                Ok(None)
                            })
                        }),
                    );
                }
                let api = Rc::new(NoWrites);
                let poster = events::spawn_poster(
                    api.clone(),
                    events::PostingSettings::default(),
                    clock.clone(),
                );
                let mut engine =
                    OperatorEngine::new(registry, ReconcileSettings::default(), clock, poster);
                for resource in [&a, &b] {
                    engine.bind(ResourceBinding {
                        selector: resource.clone(),
                        api: api.clone(),
                        status_subresource: true,
                    });
                }
                let engine = engine.shared();
                let informer = |resource: &ResourceSelector, kind| InformerEvent {
                    resource: resource.clone(),
                    scope: Some("bench-ns".to_owned()),
                    kind,
                };
                engine
                    .dispatch(informer(
                        &a,
                        InformerEventKind::Object(event(
                            Some(WatchEventType::Added),
                            body("a", "1"),
                        )),
                    ))
                    .await;
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                }
                assert!(!first.get(), "the worker is busy");
                let (tx, mut rx) = mpsc::channel(8);
                for event in [
                    informer(&a, InformerEventKind::ListingStart),
                    informer(&a, InformerEventKind::Object(event(None, body("a", "2")))),
                    informer(
                        &a,
                        InformerEventKind::Object(event(
                            Some(WatchEventType::Deleted),
                            body("a", "3"),
                        )),
                    ),
                    informer(&a, InformerEventKind::ListingStart),
                    informer(
                        &b,
                        InformerEventKind::Object(event(
                            Some(WatchEventType::Added),
                            body("b", "1"),
                        )),
                    ),
                ] {
                    tx.try_send(event).unwrap();
                }
                engine
                    .finish_topology_removal(&(a.clone(), Some("bench-ns".to_owned())), &mut rx)
                    .await;
                assert_eq!(rx.len(), 0);
                assert!(
                    engine.listings.borrow().is_empty(),
                    "straggling Init cannot survive cleanup"
                );
                assert_eq!(engine.seen_count(), 1, "only the other selector remains");
                gate.notify_one();
                for _ in 0..32 {
                    tokio::task::yield_now().await;
                }
                let own: Vec<_> = seen
                    .borrow()
                    .iter()
                    .filter(|entry| entry.0 == a.group)
                    .map(|entry| (entry.1.clone(), entry.2.clone()))
                    .collect();
                assert_eq!(
                    own,
                    vec![
                        (Some("ADDED".to_owned()), json!("1")),
                        (None, json!("2")),
                        (Some("DELETED".to_owned()), json!("3"))
                    ]
                );
                assert_eq!(
                    engine.worker_count(),
                    1,
                    "no removed-scope worker is recreated"
                );
                engine.shutdown.trigger();
                for worker in engine.workers.borrow_mut().drain().map(|(_, w)| w) {
                    worker.task.abort();
                }
                engine.poster.stop().await;
            })
            .await;
    }

    #[test]
    fn a_new_uid_resets_the_objects_memory() {
        // kopf keys the object's memory on its uid (`_build_key`): a
        // same-name recreation is a different object, so the
        // previous incarnation's throttle window, freshest body, and carried
        // patch must not carry over.
        let mut memory = ResourceMemory::new(body("uid-1", "1"), false, 0);
        assert!(
            memory.activate_throttle(0) > Duration::ZERO,
            "the throttle is armed"
        );
        memory.remaining_patch = Some(crate::operator::engine::patch::Patch::new());

        assert!(reset_memory_for_new_incarnation(
            &mut memory,
            &event(Some(WatchEventType::Added), body("uid-2", "10")),
            0,
        ));

        assert!(
            memory.throttled_until_ns.is_none(),
            "the throttle window is dropped"
        );
        assert_eq!(memory.error_throttle, 0, "the throttle position is dropped");
        assert!(
            memory.remaining_patch.is_none(),
            "the carried patch is dropped"
        );
        assert_eq!(
            body_uid(&memory.latest_body.borrow()),
            Some("uid-2"),
            "the new incarnation's body is the memory's freshest"
        );
    }

    #[test]
    fn a_listed_first_sighting_of_a_new_uid_keeps_the_listing_flag() {
        // The replacement memory is born with the new incarnation's first
        // sighting, so a re-list of the recreation still drives resume.
        let mut memory = ResourceMemory::new(body("uid-1", "1"), false, 0);
        assert!(reset_memory_for_new_incarnation(
            &mut memory,
            &event(None, body("uid-2", "10")),
            0,
        ));
        assert!(
            memory.noticed_by_listing,
            "the recreation was seen via a listing"
        );
    }

    #[test]
    fn the_same_uid_and_a_deleted_event_keep_the_objects_memory() {
        let mut memory = ResourceMemory::new(body("uid-1", "1"), false, 0);
        assert!(
            !reset_memory_for_new_incarnation(
                &mut memory,
                &event(Some(WatchEventType::Modified), body("uid-1", "2")),
                0,
            ),
            "a repeat Apply of the same incarnation is not a reincarnation"
        );
        // A DELETED is the current object's final sighting, not a
        // reincarnation: the worker's cleanup path depends on seeing it.
        assert!(
            !reset_memory_for_new_incarnation(
                &mut memory,
                &event(Some(WatchEventType::Deleted), body("uid-2", "10")),
                0,
            ),
            "a DELETED never resets the memory"
        );
        assert_eq!(
            body_uid(&memory.latest_body.borrow()),
            Some("uid-1"),
            "the memory still holds the current incarnation"
        );
    }

    #[test]
    fn a_body_without_a_uid_keeps_the_objects_memory() {
        // A body with no uid keeps the dispatcher's presence-only
        // classification, so it is not a reincarnation.
        let mut memory = ResourceMemory::new(body("uid-1", "1"), false, 0);
        assert!(!reset_memory_for_new_incarnation(
            &mut memory,
            &event(
                Some(WatchEventType::Added),
                json!({"metadata": {"name": "bench-1"}}),
            ),
            0,
        ));
        assert_eq!(body_uid(&memory.latest_body.borrow()), Some("uid-1"));
    }
}
