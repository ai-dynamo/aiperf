// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The per-object reconcile cycle: kopf's `process_resource_event`,
//! `process_resource_causes`, and `application.apply` as one deterministic
//! state machine.
//!
//! Per watch event for one object, in order:
//!
//! 1. build the cause (create/update/delete/resume/noop/free/gone) from the
//!    stored diff-base essence and the deletion state;
//! 2. run the low-level event handlers (errors ignored);
//! 3. spawn/stop the object's timers;
//! 4. gate on the handler prematch (a cause with no prematching handler —
//!    e.g. an unowned namespace — is blind: no state is stored). Blindness
//!    from authority that is still being resolved (the registry's
//!    authority-retry policy) is a deferral, not a mismatch: the cycle
//!    schedules renewal-cadence re-evaluation so the cause runs once
//!    ownership is proved, and never runs without it;
//! 5. install the finalizer *instead of* running handlers when it is
//!    required but missing (the finalizer patch's own watch event re-enters
//!    the cycle), release it when nothing requires it anymore — but only
//!    while the registry's authority gate holds: an object in a namespace
//!    this operator no longer owns keeps its finalizer for the new owner;
//! 6. run ONE of the cause's awakened handlers per cycle — the one with
//!    the fewest retries so far (kopf's default `asap` lifecycle) — through
//!    the retry state machine, persist the progress records, deliver the
//!    result into `status.<handler-id>`, and store the new diff-base when
//!    the cause is done; the stored records' patch re-enters the cycle for
//!    the remaining handlers, so each handler sees the earlier handlers'
//!    applied writes;
//! 7. release the finalizer on completed deletions (again only with
//!    authority);
//! 8. publish status, then checkpoint progress/diff-base in the body, then
//!    finalize. All writes are UID/RV guarded. Failed logical batches replay
//!    before handler dispatch; status already published is not sent again.
//!    Transient requests retain the shared nine-attempt request budget;
//!    optimistic conflicts requeue without activating the framework throttle.
//!
//! kopf's touch-dummy keepalives are NOT ported: kopf needs them because
//! its only re-entry signal is the watch stream. This engine re-enters on
//! the applied patch's returned body directly and schedules delayed retries
//! on the injected clock, which is the same observable timing without
//! writing `kopf.zalando.org/touch-dummy` annotations. The re-entry makes
//! the watch stream's later delivery of the operator's own patch a
//! duplicate of an already-processed state, so the worker drops any event
//! whose resourceVersion is not newer than the freshest body it processed
//! OR APPLIED (`engine::is_stale_event`): the worker advances the freshest
//! body record to the applied patch body, which also filters the
//! intermediate writes of a multi-write patch sequence (body merge, then
//! status merge) that the stream can deliver after the cycle already
//! re-entered on the final body. This is the port-native form of kopf's
//! consistency wait (`settings.persistence.consistency_timeout`), in which
//! the worker runs no state-dependent cause until its own patch's
//! resourceVersion arrives. Without it, the superseded body predates the
//! stored diff-base and re-detects creation, re-running create handlers
//! against children the earlier run already created.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;
use std::time::Duration;

use serde_json::{Map, Value, json};
use tracing::{debug, error, info, warn};

use crate::operator::engine::clock::EngineClock;
use crate::operator::engine::error::{DEFAULT_HANDLER_BACKOFF, ERROR_THROTTLE_DELAYS, EngineError};
use crate::operator::engine::essence::{self, Diff};
use crate::operator::engine::events::EventSink;
use crate::operator::engine::handler::{HandlerArgs, HandlerKind, Reason, object_identity};
use crate::operator::engine::json_paths::{self, FieldPath};
use crate::operator::engine::patch::{FinalizerOp, Patch};
use crate::operator::engine::progress::{self, Outcome, State};
use crate::operator::engine::registry::{CauseView, HandlerRegistry, ResourceSelector};
use crate::operator::engine::timers::{self, TimerHost};
use crate::operator::engine::watch::RawEvent;

/// Engine-level settings mirroring the kopf `OperatorSettings` the AIPerf
/// operator configures. kopf's `persistence.consistency_timeout` has no
/// setting here: its guarantee (no state-dependent cause runs until the
/// operator's own patch's resourceVersion arrives) is enforced by the
/// worker's stale-event drop on the re-entry stream — see the module docs.
#[derive(Clone, Debug)]
pub struct ReconcileSettings {
    /// The finalizer (`settings.persistence.finalizer`; AIPerf:
    /// `aiperf.nvidia.com/finalizer`).
    pub finalizer: String,
    /// Diff-base ignored fields (`["spec.inlineRecords"]` for AIPerf).
    pub ignored_fields: Vec<FieldPath>,
}

impl Default for ReconcileSettings {
    fn default() -> Self {
        Self {
            finalizer: aiperf_core::kubernetes_contracts::vocabulary::finalizers::CR.to_owned(),
            ignored_fields: vec![json_paths::parse_field("spec.inlineRecords")],
        }
    }
}

/// The patch/get surface for one resource kind (production: the kube
/// client; tests: the in-memory fake).
pub trait ResourceApi {
    /// Merge-patch the main resource; returns the patched body.
    fn patch_merge<'a>(
        &'a self,
        namespace: Option<&'a str>,
        name: &'a str,
        patch: &'a Value,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>>;

    /// Merge-patch the `status` subresource; returns the patched body.
    fn patch_merge_status<'a>(
        &'a self,
        namespace: Option<&'a str>,
        name: &'a str,
        patch: &'a Value,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>>;

    /// JSON-patch the main resource (the ops already carry the
    /// resourceVersion `test` guard); returns the patched body.
    fn patch_json<'a>(
        &'a self,
        namespace: Option<&'a str>,
        name: &'a str,
        ops: &'a [Value],
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>>;

    /// JSON-patch the `status` subresource.
    ///
    /// Distinct from [`Self::patch_json`] because a resource with the status
    /// subresource enabled **does not persist `.status` writes sent to the main
    /// endpoint**. A fenced status write sent there passes its `test` ops and
    /// changes nothing, which is the worst shape of failure: the guard appears
    /// to work while the status never publishes.
    fn patch_json_status<'a>(
        &'a self,
        namespace: Option<&'a str>,
        name: &'a str,
        ops: &'a [Value],
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>>;
}

/// Per-object memory (kopf's `ResourceMemory`): carried across the cycles
/// of one object, dropped when the object is gone.
pub struct ResourceMemory {
    /// Whether the object was seen via an initial listing (drives resume).
    ///
    /// Sticky from the first sighting: kopf sets it only when the memory is
    /// created (`ResourceMemories.recall`) and a later
    /// event's `recall` returns the existing memory untouched — so a
    /// MODIFIED after an initial listing keeps the flag on (a resume
    /// registration that still owes a retry keeps matching), and a re-list
    /// (`event_type: None`, e.g. the informer's 410 recovery) of an object
    /// first seen via ADDED never turns it on. The engine passes the flag of
    /// the event that spawned the worker; a DELETED event drops the memory
    /// (and its worker), so the next sighting starts fresh, as kopf's
    /// `memories.forget` does.
    pub noticed_by_listing: bool,
    /// Whether any cause fully handled at least once (resume runs once).
    pub fully_handled_once: bool,
    /// The logical publication batch retained after an interrupted write.
    pub remaining_patch: Option<Patch>,
    /// Events awaiting the same durable transition as `remaining_patch`.
    pending_events: Option<EventSink>,
    /// Events already published for the current essential cause.
    committed_events: std::collections::HashSet<String>,
    event_cause: Option<Value>,
    pending_deletion: bool,
    pending_fully_handled_once: bool,
    /// An authority epoch ended before this batch completed. Unpublished
    /// progress-only outcomes and stale finalizer releases need fresh handlers.
    publication_lost_authority: bool,
    publication_conflicts: u32,
    publication_not_before_ns: i64,
    /// The freshest known body, shared with the object's timers. Updated at
    /// the start of every cycle and advanced by the worker to the applied
    /// patch's body after a patched cycle (never backwards), so it doubles
    /// as the applied-write high-water mark the stale gate compares
    /// against.
    pub latest_body: Rc<RefCell<Value>>,
    /// The framework-error throttle position (index into
    /// [`ERROR_THROTTLE_DELAYS`]).
    pub error_throttle: usize,
    /// The framework-error throttle window's end (monotonic ns) — kopf's
    /// `Throttler.active_until`. While it is in the future the worker
    /// consumes events WITHOUT running the cycle (kopf's `should_run=False`
    /// skips the whole processing block), and the position does not
    /// advance; the wake scheduled at activation re-enters when the window
    /// ends.
    pub throttled_until_ns: Option<i64>,
    /// Monotonic time of the last essential change (timer idle gate),
    /// shared with the object's timer daemons.
    pub idle_reset_ns: Rc<std::cell::Cell<i64>>,
    /// Running timer daemons by handler id.
    pub timers: HashMap<String, timers::TimerDaemon>,
}

impl ResourceMemory {
    /// Fresh memory for a newly seen object. `noticed_by_listing` is the
    /// first sighting's kind (`event_type.is_none()`); it never changes
    /// afterwards (see the field's docs). `born_at_ns` starts the idle clock
    /// on the injected timeline at this object's appearance.
    #[must_use]
    pub fn new(body: Value, noticed_by_listing: bool, born_at_ns: i64) -> Self {
        Self {
            noticed_by_listing,
            fully_handled_once: false,
            remaining_patch: None,
            pending_events: None,
            committed_events: std::collections::HashSet::new(),
            event_cause: None,
            pending_deletion: false,
            pending_fully_handled_once: false,
            publication_lost_authority: false,
            publication_conflicts: 0,
            publication_not_before_ns: 0,
            latest_body: Rc::new(RefCell::new(body)),
            error_throttle: 0,
            throttled_until_ns: None,
            idle_reset_ns: Rc::new(std::cell::Cell::new(born_at_ns)),
            timers: HashMap::new(),
        }
    }

    /// kopf's `throttled` gate: while a
    /// framework-error window is active, the cycle is suppressed — the
    /// event is consumed but not processed, and the Fibonacci position does
    /// not advance. Once the clock passes the window the cycle runs on the
    /// latest event (kopf's first sleep elapsing uninterrupted).
    pub fn throttle_gate(&self, now_ns: i64) -> Throttle {
        match self.throttled_until_ns {
            Some(until) if now_ns < until => {
                Throttle::Wait(crate::operator::engine::clock::ns_duration(until - now_ns))
            }
            _ => Throttle::Run,
        }
    }

    /// kopf's throttle activation on a framework error:
    /// the next `error_delays` step opens the window and the position
    /// advances — only here, never per suppressed event.
    pub fn activate_throttle(&mut self, now_ns: i64) -> Duration {
        let delay = next_throttle_delay(&mut self.error_throttle);
        self.throttled_until_ns =
            Some(now_ns.saturating_add(crate::operator::engine::clock::duration_ns(delay)));
        delay
    }

    /// kopf's throttle reset after a cycle that ran and did not raise.
    pub fn clear_throttle(&mut self) {
        reset_throttle(&mut self.error_throttle);
        self.throttled_until_ns = None;
    }
}

/// The result of processing one event.
pub struct ProcessOutcome {
    /// Pending handler/timer delays; the engine re-enters after the minimum.
    pub delays: Vec<Duration>,
    /// Whether a changing cause matched handlers (kopf's `matched`).
    pub matched: bool,
    /// The body after the applied patch, when a patch was applied — the
    /// engine re-enters the cycle with it (kopf waits for its own patch's
    /// watch event; same effect without the round trip).
    pub patched_body: Option<Value>,
}

/// kopf's `throttled` wrapper result: whether the cycle may run now, and
/// the delay to wait when it may not.
pub enum Throttle {
    /// Run the cycle.
    Run,
    /// A framework error is being throttled; re-enter after the delay.
    Wait(Duration),
}

/// Process one raw watch event for one object.
///
/// Framework failures (API rejections, corrupt stored state) surface as
/// [`EngineError`]; the caller throttles them per object. Handler failures
/// never surface here — they become retry state.
#[allow(clippy::too_many_arguments)]
pub async fn process_resource_event(
    registry: &HandlerRegistry,
    settings: &ReconcileSettings,
    resource: &ResourceSelector,
    status_subresource: bool,
    api: &Rc<dyn ResourceApi>,
    events: &EventSink,
    clock: &EngineClock,
    memory: &mut ResourceMemory,
    raw_event: RawEvent,
    timer_host: &TimerHost,
    shutdown: &crate::operator::engine::runtime::Shutdown,
) -> Result<ProcessOutcome, EngineError> {
    let event_type = raw_event.event_type;
    let deleted_event = event_type == Some(crate::operator::engine::watch::WatchEventType::Deleted);
    let body = raw_event.body;
    let fully_handled_before_cycle = memory.fully_handled_once;
    *memory.latest_body.borrow_mut() = body.clone();

    // The identity kopf's object logger prefixes each per-object message with
    // (`ObjectPrefixingMixin`). The CLI formatters ignore
    // span context, so it rides the event fields of every cycle log below.
    let (namespace, name) = object_identity(&body);

    // Gone is an observation of a departed UID, not an opportunity to finish
    // its publication. Replaying first can swallow the real DELETED callback
    // (or retry a predecessor write against a same-name replacement).
    if deleted_event
        || memory.remaining_patch.as_ref().is_some_and(|pending| {
            pending
                .incarnation_uid
                .as_deref()
                .or(pending.fence_uid.as_deref())
                .is_some_and(|uid| {
                    body.pointer("/metadata/uid").and_then(Value::as_str) != Some(uid)
                })
        })
    {
        memory.remaining_patch = None;
        memory.pending_events = None;
        memory.publication_conflicts = 0;
        memory.publication_not_before_ns = 0;
        memory.publication_lost_authority = false;
    }

    // Finish publication before dispatching any handler again. In particular a
    // cancel retry must not attempt to delete an already-reaped JobSet before
    // retrying its terminal status. A replacement incarnation discards the batch.
    if memory.remaining_patch.is_some() && !registry.has_authority(&body) {
        let _ = timers::stop_timers(&mut memory.timers).await;
        memory.publication_lost_authority = true;
        return Ok(ProcessOutcome {
            delays: registry.authority_retry_delay(&body).into_iter().collect(),
            matched: false,
            patched_body: None,
        });
    }
    if memory.publication_lost_authority && registry.has_authority(&body) {
        if let Some(pending) = memory.remaining_patch.as_mut() {
            if !pending.status_published && pending.overlay.get("status").is_none() {
                // Recompute progress-only outcomes in the recovered epoch.
                // Status-bearing transitions must still publish before handlers
                // repeat effects such as deleting an already-reaped JobSet.
                memory.remaining_patch = None;
                memory.pending_events = None;
            } else if is_deletion_ongoing(&body) {
                // A release cannot outlive the authority epoch of its cleanup.
                // Finish pending publication, then run fresh deletion cleanup.
                pending
                    .fns
                    .retain(|op| !matches!(op, FinalizerOp::Allow(_)));
                if pending.is_empty() {
                    memory.remaining_patch = None;
                    memory.pending_events = None;
                }
            }
        }
        memory.publication_lost_authority = false;
        memory.publication_conflicts = 0;
        memory.publication_not_before_ns = 0;
    }
    if memory.remaining_patch.is_some()
        && !(is_deletion_ongoing(&body) && !memory.pending_deletion)
        && clock.now_ns() < memory.publication_not_before_ns
    {
        return Ok(ProcessOutcome {
            delays: vec![crate::operator::engine::clock::ns_duration(
                memory.publication_not_before_ns - clock.now_ns(),
            )],
            matched: false,
            patched_body: None,
        });
    }
    if let Some(mut pending) = memory.remaining_patch.take() {
        if (is_deletion_ongoing(&body) && !memory.pending_deletion)
            || pending.fence_uid.as_deref().is_some_and(|uid| {
                body.pointer("/metadata/uid").and_then(Value::as_str) != Some(uid)
            })
        {
            memory.pending_events = None;
            memory.publication_conflicts = 0;
            memory.publication_not_before_ns = 0;
        } else {
            let patched = apply_memory_patch(
                api,
                &body,
                &mut pending,
                status_subresource,
                clock,
                memory,
                events,
                registry,
            )
            .await?;
            if memory.remaining_patch.is_none() {
                memory.fully_handled_once = memory.pending_fully_handled_once;
            }
            let delays = if registry.has_authority(&body) {
                vec![publication_delay(memory.publication_conflicts)]
            } else {
                registry.authority_retry_delay(&body).into_iter().collect()
            };
            return Ok(ProcessOutcome {
                delays,
                matched: false,
                patched_body: patched,
            });
        }
    }
    let mut patch = Patch {
        incarnation_uid: body
            .pointer("/metadata/uid")
            .and_then(Value::as_str)
            .map(str::to_owned),
        ..Patch::new()
    };

    let now_utc_ns = clock.now_utc_ns();
    let now_ns = clock.now_ns();

    // --- Cause detection (kopf's `_detect_causes`) -------------------------
    let extra_fields = registry.extra_fields(resource);
    // Deletion must remain possible even when an old diff-base is corrupt.
    let old = match essence::fetch_essence(&body) {
        Ok(old) => old,
        Err(_)
            if is_deletion_ongoing(&body)
                || event_type == Some(crate::operator::engine::watch::WatchEventType::Deleted) =>
        {
            None
        }
        Err(error) => return Err(EngineError::StateDecode(error.to_string())),
    }
    .map(|mut essence| {
        essence::clear_progress_state(&mut essence);
        essence
    });
    let mut new = essence::build_essence(&body, &extra_fields, &settings.ignored_fields);
    essence::clear_progress_state(&mut new);
    let diff: Diff = essence::diff(old.as_ref(), Some(&new));
    if memory.event_cause.as_ref() != Some(&new) {
        memory.committed_events.clear();
        memory.event_cause = Some(new.clone());
    }
    let transaction = events.transaction();
    let cycle_events = &transaction;

    let deletion_ongoing = is_deletion_ongoing(&body);
    let deletion_blocked = is_deletion_blocked(&body, &settings.finalizer);

    let initial = memory.noticed_by_listing && !memory.fully_handled_once;
    let reason = if deleted_event {
        Some(Reason::Gone)
    } else if deletion_ongoing && !deletion_blocked {
        Some(Reason::Free)
    } else if deletion_ongoing {
        Some(Reason::Delete)
    } else if old.is_none() {
        Some(Reason::Create)
    } else if diff.is_empty() && initial {
        Some(Reason::Resume)
    } else if diff.is_empty() {
        Some(Reason::Noop)
    } else {
        Some(Reason::Update)
    };

    let view = reason.map(|reason| CauseView {
        resource,
        reason,
        body: &body,
        old: old.as_ref(),
        new: Some(&new),
        // kopf: creation never mixes with resuming, even for an object
        // detected on startup listing.
        initial: initial && reason != Reason::Create,
        deleted: deleted_event || deletion_ongoing,
    });

    // --- Low-level event handlers (kopf's watching cause) ------------------
    let watching = registry.matched_watching_handlers(resource, &body);
    if !watching.is_empty() {
        let mut outcomes = BTreeMap::new();
        for handler in watching {
            let args = HandlerArgs {
                kind: HandlerKind::Event,
                body: Rc::new(body.clone()),
                patch: Rc::new(RefCell::new(Patch::new())),
                old: Rc::new(None),
                new: Rc::new(None),
                diff: Rc::new(Vec::new()),
                initial,
                deleted: deleted_event,
                event_type: event_type.map(|t| Rc::from(t.as_kopf_str())),
                retry: 0,
                started_utc_ns: now_utc_ns,
                runtime: Duration::ZERO,
                events: cycle_events.clone(),
                clock: clock.clone(),
            };
            // Watching handlers share the cycle's patch for result delivery,
            // but their own writes go through the same cell below.
            let cell = args.patch.clone();
            let fresh = progress::HandlerState::from_scratch(now_utc_ns, None);
            let outcome = execute_handler_once(
                handler.handler.as_ref(),
                &handler.id,
                args,
                &fresh,
                None,
                None,
                None,
                crate::operator::engine::registry::ErrorsMode::Ignored,
                clock,
            )
            .await
            .ok_or(EngineError::Shutdown)?;
            let handler_patch = std::mem::take(&mut *cell.borrow_mut());
            merge_overlay(&mut patch, handler_patch);
            outcomes.insert(handler.id.clone(), outcome);
        }
        progress::deliver_results(&outcomes, &mut patch);
    }

    // --- Timers (kopf's spawning cause) ------------------------------------
    let mut spawning_delays: Vec<Duration> = Vec::new();
    if registry.has_timers(resource) {
        if deletion_ongoing || deleted_event {
            spawning_delays = timers::stop_timers(&mut memory.timers).await;
        } else {
            if !diff.is_empty() {
                memory.idle_reset_ns.set(now_ns);
            }
            let handlers = registry.matched_timers(resource, &body);
            timers::spawn_timers(
                &handlers,
                &mut memory.timers,
                memory.latest_body.clone(),
                memory.idle_reset_ns.clone(),
                api.clone(),
                events.clone(),
                clock.clone(),
                timer_host,
                shutdown,
            );
            spawning_delays = timers::match_timers(&handlers, &mut memory.timers).await;
        }
    }

    // --- Prematch gate (kopf: blind to filtered-out objects) ---------------
    let view = match view {
        Some(view) if reason.is_some_and(Reason::invokes_handlers) && !registry.prematch(&view) => {
            None
        }
        other => other,
    };

    // --- Finalizer bookkeeping (kopf's block/allow ordering) ---------------
    let mut changing_view = view;
    let spawning_requires_finalizer = registry.has_timers(resource)
        && !deletion_ongoing
        && !deleted_event
        && registry
            .matched_timers(resource, &body)
            .iter()
            .any(|handler| {
                memory
                    .timers
                    .get(&handler.id)
                    .is_some_and(|timer| !timer.forever_stopped())
            });
    let changing_requires_finalizer = changing_view
        .as_ref()
        .is_some_and(|view| registry.changing_requires_finalizer(view));
    let deletion_must_be_blocked = spawning_requires_finalizer || changing_requires_finalizer;
    // Losing authority (the namespace claim) also blinds every handler, which
    // would otherwise read as "nothing requires the finalizer". Never touch the
    // finalizer of an object this operator does not currently own: the holder
    // runs its delete handler and releases it.
    let has_authority = registry.has_authority(&body);
    if has_authority && deletion_ongoing {
        // A release belongs to the cleanup outcome that justified it. Recompute
        // it from this cycle's handlers instead of letting an older Allow
        // outlive a later retry or a different authority epoch.
        patch.fns.retain(|op| !matches!(op, FinalizerOp::Allow(_)));
    }
    if !has_authority && deletion_blocked {
        debug!(
            namespace = %namespace.unwrap_or(""),
            name = %name.unwrap_or(""),
            "keeping the finalizer: this operator does not own the namespace"
        );
    }

    if has_authority && deletion_must_be_blocked && !deletion_blocked && !deletion_ongoing {
        debug!(
            namespace = %namespace.unwrap_or(""),
            name = %name.unwrap_or(""),
            "adding the finalizer, thus preventing the actual deletion"
        );
        patch.block_deletion(&settings.finalizer);
        changing_view = None; // handlers run on the next cycle
    }
    if has_authority && !deletion_must_be_blocked && deletion_blocked {
        debug!(
            namespace = %namespace.unwrap_or(""),
            name = %name.unwrap_or(""),
            "removing the finalizer, as there are no handlers requiring it"
        );
        patch.allow_deletion(&settings.finalizer);
        changing_view = None;
    }

    // --- The changing cause (kopf's `process_changing_cause`) ---------------
    let mut changing_delays: Vec<Duration> = Vec::new();
    let mut matched = false;
    let mut deletion_failed = false;
    if let Some(view) = changing_view.as_ref()
        && view.reason.invokes_handlers()
    {
        if view.reason == Reason::Resume {
            // kopf logs nothing for a handler-less resume, which makes an
            // operator restart invisible at INFO level: the initial-listing
            // cycle for a pre-existing object ran, matched nothing, and
            // stored no record. Announce the resume itself. A completed
            // resume flips `fully_handled_once` (later identical cycles are
            // Noop), so a quiet object logs this once per incarnation; a
            // resume handler that still owes retries re-logs per attempt,
            // mirroring kopf's per-invocation handler lines.
            info!(
                namespace = %namespace.unwrap_or(""),
                name = %name.unwrap_or(""),
                "resumed a pre-existing object from the initial listing"
            );
        }
        let owned: Vec<String> = registry
            .changing_handlers_for(resource)
            .iter()
            .map(|handler| handler.id.clone())
            .collect();
        let handlers = registry.matched_changing_handlers(view);
        let matched_ids: Vec<String> = handlers.iter().map(|handler| handler.id.clone()).collect();
        let purpose = progress::purpose_of(view.reason);
        // kopf's `with_purpose(cause.reason)` takes the
        // default `handlers=()`: it sets the state's
        // purpose and re-purposes NOTHING. Records carried over from another
        // purpose stay foreign — which is what makes `state.extras` non-empty
        // below. Re-purposing every owned record here would empty `extras`
        // unconditionally and kill the supersede handling.
        let mut state = State::from_storage(&body, &owned, now_utc_ns)
            .with_purpose(purpose, &[])
            .with_handlers(&matched_ids, now_utc_ns);

        // kopf's supersede reporting: one log line
        // per carried-over purpose, re-purposing THIS cause's matched
        // handlers; any record still foreign afterwards belongs to a handler
        // this cause did not match, so every owned record is purged up front
        // (the current cause's own records are re-stored when it runs).
        let extras = state.extras();
        for (extra, (success, failure, running)) in &extras {
            info!(
                namespace = %namespace.unwrap_or(""),
                name = %name.unwrap_or(""),
                purpose = %purpose.unwrap_or("update"),
                extra = %extra,
                success = %success,
                failure = %failure,
                running = %running,
                "purpose superseded"
            );
            state = state.with_purpose(purpose, &matched_ids);
        }
        if !state.extras().is_empty() {
            state.purge(&body, &mut patch, &owned);
        }

        let done;
        if handlers.is_empty() {
            done = true; // `skip`
        } else {
            matched = true;
            // kopf's default lifecycle is `asap` (the
            // default per the lifecycle records, applied via the processing and
            // execution paths): of the matched handlers that are awake,
            // exactly ONE runs per cycle — the one with the fewest retries
            // so far, ties in registration order (Python's sorted is
            // stable). The stored progress records' patch then re-enters the
            // cycle for the next handler (an applied patch skips the touch),
            // so every handler observes the
            // earlier handlers' APPLIED writes in its body, and each handler
            // costs one patch round trip — never a merged multi-handler
            // cycle against a pre-cycle snapshot.
            let mut todo: Vec<&crate::operator::engine::registry::ChangingHandler> = handlers
                .iter()
                .copied()
                .filter(|handler| {
                    state
                        .get(&handler.id)
                        .is_some_and(|handler_state| handler_state.awakened(now_utc_ns))
                })
                .collect();
            todo.sort_by_key(|handler| {
                state
                    .get(&handler.id)
                    .map_or(0, |handler_state| handler_state.retries)
            });
            let mut outcomes = BTreeMap::new();
            if let Some(handler) = todo.first() {
                let handler = *handler;
                let handler_state = state
                    .get(&handler.id)
                    .cloned()
                    .unwrap_or_else(|| progress::HandlerState::from_scratch(now_utc_ns, purpose));
                let (old_value, new_value, reduced_diff) = match &handler.field {
                    Some(field) => (
                        Rc::new(
                            view.old
                                .and_then(|old| json_paths::resolve(old, field).cloned()),
                        ),
                        Rc::new(json_paths::resolve(&new, field).cloned()),
                        Rc::new(essence::reduce(&diff, field)),
                    ),
                    None => (
                        Rc::new(view.old.cloned()),
                        Rc::new(Some(new.clone())),
                        Rc::new(diff.clone()),
                    ),
                };
                let args = HandlerArgs {
                    kind: HandlerKind::Cause(view.reason),
                    body: Rc::new(body.clone()),
                    patch: Rc::new(RefCell::new(Patch::new())),
                    old: old_value,
                    new: new_value,
                    diff: reduced_diff,
                    initial: view.initial,
                    deleted: view.deleted,
                    event_type: None,
                    retry: handler_state.retries,
                    started_utc_ns: handler_state.started_utc_ns,
                    runtime: handler_state.runtime(now_utc_ns),
                    events: cycle_events.clone(),
                    clock: clock.clone(),
                };
                let cell = args.patch.clone();
                let outcome = execute_handler_once(
                    handler.handler.as_ref(),
                    &handler.id,
                    args,
                    &handler_state,
                    handler.timeout,
                    handler.retries,
                    handler.backoff,
                    handler.errors.unwrap_or_default(),
                    clock,
                )
                .await
                .ok_or(EngineError::Shutdown)?;
                let handler_patch = std::mem::take(&mut *cell.borrow_mut());
                merge_overlay(&mut patch, handler_patch);
                outcomes.insert(handler.id.clone(), outcome);
            }
            let now_utc_ns = clock.now_utc_ns();
            state = state.with_outcomes(&outcomes, now_utc_ns);
            state.store(&body, &mut patch);
            progress::deliver_results(&outcomes, &mut patch);
            if state.done() {
                let (success, failure, _running) = state.counts();
                info!(
                    namespace = %namespace.unwrap_or(""),
                    name = %name.unwrap_or(""),
                    purpose = %purpose.unwrap_or("update"),
                    success = %success,
                    failure = %failure,
                    "processed"
                );
                if view.reason != Reason::Delete || failure == 0 {
                    state.purge(&body, &mut patch, &owned);
                }
            }
            deletion_failed = view.reason == Reason::Delete && state.counts().1 > 0;
            done = state.done();
            changing_delays = state.delays(now_utc_ns);
        }

        if done {
            if old.as_ref() != Some(&new) {
                essence::store_essence(&mut patch.overlay, &body, &new);
            }
            memory.fully_handled_once = true;
        }
    }

    // --- Finalizer release on completed deletion ----------------------------
    // Handler awaits can overlap a claim renewal. Re-evaluate authority before
    // choosing a recovery wake or allowing any finalizer/write-phase action.
    let has_authority_at_write = registry.has_authority(&body);
    let mut delays = spawning_delays;
    delays.extend(changing_delays);
    if has_authority_at_write
        && !deleted_event
        && deletion_ongoing
        && deletion_blocked
        && delays.is_empty()
        && !deletion_failed
    {
        debug!(
            namespace = %namespace.unwrap_or(""),
            name = %name.unwrap_or(""),
            "removing the finalizer, thus allowing the actual deletion"
        );
        patch.allow_deletion(&settings.finalizer);
    }

    // --- Apply (kopf's `application.apply` / `patch_and_check`) -------------
    memory.pending_events = Some(transaction);
    memory.pending_deletion = deletion_ongoing;
    memory.pending_fully_handled_once = memory.fully_handled_once;
    let patched = apply_memory_patch(
        api,
        &body,
        &mut patch,
        status_subresource,
        clock,
        memory,
        events,
        registry,
    )
    .await;
    if memory.remaining_patch.is_some() {
        memory.fully_handled_once = fully_handled_before_cycle;
    }
    let patched = patched?;
    if !registry.has_authority(&body) {
        delays.retain(|delay| *delay > Duration::ZERO);
        if let Some(delay) = registry.authority_retry_delay(&body) {
            delays.push(delay);
        }
    } else if memory.remaining_patch.is_some() {
        delays.push(publication_delay(memory.publication_conflicts));
    }
    Ok(ProcessOutcome {
        delays,
        matched,
        patched_body: patched,
    })
}

/// Whether the object is being deleted (`metadata.deletionTimestamp` set).
#[must_use]
pub fn is_deletion_ongoing(body: &Value) -> bool {
    body.get("metadata")
        .and_then(|m| m.get("deletionTimestamp"))
        .is_some_and(|ts| !ts.is_null())
}

/// Whether the finalizer blocks the deletion.
#[must_use]
pub fn is_deletion_blocked(body: &Value, finalizer: &str) -> bool {
    body.get("metadata")
        .and_then(|m| m.get("finalizers"))
        .and_then(Value::as_array)
        .is_some_and(|finalizers| finalizers.iter().any(|f| f.as_str() == Some(finalizer)))
}

/// Fold one handler's patch into the cycle's patch (overlay merge; deferred
/// transforms append).
///
/// The status fence travels with the overlay it guards: a handler that
/// re-read the CR's identity and fenced its status write must keep that guard
/// when its patch is folded into the cycle's, or the authority write degrades
/// to an unfenced merge that can land on a replacement CR.
fn merge_overlay(into: &mut Patch, from: Patch) {
    if !into.overlay.is_object() {
        into.overlay = Value::Object(Map::new());
    }
    if let (Value::Object(target), Value::Object(source)) = (&mut into.overlay, &from.overlay) {
        merge_values(target, source);
    }
    into.fns.extend(from.fns);
    if from.fence_uid.is_some() {
        into.fence_uid = from.fence_uid;
    }
}

/// RFC 7386 merge for the overlay assembly (null deletes on application,
/// not here — both sides stay sparse).
fn merge_values(target: &mut Map<String, Value>, source: &Map<String, Value>) {
    for (key, value) in source {
        match (target.get_mut(key), value) {
            (Some(Value::Object(existing)), Value::Object(incoming)) => {
                merge_values(existing, incoming);
            }
            _ => {
                target.insert(key.clone(), value.clone());
            }
        }
    }
}

/// Invoke one handler once and classify the outcome (kopf's
/// `execute_handler_once`): timeout/retries guards first, then the call,
/// then the temporary/permanent/unexpected mapping. Handler panics map to
/// `Unexpected` (kopf catches exceptions). `None` is the only failure this
/// can produce: engine shutdown cancelled the dispatch, and the caller
/// converts it back to [`EngineError::Shutdown`].
#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_handler_once(
    handler: &dyn crate::operator::engine::handler::Handle,
    name: &str,
    args: HandlerArgs,
    state: &progress::HandlerState,
    timeout: Option<Duration>,
    retries: Option<u64>,
    backoff: Option<Duration>,
    errors: crate::operator::engine::registry::ErrorsMode,
    clock: &EngineClock,
) -> Option<Outcome> {
    let now_utc_ns = clock.now_utc_ns();

    // Strict guards before invocation (kopf's HandlerTimeoutError /
    // HandlerRetriesError pre-checks).
    if timeout.is_some_and(|t| state.runtime(now_utc_ns) >= t) {
        return Some(Outcome {
            final_: true,
            exception: Some(format!(
                "handler has timed out after {:?}",
                state.runtime(now_utc_ns)
            )),
            delay: None,
            result: None,
            diagnostic: None,
        });
    }
    if retries.is_some_and(|limit| state.retries >= limit) {
        return Some(Outcome {
            final_: true,
            exception: Some("handler has exceeded its retries".to_owned()),
            delay: None,
            result: None,
            diagnostic: None,
        });
    }

    // Handlers run as their own task so a panic becomes an unexpected
    // failure rather than killing the object's worker. The invocation
    // consumes `args`, so the object identity for the failure diagnostic
    // below is captured first.
    let (namespace, object_name) = object_identity(&args.body);
    let namespace = namespace.map(str::to_owned);
    let object_name = object_name.map(str::to_owned);
    let retry_backoff =
        backoff.unwrap_or_else(|| handler_backoff(args.uid().unwrap_or(""), name, state.retries));
    let future = crate::operator::engine::handler::track_invocation(
        clock.inner(),
        name,
        handler.handle(args),
    );
    let task = tokio::task::spawn_local(future);
    // Dropping a JoinHandle detaches it. Cancellation of the dispatch must
    // cancel the invocation too, so its metrics drop-guard observes an error.
    struct AbortOnDrop(tokio::task::AbortHandle);
    impl Drop for AbortOnDrop {
        fn drop(&mut self) {
            self.0.abort();
        }
    }
    let _abort = AbortOnDrop(task.abort_handle());
    let result = match task.await {
        Ok(result) => result,
        Err(error) if error.is_cancelled() => return None,
        Err(error) => Err(crate::operator::engine::error::HandlerError::unexpected(
            format!("handler panicked: {error}"),
        )),
    };
    let outcome = progress::outcome_of(
        result,
        state,
        retries,
        timeout,
        retry_backoff,
        errors,
        now_utc_ns,
    );
    // Log every handler failure at ERROR, including Ignored failures that
    // leave no progress state (kopf's object logger does the same). Messages
    // can carry credentials or URLs, so redact before emission.
    if let Some(message) = outcome.exception.as_ref().or(outcome.diagnostic.as_ref()) {
        error!(
            namespace = %namespace.as_deref().unwrap_or(""),
            name = %object_name.as_deref().unwrap_or(""),
            handler = %name,
            error = %aiperf_core::model::exchange::redact::redact_diagnostic(message),
            "handler failed"
        );
    }
    Some(outcome)
}

/// Retry dispersion is deterministic for an incarnation/handler/attempt, so
/// injected-clock controls remain reproducible and replicas do not synchronize.
fn handler_backoff(uid: &str, name: &str, retries: u64) -> Duration {
    let hash = uid
        .bytes()
        .chain(name.bytes())
        .chain(retries.to_le_bytes())
        .fold(0xcbf29ce484222325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        });
    let base = DEFAULT_HANDLER_BACKOFF
        .saturating_mul(1_u32 << retries.min(3))
        .min(Duration::from_secs(300));
    base.mul_f64(1.0 + (hash % 251) as f64 / 1000.0)
}

/// Apply a timer daemon's own patch (same `patch_and_check` rules as the
/// per-cycle apply; deferred transforms that conflict carry over inside the
/// daemon's patch).
pub(crate) async fn apply_timer_patch(
    api: &Rc<dyn ResourceApi>,
    latest_body: &RefCell<Value>,
    patch: &mut Patch,
    status_subresource: bool,
    clock: &EngineClock,
) -> Result<bool, EngineError> {
    let mut fresh = latest_body.borrow().clone();
    let result = apply_patch(
        api,
        &mut fresh,
        patch,
        status_subresource,
        clock,
        None,
        Some(latest_body),
    )
    .await;
    crate::operator::engine::runtime::advance_latest_body(latest_body, &fresh);
    result
}

/// Apply and retain the entire logical transition on failure, not merely the
/// finalizer transforms. Replaying this batch never re-invokes its handlers.
#[allow(clippy::too_many_arguments)]
async fn apply_memory_patch(
    api: &Rc<dyn ResourceApi>,
    body: &Value,
    patch: &mut Patch,
    status_subresource: bool,
    clock: &EngineClock,
    memory: &mut ResourceMemory,
    events: &EventSink,
    registry: &HandlerRegistry,
) -> Result<Option<Value>, EngineError> {
    if !patch.status_published
        && patch
            .overlay
            .get("status")
            .is_some_and(|status| would_regress_terminal_status(body.get("status"), status))
    {
        // No transition was published: its Event/dedupe identity must not be
        // committed merely because the remaining checkpoint/finalizer succeeds.
        memory.pending_events = None;
    }
    let mut fresh = body.clone();
    let result = apply_patch(
        api,
        &mut fresh,
        patch,
        status_subresource,
        clock,
        Some(registry),
        Some(&memory.latest_body),
    )
    .await;
    crate::operator::engine::runtime::advance_latest_body(&memory.latest_body, &fresh);
    if !registry.has_authority(body) {
        memory.publication_lost_authority = true;
    }
    if result.is_err() || !patch.is_empty() {
        memory.remaining_patch = Some(patch.clone());
    } else {
        memory.remaining_patch = None;
        if let Some(batch) = memory.pending_events.take()
            && matches!(result, Ok(true))
        {
            batch.commit_to(events, &mut memory.committed_events);
        }
    }
    match result {
        Err(EngineError::Api(error)) if error.is_conflict() || error.is_unprocessable() => {
            memory.publication_conflicts = memory.publication_conflicts.saturating_add(1);
            warn!(
                code = error.code,
                conflicts = memory.publication_conflicts,
                "reconcile publication rejected; retaining the logical batch"
            );
            if memory.publication_conflicts > 3 {
                // 422 may be admission validation, not an optimistic test.
                // Exhaust the short conflict budget into the loud framework
                // throttle, retaining the finalizer and both overlays.
                return Err(error.into());
            }
            memory.publication_not_before_ns =
                clock
                    .now_ns()
                    .saturating_add(crate::operator::engine::clock::duration_ns(
                        publication_delay(memory.publication_conflicts),
                    ));
            Ok((fresh != *body).then_some(fresh))
        }
        other => {
            if other.is_ok() && memory.remaining_patch.is_none() {
                memory.publication_conflicts = 0;
                memory.publication_not_before_ns = 0;
            }
            other.map(|_| (fresh != *body).then_some(fresh))
        }
    }
}

fn publication_delay(conflicts: u32) -> Duration {
    Duration::from_millis(250_u64.saturating_mul(1_u64 << conflicts.min(7)))
        .min(Duration::from_secs(30))
}

#[cfg(test)]
async fn patch_and_check(
    api: &Rc<dyn ResourceApi>,
    body: &Value,
    patch: &mut Patch,
    status_subresource: bool,
    clock: &EngineClock,
) -> Result<Option<Value>, EngineError> {
    let mut fresh = body.clone();
    apply_patch(
        api,
        &mut fresh,
        patch,
        status_subresource,
        clock,
        None,
        None,
    )
    .await?;
    Ok((fresh != *body).then_some(fresh))
}

/// Whether a rebased phase write would overwrite terminal authority. Accepted
/// cancellation can supersede completion/failure, never the reverse.
pub(crate) fn would_regress_terminal_status(live: Option<&Value>, proposed: &Value) -> bool {
    let live = live
        .and_then(|status| status.get("phase"))
        .and_then(Value::as_str);
    let proposed = proposed.get("phase").and_then(Value::as_str);
    match (live, proposed) {
        (Some(live), Some(proposed)) if is_terminal_phase(live) => {
            !live.eq_ignore_ascii_case(proposed) && !proposed.eq_ignore_ascii_case("Cancelled")
        }
        _ => false,
    }
}

/// The terminal phase vocabulary shared by job/sweep publication guards.
pub(crate) fn is_terminal_phase(phase: &str) -> bool {
    [
        "Completed",
        "Failed",
        "Cancelled",
        "Succeeded",
        "PartiallyFailed",
    ]
    .iter()
    .any(|terminal| phase.eq_ignore_ascii_case(terminal))
}

/// Status first, checkpoint last: the body contains handler progress and the
/// diff-base. Never advertise a handled cause until status publication succeeds.
/// Every main-resource write carries a UID test; snapshot-derived merges also
/// carry an RV test so null deletion and parent creation retain RFC 7386 semantics.
async fn apply_patch(
    api: &Rc<dyn ResourceApi>,
    fresh: &mut Value,
    patch: &mut Patch,
    status_subresource: bool,
    clock: &EngineClock,
    authority: Option<&HandlerRegistry>,
    latest_body: Option<&RefCell<Value>>,
) -> Result<bool, EngineError> {
    if patch.is_empty() {
        return Ok(true);
    }
    if patch.incarnation_uid.is_none() {
        patch.incarnation_uid = fresh
            .pointer("/metadata/uid")
            .and_then(Value::as_str)
            .map(str::to_owned);
    }
    if authority.is_some_and(|registry| !registry.has_authority(fresh)) {
        return Ok(false);
    }
    let namespace = fresh
        .pointer("/metadata/namespace")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let name = fresh
        .pointer("/metadata/name")
        .and_then(Value::as_str)
        .ok_or_else(|| EngineError::StateDecode("object has no metadata.name".into()))?
        .to_owned();
    let uid = patch
        .fence_uid
        .clone()
        .or_else(|| patch.incarnation_uid.clone())
        .ok_or_else(|| EngineError::StateDecode("object has no metadata.uid".into()))?;
    if patch.incarnation_uid.as_deref() != Some(uid.as_str()) {
        return Err(crate::operator::engine::error::ApiRejection {
            code: 409,
            reason: "ReconcileIncarnationChanged".into(),
        }
        .into());
    }
    // Handlers may attach an explicit snapshot fence. It is a precondition,
    // never a metadata value to write back after status bumps the version.
    if patch
        .overlay
        .pointer("/metadata/resourceVersion")
        .is_some_and(|version| Some(version) != fresh.pointer("/metadata/resourceVersion"))
    {
        return Err(crate::operator::engine::error::ApiRejection {
            code: 409,
            reason: "ReconcileSnapshotChanged".into(),
        }
        .into());
    }
    if let Some(metadata) = patch
        .overlay
        .get_mut("metadata")
        .and_then(Value::as_object_mut)
    {
        metadata.remove("resourceVersion");
    }
    let object_ref = format!("{}/{name}", namespace.as_deref().unwrap_or(""));
    let (body_merge, status_merge) = if status_subresource {
        patch.split_overlay()
    } else {
        (Some(patch.overlay.clone()), None)
    };
    if let Some(status) = status_merge
        && !patch.status_published
        && !would_regress_terminal_status(fresh.get("status"), &status)
    {
        let ops = Patch::fenced_merge_ops(fresh, &json!({"status": status}), &uid);
        if !ops.is_empty() {
            let what = format!("PATCH {object_ref}/status");
            match crate::operator::engine::retry::with_backoffs_while(
                clock,
                &what,
                || authority.is_none_or(|registry| registry.has_authority(fresh)),
                || api.patch_json_status(namespace.as_deref(), &name, &ops),
            )
            .await
            {
                Ok(Some(body)) => {
                    if let Some(latest_body) = latest_body {
                        crate::operator::engine::runtime::advance_latest_body(latest_body, &body);
                    }
                    *fresh = body;
                }
                Ok(None) => return Ok(false),
                Err(EngineError::Api(error)) if error.is_not_found() => {
                    *patch = Patch::new();
                    return Ok(false);
                }
                Err(error) => return Err(error),
            }
        }
    }
    if status_subresource {
        patch.status_published = true;
    }
    if let Some(mut merge) = body_merge {
        if !status_subresource
            && merge
                .get("status")
                .is_some_and(|status| would_regress_terminal_status(fresh.get("status"), status))
            && let Some(fields) = merge.as_object_mut()
        {
            fields.remove("status");
        }
        if let Some(metadata) = merge.get_mut("metadata").and_then(Value::as_object_mut) {
            metadata.remove("resourceVersion");
        }
        let ops = Patch::fenced_merge_ops(fresh, &merge, &uid);
        if !ops.is_empty() {
            let what = format!("PATCH {object_ref}");
            match crate::operator::engine::retry::with_backoffs_while(
                clock,
                &what,
                || authority.is_none_or(|registry| registry.has_authority(fresh)),
                || api.patch_json(namespace.as_deref(), &name, &ops),
            )
            .await
            {
                Ok(Some(body)) => {
                    if let Some(latest_body) = latest_body {
                        crate::operator::engine::runtime::advance_latest_body(latest_body, &body);
                    }
                    *fresh = body;
                }
                Ok(None) => return Ok(false),
                Err(EngineError::Api(error)) if error.is_not_found() => {
                    *patch = Patch::new();
                    return Ok(false);
                }
                Err(error) => return Err(error),
            }
        }
    }
    patch.status_published = true;
    // Both overlays succeeded. Keep finalizer transforms until their own write
    // succeeds, including during conflicts; never discard them on an error.
    patch.overlay = json!({});
    if is_deletion_ongoing(fresh) {
        patch
            .fns
            .retain(|op| matches!(op, crate::operator::engine::patch::FinalizerOp::Allow(_)));
    }
    let ops = patch.finalizer_ops(fresh);
    if !ops.is_empty() {
        let guarded = Patch::guarded_ops(fresh, &uid, ops);
        let what = format!("PATCH {object_ref}");
        match crate::operator::engine::retry::with_backoffs_while(
            clock,
            &what,
            || authority.is_none_or(|registry| registry.has_authority(fresh)),
            || api.patch_json(namespace.as_deref(), &name, &guarded),
        )
        .await
        {
            Ok(Some(body)) => {
                if let Some(latest_body) = latest_body {
                    crate::operator::engine::runtime::advance_latest_body(latest_body, &body);
                }
                *fresh = body;
            }
            Ok(None) => return Ok(false),
            Err(EngineError::Api(error)) if error.is_unprocessable() => return Err(error.into()),
            Err(EngineError::Api(error)) if error.is_not_found() => {
                *patch = Patch::new();
                return Ok(false);
            }
            Err(error) => return Err(error),
        }
    }
    patch.fns.clear();
    Ok(true)
}

/// The per-object throttle for framework errors (kopf's
/// `settings.queueing.error_delays`): successive failures advance through
/// the sequence; the last delay repeats.
pub fn next_throttle_delay(position: &mut usize) -> Duration {
    let delay = ERROR_THROTTLE_DELAYS
        .get(*position)
        .or_else(|| ERROR_THROTTLE_DELAYS.last())
        .copied()
        .unwrap_or(Duration::from_secs(610));
    *position = position.saturating_add(1);
    delay
}

/// Reset the throttle after a successful cycle.
pub fn reset_throttle(position: &mut usize) {
    *position = 0;
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::VecDeque;

    use super::*;
    use crate::operator::engine::error::ApiRejection;

    #[test]
    fn default_handler_backoff_is_seeded_exponential_and_bounded() {
        assert_eq!(
            handler_backoff("uid", "create", 0),
            handler_backoff("uid", "create", 0)
        );
        assert_ne!(
            handler_backoff("uid", "create", 0),
            handler_backoff("other", "create", 0)
        );
        assert!(handler_backoff("uid", "create", 1) > handler_backoff("uid", "create", 0));
        assert!(handler_backoff("uid", "create", u64::MAX) <= Duration::from_secs(375));
        assert!(publication_delay(u32::MAX) <= Duration::from_secs(30));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn superseded_status_neither_posts_an_event_nor_consumes_its_dedupe_key() {
        use crate::operator::engine::events::{EventType, PostingSettings};
        let clock =
            EngineClock::simulated(Rc::new(aiperf_core::clock::SimClock::new()), 0).unwrap();
        let body = json!({"metadata":{"uid":"uid", "namespace":"ns", "name":"b", "resourceVersion":"1"},
            "status":{"phase":"Cancelled"}});
        let recording = Rc::new(RecordingResourceApi::new(&body));
        let api: Rc<dyn ResourceApi> = recording;
        let (events, _) = EventSink::new(PostingSettings::default());
        let batch = events.transaction();
        batch.post(&body, EventType::Normal, "Completed", "completed");
        let mut memory = ResourceMemory::new(body.clone(), false, clock.now_ns());
        memory.pending_events = Some(batch);
        let mut patch = Patch::new();
        patch.set_status("phase", json!("Completed"));
        patch.set_annotation("checkpoint", json!("done"));
        apply_memory_patch(
            &api,
            &body,
            &mut patch,
            true,
            &clock,
            &mut memory,
            &events,
            &HandlerRegistry::new(),
        )
        .await
        .unwrap();
        assert_eq!(events.queued_len(), 0);
        assert!(memory.committed_events.is_empty());
    }

    #[test]
    fn deletion_state_reads_the_body() {
        let body = json!({
            "metadata": {
                "deletionTimestamp": "2026-10-26T00:00:00Z",
                "finalizers": ["aiperf.nvidia.com/finalizer"],
            }
        });
        assert!(is_deletion_ongoing(&body));
        assert!(is_deletion_blocked(&body, "aiperf.nvidia.com/finalizer"));
        let free = json!({"metadata": {"deletionTimestamp": "2026-10-26T00:00:00Z"}});
        assert!(is_deletion_ongoing(&free));
        assert!(!is_deletion_blocked(&free, "aiperf.nvidia.com/finalizer"));
    }

    #[test]
    fn overlay_merge_is_deep_for_objects() {
        let mut patch = Patch::new();
        patch.set_status("phase", json!("Running"));
        let mut other = Patch::new();
        other.set_status("jobId", json!("j1"));
        other.block_deletion("f");
        merge_overlay(&mut patch, other);
        assert_eq!(
            patch.overlay["status"],
            json!({"phase": "Running", "jobId": "j1"})
        );
        assert_eq!(patch.fns.len(), 1);
    }

    #[test]
    fn overlay_merge_carries_the_status_fence() {
        // A handler that re-read the CR identity and fenced its status write
        // must keep that guard once its patch is folded into the cycle's;
        // otherwise the authority write degrades to an unfenced merge that can
        // land on a replacement CR.
        let mut patch = Patch::new();
        patch.set_annotation("aiperf.nvidia.com/progress", json!("1"));
        let mut other = Patch::new();
        other.set_status("phase", json!("Cancelled"));
        other.fence_on_uid("uid-1");
        merge_overlay(&mut patch, other);
        assert_eq!(patch.fence_uid.as_deref(), Some("uid-1"));
        // The cycle's body annotations survive the merge alongside the fence.
        assert_eq!(
            patch.overlay["metadata"]["annotations"]["aiperf.nvidia.com/progress"],
            json!("1")
        );
        assert_eq!(patch.overlay["status"]["phase"], json!("Cancelled"));
    }

    /// A scripted merge-patch endpoint for the patch-path retry tests:
    /// fails with the queued errors, then applies; every attempt is
    /// counted. The other endpoints are never reached (the patch carries a
    /// body-only overlay, no fence, no transforms).
    #[derive(Default)]
    struct ScriptedResourceApi {
        merge_attempts: Cell<usize>,
        merge_failures: RefCell<VecDeque<EngineError>>,
    }

    impl ScriptedResourceApi {
        fn fail(&self, code: u16) {
            self.merge_failures
                .borrow_mut()
                .push_back(EngineError::Api(ApiRejection {
                    code,
                    reason: "scripted".to_owned(),
                }));
        }
    }

    impl ResourceApi for ScriptedResourceApi {
        fn patch_merge<'a>(
            &'a self,
            namespace: Option<&'a str>,
            name: &'a str,
            _patch: &'a Value,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
            self.merge_attempts.set(self.merge_attempts.get() + 1);
            let outcome = match self.merge_failures.borrow_mut().pop_front() {
                Some(error) => Err(error),
                None => Ok(json!({
                    "metadata": {
                        "name": name,
                        "namespace": namespace,
                        "uid": "uid-1",
                        "resourceVersion": "2",
                    },
                })),
            };
            Box::pin(async move { outcome })
        }

        fn patch_merge_status<'a>(
            &'a self,
            _namespace: Option<&'a str>,
            _name: &'a str,
            _patch: &'a Value,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
            panic!("the test patch carries no status overlay")
        }

        fn patch_json<'a>(
            &'a self,
            _namespace: Option<&'a str>,
            _name: &'a str,
            _ops: &'a [Value],
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
            self.patch_merge(_namespace, _name, &Value::Null)
        }

        fn patch_json_status<'a>(
            &'a self,
            _namespace: Option<&'a str>,
            _name: &'a str,
            _ops: &'a [Value],
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
            panic!("the test patch carries no fence")
        }
    }

    /// Records every write the cycle issues and answers each with the body it
    /// was constructed over, so a test can assert which writes a cycle made.
    struct RecordingResourceApi {
        body: Value,
        writes: RefCell<Vec<(&'static str, Value)>>,
        on_write: Option<Rc<dyn Fn(&'static str)>>,
    }

    impl RecordingResourceApi {
        fn new(body: &Value) -> Self {
            Self {
                body: body.clone(),
                writes: RefCell::new(Vec::new()),
                on_write: None,
            }
        }

        fn with_hook(body: &Value, on_write: Rc<dyn Fn(&'static str)>) -> Self {
            Self {
                body: body.clone(),
                writes: RefCell::new(Vec::new()),
                on_write: Some(on_write),
            }
        }

        fn record(
            &self,
            kind: &'static str,
            payload: Value,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + '_>> {
            self.writes.borrow_mut().push((kind, payload));
            if let Some(on_write) = &self.on_write {
                on_write(kind);
            }
            let body = self.body.clone();
            Box::pin(async move { Ok(body) })
        }

        fn touched_finalizers(&self) -> bool {
            self.writes
                .borrow()
                .iter()
                .any(|(_, payload)| payload.to_string().contains("finalizers"))
        }
    }

    impl ResourceApi for RecordingResourceApi {
        fn patch_merge<'a>(
            &'a self,
            _namespace: Option<&'a str>,
            _name: &'a str,
            patch: &'a Value,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
            self.record("merge", patch.clone())
        }

        fn patch_merge_status<'a>(
            &'a self,
            _namespace: Option<&'a str>,
            _name: &'a str,
            patch: &'a Value,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
            self.record("merge_status", patch.clone())
        }

        fn patch_json<'a>(
            &'a self,
            _namespace: Option<&'a str>,
            _name: &'a str,
            ops: &'a [Value],
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
            self.record("json", Value::Array(ops.to_vec()))
        }

        fn patch_json_status<'a>(
            &'a self,
            _namespace: Option<&'a str>,
            _name: &'a str,
            ops: &'a [Value],
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
            self.record("json_status", Value::Array(ops.to_vec()))
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn identical_pending_status_completes_without_any_api_request() {
        let clock =
            EngineClock::simulated(Rc::new(aiperf_core::clock::SimClock::new()), 0).expect("clock");
        let body = json!({
            "metadata": {"name": "b", "namespace": "ns", "uid": "uid-1", "resourceVersion": "7"},
            "status": {"observedGeneration": 2},
        });
        let recording = Rc::new(RecordingResourceApi::new(&body));
        let api: Rc<dyn ResourceApi> = recording.clone();
        let mut patch = Patch {
            incarnation_uid: Some("uid-1".to_owned()),
            ..Patch::new()
        };
        patch.set_status("observedGeneration", json!(2));
        assert!(
            patch_and_check(&api, &body, &mut patch, true, &clock)
                .await
                .expect("identical replay")
                .is_none()
        );
        assert!(
            recording.writes.borrow().is_empty(),
            "not even test-only status ops are sent"
        );
        assert!(patch.is_empty());
    }

    /// Drive one MODIFIED cycle for `body` against a [`RecordingResourceApi`].
    async fn run_modified_cycle(
        registry: &HandlerRegistry,
        settings: &ReconcileSettings,
        clock: &EngineClock,
        memory: &mut ResourceMemory,
        body: Value,
    ) -> Rc<RecordingResourceApi> {
        let recording = Rc::new(RecordingResourceApi::new(&body));
        let api: Rc<dyn ResourceApi> = recording.clone();
        process_resource_event(
            registry,
            settings,
            &ResourceSelector::aiperf_jobs(),
            true,
            &api,
            &EventSink::detached(),
            clock,
            memory,
            RawEvent {
                event_type: Some(crate::operator::engine::watch::WatchEventType::Modified),
                body,
            },
            &TimerHost {
                status_subresource: true,
            },
            &crate::operator::engine::runtime::Shutdown::default(),
        )
        .await
        .expect("cycle");
        recording
    }

    #[tokio::test(flavor = "current_thread")]
    async fn status_withheld_by_authority_replays_before_handler_effects_repeat() {
        use crate::operator::engine::registry::Filters;

        tokio::task::LocalSet::new().run_until(async {
            let clock = EngineClock::simulated(
                Rc::new(aiperf_core::clock::SimClock::new()), 0,
            ).expect("clock");
            let settings = ReconcileSettings::default();
            let owns = Rc::new(Cell::new(true));
            let calls = Rc::new(Cell::new(0_u32));
            let gate: crate::operator::engine::registry::WhenFilter = {
                let owns = owns.clone();
                Rc::new(move |_| owns.get())
            };
            let mut registry = HandlerRegistry::new();
            registry.set_authority(gate.clone(), Rc::new(|_| None));
            registry.on_create(
                ResourceSelector::aiperf_jobs(), "create", Filters {
                    when: Some(gate), ..Filters::default()
                },
                crate::operator::engine::handler::handler_fn({
                    let owns = owns.clone();
                    let calls = calls.clone();
                    move |args| {
                        let owns = owns.clone();
                        let calls = calls.clone();
                        Box::pin(async move {
                            calls.set(calls.get() + 1);
                            args.patch.borrow_mut().set_status("phase", json!("Completed"));
                            owns.set(false);
                            Ok(None)
                        })
                    }
                }),
            );
            let body = json!({
                "metadata": {"name": "b", "namespace": "ns", "uid": "uid-1", "resourceVersion": "7"},
                "spec": {"x": 1},
            });
            let mut memory = ResourceMemory::new(body.clone(), false, clock.now_ns());
            let denied = run_modified_cycle(&registry, &settings, &clock, &mut memory, body.clone()).await;
            assert_eq!(calls.get(), 1);
            assert!(denied.writes.borrow().is_empty());
            assert!(memory.remaining_patch.as_ref().expect("pending status").overlay.get("status").is_some());

            owns.set(true);
            let replay = run_modified_cycle(&registry, &settings, &clock, &mut memory, body).await;
            assert_eq!(calls.get(), 1, "publication precedes another handler invocation");
            assert_eq!(replay.writes.borrow()[0].0, "json_status");
            assert!(memory.remaining_patch.is_none());
            assert!(memory.fully_handled_once);
        }).await;
    }

    /// A scoped operator installed its finalizer while it owned the namespace,
    /// then a rival won the namespace Lease. Every later cycle — an ordinary
    /// MODIFIED and the deletion itself — must leave the finalizer in place and
    /// must not run `on_delete`, so the new owner (which cannot add a finalizer
    /// once `deletionTimestamp` is set) still finalizes the CR with its own
    /// delete handler. Regaining ownership restores the normal release.
    #[tokio::test(flavor = "current_thread")]
    async fn a_lost_namespace_keeps_the_finalizer_and_skips_the_delete_handler() {
        use crate::operator::engine::registry::Filters;

        tokio::task::LocalSet::new()
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim, 0).expect("clock");
                let settings = ReconcileSettings::default();
                let resource = ResourceSelector::aiperf_jobs();
                let owns = Rc::new(Cell::new(true));
                let gate: crate::operator::engine::registry::WhenFilter = {
                    let owns = owns.clone();
                    Rc::new(move |_: &crate::operator::engine::registry::FilterContext| owns.get())
                };
                let deletes = Rc::new(Cell::new(0_u32));
                let mut registry = HandlerRegistry::new();
                registry.set_authority(gate.clone(), Rc::new(|_| None));
                registry.on_delete(
                    resource.clone(),
                    "on_delete",
                    false,
                    Filters {
                        when: Some(gate),
                        ..Filters::default()
                    },
                    {
                        let deletes = deletes.clone();
                        crate::operator::engine::handler::handler_fn(move |_| {
                            deletes.set(deletes.get() + 1);
                            Box::pin(async { Ok(None) })
                        })
                    },
                );
                let live = json!({
                    "metadata": {
                        "name": "b", "namespace": "ns", "uid": "uid-1", "resourceVersion": "5",
                        "finalizers": [settings.finalizer.clone()],
                    },
                    "spec": {"x": 1},
                });
                let mut deleting = live.clone();
                deleting["metadata"]["deletionTimestamp"] = json!("2026-11-12T00:00:00Z");

                owns.set(false);
                let mut memory = ResourceMemory::new(Value::Null, false, clock.now_ns());
                let mut deferred = Patch::new();
                deferred.allow_deletion(&settings.finalizer);
                memory.remaining_patch = Some(deferred);
                let recording =
                    run_modified_cycle(&registry, &settings, &clock, &mut memory, live.clone())
                        .await;
                assert!(
                    !recording.touched_finalizers(),
                    "an unowned MODIFIED must not release the finalizer: {:?}",
                    recording.writes.borrow()
                );
                assert!(
                    memory.remaining_patch.is_some(),
                    "the unowned cycle retains its deferred transform"
                );

                let recording =
                    run_modified_cycle(&registry, &settings, &clock, &mut memory, deleting.clone())
                        .await;
                assert!(
                    !recording.touched_finalizers(),
                    "an unowned deletion must not release the finalizer: {:?}",
                    recording.writes.borrow()
                );
                assert_eq!(
                    deletes.get(),
                    0,
                    "the unowned operator runs no delete handler"
                );
                assert!(
                    memory.remaining_patch.is_some(),
                    "the unowned deletion also retains its deferred transform"
                );

                owns.set(true);
                let recording =
                    run_modified_cycle(&registry, &settings, &clock, &mut memory, deleting).await;
                assert_eq!(deletes.get(), 1, "the owner runs on_delete");
                assert!(
                    recording.touched_finalizers(),
                    "the owner releases the finalizer after on_delete: {:?}",
                    recording.writes.borrow()
                );
                assert!(
                    memory.remaining_patch.is_none(),
                    "the recovered owner consumes the deferred transform"
                );
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn authority_lost_during_a_delete_handler_blocks_the_write_phase() {
        use crate::operator::engine::registry::Filters;

        tokio::task::LocalSet::new()
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim, 0).expect("clock");
                let settings = ReconcileSettings::default();
                let resource = ResourceSelector::aiperf_jobs();
                let owns = Rc::new(Cell::new(true));
                let gate: crate::operator::engine::registry::WhenFilter = {
                    let owns = owns.clone();
                    Rc::new(move |_: &crate::operator::engine::registry::FilterContext| owns.get())
                };
                let lose_once = Rc::new(Cell::new(true));
                let deletes = Rc::new(Cell::new(0_u32));
                let mut registry = HandlerRegistry::new();
                registry.set_authority(gate.clone(), Rc::new(|_| None));
                registry.on_delete(
                    resource,
                    "on_delete",
                    false,
                    Filters {
                        when: Some(gate),
                        ..Filters::default()
                    },
                    {
                        let owns = owns.clone();
                        let lose_once = lose_once.clone();
                        let deletes = deletes.clone();
                        crate::operator::engine::handler::handler_fn(move |_| {
                            let owns = owns.clone();
                            let lose_once = lose_once.clone();
                            let deletes = deletes.clone();
                            Box::pin(async move {
                                deletes.set(deletes.get() + 1);
                                if lose_once.replace(false) {
                                    owns.set(false);
                                }
                                Ok(None)
                            })
                        })
                    },
                );
                let deleting = json!({
                    "metadata": {
                        "name": "b", "namespace": "ns", "uid": "uid-1", "resourceVersion": "5",
                        "deletionTimestamp": "2026-11-12T00:00:00Z",
                        "finalizers": [settings.finalizer.clone()],
                    },
                    "spec": {"x": 1},
                });
                let mut memory = ResourceMemory::new(Value::Null, false, clock.now_ns());
                let mut deferred = Patch::new();
                deferred.allow_deletion(&settings.finalizer);
                memory.remaining_patch = Some(deferred);

                let recording =
                    run_modified_cycle(&registry, &settings, &clock, &mut memory, deleting.clone())
                        .await;
                assert_eq!(deletes.get(), 1, "the initially owned handler ran");
                assert!(
                    !owns.get(),
                    "the handler revoked authority during its await"
                );
                assert!(
                    !recording.touched_finalizers(),
                    "the post-handler authority check blocks the write: {:?}",
                    recording.writes.borrow()
                );
                let remaining = memory.remaining_patch.as_ref().expect("pending body");
                assert!(remaining.fns.is_empty(), "the stale release was discarded");
                assert!(
                    remaining
                        .overlay
                        .as_object()
                        .is_some_and(|overlay| !overlay.is_empty()),
                    "unpublished body progress remains pending"
                );

                let recording =
                    run_modified_cycle(&registry, &settings, &clock, &mut memory, deleting.clone())
                        .await;
                assert_eq!(deletes.get(), 1, "the unowned cycle runs no handler");
                assert!(!recording.touched_finalizers());
                let remaining = memory.remaining_patch.as_ref().expect("pending body");
                assert!(remaining.fns.is_empty());
                assert!(
                    remaining
                        .overlay
                        .as_object()
                        .is_some_and(|overlay| !overlay.is_empty())
                );

                owns.set(true);
                let recording =
                    run_modified_cycle(&registry, &settings, &clock, &mut memory, deleting).await;
                assert_eq!(deletes.get(), 2, "the recovered owner runs the handler");
                assert!(recording.touched_finalizers());
                assert!(memory.remaining_patch.is_none());
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_carried_release_waits_for_fresh_delete_handler_success() {
        use crate::operator::engine::registry::Filters;

        tokio::task::LocalSet::new()
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim, 0).expect("clock");
                let settings = ReconcileSettings::default();
                let resource = ResourceSelector::aiperf_jobs();
                let gate: crate::operator::engine::registry::WhenFilter = Rc::new(|_| true);
                let attempts = Rc::new(Cell::new(0_u32));
                let mut registry = HandlerRegistry::new();
                registry.set_authority(gate.clone(), Rc::new(|_| None));
                registry.on_delete(
                    resource,
                    "on_delete",
                    false,
                    Filters {
                        when: Some(gate),
                        ..Filters::default()
                    },
                    {
                        let attempts = attempts.clone();
                        crate::operator::engine::handler::handler_fn(move |_| {
                            let attempts = attempts.clone();
                            Box::pin(async move {
                                attempts.set(attempts.get() + 1);
                                if attempts.get() == 1 {
                                    Err(crate::operator::engine::error::HandlerError::temporary(
                                        "cleanup retry",
                                        Duration::from_secs(60),
                                    ))
                                } else {
                                    Ok(None)
                                }
                            })
                        })
                    },
                );
                let deleting = json!({
                    "metadata": {
                        "name": "b", "namespace": "ns", "uid": "uid-1", "resourceVersion": "5",
                        "deletionTimestamp": "2026-11-12T00:00:00Z",
                        "finalizers": [settings.finalizer.clone()],
                    },
                    "spec": {"x": 1},
                });
                let mut memory = ResourceMemory::new(Value::Null, false, clock.now_ns());
                let mut deferred = Patch::new();
                deferred.allow_deletion(&settings.finalizer);
                memory.remaining_patch = Some(deferred);

                let recording =
                    run_modified_cycle(&registry, &settings, &clock, &mut memory, deleting.clone())
                        .await;
                assert_eq!(attempts.get(), 1);
                assert!(
                    !recording.touched_finalizers(),
                    "a carried release cannot outlive the handler's retry: {:?}",
                    recording.writes.borrow()
                );

                let recording =
                    run_modified_cycle(&registry, &settings, &clock, &mut memory, deleting).await;
                assert_eq!(attempts.get(), 2);
                assert!(
                    recording.touched_finalizers(),
                    "fresh cleanup success releases the finalizer: {:?}",
                    recording.writes.borrow()
                );
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_resume_denied_at_write_stays_resumable_after_authority_recovers() {
        use crate::operator::engine::registry::Filters;

        tokio::task::LocalSet::new()
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim, 0).expect("clock");
                let settings = ReconcileSettings::default();
                let resource = ResourceSelector::aiperf_jobs();
                let owns = Rc::new(Cell::new(true));
                let gate: crate::operator::engine::registry::WhenFilter = {
                    let owns = owns.clone();
                    Rc::new(move |_: &crate::operator::engine::registry::FilterContext| owns.get())
                };
                let lose_once = Rc::new(Cell::new(true));
                let resumes = Rc::new(Cell::new(0_u32));
                let mut registry = HandlerRegistry::new();
                registry.set_authority(gate.clone(), Rc::new(|_| None));
                registry.on_resume(
                    resource,
                    "on_resume",
                    Filters {
                        when: Some(gate),
                        ..Filters::default()
                    },
                    {
                        let owns = owns.clone();
                        let lose_once = lose_once.clone();
                        let resumes = resumes.clone();
                        crate::operator::engine::handler::handler_fn(move |_| {
                            let owns = owns.clone();
                            let lose_once = lose_once.clone();
                            let resumes = resumes.clone();
                            Box::pin(async move {
                                resumes.set(resumes.get() + 1);
                                if lose_once.replace(false) {
                                    owns.set(false);
                                }
                                Ok(None)
                            })
                        })
                    },
                );
                let mut body = json!({
                    "metadata": {
                        "name": "b", "namespace": "ns", "uid": "uid-1", "resourceVersion": "5",
                    },
                    "spec": {"x": 1},
                });
                let stored = essence::build_essence(&body, &[], &settings.ignored_fields);
                body["metadata"]["annotations"] = json!({
                    "kopf.zalando.org/last-handled-configuration": essence::encode_essence(&stored),
                });
                let mut memory = ResourceMemory::new(Value::Null, true, clock.now_ns());

                let recording =
                    run_modified_cycle(&registry, &settings, &clock, &mut memory, body.clone())
                        .await;
                assert_eq!(resumes.get(), 1, "the initially owned Resume ran");
                assert!(
                    recording.writes.borrow().is_empty(),
                    "denied Resume publishes nothing"
                );
                assert!(
                    !memory.fully_handled_once,
                    "denied publication cannot mark Resume handled"
                );

                let recording =
                    run_modified_cycle(&registry, &settings, &clock, &mut memory, body.clone())
                        .await;
                assert_eq!(resumes.get(), 1, "the unowned Resume remains filtered");
                assert!(recording.writes.borrow().is_empty());
                assert!(!memory.fully_handled_once);

                owns.set(true);
                let _ = run_modified_cycle(&registry, &settings, &clock, &mut memory, body).await;
                assert_eq!(resumes.get(), 2, "recovery reruns Resume, not Noop");
                assert!(memory.fully_handled_once);
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn authority_lost_after_a_body_write_cancels_the_finalizer_attempt() {
        use crate::operator::engine::registry::Filters;

        tokio::task::LocalSet::new()
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim, 0).expect("clock");
                let settings = ReconcileSettings::default();
                let resource = ResourceSelector::aiperf_jobs();
                let owns = Rc::new(Cell::new(true));
                let gate: crate::operator::engine::registry::WhenFilter = {
                    let owns = owns.clone();
                    Rc::new(move |_: &crate::operator::engine::registry::FilterContext| owns.get())
                };
                let retry: crate::operator::engine::registry::AuthorityRetry = {
                    let owns = owns.clone();
                    Rc::new(
                        move |_: &crate::operator::engine::registry::FilterContext| {
                            (!owns.get()).then_some(Duration::from_secs(60))
                        },
                    )
                };
                let mut registry = HandlerRegistry::new();
                registry.set_authority(gate.clone(), retry);
                registry.on_delete(
                    resource.clone(),
                    "on_delete",
                    false,
                    Filters {
                        when: Some(gate),
                        ..Filters::default()
                    },
                    crate::operator::engine::handler::handler_fn(|_| Box::pin(async { Ok(None) })),
                );
                let body = json!({
                    "metadata": {
                        "name": "b", "namespace": "ns", "uid": "uid-1", "resourceVersion": "5",
                        "deletionTimestamp": "2026-11-12T00:00:00Z",
                        "finalizers": [settings.finalizer.clone()],
                    },
                    "spec": {"x": 1},
                });
                let recording = Rc::new(RecordingResourceApi::with_hook(&body, {
                    let owns = owns.clone();
                    Rc::new(move |kind| {
                        if kind == "json" {
                            owns.set(false);
                        }
                    })
                }));
                let api: Rc<dyn ResourceApi> = recording.clone();
                let mut memory = ResourceMemory::new(Value::Null, false, clock.now_ns());
                let outcome = process_resource_event(
                    &registry,
                    &settings,
                    &resource,
                    true,
                    &api,
                    &EventSink::detached(),
                    &clock,
                    &mut memory,
                    RawEvent {
                        event_type: Some(crate::operator::engine::watch::WatchEventType::Modified),
                        body,
                    },
                    &TimerHost {
                        status_subresource: true,
                    },
                    &crate::operator::engine::runtime::Shutdown::default(),
                )
                .await
                .expect("cycle");
                assert_eq!(recording.writes.borrow().len(), 1);
                assert_eq!(recording.writes.borrow()[0].0, "json");
                assert!(
                    !recording.touched_finalizers(),
                    "authority withdrawn after the body write cancels the finalizer request"
                );
                assert!(memory.remaining_patch.is_some());
                assert_eq!(outcome.delays, vec![Duration::from_secs(60)]);
            })
            .await;
    }

    /// A body-only overlay patch for one object.
    fn test_patch() -> (Value, Patch) {
        let body = json!({
            "metadata": {"name": "b", "namespace": "n", "uid": "uid-1", "resourceVersion": "1"},
        });
        let mut patch = Patch::new();
        patch.set(&json_paths::parse_field("spec.retry"), json!(1));
        (body, patch)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_body_only_patch_completes_without_a_status_phase() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(sim, 0).expect("clock");
        let api: Rc<dyn ResourceApi> = Rc::new(ScriptedResourceApi::default());
        let (body, mut patch) = test_patch();
        let outcome = patch_and_check(&api, &body, &mut patch, true, &clock)
            .await
            .expect("body-only patch");
        assert!(outcome.is_some());
        assert!(patch.is_empty());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn main_resource_status_is_not_retained_for_replay() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(sim, 0).expect("clock");
        let scripted = Rc::new(ScriptedResourceApi::default());
        let api: Rc<dyn ResourceApi> = scripted.clone();
        let (body, mut patch) = test_patch();
        patch.set_status("phase", json!("Running"));
        let outcome = patch_and_check(&api, &body, &mut patch, false, &clock)
            .await
            .expect("main-resource status patch");
        assert!(outcome.is_some());
        assert!(patch.is_empty());

        let _ = patch_and_check(&api, &body, &mut patch, false, &clock)
            .await
            .expect("no replay cycle");
        assert_eq!(
            scripted.merge_attempts.get(),
            1,
            "status is sent exactly once"
        );
    }

    /// Let a spawned apply observe the latest clock advance.
    async fn settle() {
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
    }

    /// The patch path absorbs a transient rejection in place (kopf's
    /// `api.request` loop): a 403 sleeps the first
    /// `error_backoffs` delay and re-issues the SAME merge patch — the
    /// handler does not re-run, the cycle does not throttle.
    #[tokio::test(flavor = "current_thread")]
    async fn a_transient_patch_rejection_is_retried_through_kopfs_backoffs() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim.clone(), 0).expect("clock");
                let scripted = Rc::new(ScriptedResourceApi::default());
                scripted.fail(403);
                scripted.fail(403);
                let api: Rc<dyn ResourceApi> = scripted.clone();
                let apply = {
                    let clock = clock.clone();
                    tokio::task::spawn_local(async move {
                        let (body, mut patch) = test_patch();
                        patch_and_check(&api, &body, &mut patch, true, &clock).await
                    })
                };
                settle().await;
                assert_eq!(scripted.merge_attempts.get(), 1);
                // The first backoff is 1 s: nothing before it elapses.
                sim.advance_to(999_999_999);
                settle().await;
                assert_eq!(scripted.merge_attempts.get(), 1);
                // Attempt 2 at t=1s (fails, 1 s backoff), attempt 3 at t=2s
                // lands the patch.
                sim.advance_to(1_000_000_000);
                settle().await;
                assert_eq!(scripted.merge_attempts.get(), 2);
                sim.advance_to(2_000_000_000);
                settle().await;
                assert_eq!(scripted.merge_attempts.get(), 3);
                let outcome = apply.await.expect("apply task");
                assert!(
                    matches!(outcome, Ok(Some(ref patched)) if patched["metadata"]["resourceVersion"] == "2"),
                    "the retried patch applied: {outcome:?}"
                );
            })
            .await;
    }

    /// A permanent rejection (400) is NOT retried — kopf retries only
    /// connection errors, timeouts, 403, 429, and 5xx —
    /// and the error escalates to the cycle's error throttle on the first
    /// attempt.
    #[tokio::test(flavor = "current_thread")]
    async fn a_permanent_patch_rejection_escalates_without_retrying() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim.clone(), 0).expect("clock");
                let scripted = Rc::new(ScriptedResourceApi::default());
                scripted.fail(400);
                let api: Rc<dyn ResourceApi> = scripted.clone();
                let apply = {
                    let clock = clock.clone();
                    tokio::task::spawn_local(async move {
                        let (body, mut patch) = test_patch();
                        patch_and_check(&api, &body, &mut patch, true, &clock).await
                    })
                };
                settle().await;
                assert_eq!(scripted.merge_attempts.get(), 1);
                // Well past the whole backoff sequence: still one attempt.
                sim.advance_to(100_000_000_000);
                settle().await;
                assert_eq!(scripted.merge_attempts.get(), 1);
                let outcome = apply.await.expect("apply task");
                assert!(
                    matches!(outcome, Err(EngineError::Api(ref rejection)) if rejection.code == 400),
                    "the 400 escalated: {outcome:?}"
                );
            })
            .await;
    }

    /// A 404 keeps its meaning through the retry wrapper — the object is
    /// gone, the patch is skipped, and the write is NOT retried (404 is not
    /// in kopf's retryable set).
    #[tokio::test(flavor = "current_thread")]
    async fn a_missing_object_still_skips_the_patch_without_retrying() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim.clone(), 0).expect("clock");
                let scripted = Rc::new(ScriptedResourceApi::default());
                scripted.fail(404);
                let api: Rc<dyn ResourceApi> = scripted.clone();
                let apply = {
                    let clock = clock.clone();
                    tokio::task::spawn_local(async move {
                        let (body, mut patch) = test_patch();
                        patch_and_check(&api, &body, &mut patch, true, &clock).await
                    })
                };
                settle().await;
                let outcome = apply.await.expect("apply task");
                assert!(matches!(outcome, Ok(None)), "the 404 skipped: {outcome:?}");
                // Well past the whole backoff sequence: still one attempt.
                sim.advance_to(100_000_000_000);
                settle().await;
                assert_eq!(scripted.merge_attempts.get(), 1);
            })
            .await;
    }

    /// A returned handler failure is retry state, not a cycle error, so the
    /// engine must still emit a diagnostic for it (kopf logs every handler
    /// failure through the object logger; the oracle's handlers log their
    /// transient failures themselves). The line names
    /// the object and carries the redacted message.
    #[tokio::test(flavor = "current_thread")]
    async fn a_returned_handler_failure_is_logged_with_the_object_identity() {
        use std::sync::{Arc, Mutex};
        use tracing::{
            Event, Metadata, Subscriber,
            field::{Field, Visit},
            span::{Attributes, Id, Record},
        };

        /// A minimal subscriber that records the `message`/`name`/`error`
        /// fields of every WARN event. Implemented inline so the assertion
        /// needs no extra dev-dependency.
        struct CaptureWarnings(Arc<Mutex<Vec<(String, String, String)>>>);
        impl Subscriber for CaptureWarnings {
            fn enabled(&self, metadata: &Metadata<'_>) -> bool {
                *metadata.level() <= tracing::Level::WARN
            }
            fn new_span(&self, _: &Attributes<'_>) -> Id {
                Id::from_u64(1)
            }
            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}
            fn event(&self, event: &Event<'_>) {
                struct Fields {
                    message: Option<String>,
                    name: Option<String>,
                    error: Option<String>,
                }
                impl Fields {
                    fn set(&mut self, field: &Field, value: String) {
                        match field.name() {
                            "message" => self.message = Some(value),
                            "name" => self.name = Some(value),
                            "error" => self.error = Some(value),
                            _ => {}
                        }
                    }
                }
                impl Visit for Fields {
                    fn record_str(&mut self, field: &Field, value: &str) {
                        self.set(field, value.to_owned());
                    }
                    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                        // `%field` records through `record_debug`; the
                        // `DisplayValue` wrapper's `Debug` is its `Display`.
                        self.set(field, format!("{value:?}"));
                    }
                }
                let mut fields = Fields {
                    message: None,
                    name: None,
                    error: None,
                };
                event.record(&mut fields);
                if fields.message.as_deref() == Some("handler failed") {
                    self.0.lock().unwrap().push((
                        fields.message.unwrap_or_default(),
                        fields.name.unwrap_or_default(),
                        fields.error.unwrap_or_default(),
                    ));
                }
            }
            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}
        }

        tokio::task::LocalSet::new()
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim, 0).expect("clock");
                let capture = Arc::new(Mutex::new(Vec::new()));
                let handler = crate::operator::engine::handler::handler_fn(|_| {
                    Box::pin(async {
                        Err(crate::operator::engine::error::HandlerError::temporary(
                            "Transient error creating AIPerfJob ns/b: secret=abc",
                            Duration::from_secs(5),
                        ))
                    })
                });
                let args = HandlerArgs {
                    kind: HandlerKind::Cause(Reason::Update),
                    body: Rc::new(json!({"metadata": {"name": "b", "namespace": "ns"}})),
                    patch: Rc::new(RefCell::new(Patch::new())),
                    old: Rc::new(None),
                    new: Rc::new(None),
                    diff: Rc::new(Vec::new()),
                    initial: false,
                    deleted: false,
                    event_type: None,
                    retry: 0,
                    started_utc_ns: 0,
                    runtime: Duration::ZERO,
                    events: EventSink::detached(),
                    clock: clock.clone(),
                };
                let state = progress::HandlerState::from_scratch(0, Some("update"));
                // `set_default` scopes the thread-local dispatcher across the
                // await; the local task runs on this same thread.
                let _guard =
                    tracing::subscriber::set_default(CaptureWarnings(Arc::clone(&capture)));
                tracing::callsite::rebuild_interest_cache();
                let outcome = execute_handler_once(
                    handler.as_ref(),
                    "on_create",
                    args,
                    &state,
                    None,
                    None,
                    None,
                    crate::operator::engine::registry::ErrorsMode::Temporary,
                    &clock,
                )
                .await
                .expect("dispatch");
                assert!(
                    outcome.exception.is_some(),
                    "the failure is retry state: {outcome:?}"
                );
                let warnings = capture.lock().unwrap().clone();
                assert_eq!(warnings.len(), 1, "one diagnostic: {warnings:?}");
                let (message, name, error) = &warnings[0];
                assert_eq!(message, "handler failed");
                assert_eq!(name, "b", "the object identity rides the event fields");
                assert!(
                    error.contains("Transient error creating AIPerfJob ns/b"),
                    "the failure text survives: {error}"
                );
                assert!(
                    !error.contains("abc") && error.contains("<redacted>"),
                    "the credential is redacted: {error}"
                );
            })
            .await;
    }

    /// kopf's `ErrorsMode.IGNORED` suppresses retries, progress failures, and
    /// Kubernetes events, but still logs the handler exception at ERROR.
    #[test]
    fn an_ignored_watching_handler_failure_is_logged_at_error() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::an_ignored_watching_handler_failure_is_logged_at_error"
            ),
            &[],
        ) {
            return;
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        let local = tokio::task::LocalSet::new();
        let ((), logs) = aiperf_test_support::tracing_capture::capture_logs_at_level(
            tracing::Level::ERROR,
            || {
                runtime.block_on(local.run_until(async {
                    let clock =
                        EngineClock::simulated(Rc::new(aiperf_core::clock::SimClock::new()), 0)
                            .expect("clock");
                    let handler = crate::operator::engine::handler::handler_fn(|_| {
                        Box::pin(async {
                            Err(crate::operator::engine::error::HandlerError::unexpected(
                                "watching boom",
                            ))
                        })
                    });
                    let args = HandlerArgs {
                        kind: HandlerKind::Event,
                        body: Rc::new(json!({"metadata": {"name": "b", "namespace": "ns"}})),
                        patch: Rc::new(RefCell::new(Patch::new())),
                        old: Rc::new(None),
                        new: Rc::new(None),
                        diff: Rc::new(Vec::new()),
                        initial: false,
                        deleted: false,
                        event_type: Some(Rc::from("MODIFIED")),
                        retry: 0,
                        started_utc_ns: 0,
                        runtime: Duration::ZERO,
                        events: EventSink::detached(),
                        clock: clock.clone(),
                    };
                    let state = progress::HandlerState::from_scratch(0, None);
                    let outcome = execute_handler_once(
                        handler.as_ref(),
                        "on_event",
                        args,
                        &state,
                        None,
                        None,
                        None,
                        crate::operator::engine::registry::ErrorsMode::Ignored,
                        &clock,
                    )
                    .await
                    .expect("dispatch");
                    assert!(outcome.final_);
                    assert!(
                        outcome.exception.is_none(),
                        "ignored failures do not become progress failures: {outcome:?}"
                    );
                }));
            },
        );
        assert_eq!(
            logs.lines()
                .filter(|line| line.contains("handler failed"))
                .count(),
            1,
            "one ERROR diagnostic: {logs}"
        );
        assert!(
            logs.contains("watching boom"),
            "the ignored failure text survives: {logs}"
        );
    }
}
