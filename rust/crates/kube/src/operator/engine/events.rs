// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kubernetes Event emission, kopf-compatible.
//!
//! Ports `kopf._core.engines.posting` + `_cogs.clients.events`: handlers
//! call [`EventSink::post`] (the `kopf.info`/`kopf.warn` equivalent) or
//! [`EventSink::event`] (the raw `kopf.event` entrypoint); events are queued
//! and posted by background workers. A router drains the shared queue into
//! per-object sub-queues, one worker each, so one object's retrying event
//! never delays another object's (`posting.poster`). A worker posts each
//! event through the shared request budget in [`crate::operator::engine::retry`]:
//! the body, timestamps included, is built once. Explicit retryable API rejections
//! (403 Forbidden, 429 Too Many Requests, 5xx) use
//! `settings.networking.error_backoffs` (1, 1, 2, 3, 5, 8, 13, 21 seconds;
//! nine attempts). Unlike kopf, an ambiguous transport or response-decode failure
//! drops the queued request without replay: the generated-name Event may already
//! exist, including after an unreadable successful response. Events remain
//! best-effort and never fail a handling cycle.
//!
//! The posted body is kopf's exact core/v1 `Event` shape (`action: "Action?"`,
//! `reportingComponent: "kopf"`, `generateName: "kopf-event-"`, first/last/
//! eventTime, `source.component`). The chart's RBAC grants only the core/v1
//! `events` resource, so this deliberately does NOT use
//! `kube::runtime::events::Recorder`, which posts `events.k8s.io/v1` — a
//! different API the operator has no permission for.
//!
//! Additional resource-only differences from kopf: a worker exits as
//! soon as its sub-queue drains rather than after `posting.idle_timeout`
//! (1 s) of dormancy, and a 429's `Retry-After` is not honored — the kube
//! client's error path drops both the response headers and the Status
//! details, so the standard backoff applies (kopf's default honors the
//! server-requested delay only when it exceeds the configured backoff;
//! see [`crate::operator::engine::retry`]).
//!
//! Two native bounds kopf does not have (its event queue and sub-queues
//! are unbounded): the shared queue and every per-object sub-queue cap at
//! `EVENT_QUEUE_CAPACITY`/`EVENT_SUB_QUEUE_CAPACITY`. On overflow the
//! OLDEST queued event drops with a warning — kopf's own loss mode under
//! POST failure (its retry loop drops the still-unposted head event after
//! the ninth attempt, and shutdown drops the queues whole). Events are
//! diagnostics: they never gate or delay a handling cycle, so the bounds
//! cannot change observable reconcile behaviour; without them a burst of
//! handler events outliving a full retry backoff (~54 s per event) would
//! accumulate cloned payloads without limit until the operator OOMs.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;

use serde_json::{Value, json};
use tracing::warn;

use crate::operator::engine::clock::EngineClock;
use crate::operator::engine::error::EngineError;
use crate::operator::engine::timefmt;

/// kopf's `MAX_MESSAGE_LENGTH` for events.
const MAX_MESSAGE_LENGTH: usize = 1024;
/// kopf's `CUT_MESSAGE_INFIX`.
const CUT_MESSAGE_INFIX: &str = "...";
/// The shared posting queue's capacity — a native bound (kopf's
/// `event_queue` is unbounded; see the module docs). Generous against a
/// single chatty cycle — kopf posts one event per log record at the
/// posting level — while capping what a stalled poster can retain: entries
/// carry only the kopf object reference, never the object body.
const EVENT_QUEUE_CAPACITY: usize = 4096;
/// One object's posting sub-queue capacity — a native bound, same
/// rationale. Far past what an object's cycles emit during one event's
/// full retry backoff (1+1+2+3+5+8+13+21 s; the worker holds the queue
/// for that long per failed event).
const EVENT_SUB_QUEUE_CAPACITY: usize = 256;
/// The event severity (`kopf.info`/`kopf.warn`/`kopf.exception`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum EventType {
    /// `Normal` events (`kopf.info`).
    Normal,
    /// `Warning` events (`kopf.warn`).
    Warning,
    /// `Error` events (`kopf.exception`; unused by AIPerf's helpers).
    Error,
}

impl EventType {
    fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "Normal",
            Self::Warning => "Warning",
            Self::Error => "Error",
        }
    }
}

/// The posting-level gate (`settings.posting.level`; AIPerf sets INFO).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PostingSettings {
    /// `posting.enabled` (default true). kopf quirk, ported faithfully:
    /// `kopf.warn` ignores this flag; `info`/`event`/`exception` honor it.
    pub enabled: bool,
    /// Post `Normal` events (`level <= INFO`).
    pub post_normal: bool,
    /// Post `Warning` events (`level <= WARNING`).
    pub post_warning: bool,
    /// Post `Error` events (`level <= ERROR`).
    pub post_error: bool,
    /// `generateName` prefix (`posting.event_name_prefix`).
    pub name_prefix: String,
    /// `reportingComponent`/`source.component` (`posting.reporting_component`).
    pub reporting_component: String,
    /// `reportingInstance` (`posting.reporting_instance`).
    pub reporting_instance: String,
    /// Namespace for cluster-scoped objects' events (kopf: the operator's
    /// own namespace, else `default`).
    pub default_namespace: String,
}

impl Default for PostingSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            post_normal: true,
            post_warning: true,
            post_error: true,
            name_prefix: "kopf-event-".to_owned(),
            reporting_component: "kopf".to_owned(),
            reporting_instance: "dev".to_owned(),
            default_namespace: "default".to_owned(),
        }
    }
}

/// One queued event (the `K8sEvent` kopf routes). Like kopf's
/// `K8sEvent.ref`, only the kopf object reference is retained — built once
/// at enqueue — so a backed-up queue holds a few small strings per event
/// rather than a clone of the whole object body.
#[derive(Clone, Debug)]
struct PostedEvent {
    reference: Value,
    event_type: EventType,
    reason: String,
    message: String,
}

impl PostedEvent {
    fn reference_body(&self) -> Value {
        json!({"apiVersion": self.reference.get("apiVersion"), "kind": self.reference.get("kind"),
            "metadata": {"name": self.reference.get("name"), "namespace": self.reference.get("namespace"),
                "uid": self.reference.get("uid")}})
    }
}

/// kopf's `_event_key`: the uid when the reference has
/// one (unique in time and space), else the identity fields. Routes one
/// object's events to one sub-queue and worker.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum EventKey {
    /// `ref['uid']`.
    Uid(String),
    /// `(apiVersion, kind, namespace, name)` for objects without a uid.
    Identity {
        /// `ref['apiVersion']`.
        api_version: Option<String>,
        /// `ref['kind']`.
        kind: Option<String>,
        /// `ref['namespace']`.
        namespace: Option<String>,
        /// `ref['name']`.
        name: Option<String>,
    },
}

/// Build the routing key from the event's stored kopf reference (the
/// `build_object_reference` output, empty fields already dropped).
fn event_key(reference: &Value) -> EventKey {
    let field = |key: &str| {
        reference
            .get(key)
            .and_then(Value::as_str)
            .map(str::to_owned)
    };
    if let Some(uid) = field("uid") {
        return EventKey::Uid(uid);
    }
    EventKey::Identity {
        api_version: field("apiVersion"),
        kind: field("kind"),
        namespace: field("namespace"),
        name: field("name"),
    }
}

/// One object's posting sub-queue.
type EventSubQueue = Rc<RefCell<VecDeque<PostedEvent>>>;
/// The router's live sub-queues, one per object key.
type SubQueues = Rc<RefCell<HashMap<EventKey, EventSubQueue>>>;

/// The event-POST transport.
pub trait EventApi {
    /// POST the event body to `/api/v1/namespaces/{namespace}/events`.
    fn post_event<'a>(
        &'a self,
        namespace: &'a str,
        body: &'a Value,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<(), EngineError>> + 'a>>;
}

/// The handler-facing event sink (`kopf.info`/`kopf.warn` equivalents).
///
/// Cheap to clone; events are drained by the poster task in per-object
/// order. A detached sink (tests without an apiserver) records nothing.
#[derive(Clone)]
pub struct EventSink {
    inner: Rc<EventSinkInner>,
}

struct EventSinkInner {
    queue: RefCell<VecDeque<PostedEvent>>,
    notify: tokio::sync::Notify,
    settings: PostingSettings,
    detached: bool,
}

impl EventSink {
    /// A sink with no poster behind it (unit tests, detached handlers).
    #[must_use]
    pub fn detached() -> Self {
        Self {
            inner: Rc::new(EventSinkInner {
                queue: RefCell::new(VecDeque::new()),
                notify: tokio::sync::Notify::new(),
                settings: PostingSettings::default(),
                detached: true,
            }),
        }
    }

    /// A posting sink with its drain half (`spawn_poster` is the production
    /// caller; engine unit tests drive the sink without a poster).
    pub(crate) fn new(settings: PostingSettings) -> (Self, EventDrain) {
        let inner = Rc::new(EventSinkInner {
            queue: RefCell::new(VecDeque::new()),
            notify: tokio::sync::Notify::new(),
            settings,
            detached: false,
        });
        (
            Self {
                inner: inner.clone(),
            },
            EventDrain { inner },
        )
    }

    /// Buffer a reconcile cycle's diagnostics until its writes are durable.
    pub(crate) fn transaction(&self) -> Self {
        Self::new(self.inner.settings.clone()).0
    }

    /// Publish a committed batch, deduplicating only after persistence succeeds.
    /// This is process-local best effort, not exactly-once Event delivery.
    pub(crate) fn commit_to(&self, sink: &Self, seen: &mut std::collections::HashSet<String>) {
        for event in self.inner.queue.borrow_mut().drain(..) {
            let key = format!(
                "{:?}:{:?}:{}:{}",
                event.reference, event.event_type, event.reason, event.message
            );
            if seen.insert(key) {
                sink.enqueue(
                    &event.reference_body(),
                    event.event_type,
                    &event.reason,
                    &event.message,
                );
            }
        }
    }

    /// Post an event for the object (`kopf.info`/`kopf.warn`).
    ///
    /// Best-effort and never fails: the object reference drops empty fields,
    /// the message truncates at 1024 chars, and events about `v1` Event
    /// objects themselves are dropped (kopf's explosion guard).
    pub fn post(&self, body: &Value, event_type: EventType, reason: &str, message: &str) {
        let settings = &self.inner.settings;
        let allowed = match event_type {
            EventType::Normal => settings.enabled && settings.post_normal,
            // kopf's `warn` checks only the level, not `enabled`.
            EventType::Warning => settings.post_warning,
            EventType::Error => settings.enabled && settings.post_error,
        };
        if allowed {
            self.enqueue(body, event_type, reason, message);
        }
    }

    /// Queued, not-yet-routed events — the test assertion seam for code
    /// paths (like the timer daemon's panic guard) that must prove an event
    /// was posted without standing up a poster.
    #[cfg(test)]
    pub(crate) fn queued_len(&self) -> usize {
        self.inner.queue.borrow().len()
    }

    /// Post an event through the raw `kopf.event` entrypoint,
    /// which the oracle's `SweepRejected` and
    /// `ShutdownSignalFailed` sites call directly. The gate is
    /// `settings.posting.enabled` ONLY — the posting level is never
    /// consulted, for any event type.
    pub fn event(&self, body: &Value, event_type: EventType, reason: &str, message: &str) {
        if self.inner.settings.enabled {
            self.enqueue(body, event_type, reason, message);
        }
    }

    /// Queue one admitted event (the shared body of kopf's `enqueue`).
    fn enqueue(&self, body: &Value, event_type: EventType, reason: &str, message: &str) {
        if self.inner.detached {
            return;
        }
        if body.get("apiVersion").and_then(Value::as_str) == Some("v1")
            && body.get("kind").and_then(Value::as_str) == Some("Event")
        {
            return;
        }
        let mut queue = self.inner.queue.borrow_mut();
        if queue.len() >= EVENT_QUEUE_CAPACITY {
            // The bound is a native addition (kopf's queue is unbounded);
            // the overflow policy is kopf's own loss mode — drop the
            // oldest still-unposted event, with a warning (its retry loop
            // drops the head event the same way, silently dropping is not
            // an option). Events are diagnostics: the drop never gates or
            // delays a handling cycle.
            if let Some(dropped) = queue.pop_front() {
                warn!(
                    reason = %dropped.reason,
                    "event posting queue is full; dropping the oldest queued event"
                );
            }
        }
        queue.push_back(PostedEvent {
            reference: object_reference(body),
            event_type,
            reason: reason.to_owned(),
            message: truncate_message(message),
        });
        drop(queue);
        self.inner.notify.notify_one();
    }
}

/// kopf's message truncation: past 1024 chars, keep the first 511 and the
/// last 510 joined by `...` (counted in codepoints, as Python does).
#[must_use]
pub fn truncate_message(message: &str) -> String {
    let length = message.chars().count();
    if length <= MAX_MESSAGE_LENGTH {
        return message.to_owned();
    }
    let prefix_len = MAX_MESSAGE_LENGTH / 2 - CUT_MESSAGE_INFIX.len() / 2;
    let suffix_len =
        MAX_MESSAGE_LENGTH / 2 - (CUT_MESSAGE_INFIX.len() - CUT_MESSAGE_INFIX.len() / 2);
    let prefix: String = message.chars().take(prefix_len).collect();
    let suffix: String = {
        let skip = length.saturating_sub(suffix_len);
        message.chars().skip(skip).collect()
    };
    format!("{prefix}{CUT_MESSAGE_INFIX}{suffix}")
}

/// The exact event body kopf posts (`_cogs.clients.events.post_event`).
/// `reference` is the stored kopf object reference (the
/// [`object_reference`] output), as kopf's `post_event(ref=...)` takes it.
#[must_use]
pub fn build_event_body(
    reference: &Value,
    event_type: EventType,
    reason: &str,
    message: &str,
    settings: &PostingSettings,
    now_utc_ns: i64,
) -> (String, Value) {
    let namespace = reference
        .get("namespace")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| settings.default_namespace.clone());
    let now = timefmt::format_iso8601_auto(now_utc_ns);
    let mut full_reference = reference.clone();
    full_reference["namespace"] = json!(namespace);
    let body = json!({
        "metadata": {
            "namespace": namespace,
            "generateName": settings.name_prefix,
        },
        "action": "Action?",
        "type": event_type.as_str(),
        "reason": reason,
        "message": message,
        "reportingComponent": settings.reporting_component,
        "reportingInstance": settings.reporting_instance,
        "source": {"component": settings.reporting_component},
        "involvedObject": full_reference,
        "firstTimestamp": now,
        "lastTimestamp": now,
        "eventTime": now,
    });
    (namespace, body)
}

/// kopf's `build_object_reference`: apiVersion/kind/name/uid/namespace,
/// empty fields dropped.
#[must_use]
pub fn object_reference(body: &Value) -> Value {
    let metadata = body.get("metadata").cloned().unwrap_or(Value::Null);
    let mut reference = serde_json::Map::new();
    for (key, value) in [
        ("apiVersion", body.get("apiVersion").cloned()),
        ("kind", body.get("kind").cloned()),
        ("name", metadata.get("name").cloned()),
        ("uid", metadata.get("uid").cloned()),
        ("namespace", metadata.get("namespace").cloned()),
    ] {
        if let Some(value) = value
            && !(value.is_null() || value.as_str().is_some_and(str::is_empty))
        {
            reference.insert(key.to_owned(), value);
        }
    }
    Value::Object(reference)
}

/// The poster's drain half; driven by [`spawn_poster`].
pub struct EventDrain {
    inner: Rc<EventSinkInner>,
}

/// The posting handle the engine keeps: the sink plus the background task.
pub struct EventPoster {
    sink: EventSink,
    task: RefCell<Option<tokio::task::JoinHandle<()>>>,
    failure: tokio::sync::watch::Receiver<Option<String>>,
}

impl EventPoster {
    /// The handler-facing sink.
    #[must_use]
    pub fn sink(&self) -> EventSink {
        self.sink.clone()
    }

    /// Wait for a terminal credential refusal from a posting worker.
    pub(crate) async fn failed(&self) -> EngineError {
        let mut failure = self.failure.clone();
        loop {
            if let Some(detail) = failure.borrow().clone() {
                return EngineError::CredentialProvider(detail);
            }
            if failure.changed().await.is_err() {
                std::future::pending::<()>().await;
            }
        }
    }

    /// Stop the poster; queued events are dropped (kopf drops the queue on
    /// operator shutdown too).
    pub async fn stop(&self) {
        let task = self.task.borrow_mut().take();
        if let Some(task) = task {
            task.abort();
            let _ = task.await;
        }
    }
}

/// Post one event with the shared backoff budget for explicit API rejections.
/// Transport/response failures cannot establish that a generated-name create
/// failed before commit, so they drop immediately rather than duplicate it.
/// A terminal credential-provider refusal stops posting and fails the engine.
async fn post_with_backoffs(
    api: &Rc<dyn EventApi>,
    settings: &PostingSettings,
    clock: &EngineClock,
    event: &PostedEvent,
) -> Result<(), EngineError> {
    let (namespace, body) = build_event_body(
        &event.reference,
        event.event_type,
        &event.reason,
        &event.message,
        settings,
        clock.now_utc_ns(),
    );
    let what = format!("POST {namespace}/events (reason: {})", event.reason);
    if let Err(error) = crate::operator::engine::retry::with_backoffs_if(
        clock,
        &what,
        || api.post_event(&namespace, &body),
        |error| matches!(error, EngineError::Api(_)),
    )
    .await
    {
        if matches!(error, EngineError::CredentialProvider(_)) {
            return Err(error);
        }
        warn!(%error, reason = %event.reason, "failed to post an event; dropping it");
    }
    Ok(())
}

/// Remove a worker's sub-queue when the worker exits for ANY reason —
/// drained, aborted with the router, or panicked — so the router can only
/// ever route to a live worker (kopf's `finally: del subqueues[key]`).
struct SubQueueGuard {
    subqueues: SubQueues,
    key: EventKey,
}

impl Drop for SubQueueGuard {
    fn drop(&mut self) {
        self.subqueues.borrow_mut().remove(&self.key);
    }
}

/// One object's posting worker (`posting._poster_worker`): drains its
/// sub-queue in order, then exits; the router re-creates queue and worker
/// on the object's next event.
async fn post_worker(
    queue: EventSubQueue,
    guard: SubQueueGuard,
    api: Rc<dyn EventApi>,
    settings: PostingSettings,
    clock: EngineClock,
    failure: tokio::sync::watch::Sender<Option<String>>,
) {
    loop {
        let event = queue.borrow_mut().pop_front();
        // No await between an empty pop and the guard's removal: on a single
        // thread the router can only route to a live worker or spawn a new
        // one, never strand an event on a dead queue (kopf's "no async/await
        // between this break and the finally-block" invariant).
        let Some(event) = event else { break };
        if let Err(EngineError::CredentialProvider(detail)) =
            post_with_backoffs(&api, &settings, &clock, &event).await
        {
            let _ = failure.send_if_modified(|first| {
                if first.is_some() {
                    false
                } else {
                    *first = Some(detail);
                    true
                }
            });
            break;
        }
    }
    drop(guard);
}

/// Spawn the background poster on the current `LocalSet` (`posting.poster`).
///
/// The router drains the shared queue into per-object sub-queues, one worker
/// task each: one object's events post in order, and its retries never block
/// another object's events. Dropping the router's `JoinSet` on `stop` aborts
/// the live workers (kopf's poster finally terminates its per-object
/// workers).
#[must_use]
pub fn spawn_poster(
    api: Rc<dyn EventApi>,
    settings: PostingSettings,
    clock: EngineClock,
) -> EventPoster {
    let (sink, drain) = EventSink::new(settings);
    let inner = drain.inner;
    let (failure, failed) = tokio::sync::watch::channel(None);
    let task = tokio::task::spawn_local(async move {
        let mut terminal = failure.subscribe();
        let subqueues: SubQueues = Rc::new(RefCell::new(HashMap::new()));
        let mut workers = tokio::task::JoinSet::new();
        loop {
            if terminal.borrow().is_some() {
                return;
            }
            let next = inner.queue.borrow_mut().pop_front();
            let Some(event) = next else {
                tokio::select! {
                    () = inner.notify.notified() => {}
                    _ = terminal.changed() => return,
                }
                continue;
            };
            // Reap finished workers so the set stays bounded by live objects.
            while workers.try_join_next().is_some() {}
            let key = event_key(&event.reference);
            let existing = subqueues.borrow().get(&key).cloned();
            let queue = match existing {
                Some(queue) => queue,
                None => {
                    let queue: EventSubQueue = Rc::new(RefCell::new(VecDeque::new()));
                    subqueues
                        .borrow_mut()
                        .insert(key.clone(), Rc::clone(&queue));
                    workers.spawn_local(post_worker(
                        Rc::clone(&queue),
                        SubQueueGuard {
                            subqueues: Rc::clone(&subqueues),
                            key,
                        },
                        Rc::clone(&api),
                        inner.settings.clone(),
                        clock.clone(),
                        failure.clone(),
                    ));
                    queue
                }
            };
            let mut queue = queue.borrow_mut();
            if queue.len() >= EVENT_SUB_QUEUE_CAPACITY {
                // The per-object half of the native bound: one object's
                // retrying event holds its worker for the whole backoff
                // sequence while its handlers keep emitting, so the
                // backlog must cap somewhere. Same loss mode as the shared
                // queue: drop the oldest, with a warning.
                if let Some(dropped) = queue.pop_front() {
                    warn!(
                        reason = %dropped.reason,
                        "per-object event queue is full; dropping the oldest queued event"
                    );
                }
            }
            queue.push_back(event);
        }
    });
    EventPoster {
        sink,
        task: RefCell::new(Some(task)),
        failure: failed,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::operator::engine::error::ApiRejection;

    /// A scripted apiserver rejection class, by HTTP status.
    #[derive(Clone, Copy)]
    enum FailKind {
        Forbidden,
        TooManyRequests,
        NotFound,
    }

    impl FailKind {
        fn error(self) -> EngineError {
            let (code, reason) = match self {
                Self::Forbidden => (403, "Forbidden"),
                Self::TooManyRequests => (429, "TooManyRequests"),
                Self::NotFound => (404, "NotFound"),
            };
            EngineError::Api(ApiRejection {
                code,
                reason: reason.to_owned(),
            })
        }
    }

    /// The event transport under test: records every attempt, fails the
    /// scripted reasons (`None` remaining = fail forever), posts the rest.
    #[derive(Default)]
    struct ScriptedApi {
        attempts: RefCell<Vec<String>>,
        posted: RefCell<Vec<String>>,
        failures: RefCell<HashMap<String, (FailKind, Option<usize>)>>,
    }

    impl ScriptedApi {
        fn fail(self: &Rc<Self>, reason: &str, kind: FailKind, times: Option<usize>) {
            self.failures
                .borrow_mut()
                .insert(reason.to_owned(), (kind, times));
        }
    }

    impl EventApi for ScriptedApi {
        fn post_event<'a>(
            &'a self,
            _namespace: &'a str,
            body: &'a Value,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<(), EngineError>> + 'a>> {
            Box::pin(async move {
                let reason = body["reason"].as_str().expect("reason").to_owned();
                self.attempts.borrow_mut().push(reason.clone());
                let failure = {
                    let mut failures = self.failures.borrow_mut();
                    match failures.get_mut(&reason) {
                        Some((kind, None)) => Some(kind.error()),
                        Some((kind, Some(remaining))) if *remaining > 0 => {
                            *remaining -= 1;
                            Some(kind.error())
                        }
                        _ => None,
                    }
                };
                match failure {
                    Some(error) => Err(error),
                    None => {
                        self.posted.borrow_mut().push(reason);
                        Ok(())
                    }
                }
            })
        }
    }

    /// Let the router and worker tasks observe progress.
    async fn settle() {
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
    }

    /// kopf retries a retryable failure through `posting.default_backoffs`
    /// and the event lands once the apiserver recovers:
    /// 403 Forbidden is retried.
    #[tokio::test(flavor = "current_thread")]
    async fn retryable_failures_are_retried_through_kopfs_backoffs_until_the_event_posts() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim.clone(), 0).expect("clock");
                let api = Rc::new(ScriptedApi::default());
                api.fail("Created", FailKind::Forbidden, Some(2));
                let poster = spawn_poster(api.clone(), PostingSettings::default(), clock);
                let object = json!({"metadata": {"name": "b", "namespace": "n"}});
                poster
                    .sink()
                    .post(&object, EventType::Normal, "Created", "message");
                settle().await;
                assert_eq!(*api.attempts.borrow(), ["Created"]);
                assert!(api.posted.borrow().is_empty());
                // The first backoff is 1 s: nothing before it elapses.
                sim.advance_to(999_999_999);
                settle().await;
                assert_eq!(
                    api.attempts.borrow().len(),
                    1,
                    "no retry before the first backoff elapses"
                );
                // Attempt 2 at t=1s (fails, 1 s backoff), attempt 3 at t=2s
                // lands the event.
                sim.advance_to(1_000_000_000);
                settle().await;
                assert_eq!(api.attempts.borrow().len(), 2);
                assert!(api.posted.borrow().is_empty());
                sim.advance_to(2_000_000_000);
                settle().await;
                assert_eq!(api.attempts.borrow().len(), 3);
                assert_eq!(*api.posted.borrow(), ["Created"]);
                poster.stop().await;
            })
            .await;
    }

    /// A permanent rejection (404) is NOT retried — kopf retries only
    /// connection errors, timeouts, 403, 429, and 5xx —
    /// and the dropped event never holds up the next one.
    #[tokio::test(flavor = "current_thread")]
    async fn a_permanent_rejection_drops_after_one_attempt_without_blocking_the_queue() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim.clone(), 0).expect("clock");
                let api = Rc::new(ScriptedApi::default());
                api.fail("First", FailKind::NotFound, None);
                let poster = spawn_poster(api.clone(), PostingSettings::default(), clock);
                let object = json!({"metadata": {"name": "b", "namespace": "n"}});
                for reason in ["First", "Second"] {
                    poster
                        .sink()
                        .post(&object, EventType::Normal, reason, "message");
                }
                settle().await;
                assert_eq!(*api.attempts.borrow(), ["First", "Second"]);
                assert_eq!(*api.posted.borrow(), ["Second"]);
                // Well past the whole backoff sequence: still one attempt.
                sim.advance_to(100_000_000_000);
                settle().await;
                assert_eq!(*api.attempts.borrow(), ["First", "Second"]);
                poster.stop().await;
            })
            .await;
    }

    /// A retryable failure that never clears drops after the ninth attempt
    /// (1 initial + 8 backoffs: 1, 1, 2, 3, 5, 8, 13, 21), and the drop does
    /// not wedge the poster for later events.
    #[tokio::test(flavor = "current_thread")]
    async fn a_retryable_failure_drops_after_nine_attempts() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim.clone(), 0).expect("clock");
                let api = Rc::new(ScriptedApi::default());
                api.fail("Stuck", FailKind::TooManyRequests, None);
                let poster = spawn_poster(api.clone(), PostingSettings::default(), clock);
                let object = json!({"metadata": {"name": "b", "namespace": "n"}});
                poster
                    .sink()
                    .post(&object, EventType::Normal, "Stuck", "message");
                settle().await;
                assert_eq!(api.attempts.borrow().len(), 1);
                // Attempts land at the cumulative backoff instants.
                for (elapsed_s, expected) in [
                    (1, 2),
                    (2, 3),
                    (4, 4),
                    (7, 5),
                    (12, 6),
                    (20, 7),
                    (33, 8),
                    (54, 9),
                ] {
                    sim.advance_to(elapsed_s * 1_000_000_000);
                    settle().await;
                    assert_eq!(
                        api.attempts.borrow().len(),
                        expected,
                        "attempt count at t={elapsed_s}s"
                    );
                }
                // Exhausted: no tenth attempt, however much time passes.
                sim.advance_to(1_000_000_000_000);
                settle().await;
                assert_eq!(api.attempts.borrow().len(), 9);
                assert!(api.posted.borrow().is_empty());
                // The poster still serves later events.
                poster
                    .sink()
                    .post(&object, EventType::Normal, "Later", "message");
                settle().await;
                assert_eq!(*api.posted.borrow(), ["Later"]);
                poster.stop().await;
            })
            .await;
    }

    /// kopf routes events to per-object workers (`posting.poster`): one
    /// object's retrying event never delays another object's events.
    #[tokio::test(flavor = "current_thread")]
    async fn one_objects_retrying_event_does_not_block_another_objects_events() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim.clone(), 0).expect("clock");
                let api = Rc::new(ScriptedApi::default());
                api.fail("Stuck", FailKind::TooManyRequests, None);
                let poster = spawn_poster(api.clone(), PostingSettings::default(), clock);
                let stuck_object = json!({"metadata": {"name": "a", "namespace": "n"}});
                let other_object = json!({"metadata": {"name": "b", "namespace": "n"}});
                poster
                    .sink()
                    .post(&stuck_object, EventType::Normal, "Stuck", "message");
                poster
                    .sink()
                    .post(&other_object, EventType::Normal, "Created", "message");
                // No clock advance at all: the other object's event lands
                // while the first object's sits in its backoff sleep.
                settle().await;
                assert_eq!(*api.posted.borrow(), ["Created"]);
                assert_eq!(api.attempts.borrow().len(), 2);
                // The retrying object still runs its full backoff sequence:
                // step through the cumulative backoff instants (each retry
                // re-sleeps from the wake instant, so one big jump would
                // land mid-sequence).
                for elapsed_s in [1, 2, 4, 7, 12, 20, 33, 54] {
                    sim.advance_to(elapsed_s * 1_000_000_000);
                    settle().await;
                }
                let stuck_attempts = api
                    .attempts
                    .borrow()
                    .iter()
                    .filter(|reason| reason.as_str() == "Stuck")
                    .count();
                assert_eq!(stuck_attempts, 9);
                assert_eq!(*api.posted.borrow(), ["Created"]);
                poster.stop().await;
            })
            .await;
    }

    /// `kopf.event` gates on `settings.posting.enabled` ONLY;
    /// the level is never consulted. `kopf.warn` is the
    /// mirror image: level only, never `enabled`.
    #[test]
    fn raw_event_entrypoint_follows_kopfs_enabled_only_gate() {
        let object = json!({"metadata": {"name": "b", "namespace": "n"}});
        let disabled = PostingSettings {
            enabled: false,
            ..PostingSettings::default()
        };
        let (sink, _drain) = EventSink::new(disabled);
        sink.event(&object, EventType::Warning, "SweepRejected", "m");
        assert!(
            sink.inner.queue.borrow().is_empty(),
            "kopf.event honors posting.enabled=false"
        );
        sink.post(&object, EventType::Warning, "Warned", "m");
        assert_eq!(
            sink.inner.queue.borrow().len(),
            1,
            "kopf.warn ignores posting.enabled"
        );

        let level_gated = PostingSettings {
            post_normal: false,
            post_warning: false,
            post_error: false,
            ..PostingSettings::default()
        };
        let (sink, _drain) = EventSink::new(level_gated);
        sink.event(&object, EventType::Warning, "SweepRejected", "m");
        sink.event(&object, EventType::Normal, "Raw", "m");
        assert_eq!(
            sink.inner.queue.borrow().len(),
            2,
            "kopf.event never consults posting.level"
        );
        sink.post(&object, EventType::Warning, "Warned", "m");
        sink.post(&object, EventType::Normal, "Informed", "m");
        assert_eq!(
            sink.inner.queue.borrow().len(),
            2,
            "kopf.warn/kopf.info honor posting.level"
        );
    }

    #[test]
    fn transition_events_are_deduped_only_when_the_batch_commits() {
        let (sink, _) = EventSink::new(PostingSettings::default());
        let batch = sink.transaction();
        let body = json!({"metadata": {"uid": "uid-1", "name": "b", "namespace": "ns"}});
        let mut seen = std::collections::HashSet::new();
        batch.post(&body, EventType::Normal, "Created", "created");
        assert_eq!(sink.queued_len(), 0);
        assert!(
            seen.is_empty(),
            "a failed write must not consume dedupe identity"
        );
        batch.commit_to(&sink, &mut seen);
        assert_eq!(sink.queued_len(), 1);
        let retry = sink.transaction();
        retry.post(&body, EventType::Normal, "Created", "created");
        retry.commit_to(&sink, &mut seen);
        assert_eq!(sink.queued_len(), 1);
        let mut replacement = body;
        replacement["metadata"]["uid"] = json!("uid-2");
        retry.post(&replacement, EventType::Normal, "Created", "created");
        retry.commit_to(&sink, &mut seen);
        assert_eq!(
            sink.queued_len(),
            2,
            "a replacement has an independent transition"
        );
    }

    #[test]
    fn message_truncation_matches_kopf() {
        let short = "short message";
        assert_eq!(truncate_message(short), short);
        let long: String = "x".repeat(2000);
        let truncated = truncate_message(&long);
        assert_eq!(truncated.chars().count(), 1024);
        assert!(truncated.starts_with(&"x".repeat(511)));
        assert!(truncated.ends_with(&"x".repeat(510)));
        assert!(truncated.contains("..."));
    }

    #[test]
    fn event_body_matches_the_kopf_shape() {
        let object = json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfJob",
            "metadata": {"name": "bench", "namespace": "aiperf", "uid": "u1"},
        });
        let settings = PostingSettings::default();
        let (namespace, body) = build_event_body(
            &object_reference(&object),
            EventType::Normal,
            "Created",
            "Created benchmark job bench with 2 workers",
            &settings,
            1_793_018_096_789_012_000,
        );
        assert_eq!(namespace, "aiperf");
        assert_eq!(body["metadata"]["generateName"], json!("kopf-event-"));
        assert_eq!(body["action"], json!("Action?"));
        assert_eq!(body["type"], json!("Normal"));
        assert_eq!(body["reason"], json!("Created"));
        assert_eq!(body["reportingComponent"], json!("kopf"));
        assert_eq!(body["reportingInstance"], json!("dev"));
        assert_eq!(body["source"]["component"], json!("kopf"));
        assert_eq!(
            body["involvedObject"],
            json!({
                "apiVersion": "aiperf.nvidia.com/v1alpha1",
                "kind": "AIPerfJob",
                "name": "bench",
                "uid": "u1",
                "namespace": "aiperf",
            })
        );
        assert_eq!(
            body["firstTimestamp"],
            json!("2026-10-26T12:34:56.789012+00:00")
        );
    }

    #[test]
    fn whole_second_timestamps_omit_fractional_digits_like_python_auto() {
        let object = json!({"apiVersion": "v1", "kind": "Pod", "metadata": {"name": "p"}});
        let (_, body) = build_event_body(
            &object_reference(&object),
            EventType::Normal,
            "Running",
            "m",
            &PostingSettings::default(),
            1_793_018_096_000_000_000,
        );
        // A Pod with no namespace falls back to the configured default
        // namespace; the timestamp uses Python's isoformat("auto"): no
        // fraction when microseconds are zero.
        assert_eq!(body["metadata"]["namespace"], json!("default"));
        assert_eq!(body["eventTime"], json!("2026-10-26T12:34:56+00:00"));
    }

    #[test]
    fn events_about_events_are_dropped() {
        let (sink, _drain) = EventSink::new(PostingSettings::default());
        let event_object = json!({"apiVersion": "v1", "kind": "Event", "metadata": {"name": "e"}});
        sink.post(&event_object, EventType::Normal, "Logging", "m");
        assert!(sink.inner.queue.borrow().is_empty());
        // A normal object is queued.
        sink.post(
            &json!({"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
                    "metadata": {"name": "b", "namespace": "n"}}),
            EventType::Normal,
            "Created",
            "m",
        );
        assert_eq!(sink.inner.queue.borrow().len(), 1);
    }

    /// The shared queue's native bound: past capacity the OLDEST queued
    /// events drop (kopf's own loss mode under POST failure) and the
    /// freshest survive.
    #[test]
    fn a_full_shared_queue_drops_the_oldest_events() {
        let (sink, _drain) = EventSink::new(PostingSettings::default());
        let object = json!({"metadata": {"name": "b", "namespace": "n"}});
        for i in 0..EVENT_QUEUE_CAPACITY + 2 {
            sink.post(&object, EventType::Normal, &format!("R{i}"), "m");
        }
        let queue = sink.inner.queue.borrow();
        assert_eq!(queue.len(), EVENT_QUEUE_CAPACITY);
        assert_eq!(queue.front().expect("front").reason, "R2");
        assert_eq!(
            queue.back().expect("back").reason,
            format!("R{}", EVENT_QUEUE_CAPACITY + 1)
        );
    }

    /// The per-object sub-queue's native bound: while one event spends its
    /// whole retry backoff, the object's newer events fill the sub-queue
    /// to its cap and overflow drops the oldest; once the stuck event
    /// exhausts its ninth attempt, every surviving event posts in order.
    #[tokio::test(flavor = "current_thread")]
    async fn a_full_sub_queue_drops_the_oldest_events_and_preserves_order() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim.clone(), 0).expect("clock");
                let api = Rc::new(ScriptedApi::default());
                api.fail("Stuck", FailKind::TooManyRequests, None);
                let poster = spawn_poster(api.clone(), PostingSettings::default(), clock);
                let object = json!({"metadata": {"name": "b", "namespace": "n"}});
                poster
                    .sink()
                    .post(&object, EventType::Normal, "Stuck", "message");
                settle().await;
                assert_eq!(api.attempts.borrow().len(), 1);
                // Overflow the sub-queue behind the retrying event: one
                // event is held by the worker, so CAPACITY + 9 more posts
                // drop the 9 oldest.
                let overflow = 9;
                for i in 0..EVENT_SUB_QUEUE_CAPACITY + overflow {
                    poster
                        .sink()
                        .post(&object, EventType::Normal, &format!("e{i}"), "message");
                }
                settle().await;
                // Step the stuck event through its nine attempts.
                for elapsed_s in [1, 2, 4, 7, 12, 20, 33, 54] {
                    sim.advance_to(elapsed_s * 1_000_000_000);
                    settle().await;
                }
                let stuck_attempts = api
                    .attempts
                    .borrow()
                    .iter()
                    .filter(|reason| reason.as_str() == "Stuck")
                    .count();
                assert_eq!(stuck_attempts, 9, "the stuck event exhausts its retries");
                // The 9 oldest overflowed events are gone; the rest posted
                // in order.
                let expected: Vec<String> = (overflow..EVENT_SUB_QUEUE_CAPACITY + overflow)
                    .map(|i| format!("e{i}"))
                    .collect();
                assert_eq!(*api.posted.borrow(), expected);
                poster.stop().await;
            })
            .await;
    }
}
