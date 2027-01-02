// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The handler interface and the cause context handed to handlers.
//!
//! A handler is a `Send`-free, single-threaded callable (the engine runs on
//! a `tokio::task::LocalSet`, matching kopf's one-asyncio-loop execution
//! model) receiving an owned-refs snapshot of the cause plus the shared
//! patch cell. Returning `Ok(Some(value))` delivers the result into
//! `status.<handler-id>` (a mapping merges key-by-key), exactly like kopf's
//! `deliver_results`; returning `Err` feeds the retry state machine.

use std::cell::RefCell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::time::Duration;

use serde_json::Value;

use crate::operator::engine::clock::EngineClock;
use crate::operator::engine::error::HandlerError;
use crate::operator::engine::essence::Diff;
use crate::operator::engine::events::EventSink;
use crate::operator::engine::json_paths;
use crate::operator::engine::patch::Patch;

/// The kopf cause reasons that invoke changing handlers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Reason {
    /// First handling of an object with no stored diff-base.
    Create,
    /// An essential diff against the stored diff-base.
    Update,
    /// Deletion in progress with the finalizer still present.
    Delete,
    /// A pre-existing, already-handled object seen on (re-)listing.
    Resume,
    /// The object is gone from the cluster (informational; no handlers).
    Gone,
    /// Deletion in progress but nothing blocks it (informational).
    Free,
    /// An event with no essential change (informational).
    Noop,
}

impl Reason {
    /// kopf's persisted `purpose` spelling for the cause.
    #[must_use]
    pub fn as_purpose(self) -> Option<&'static str> {
        match self {
            Self::Create => Some("create"),
            Self::Update => Some("update"),
            Self::Delete => Some("delete"),
            Self::Resume => Some("resume"),
            Self::Gone | Self::Free | Self::Noop => None,
        }
    }

    /// Whether handlers run for this reason (kopf's `HANDLER_REASONS`).
    #[must_use]
    pub fn invokes_handlers(self) -> bool {
        self.as_purpose().is_some()
    }
}

/// What kind of invocation a handler is running under.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HandlerKind {
    /// A resource-changing cause (create/update/delete/resume).
    Cause(Reason),
    /// A low-level watch event (`kopf.on.event`); errors are ignored and no
    /// state is persisted.
    Event,
    /// A timer tick (`kopf.timer`); retry state is in-memory only.
    Timer,
}

/// The cause snapshot handed to a handler.
///
/// All fields are cheap clones (`Rc`/`Copy`); `patch` is the shared cell the
/// engine applies after the handler returns. `old`/`new`/`diff` are the
/// cause's essences — reduced to the handler's own field for field watchers,
/// as kopf's `adjust_cause` does.
#[derive(Clone)]
pub struct HandlerArgs {
    /// The invocation kind.
    pub kind: HandlerKind,
    /// The current object body (the event's body, as kopf hands it).
    pub body: Rc<Value>,
    /// The accumulated patch for this cycle.
    pub patch: Rc<RefCell<Patch>>,
    /// The stored essence (field-reduced for field handlers), absent when
    /// there is no diff-base (creation).
    pub old: Rc<Option<Value>>,
    /// The current essence (field-reduced for field handlers).
    pub new: Rc<Option<Value>>,
    /// The cause diff (field-reduced for field handlers).
    pub diff: Rc<Diff>,
    /// Whether the object was first seen in an initial listing and has not
    /// been fully handled since (kopf's `initial`).
    pub initial: bool,
    /// Whether the object is being deleted.
    pub deleted: bool,
    /// The raw watch event type (`ADDED`/`MODIFIED`/`DELETED`) for event
    /// handlers; `None` for a listed object (kopf's `type: None`).
    pub event_type: Option<Rc<str>>,
    /// The handler's own retry counter (0 on the first attempt).
    pub retry: u64,
    /// When this handler's current attempt sequence started (UTC ns).
    pub started_utc_ns: i64,
    /// How long the handler has been retrying.
    pub runtime: Duration,
    /// The event-posting sink (`kopf.info`/`kopf.warn` equivalent).
    pub events: EventSink,
    /// The engine clock.
    pub clock: EngineClock,
}

impl HandlerArgs {
    /// `metadata.name` (always present on a served object).
    #[must_use]
    pub fn name(&self) -> &str {
        json_paths::resolve(&self.body, &["metadata".to_owned(), "name".to_owned()])
            .and_then(Value::as_str)
            .unwrap_or("")
    }

    /// `metadata.namespace`, absent for cluster-scoped objects.
    #[must_use]
    pub fn namespace(&self) -> Option<&str> {
        json_paths::resolve(&self.body, &["metadata".to_owned(), "namespace".to_owned()])
            .and_then(Value::as_str)
    }

    /// `metadata.uid`.
    #[must_use]
    pub fn uid(&self) -> Option<&str> {
        json_paths::resolve(&self.body, &["metadata".to_owned(), "uid".to_owned()])
            .and_then(Value::as_str)
    }

    /// The `spec` stanza.
    #[must_use]
    pub fn spec(&self) -> Option<&Value> {
        self.body.get("spec")
    }

    /// The `status` stanza.
    #[must_use]
    pub fn status(&self) -> Option<&Value> {
        self.body.get("status")
    }

    /// The `metadata` stanza.
    #[must_use]
    pub fn meta(&self) -> Option<&Value> {
        self.body.get("metadata")
    }

    /// `metadata.annotations`.
    #[must_use]
    pub fn annotations(&self) -> Option<&serde_json::Map<String, Value>> {
        self.meta()
            .and_then(|m| m.get("annotations"))
            .and_then(Value::as_object)
    }

    /// `metadata.labels`.
    #[must_use]
    pub fn labels(&self) -> Option<&serde_json::Map<String, Value>> {
        self.meta()
            .and_then(|m| m.get("labels"))
            .and_then(Value::as_object)
    }
}

/// The `(namespace, name)` a body identifies, for per-object diagnostics.
///
/// kopf's `ObjectPrefixingMixin` prefixes every
/// object-logger message with `[namespace/name]`, so the identity is part of
/// the message text; this engine's CLI formatters ignore span context, so it
/// must ride the event fields instead. `namespace` is absent for
/// cluster-scoped objects, `name` only for a body that is not a served object.
#[must_use]
pub(crate) fn object_identity(body: &Value) -> (Option<&str>, Option<&str>) {
    let metadata = body.get("metadata");
    (
        metadata
            .and_then(|m| m.get("namespace"))
            .and_then(Value::as_str),
        metadata.and_then(|m| m.get("name")).and_then(Value::as_str),
    )
}

/// A handler's result: an optional value delivered into
/// `status.<handler-id>` (kopf's result delivery), or a classified failure.
pub type HandlerOutcome = Result<Option<Value>, HandlerError>;

/// The boxed future a handler returns.
pub type HandlerFuture = Pin<Box<dyn Future<Output = HandlerOutcome>>>;

/// A composition-owned decorator for one named handler future.
///
/// The engine owns dispatch but not the metrics implementation. The decorator
/// receives the raw handler result, before retry/error-mode conversion.
pub type HandlerTracker =
    fn(Rc<dyn aiperf_core::clock::Clock>, String, HandlerFuture) -> HandlerFuture;

static HANDLER_TRACKER: std::sync::OnceLock<HandlerTracker> = std::sync::OnceLock::new();

/// Install the process-wide handler decorator before dispatch begins.
///
/// The first installation wins; repeated server initialization is harmless.
pub fn install_handler_tracker(tracker: HandlerTracker) {
    HANDLER_TRACKER.get_or_init(|| tracker);
}

pub(crate) fn track_invocation(
    clock: Rc<dyn aiperf_core::clock::Clock>,
    name: &str,
    future: HandlerFuture,
) -> HandlerFuture {
    match HANDLER_TRACKER.get() {
        Some(tracker) => tracker(clock, name.to_owned(), future),
        None => future,
    }
}

/// A reconcile/event/timer handler.
///
/// Implementations must tolerate concurrent invocation across objects
/// (cooperative interleaving on the engine's single loop), exactly as under
/// kopf. Prefer a closure via [`handler_fn`].
pub trait Handle {
    /// Invoke the handler once for the given cause.
    fn handle(&self, args: HandlerArgs) -> HandlerFuture;
}

impl<F> Handle for F
where
    F: Fn(HandlerArgs) -> HandlerFuture,
{
    fn handle(&self, args: HandlerArgs) -> HandlerFuture {
        self(args)
    }
}

/// Wrap a closure as a handler:
/// `handler_fn(move |args| Box::pin(async move { ... }))`.
#[must_use]
pub fn handler_fn<F>(f: F) -> Rc<dyn Handle>
where
    F: Fn(HandlerArgs) -> HandlerFuture + 'static,
{
    Rc::new(f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn args_accessors_read_the_body() {
        let body = Rc::new(json!({
            "metadata": {"name": "bench", "namespace": "aiperf", "uid": "u1",
                         "labels": {"app": "aiperf"}},
            "spec": {"cancel": false},
            "status": {"phase": "Pending"},
        }));
        let patch = Rc::new(RefCell::new(Patch::new()));
        let events = EventSink::detached();
        let clock = EngineClock::simulated(Rc::new(aiperf_core::clock::SimClock::new()), 0)
            .expect("sim clock");
        let args = HandlerArgs {
            kind: HandlerKind::Cause(Reason::Update),
            body,
            patch,
            old: Rc::new(None),
            new: Rc::new(Some(json!({"spec": {"cancel": true}}))),
            diff: Rc::new(Vec::new()),
            initial: false,
            deleted: false,
            event_type: None,
            retry: 0,
            started_utc_ns: 0,
            runtime: Duration::ZERO,
            events,
            clock,
        };
        assert_eq!(args.name(), "bench");
        assert_eq!(args.namespace(), Some("aiperf"));
        assert_eq!(args.uid(), Some("u1"));
        assert_eq!(args.labels().expect("labels")["app"], json!("aiperf"));
        assert_eq!(args.status().expect("status")["phase"], json!("Pending"));
    }
}
