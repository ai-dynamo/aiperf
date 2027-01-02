// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The informer: watch streams over the custom resources, Pods, and
//! JobSets.
//!
//! Production informers run on `kube::runtime::watcher` — the premier
//! kube-rs machinery, which owns the list-then-watch discipline, paginated
//! listing, and resource-version recovery (re-list on `410 Gone`). This
//! module maps its event stream onto kopf's event vocabulary (`Listed` for
//! the initial listing — kopf's `type: None`, which drives resume
//! semantics) and bounds the record sizes at the HTTP layer (see
//! [`crate::operator::engine::client`]).
//!
//! kube's listing boundaries are carried through rather than dropped: a
//! re-list emits `Init`, one `InitApply` per listed object, then `InitDone`,
//! and it emits NO `Delete` for an object that vanished while the watch was
//! down — kube-runtime's watcher docs state that objects previously
//! `Applied` but absent from the `InitApply` events "should be assumed to
//! have been `Deleted`". [`InformerEventKind::ListingStart`] and
//! [`InformerEventKind::ListingDone`] are what let the engine reconcile its
//! live workers against that listing (see [`crate::operator::engine::runtime`]).
//!
//! kube's watcher applies no reconnect backoff of its own: it propagates an
//! error and recovers on the next poll. A surfaced error ends one `run`, but
//! the source retains the SAME stream (including its RV and bookmark cursor)
//! for that next poll. Reconnect pacing belongs to the
//! engine's supervisor (`crate::operator::engine::runtime`), which routes it through the
//! injected [`EngineClock`](crate::operator::engine::clock::EngineClock) like every other
//! engine delay.

use std::cell::RefCell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;

use futures::StreamExt;
use http_body_util::BodyExt;
use kube::api::DynamicObject;
use kube::runtime::watcher;
use serde_json::Value;
use tokio::sync::mpsc;
use tracing::{debug, warn};

use crate::operator::engine::error::EngineError;
use crate::operator::engine::registry::ResourceSelector;

/// The kopf watch-event types (`ADDED`/`MODIFIED`/`DELETED`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WatchEventType {
    /// `ADDED`.
    Added,
    /// `MODIFIED`.
    Modified,
    /// `DELETED`.
    Deleted,
}

impl WatchEventType {
    /// kopf's raw event type spelling.
    #[must_use]
    pub fn as_kopf_str(self) -> &'static str {
        match self {
            Self::Added => "ADDED",
            Self::Modified => "MODIFIED",
            Self::Deleted => "DELETED",
        }
    }
}

/// One raw event for one object. `event_type == None` is kopf's
/// `type: None` — an object seen in a listing, including a recovery relist.
/// It seeds first-sighting identity without becoming ADDED. The engine may
/// suppress equal/older listed bodies; a fresh memory retains this listing
/// origin for resume semantics.
#[derive(Clone, Debug)]
pub struct RawEvent {
    /// The event kind; `None` for a listed object.
    pub event_type: Option<WatchEventType>,
    /// The object body.
    pub body: Value,
}

/// What one informer event carries: one object's raw event, or a listing
/// boundary.
///
/// kube's watcher re-lists on `410 Gone` and emits `Init`, one `InitApply`
/// per listed object, then `InitDone` — with no `Delete` for an object that
/// vanished while the watch was down. The boundary is therefore the only
/// signal that a listing completed, and the engine reconciles its live
/// workers against it (see [`crate::operator::engine::runtime`]).
#[derive(Clone, Debug)]
pub enum InformerEventKind {
    /// One object's event.
    Object(RawEvent),
    /// kube's `Init`: a listing opened.
    ListingStart,
    /// kube's `InitDone`: the listing completed.
    ListingDone,
    /// The server accepted a watch with HTTP 200 and its body is still open.
    /// This proves quiet reconnects without replacing the retained cursor.
    WatchConnected,
}

/// The informer's output: one event per object per watch stream, plus the
/// listing boundaries.
#[derive(Clone, Debug)]
pub struct InformerEvent {
    /// The resource the object belongs to.
    pub resource: ResourceSelector,
    /// The namespace scope the event arrived on (the watch's namespace; the
    /// object's own namespace is read from its body).
    pub scope: Option<String>,
    /// What the event carries.
    pub kind: InformerEventKind,
}

/// How an [`EventSource`] run ended.
///
/// The classification matters to the kopf-equivalent observers (the
/// namespace and CRD watches): kopf's
/// observers park with a warning when the apiserver FORBIDS the watch, die
/// on any other API error (an observer is a guarded root task, and a root
/// task takes the whole operator down), and reconnect on transport
/// failures. Concrete terminal credential-provider conditions fail both
/// observers and the engine; other non-shutdown ends restart informers.
#[derive(Debug)]
pub enum SourceEnd {
    /// The shutdown signal resolved.
    Shutdown,
    /// The stream ended without an error.
    Ended,
    /// The stream failed with a classified error.
    Failed(EngineError),
    /// An ERROR record inside an established watch, not an HTTP rejection.
    /// Kopf only recovers resource-version expiry here; other records fail
    /// the observer rather than entering the HTTP request retry window.
    WatchError(EngineError),
}

/// A kopf-shaped event source: production wraps `kube::runtime::watcher`;
/// tests feed scripted streams. Dropping the receiver stops the informer.
///
/// `out` is deliberately bounded (the engine sizes it): an informer that
/// outpaces the dispatcher paces its watch read instead of accumulating
/// object bodies — the same backpressure kube's own reflector gets from
/// stream flow control. Accepted events stay ordered and lossless during
/// topology removal; a producer-side send still pending at cancellation has
/// not been accepted. Implementations must drop every `out` clone when `run`
/// returns or is dropped, so the supervisor can drain its accepted backlog.
pub trait EventSource {
    /// Drive the stream, emitting events into `out` until `shutdown`
    /// resolves or the receiver is dropped.
    fn run(
        self: Rc<Self>,
        out: mpsc::Sender<InformerEvent>,
        shutdown: Pin<Box<dyn Future<Output = ()>>>,
    ) -> Pin<Box<dyn Future<Output = SourceEnd>>>;
}

type WatchStream =
    Pin<Box<dyn futures::Stream<Item = Result<watcher::Event<DynamicObject>, watcher::Error>>>>;

/// A production informer over `kube::runtime::watcher`.
pub struct KubeEventSource {
    resource: ResourceSelector,
    scope: Option<String>,
    api: kube::Api<DynamicObject>,
    // The watcher owns list/watch recovery, including bookmarks it does not
    // emit. Keep it across `run` failures rather than reconstructing a watcher
    // at the supervisor boundary and losing its continuation cursor.
    stream: RefCell<WatchStream>,
    // kube-runtime hides successful watch opens and bookmarks. Observe only
    // actual HTTP 200 acceptance at the existing client's service boundary.
    // Weak tokens expire with their response body, so a fast EOF cannot leave
    // a stale open notification that certifies the next, still-pending request.
    connections: RefCell<mpsc::UnboundedReceiver<std::sync::Weak<()>>>,
}

impl KubeEventSource {
    /// An informer for one resource in one namespace scope (`None` =
    /// cluster-wide).
    #[must_use]
    pub fn new(client: kube::Client, resource: ResourceSelector, scope: Option<String>) -> Self {
        let api_resource = crate::operator::engine::client::api_resource(&resource);
        let namespace = client.default_namespace().to_owned();
        let (connected, connections) = mpsc::unbounded_channel();
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let client = client.clone();
            let connected = connected.clone();
            let is_watch = request
                .uri()
                .query()
                .is_some_and(|query| query.split('&').any(|pair| pair == "watch=true"));
            async move {
                // Forward unchanged through the original authentication,
                // response bounds, and transport policy; no second connection.
                let response = client.send(request).await?;
                let connection = (is_watch && response.status() == http::StatusCode::OK)
                    .then(|| std::sync::Arc::new(()));
                if let Some(connection) = &connection {
                    let _ = connected.send(std::sync::Arc::downgrade(connection));
                }
                Ok::<_, kube::Error>(response.map(|body| {
                    body.map_frame(move |frame| {
                        // Retain proof only as long as this exact body lives.
                        let _keep_connection = &connection;
                        frame
                    })
                }))
            }
        });
        let client = kube::Client::new(service, namespace);
        let api = match &scope {
            Some(namespace) => kube::Api::namespaced_with(client, namespace, &api_resource),
            None => kube::Api::all_with(client, &api_resource),
        };
        let stream = watcher(api.clone(), watcher_config(&resource)).boxed_local();
        Self {
            resource,
            scope,
            api,
            stream: RefCell::new(stream),
            connections: RefCell::new(connections),
        }
    }
}

impl EventSource for KubeEventSource {
    fn run(
        self: Rc<Self>,
        out: mpsc::Sender<InformerEvent>,
        shutdown: Pin<Box<dyn Future<Output = ()>>>,
    ) -> Pin<Box<dyn Future<Output = SourceEnd>>> {
        let source = self.clone();
        Box::pin(async move {
            tokio::pin!(shutdown);
            loop {
                let event = tokio::select! {
                    biased;
                    () = &mut shutdown => return SourceEnd::Shutdown,
                    // Prefer concrete records/errors to a queued open signal.
                    // Borrow only while polling, never across an await. A
                    // supervisor resumes this same stream after a surfaced error.
                    event = futures::future::poll_fn(|cx| {
                        source.stream.borrow_mut().as_mut().poll_next(cx)
                    }) => event,
                    Some(connection) = futures::future::poll_fn(|cx| {
                        source.connections.borrow_mut().poll_recv(cx)
                    }) => {
                        if connection.strong_count() > 0
                            && out.send(InformerEvent {
                                resource: source.resource.clone(),
                                scope: source.scope.clone(),
                                kind: InformerEventKind::WatchConnected,
                            }).await.is_err()
                        {
                            return SourceEnd::Ended;
                        }
                        continue;
                    }
                };
                let Some(event) = event else {
                    return SourceEnd::Ended;
                };
                let mapped = match event {
                    // The listing boundaries are carried, not skipped: the
                    // engine reconciles its live workers against the listing
                    // they delimit (a re-list emits no `Delete` for an object
                    // that vanished while the watch was down).
                    Ok(watcher::Event::Init) => InformerEventKind::ListingStart,
                    Ok(watcher::Event::InitDone) => InformerEventKind::ListingDone,
                    Ok(watcher::Event::InitApply(object)) => InformerEventKind::Object(RawEvent {
                        event_type: None,
                        body: crate::operator::engine::client::object_to_value(&object),
                    }),
                    Ok(watcher::Event::Apply(object)) => {
                        InformerEventKind::Object(RawEvent {
                            // ADDED vs MODIFIED is decided by the dispatcher
                            // from its per-object memory (a known key with the
                            // same uid is a modification; a fresh uid or a
                            // forgotten key is a new incarnation), which
                            // matches the apiserver's own distinction.
                            event_type: Some(WatchEventType::Added),
                            body: crate::operator::engine::client::object_to_value(&object),
                        })
                    }
                    Ok(watcher::Event::Delete(object)) => InformerEventKind::Object(RawEvent {
                        event_type: Some(WatchEventType::Deleted),
                        body: crate::operator::engine::client::object_to_value(&object),
                    }),
                    Err(error) => {
                        // kube's watcher surfaces the error and would recover
                        // on the next poll; end this run but retain the stream
                        // so the supervisor's retry preserves RV/bookmarks.
                        // Observers classify per
                        // kopf's observer rules.
                        warn!(%error, resource = %source.resource.plural, "watch stream failed");
                        // A response accepted before this failure cannot prove
                        // recovery, even if kube retains the failed body until
                        // its next poll (for example after a decode error).
                        while source.connections.borrow_mut().try_recv().is_ok() {}
                        let classified = watch_error(&error);
                        if !matches!(error, watcher::Error::WatchError(_))
                            && matches!(&classified, EngineError::Api(status) if status.code == 410)
                        {
                            // kube-runtime resets on an ERROR-record 410, but
                            // retains the expired cursor on an HTTP 410 surfaced
                            // as WatchFailed/WatchStartFailed. Reset that case
                            // explicitly; retain Failed vs WatchError below so
                            // observers keep their distinct reconnect timing.
                            *source.stream.borrow_mut() =
                                watcher(source.api.clone(), watcher_config(&source.resource))
                                    .boxed_local();
                        }
                        return if matches!(error, watcher::Error::WatchError(_)) {
                            SourceEnd::WatchError(classified)
                        } else {
                            SourceEnd::Failed(classified)
                        };
                    }
                };
                let event = InformerEvent {
                    resource: source.resource.clone(),
                    scope: source.scope.clone(),
                    kind: mapped,
                };
                // A full channel paces the read (the intended
                // backpressure); a closed one ends the informer.
                if out.send(event).await.is_err() {
                    debug!("informer output closed; stopping the watch");
                    return SourceEnd::Ended;
                }
            }
        })
    }
}

fn watcher_config(resource: &ResourceSelector) -> watcher::Config {
    if resource.plural == "customresourcedefinitions" {
        // CRDs carry full schemas. Eight objects at etcd's default 1.5 MiB
        // limit total 12 MiB, leaving 4 MiB for JSON/list overhead under the
        // client's 16 MiB response cap. Keep list-then-watch for older servers.
        watcher::Config::default().page_size(8)
    } else if resource.plural == aiperf_core::kubernetes_contracts::vocabulary::cr::JOB_PLURAL {
        // AIPerfJobs carry inline records up to the 1 MiB whole-resource
        // aggregate bound (`inline_records::MAX_INLINE_RECORDS_CR_BYTES`).
        // At the 500-object default page, sixteen near-limit jobs would
        // already push a page past the client's 16 MiB total-response cap,
        // and every relist of such a scope would fail against it forever —
        // the informer restarts, relists, and fails again. Eight per page
        // stays under the cap even at etcd's own 1.5 MiB object limit
        // (12 MiB).
        watcher::Config::default().page_size(8)
    } else if resource.plural == "pods" {
        // Pods are the operator's other namespace-wide watch, and a
        // supported workload: a namespace running hundreds of pods is
        // ordinary. At the 500-object default page, 500 roughly 33-KiB Pods
        // already exceed the client's 16 MiB total-response cap, so every
        // relist of such a scope would fail against it forever — the same
        // failure mode the AIPerfJob branch above describes. 256 per page is
        // about 8.4 MiB, leaving headroom for list overhead and for Pods
        // larger than the typical shape.
        watcher::Config::default().page_size(256)
    } else {
        watcher::Config::default()
    }
}

/// A scripted event source for tests: replays queued events, then parks
/// until shutdown.
pub struct ScriptedEventSource {
    /// The queued (resource, scope, event) triples.
    pub events: Rc<std::cell::RefCell<Vec<InformerEvent>>>,
}

impl EventSource for ScriptedEventSource {
    fn run(
        self: Rc<Self>,
        out: mpsc::Sender<InformerEvent>,
        shutdown: Pin<Box<dyn Future<Output = ()>>>,
    ) -> Pin<Box<dyn Future<Output = SourceEnd>>> {
        // Drain into an owned vec first: the bounded send awaits, and the
        // `RefCell` borrow must not cross the await.
        let events: Vec<InformerEvent> = self.events.borrow_mut().drain(..).collect();
        Box::pin(async move {
            for event in events {
                if out.send(event).await.is_err() {
                    return SourceEnd::Ended;
                }
            }
            shutdown.await;
            SourceEnd::Shutdown
        })
    }
}

/// Convert a watcher error into the engine error vocabulary.
///
/// An apiserver rejection maps to [`EngineError::Api`] at every stage — the
/// initial list, the watch start, a Status object delivered over the
/// stream, and a mid-stream failure — because the observers classify on the
/// status code (kopf parks a forbidden watch with a warning and dies on any
/// other API error; kopf's APIForbiddenError fallbacks).
#[must_use]
pub fn watch_error(error: &watcher::Error) -> EngineError {
    fn classify(error: &kube::Error) -> EngineError {
        if crate::client::is_terminal_provider_error(error) {
            // Only the client's concrete, credential-free provider conditions
            // enter this branch; arbitrary service error text stays transport.
            return EngineError::CredentialProvider(error.to_string());
        }
        match error {
            kube::Error::Api(status) => {
                EngineError::Api(crate::operator::engine::error::ApiRejection {
                    code: status.code,
                    reason: status.reason.clone(),
                })
            }
            other => EngineError::Transport(other.to_string()),
        }
    }
    match error {
        watcher::Error::InitialListFailed(error)
        | watcher::Error::WatchStartFailed(error)
        | watcher::Error::WatchFailed(error) => classify(error),
        watcher::Error::WatchError(status) => {
            EngineError::Api(crate::operator::engine::error::ApiRejection {
                code: status.code,
                reason: status.reason.clone(),
            })
        }
        other => EngineError::Transport(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crd_watcher_only_changes_page_size_and_fits_response_cap() {
        let config = watcher_config(&ResourceSelector::crds());
        assert_eq!(
            config,
            watcher::Config {
                page_size: Some(8),
                ..watcher::Config::default()
            }
        );
        let object_limit_bytes = 1536 * 1024;
        let page_object_bytes = config.page_size.unwrap() as usize * object_limit_bytes;
        assert_eq!(page_object_bytes, 12_582_912);
        assert!(page_object_bytes < crate::operator::engine::client::MAX_RESPONSE_BYTES);
        assert_eq!(
            crate::operator::engine::client::MAX_RESPONSE_BYTES - page_object_bytes,
            4_194_304
        );
    }

    #[test]
    fn aiperf_job_watcher_pages_fit_inline_records_under_the_response_cap() {
        let config = watcher_config(&ResourceSelector::aiperf_jobs());
        assert_eq!(
            config,
            watcher::Config {
                page_size: Some(8),
                ..watcher::Config::default()
            }
        );
        // A page of jobs at the inline-records aggregate bound, and a page
        // at etcd's own 1.5 MiB object limit, both stay under the client's
        // 16 MiB total-response cap; at the 500-object default, sixteen
        // near-limit jobs would fail every relist.
        let page_size = config.page_size.unwrap() as usize;
        let at_aggregate_bound = page_size
            * aiperf_core::kubernetes_contracts::inline_records::MAX_INLINE_RECORDS_CR_BYTES;
        assert_eq!(at_aggregate_bound, 8_388_608);
        assert!(at_aggregate_bound < crate::operator::engine::client::MAX_RESPONSE_BYTES);
        let at_etcd_bound = page_size * (1536 * 1024);
        assert_eq!(at_etcd_bound, 12_582_912);
        assert!(at_etcd_bound < crate::operator::engine::client::MAX_RESPONSE_BYTES);
    }

    #[test]
    fn pod_watcher_pages_fit_the_supported_workload_under_the_response_cap() {
        let config = watcher_config(&ResourceSelector::pods());
        assert_eq!(
            config,
            watcher::Config {
                page_size: Some(256),
                ..watcher::Config::default()
            }
        );
        // A namespace-wide Pod watch is a supported workload, and Pods are far
        // smaller than CRs — but there are far more of them. At the 500-object
        // default, 500 roughly 33-KiB Pods already exceed the client's 16 MiB
        // total-response cap, so every relist of such a scope would fail
        // against it forever. 256 per page is about 8.4 MiB at that shape,
        // leaving roughly 8 MiB of the cap for list overhead and for Pods
        // larger than the typical one.
        let page_size = config.page_size.unwrap() as usize;
        let at_typical_size = page_size * (33 * 1024);
        assert_eq!(at_typical_size, 8_650_752);
        assert!(at_typical_size < crate::operator::engine::client::MAX_RESPONSE_BYTES);
        assert!(page_size * (64 * 1024) <= crate::operator::engine::client::MAX_RESPONSE_BYTES);
    }

    #[test]
    fn non_crd_watcher_configs_remain_default() {
        for resource in [
            ResourceSelector::aiperf_sweeps(),
            ResourceSelector::aiperf_evals(),
            ResourceSelector::namespaces(),
            ResourceSelector::jobsets(),
            ResourceSelector::new("example.com", "v1", "widgets", "Widget"),
        ] {
            assert_eq!(
                watcher_config(&resource),
                watcher::Config::default(),
                "{}",
                resource.plural
            );
        }
    }

    #[tokio::test]
    async fn retries_retain_watch_rv_and_bookmarks_but_410_relists() {
        use std::collections::VecDeque;
        use std::sync::{Arc, Mutex};

        use http_body_util::Full;
        use serde_json::json;

        // Exercise both an ERROR record and a decode/transport-stage failure.
        for broken in [
            json!({"type":"ERROR", "object": {
                "kind":"Status", "apiVersion":"v1", "status":"Failure", "code":500,
                "reason":"InternalError", "message":"retry"
            }})
            .to_string(),
            "not-json".to_owned(),
        ] {
            let listed = json!({"apiVersion":"v1", "kind":"Pod", "metadata": {
                "namespace":"ns", "name":"pod", "uid":"uid-1", "resourceVersion":"9"
            }});
            let mut modified = listed.clone();
            modified["metadata"]["resourceVersion"] = json!("11");
            let listing = |rv: &str| {
                json!({
                    "apiVersion":"v1", "kind":"PodList",
                    "metadata":{"resourceVersion":rv}, "items":[listed.clone()]
                })
                .to_string()
            };
            let error_record = |code| {
                json!({"type":"ERROR", "object": {
                    "kind":"Status", "apiVersion":"v1", "status":"Failure", "code":code,
                    "reason":"Expired", "message":"retry"
                }})
                .to_string()
            };
            let replies = Arc::new(Mutex::new(VecDeque::from([
                (200, listing("10")),
                (
                    500,
                    json!({"kind":"Status", "apiVersion":"v1", "status":"Failure", "code":500,
                    "reason":"InternalError", "message":"retry"})
                    .to_string(),
                ),
                (
                    200,
                    format!(
                        "{}\n{}\n{broken}\n",
                        json!({"type":"MODIFIED", "object":modified}),
                        json!({"type":"BOOKMARK", "object":{"apiVersion":"v1", "kind":"Pod",
                        "metadata":{"resourceVersion":"20"}}})
                    ),
                ),
                (
                    410,
                    json!({"kind":"Status", "apiVersion":"v1", "status":"Failure", "code":410,
                    "reason":"Gone", "message":"expired cursor"})
                    .to_string(),
                ),
                (200, listing("30")),
                (200, format!("{}\n", error_record(410))),
                (200, listing("40")),
                (200, format!("{}\n", error_record(500))),
            ])));
            let requests = Arc::new(Mutex::new(Vec::new()));
            let recorded = requests.clone();
            let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
                recorded.lock().unwrap().push(request.uri().to_string());
                let (status, body) = replies
                    .lock()
                    .unwrap()
                    .pop_front()
                    .expect("scripted request");
                async move {
                    Ok::<_, std::convert::Infallible>(
                        http::Response::builder()
                            .status(status)
                            .body(Full::new(bytes::Bytes::from(body)))
                            .unwrap(),
                    )
                }
            });
            let source = Rc::new(KubeEventSource::new(
                kube::Client::new(service, "ns"),
                ResourceSelector::pods(),
                Some("ns".to_owned()),
            ));
            let (tx, mut rx) = mpsc::channel(32);
            for attempt in 0..5 {
                let end = source
                    .clone()
                    .run(tx.clone(), Box::pin(std::future::pending()))
                    .await;
                let expected_code = match attempt {
                    0 | 1 | 4 => 500,
                    _ => 410,
                };
                match &end {
                    SourceEnd::Failed(EngineError::Api(status)) if attempt == 0 || attempt == 2 => {
                        assert_eq!(status.code, expected_code);
                    }
                    SourceEnd::WatchError(EngineError::Api(status))
                        if attempt != 0 && attempt != 2 =>
                    {
                        assert_eq!(status.code, expected_code);
                    }
                    SourceEnd::Failed(EngineError::Transport(_))
                        if attempt == 1 && broken == "not-json" => {}
                    _ => panic!("unexpected end at attempt {attempt}: {end:?}"),
                }
            }
            let requests = requests.lock().unwrap();
            assert_eq!(requests.len(), 8, "{requests:?}");
            assert!(!requests[0].contains("watch=true"));
            assert!(requests[1].contains("resourceVersion=10"));
            assert!(
                requests[2].contains("resourceVersion=10"),
                "HTTP watch failure retains RV"
            );
            assert!(
                requests[3].contains("resourceVersion=20"),
                "bookmark survives surfaced error"
            );
            assert!(
                !requests[4].contains("watch=true"),
                "HTTP 410 resets to listing"
            );
            assert!(requests[5].contains("resourceVersion=30"));
            assert!(
                !requests[6].contains("watch=true"),
                "ERROR-record 410 relists too"
            );
            assert!(requests[7].contains("resourceVersion=40"));
            let mut kinds = Vec::new();
            while let Ok(event) = rx.try_recv() {
                kinds.push(match event.kind {
                    InformerEventKind::ListingStart => "start",
                    InformerEventKind::ListingDone => "done",
                    InformerEventKind::WatchConnected => {
                        panic!("failed or closed responses cannot prove a live connection")
                    }
                    InformerEventKind::Object(RawEvent {
                        event_type: None, ..
                    }) => "None",
                    InformerEventKind::Object(_) => "event",
                });
            }
            assert_eq!(
                kinds,
                [
                    "start", "None", "done", "event", "start", "None", "done", "start", "None",
                    "done"
                ]
            );
        }
    }

    #[tokio::test]
    async fn connection_proof_excludes_pre_error_and_closed_bodies() {
        use std::sync::{Arc, Mutex};

        use http_body_util::{Full, StreamBody};
        use serde_json::json;

        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = requests.clone();
        let accepted = Arc::new(tokio::sync::Notify::new());
        let gate = accepted.clone();
        let (old_tx, old_rx) = futures::channel::mpsc::unbounded::<
            Result<http_body::Frame<bytes::Bytes>, std::convert::Infallible>,
        >();
        old_tx
            .unbounded_send(Ok(http_body::Frame::data(bytes::Bytes::from(format!(
                "{}\n",
                json!({"type":"ERROR", "object":{"apiVersion":"v1", "kind":"Status",
                    "status":"Failure", "code":500, "reason":"InternalError"}})
            )))))
            .unwrap();
        let mut old_rx = Some(old_rx);
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let mut requests = recorded.lock().unwrap();
            requests.push(request.uri().to_string());
            let attempt = requests.len();
            let body = match attempt {
                1 => Full::new(bytes::Bytes::from(
                    json!({"apiVersion":"v1", "kind":"PodList",
                        "metadata":{"resourceVersion":"10"}, "items":[]})
                    .to_string(),
                ))
                .boxed_unsync(),
                2 => StreamBody::new(old_rx.take().unwrap()).boxed_unsync(),
                3 => Full::new(bytes::Bytes::new()).boxed_unsync(),
                4 => StreamBody::new(futures::stream::pending::<
                    Result<http_body::Frame<bytes::Bytes>, std::convert::Infallible>,
                >())
                .boxed_unsync(),
                _ => panic!("unexpected request: {requests:?}"),
            };
            let gate = gate.clone();
            async move {
                if attempt == 4 {
                    gate.notified().await;
                }
                Ok::<_, std::convert::Infallible>(http::Response::new(body))
            }
        });
        let source = Rc::new(KubeEventSource::new(
            kube::Client::new(service, "ns"),
            ResourceSelector::pods(),
            Some("ns".to_owned()),
        ));
        let (tx, mut rx) = mpsc::channel(16);
        assert!(matches!(
            source.clone().run(tx.clone(), Box::pin(std::future::pending())).await,
            SourceEnd::WatchError(EngineError::Api(status)) if status.code == 500
        ));
        assert!(matches!(
            rx.try_recv().unwrap().kind,
            InformerEventKind::ListingStart
        ));
        assert!(matches!(
            rx.try_recv().unwrap().kind,
            InformerEventKind::ListingDone
        ));
        assert!(rx.try_recv().is_err());
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let run = source.clone().run(
            tx,
            Box::pin(async {
                let _ = stopped.await;
            }),
        );
        tokio::pin!(run);
        // The in-body error retains its exact open body. Its queued HTTP 200
        // preceded the error and must not certify this quiet resumed stream.
        for _ in 0..64 {
            tokio::select! {
                biased;
                end = &mut run => panic!("unexpected source end: {end:?}"),
                () = tokio::task::yield_now() => {}
            }
        }
        assert_eq!(requests.lock().unwrap().len(), 2);
        assert!(
            rx.try_recv().is_err(),
            "pre-error acceptance is not recovery"
        );
        drop(old_tx);
        // EOF then starts an empty HTTP 200 response, closes it immediately,
        // and parks opening the next response. The closed body's notification
        // must not stand in for that not-yet-accepted request.
        for _ in 0..64 {
            tokio::select! {
                biased;
                end = &mut run => panic!("unexpected source end: {end:?}"),
                () = tokio::task::yield_now() => {}
            }
        }
        assert_eq!(requests.lock().unwrap().len(), 4);
        assert!(
            rx.try_recv().is_err(),
            "closed HTTP 200 is not a live watch"
        );
        accepted.notify_one();
        for _ in 0..64 {
            tokio::select! {
                biased;
                end = &mut run => panic!("unexpected source end: {end:?}"),
                () = tokio::task::yield_now() => {}
            }
        }
        assert!(matches!(
            rx.try_recv().unwrap().kind,
            InformerEventKind::WatchConnected
        ));
        stop.send(()).unwrap();
        assert!(matches!(run.await, SourceEnd::Shutdown));
        let requests = requests.lock().unwrap();
        assert!(!requests[0].contains("watch=true"));
        for request in &requests[1..] {
            assert!(request.contains("watch=true"));
            assert!(request.contains("resourceVersion=10"), "{request}");
        }
    }

    #[test]
    fn kopf_type_spellings() {
        assert_eq!(WatchEventType::Added.as_kopf_str(), "ADDED");
        assert_eq!(WatchEventType::Modified.as_kopf_str(), "MODIFIED");
        assert_eq!(WatchEventType::Deleted.as_kopf_str(), "DELETED");
    }
}
