// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Handler test rig: a real `HandlerContext` over the fake apiserver, a
//! recording event poster, and the `HandlerArgs` builder.
//!
//! The clock is real-anchored: the cleanup suites set on-disk mtimes against
//! the wall clock, and the layout crate's retention age policy reads the wall
//! clock internally, so a simulated clock would disagree with the filesystem.
//! No handler under test sleeps, so the real clock advances nothing.

use std::{
    cell::RefCell,
    collections::BTreeMap,
    path::{Path, PathBuf},
    pin::Pin,
    rc::Rc,
    sync::{Arc, Mutex},
    time::Duration,
};

use aiperf_kube::operator::config::OperatorConfig;
use aiperf_kube::operator::engine::cancellation::CancellationRegistry;
use aiperf_kube::operator::engine::{
    clock::EngineClock,
    error::EngineError,
    events::{EventApi, EventPoster, EventSink, PostingSettings, spawn_poster},
    handler::{HandlerArgs, HandlerKind, Reason},
    patch::Patch,
};
use aiperf_kube::operator::handlers::HandlerContext;
use aiperf_kube::operator::objects::environment::ManifestEnvironment;
use aiperf_kube::runs_index::RunsIndex;
use serde_json::Value;

/// A `HandlerContext` over `client`, with the runs index opened under
/// `results_dir` and every other service defaulted.
///
/// The runs index open is synchronous SQLite; the rig is built on the test's
/// current-thread runtime where a small blocking open is acceptable.
pub fn context(client: kube::Client, results_dir: &Path) -> HandlerContext {
    let clock = EngineClock::real().expect("real clock anchors");
    let config = OperatorConfig::from_map(&BTreeMap::new()).expect("default config parses");
    let index = RunsIndex::open(&results_dir.join(".aiperf_index.sqlite")).expect("index opens");
    HandlerContext::new(
        client,
        clock,
        Arc::new(config),
        Arc::new(ManifestEnvironment::default()),
        results_dir.to_path_buf(),
        Arc::new(index),
        Rc::new(CancellationRegistry::new(200)),
        Some(PathBuf::from("/nonexistent/aiperf")),
    )
}

/// The recording event transport: every posted core/v1 Event body, in order.
#[derive(Clone, Default)]
pub struct RecordingEvents {
    /// `(namespace, body)` per accepted POST.
    pub posted: Arc<Mutex<Vec<(String, Value)>>>,
}

impl EventApi for RecordingEvents {
    fn post_event<'a>(
        &'a self,
        namespace: &'a str,
        body: &'a Value,
    ) -> Pin<Box<dyn Future<Output = Result<(), EngineError>> + 'a>> {
        let posted = Arc::clone(&self.posted);
        Box::pin(async move {
            posted
                .lock()
                .expect("events lock")
                .push((namespace.to_owned(), body.clone()));
            Ok(())
        })
    }
}

/// The event pipeline: the sink handlers post into, the recording transport
/// behind it, and the poster task (kept alive by the rig).
pub struct Events {
    pub sink: EventSink,
    pub recorded: RecordingEvents,
    _poster: EventPoster,
}

impl Events {
    /// Start the poster on the current `LocalSet`.
    ///
    /// # Panics
    ///
    /// Outside a `LocalSet`; the rig helpers run the test body in one.
    pub fn start(clock: &EngineClock) -> Self {
        Self::start_with_settings(clock, PostingSettings::default())
    }

    /// Start the poster with explicit settings, for the gate-matrix tests.
    pub fn start_with_settings(clock: &EngineClock, settings: PostingSettings) -> Self {
        let recorded = RecordingEvents::default();
        let poster = spawn_poster(Rc::new(recorded.clone()), settings, clock.clone());
        Self {
            sink: poster.sink(),
            recorded,
            _poster: poster,
        }
    }

    /// Every posted event body, in posting order.
    pub fn posted(&self) -> Vec<Value> {
        self.recorded
            .posted
            .lock()
            .expect("events lock")
            .iter()
            .map(|(_, body)| body.clone())
            .collect()
    }
}

/// Let the poster task drain queued events onto the recording transport.
pub async fn settle() {
    for _ in 0..16 {
        tokio::task::yield_now().await;
    }
}

/// Build handler arguments over a fresh patch cell.
#[allow(clippy::too_many_arguments)]
pub fn args(
    kind: HandlerKind,
    body: Value,
    old: Option<Value>,
    new: Option<Value>,
    events: &EventSink,
    clock: &EngineClock,
    event_type: Option<&str>,
) -> (HandlerArgs, Rc<RefCell<Patch>>) {
    let patch = Rc::new(RefCell::new(Patch::new()));
    let args = HandlerArgs {
        kind,
        body: Rc::new(body),
        patch: Rc::clone(&patch),
        old: Rc::new(old),
        new: Rc::new(new),
        diff: Rc::new(Vec::new()),
        initial: false,
        deleted: matches!(kind, HandlerKind::Cause(Reason::Delete)),
        event_type: event_type.map(Rc::from),
        retry: 0,
        started_utc_ns: 0,
        runtime: Duration::ZERO,
        events: events.clone(),
        clock: clock.clone(),
    };
    (args, patch)
}

/// Run a test body on the current-thread runtime's `LocalSet`.
///
/// `#[tokio::test(flavor = "current_thread")]` supplies the runtime; the
/// `LocalSet` is what `spawn_poster`'s `spawn_local` needs.
pub async fn run_local(body: impl Future<Output = ()>) {
    tokio::task::LocalSet::new().run_until(body).await;
}
