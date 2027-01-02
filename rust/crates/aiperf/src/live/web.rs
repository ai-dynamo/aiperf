// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The local live web server: the browser surface for one observed subject
//! (a run or a sweep).
//!
//! `LiveWebServer` is the local serving adapter of the live-view contract: a
//! hyper http1 listener on its own thread and runtime, one shared projection
//! for the served identity's subject — a run's
//! [`aiperf_results::live_view::reducer::Reducer`] fed through the read-only
//! [`LiveObservation`] sink, or a sweep's
//! [`aiperf_results::live_view::sweep::SweepReducer`] fed through the bounded
//! `SweepEventV2` frame ingest ([`LiveWebServer::emit_sweep_frame`]): the
//! local publisher encodes each host observation onto the frame channel and
//! the server's drain thread decodes and reduces it, so the wire family is
//! the real observation seam rather than a bypassed contract — and read-only
//! HTTP/WebSocket routes over the embedded dashboard assets (`assets`) and
//! the versioned projection.
//!
//! Routes (all read-only; there is no control or cancel endpoint, and a
//! disconnecting client never affects the run):
//!
//! - `GET /` → permanent redirect to the run page `/runs/<id>`;
//! - `GET /runs/<id>` (and `/sweeps/<id>` for a sweep identity) → the
//!   embedded SPA `index.html`. The SPA's asset URLs are relative
//!   (`./app.js`, `./lib/ws.js`, `./vendor/…`), so the asset map is also
//!   served under the page's own prefix (`/runs/<asset>`), as well as under
//!   the kube-style `/dashboard/<asset>` prefix;
//! - `GET /api/live/runs/<id>/snapshot` → one JSON document carrying the same
//!   versioned frame sequence a WebSocket bootstrap sends:
//!   `{"schema": "aiperf.live.view/1", "identity": …, "cursor": "<rev>",
//!   "frames": [snapshot_begin, snapshot_part*, snapshot_end]}` with
//!   `Cache-Control: no-store`. It is an inspection/bootstrap route, not a
//!   replacement for any existing REST response;
//! - `GET /api/live/runs/<id>/ws` → WebSocket selecting the
//!   `aiperf.live.view.v1` subprotocol
//!   ([`aiperf_results::live_view::schema::LIVE_VIEW_SUBPROTOCOL`]). Connecting *is*
//!   the subscription — there is no client→server frame. The server pushes
//!   `snapshot_begin` → `snapshot_part`* → `snapshot_end`, then live `diff`
//!   frames. An optional `?base=<decimal-cursor>` joins a client holding an
//!   earlier cut (the GET-to-WS join): a retained cursor replays the diff
//!   chain, a cursor older than the retained window gets `reset` with
//!   `cursor_expired`, a future cursor `cursor_ahead`. A missing or wrong
//!   subprotocol is refused before the upgrade; a subject/identity mismatch
//!   is a typed `refusal` frame (`identity_mismatch`) after it, so the
//!   browser stops reconnecting instead of hammering the endpoint;
//! - `GET /healthz` → `{"status":"ok"}`;
//! - `GET /metrics` → the Prometheus text exposition of the run's live
//!   metrics (`text/plain; charset=utf-8`, no-store), the scrape target the
//!   oracle's API listener serves. A sweep subject has no run identity to
//!   describe and answers 404.
//!
//! The `/api/live/runs/<id>/config` route is deliberately **not** served:
//! configuration is not part of the projection and needs its own redaction
//! contract (the browser's `lib/api.js` fails soft on its absence — no
//! ConfigBar, no declared-SLO chips).
//!
//! Security posture: the listener binds exactly the
//! caller-supplied host and port — `127.0.0.1` by the caller's default, an
//! explicit non-loopback host only when the caller passes one; a bind failure
//! is a hard error, never a silent skip or a silent port change. Every
//! response carries a restrictive self-hosted CSP; `Host` is matched exactly
//! against the admitted bind addresses, and a WebSocket `Origin`, when
//! present (browsers always send one), must be one of those same origins.
//! Non-browser clients without an `Origin` are admitted: the surface is
//! read-only.
//!
//! Lifecycle: the server is not a daemon. [`LiveWebServer::shutdown`] (or
//! drop) stops the listener, closes the sockets, and joins the thread; the
//! CLI is never kept alive waiting for a browser.

pub(crate) mod assets;
mod projection;
pub mod prometheus;

use std::sync::Arc;
use std::time::Duration;

use aiperf_core::protocol::runner_v2::event::{
    GpuTelemetryV2, LiveMetricsV2, MetricsSnapshotV2, PhaseProgressV2, PhaseStateV2,
    RunEventKindV2, RunEventV2, RunStartedV2, WorkerStatusV2,
};
use aiperf_core::protocol::runner_v2::{PROTOCOL_V2, RunTerminalV2};
use aiperf_results::live_view::bounds::{
    MAX_SNAPSHOT_PART_BYTES, MAX_SNAPSHOT_PARTS, MAX_SUBSCRIBERS_PER_PROJECTION,
};
use aiperf_results::live_view::cursor::ResyncReason;
use aiperf_results::live_view::envelope::{
    LiveFrame, RefusalFrame, ResetFrame, SnapshotBegin, SnapshotEnd, SnapshotPart, SnapshotPayload,
};
use aiperf_results::live_view::error::LiveViewError;
use aiperf_results::live_view::identity::{LiveIdentity, SubjectKind};
use aiperf_results::live_view::schema::{LIVE_VIEW_SCHEMA, LIVE_VIEW_SUBPROTOCOL};
use aiperf_results::live_view::sweep::SweepView;
use aiperf_results::live_view::value::DecimalU64;
use anyhow::{Context as _, bail};
use bytes::Bytes;
use hyper::body::Incoming;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use tokio_tungstenite::tungstenite::handshake::derive_accept_key;
use tokio_tungstenite::tungstenite::protocol::{Role, WebSocketConfig};
use tokio_tungstenite::tungstenite::{Message, Utf8Bytes};

use crate::live::observation::{
    LiveObservation, ObservationLoss, ObservedTerminal, RunStartedObservation,
};
use crate::local_results::BuiltResponse as _;
use projection::{
    Prepared, Resume, SNAPSHOT_PACK_MARGIN_BYTES, Shared, SubjectView, encoded_entry_len,
    encoded_len, snapshot_frames,
};

#[cfg(any(test, feature = "test-util"))]
pub use projection::SweepFrameDropCounts;
pub(crate) use projection::SweepFrameDropReason;
#[cfg(feature = "kube")]
pub(crate) use projection::reduce_sweep_frames;

/// Per-frame WebSocket write deadline. A client that cannot accept one
/// bounded frame inside this window is dropped (it resynchronizes on
/// reconnect) instead of stalling its connection task.
const WRITE_TIMEOUT: Duration = Duration::from_secs(10);

/// Grace period for in-flight connections during shutdown before their tasks
/// are aborted, matching the controller API server's drain policy.
const SHUTDOWN_DRAIN: Duration = Duration::from_secs(2);

const DEFAULT_POST_COMPLETE_GRACE: Duration = Duration::from_secs(5);

fn post_complete_grace() -> anyhow::Result<Duration> {
    const VAR: &str = "AIPERF_API_SERVER_POST_COMPLETE_GRACE";
    let Some(raw) = aiperf_core::env::read_raw(VAR)? else {
        return Ok(DEFAULT_POST_COMPLETE_GRACE);
    };
    let seconds =
        aiperf_workloads::resolve::options::config::env::parse_api_post_complete_grace(&raw)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    Ok(Duration::from_secs_f64(seconds))
}

/// The HTTP body every route serves, including streamed result artifacts.
type LiveBody = crate::local_results::ResultsBody;

/// Listener-lifetime state that is independent of a run's results service.
/// A sweep has no per-run `ResultsService`, but its terminal snapshot has the
/// same polling-client retention contract after the frame drain publishes it.
struct ListenerCompletion {
    state: std::sync::Mutex<ListenerCompletionState>,
    clock: aiperf_core::clock::RealClockAnchor,
}

#[derive(Default)]
struct ListenerCompletionState {
    sweep_finished: bool,
    completed_at_ns: Option<i64>,
}

impl ListenerCompletion {
    fn new() -> Self {
        Self {
            state: std::sync::Mutex::new(ListenerCompletionState::default()),
            clock: aiperf_core::clock::process_anchor(),
        }
    }

    fn note_sweep_finished(&self) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .sweep_finished = true;
    }

    fn finalize_sweep_after_drain(&self, is_terminal_published: bool) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if is_terminal_published && state.sweep_finished && state.completed_at_ns.is_none() {
            state.completed_at_ns = Some(self.clock.now_ns());
        }
    }

    fn grace_remaining_ns(&self, now_ns: i64, grace: Duration) -> Option<i64> {
        let completed_at_ns = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .completed_at_ns?;
        let grace_ns = i64::try_from(grace.as_nanos()).unwrap_or(i64::MAX);
        Some(
            grace_ns
                .saturating_sub(now_ns.saturating_sub(completed_at_ns))
                .max(0),
        )
    }
}

/// The local live web server handle: the observation sink the event reader
/// feeds, and the owner of the listener thread.
pub struct LiveWebServer {
    shared: Arc<Shared>,
    results: Option<Arc<crate::local_results::ResultsService>>,
    completion: Arc<ListenerCompletion>,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// The printed listener URL (`http://<host>:<port>/<runs|sweeps>/<id>`).
    url: String,
    /// The bound port (the requested port, or the ephemeral port the OS
    /// assigned to an explicit port-0 test bind).
    port: u16,
    /// Test-only observation that the accept loop entered its post-run hold.
    #[cfg(feature = "test-util")]
    hold_started: std::sync::Mutex<Option<std::sync::mpsc::Receiver<i64>>>,
    /// The sweep frame ingest: the bounded channel and its drain thread.
    /// Present exactly on a sweep-subject server.
    sweep_ingest: Option<SweepIngest>,
}

/// The sweep frame ingest state: the producer end handed to the local sweep
/// publisher, the drain thread folding decoded frames into the projection,
/// and the shared drop accounting.
struct SweepIngest {
    /// The producer end; taken (dropped) at shutdown first, so the drain
    /// folds every queued frame and then sees the disconnect.
    sender: Option<projection::SweepFrameSender>,
    drops: Arc<projection::SweepFrameDrops>,
    drain: Option<std::thread::JoinHandle<()>>,
}

impl LiveWebServer {
    /// Binds `host:port` and serves the projection for `identity` until
    /// [`LiveWebServer::shutdown`] (or drop).
    ///
    /// The served subject is the one the identity names: a run identity folds
    /// protocol-v2 events into the run projection (the behaviour
    /// of this constructor); a sweep identity is served by the sweep
    /// projection — see [`LiveWebServer::start_sweep`] for the checked sweep
    /// entry point.
    ///
    /// The bind is exact: the server never falls back to another port or
    /// another host. A bind failure is a hard error so the caller can refuse
    /// the run instead of silently running without the promised surface. The
    /// listener URL is logged on stderr once the socket is bound (a console
    /// line, so a full-screen view's log pane carries it rather than the
    /// screen the view owns); no browser is launched.
    ///
    /// # Errors
    ///
    /// Returns an error when the identity id is not URL-unreserved, the host
    /// does not resolve, the bind fails (for example the port is taken), the
    /// runtime or thread cannot start, or the listener is not ready within
    /// five seconds.
    pub fn start(host: &str, port: u16, identity: LiveIdentity) -> anyhow::Result<Self> {
        Self::start_with_info_labels(host, port, identity, prometheus::InfoLabels::new())
    }

    /// [`LiveWebServer::start`] with the run's `aiperf_info` labels, which
    /// `GET /metrics` carries.
    ///
    /// # Errors
    ///
    /// The same failures as [`LiveWebServer::start`].
    pub fn start_with_info_labels(
        host: &str,
        port: u16,
        identity: LiveIdentity,
        info_labels: prometheus::InfoLabels,
    ) -> anyhow::Result<Self> {
        Self::start_with_results(host, port, identity, info_labels, None, None)
    }

    /// Starts a run's live surface together with its results API.
    pub(crate) fn start_with_results(
        host: &str,
        port: u16,
        identity: LiveIdentity,
        info_labels: prometheus::InfoLabels,
        results: Option<Arc<crate::local_results::ResultsService>>,
        post_complete_grace_override: Option<Duration>,
    ) -> anyhow::Result<Self> {
        validate_served_id(&identity.id)?;
        let post_complete_grace = match post_complete_grace_override {
            Some(grace) => grace,
            None => post_complete_grace()?,
        };
        let completion = Arc::new(ListenerCompletion::new());
        let shared = Arc::new(Shared::new(identity.clone(), info_labels));
        let collection = collection_of(identity.subject);
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        let (hold_started_tx, hold_started_rx) = std::sync::mpsc::sync_channel(1);
        #[cfg(not(feature = "test-util"))]
        drop(hold_started_rx);
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let thread_shared = Arc::clone(&shared);
        let thread_results = results.clone();
        let thread_completion = Arc::clone(&completion);
        let thread_host = host.to_owned();
        let thread = std::thread::Builder::new()
            .name("aiperf-live-web".to_owned())
            .spawn(move || {
                serve(ServeOptions {
                    host: thread_host,
                    port,
                    shared: thread_shared,
                    results: thread_results,
                    completion: thread_completion,
                    post_complete_grace,
                    stopped,
                    signals: ServeSignals {
                        ready: ready_tx,
                        hold_started: hold_started_tx,
                    },
                })
            })
            .context("start the live web server thread")?;
        let bound_port = match ready_rx.recv_timeout(Duration::from_secs(5)) {
            Ok(Ok(port)) => port,
            Ok(Err(error)) => {
                let _ = stop.send(());
                let _ = thread.join();
                bail!(error);
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                let _ = stop.send(());
                let _ = thread.join();
                bail!("timed out waiting for the live web listener")
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                let _ = stop.send(());
                let _ = thread.join();
                bail!("the live web server thread exited before binding its listener")
            }
        };
        let bind = crate::common::web_bind::WebBind {
            host: host.to_owned(),
            port,
        };
        let url = format!(
            "http://{}:{bound_port}/{collection}/{}",
            bind.display_host(),
            identity.id
        );
        // A log line, not a raw stderr write: `profile` starts the dashboard
        // before it binds this surface, so a raw write would corrupt the screen
        // the view owns (see `logging::console::forward_console_bytes`). The URL
        // rides in the message rather than a `url = %…` field, as in
        // `eval::run::attach_web_observation`.
        let mut note =
            format!("aiperf live view: {url} (read-only; closing the tab never cancels the run");
        if bind.is_unspecified() {
            // A wildcard bind is the caller's explicit exposure choice: say
            // so, and do not present the wildcard as a usable browser address.
            note.push_str(
                "; listening on all interfaces (explicit non-loopback host), so open the URL \
                 with a specific interface address — no TLS, authentication, or tenant isolation",
            );
        }
        note.push(')');
        tracing::info!("{note}");
        Ok(Self {
            shared,
            results,
            completion,
            stop: Some(stop),
            thread: Some(thread),
            url,
            port: bound_port,
            #[cfg(feature = "test-util")]
            hold_started: std::sync::Mutex::new(Some(hold_started_rx)),
            sweep_ingest: None,
        })
    }

    /// Test-support entry point for the real listener hold and results wire.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn start_results_probe(
        host: &str,
        port: u16,
        identity: LiveIdentity,
        artifact_dir: std::path::PathBuf,
        grace: Option<Duration>,
    ) -> anyhow::Result<Self> {
        let results = crate::local_results::ResultsService::local(
            artifact_dir,
            "profile_export_aiperf.json".to_owned(),
        );
        Self::start_with_results(
            host,
            port,
            identity,
            prometheus::InfoLabels::new(),
            Some(Arc::new(results)),
            grace,
        )
    }

    /// Install a direct hostile sweep view for snapshot/refusal integration
    /// tests. Reducer-based tests deliberately cannot reach this error path.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn replace_sweep_view_for_test(&self, view: SweepView) {
        self.shared.replace_sweep_view_for_test(view);
    }

    /// Take the real production observation handle for lifecycle acceptance.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn observation_probe(&self) -> Arc<dyn LiveObservation> {
        Arc::new(self.observation())
    }

    /// Disconnect the real sweep ingest before the producer ships a terminal.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    #[expect(
        clippy::expect_used,
        reason = "test-util fixture: a drain that panicked during test setup fails the test"
    )]
    pub fn disconnect_sweep_ingest_probe(&mut self) {
        if let Some(ingest) = &mut self.sweep_ingest {
            drop(ingest.sender.take());
            if let Some(drain) = ingest.drain.take() {
                drain.join().expect("sweep drain joined during test setup");
            }
        }
    }

    /// Replace the real sweep drain with a panicking thread after disconnecting
    /// its input, exercising the failed-delivery shutdown branch.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    #[expect(
        clippy::panic,
        reason = "test-util fault injection: the probe replaces the drain with a panicking thread"
    )]
    pub fn panic_sweep_drain_probe(&mut self) {
        self.disconnect_sweep_ingest_probe();
        if let Some(ingest) = &mut self.sweep_ingest {
            ingest.drain = Some(std::thread::spawn(|| {
                panic!("injected sweep drain panic");
            }));
        }
    }

    /// Take the hold-entry receiver used by the listener lifecycle tests.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    #[expect(
        clippy::expect_used,
        reason = "test-util fixture: the hold receiver is taken once per test"
    )]
    pub fn take_hold_started(&self) -> std::sync::mpsc::Receiver<i64> {
        self.hold_started
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .expect("results probe hold receiver")
    }

    /// Binds `host:port` and serves the sweep projection for `identity` until
    /// [`LiveWebServer::shutdown`] (or drop).
    ///
    /// The checked sweep sibling of [`LiveWebServer::start`]: the same
    /// listener, routes, guards, and lifecycle under `/sweeps/<id>`, serving
    /// a sweep subject. A sweep projection has no diff chain — subscribers
    /// bootstrap from the snapshot frames and each `SweepEventV2` frame
    /// published through [`LiveWebServer::emit_sweep_frame`] arrives, once
    /// the drain has decoded and reduced it, as a fresh atomic snapshot cut.
    ///
    /// # Errors
    ///
    /// In addition to [`LiveWebServer::start`]'s failures, returns an error
    /// when `identity.subject` is not [`SubjectKind::Sweep`], so a miswired
    /// caller never serves a sweep payload under a run identity.
    pub fn start_sweep(host: &str, port: u16, identity: LiveIdentity) -> anyhow::Result<Self> {
        anyhow::ensure!(
            identity.subject == SubjectKind::Sweep,
            "a sweep live view server requires a sweep-subject identity"
        );
        let mut server = Self::start(host, port, identity)?;
        // The sweep observation boundary is the `SweepEventV2` wire family:
        // the publisher encodes frames onto this bounded channel and the
        // drain thread decodes and reduces them, so the contract is the real
        // seam rather than a bypassed type.
        let (sender, frames) =
            projection::sweep_frame_channel(projection::SWEEP_FRAME_CHANNEL_CAPACITY);
        let drops = sender.drops();
        let drain = projection::spawn_sweep_frame_drain(
            Arc::clone(&server.shared),
            frames,
            Arc::clone(&drops),
        )
        .context("start the sweep frame drain thread")?;
        server.sweep_ingest = Some(SweepIngest {
            sender: Some(sender),
            drops,
            drain: Some(drain),
        });
        Ok(server)
    }

    /// Queues one encoded `SweepEventV2` frame for the drain to decode and
    /// reduce. Emission never blocks: a full or disconnected channel is a
    /// counted observation loss, never a stall of the sweep loop. A frame
    /// reaching a server without sweep ingest is a wiring error — dropped
    /// and counted, never folded.
    pub fn emit_sweep_frame(&self, frame: String) {
        match &self.sweep_ingest {
            Some(ingest) => match &ingest.sender {
                Some(sender) => sender.emit(frame),
                None => {
                    tracing::warn!(
                        "the sweep frame ingest is shut down; the frame is a counted loss"
                    );
                    ingest.drops.note(SweepFrameDropReason::Disconnected);
                }
            },
            None => tracing::warn!("a sweep frame reached a run live server; dropping it"),
        }
    }

    /// Reports a sweep frame the producer dropped before handoff (one the
    /// contract's validation refused at encode), so the drop accounting sees
    /// every loss, not only losses inside the transport.
    pub(crate) fn note_sweep_frame_dropped(&self, reason: SweepFrameDropReason) {
        if let Some(ingest) = &self.sweep_ingest {
            ingest.drops.note(reason);
        }
    }

    /// The sweep frame transport's drop accounting.
    #[cfg(any(test, feature = "test-util"))]
    pub fn sweep_frame_drops(&self) -> SweepFrameDropCounts {
        self.sweep_ingest
            .as_ref()
            .map(|ingest| ingest.drops.snapshot())
            .unwrap_or_default()
    }

    /// Folds one controller sweep observation into the projection and
    /// publishes the fresh snapshot cut to live subscribers.
    ///
    /// Meaningful on a sweep-subject server; on a run server the observation
    /// is a wiring error and is dropped, never folded into the run reducer.
    /// Test-only: the local producer path crosses the `SweepEventV2` frame
    /// ingest ([`LiveWebServer::emit_sweep_frame`]) instead, so the wire is
    /// the real seam.
    #[cfg(feature = "test-util")]
    pub fn apply_sweep_observation(
        &self,
        observation: &aiperf_results::live_view::sweep::SweepObservation,
    ) {
        self.shared.apply_sweep_observation(observation);
    }

    /// The listener URL logged on stderr at start.
    #[must_use]
    pub fn url(&self) -> &str {
        &self.url
    }

    /// The bound port.
    #[must_use]
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Borrow the run observation surface without lending the listener owner
    /// to reader or presentation threads. Their `Arc`s retain only the
    /// projection and results state, so a wedged reader cannot prevent the
    /// server handle from entering its terminal hold and shutting down.
    pub(crate) fn observation(&self) -> RunObservation {
        RunObservation {
            projection: LiveProjection::from_shared(&self.shared),
            results: self.results.clone(),
        }
    }

    /// Mark that the sweep terminal was queued. The completion clock starts
    /// only after shutdown drains that frame into the served snapshot.
    pub(crate) fn note_sweep_finished(&self) {
        self.completion.note_sweep_finished();
    }

    /// Expose the real production results owner for acceptance assertions.
    #[cfg(test)]
    pub(crate) fn results_for_test(&self) -> Option<&Arc<crate::local_results::ResultsService>> {
        self.results.as_ref()
    }

    /// Retain cancellation even if the terminal observation itself was lost.
    pub(crate) fn note_cancellation(&self) {
        if let Some(results) = &self.results {
            results.note_cancelled();
        }
    }

    /// Stops the listener, closes the sockets, and joins the server thread.
    pub fn shutdown(mut self) {
        self.stop_and_join();
    }

    fn stop_and_join(&mut self) {
        // Disconnect the sweep ingest first: the drain folds every queued
        // frame, sees the closed channel, and exits — joined before the
        // listener goes away so no published observation is stranded.
        if let Some(ingest) = &mut self.sweep_ingest {
            drop(ingest.sender.take());
            if let Some(drain) = ingest.drain.take()
                && drain.join().is_err()
            {
                tracing::warn!("the sweep frame drain thread panicked");
            }
        }
        // The terminal hold begins only after the queued terminal is actually
        // observable. A full/disconnected ingest or a panicked drain closes
        // immediately instead of retaining an unfinished projection.
        let is_terminal_published = self.shared.sweep_finished();
        self.completion
            .finalize_sweep_after_drain(is_terminal_published);
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            tracing::warn!("the live web server thread panicked");
        }
    }
}

impl Drop for LiveWebServer {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

/// The run-scoped observation handle retained by reader and drainer threads.
/// It deliberately does not contain an `Arc<LiveWebServer>`: listener shutdown
/// is owned by the parent, never by whichever background observer drops last.
pub(crate) struct RunObservation {
    projection: LiveProjection,
    results: Option<Arc<crate::local_results::ResultsService>>,
}

impl LiveObservation for RunObservation {
    fn on_run_started(&self, event: &RunStartedObservation) {
        self.projection.on_run_started(event);
    }

    fn on_phase_state(&self, event: &PhaseStateV2) {
        self.projection.on_phase_state(event);
    }

    fn on_phase_progress(&self, event: &PhaseProgressV2) {
        self.projection.on_phase_progress(event);
    }

    fn on_metrics_snapshot(&self, event: &MetricsSnapshotV2) {
        self.projection.on_metrics_snapshot(event);
    }

    fn on_live_metrics(&self, event: &LiveMetricsV2) {
        self.projection.on_live_metrics(event);
    }

    fn on_worker_status(&self, event: &WorkerStatusV2) {
        self.projection.on_worker_status(event);
    }

    fn on_gpu_telemetry(&self, event: &GpuTelemetryV2) {
        self.projection.on_gpu_telemetry(event);
    }

    fn on_terminal(&self, terminal: ObservedTerminal) {
        if let Some(results) = &self.results {
            results.note_runtime_metadata(
                terminal.run_origin_utc_ns,
                terminal.incomplete_reason.clone(),
                terminal.fatal_errors.clone(),
                terminal.runtime_submission_invalid_reasons.clone(),
            );
            if terminal.no_profile_results {
                results.note_no_profile_results();
            }
            results.note_processing_diagnostics(terminal.processing_diagnostics.clone());
            if terminal.outcome == aiperf_core::protocol::runner_v2::RunOutcomeV2::Cancelled {
                results.note_cancelled();
            }
        }
        self.projection.on_terminal(terminal);
    }

    fn on_observation_loss(&self, loss: ObservationLoss) {
        self.projection.on_observation_loss(loss);
    }

    fn finalize(&self, success: bool) {
        self.projection.finalize(success);
        if let Some(results) = &self.results {
            results.finalize(success);
        }
    }
}

impl LiveObservation for LiveWebServer {
    fn on_run_started(&self, event: &RunStartedObservation) {
        self.observation().on_run_started(event);
    }

    fn on_phase_state(&self, event: &PhaseStateV2) {
        self.observation().on_phase_state(event);
    }

    fn on_phase_progress(&self, event: &PhaseProgressV2) {
        self.observation().on_phase_progress(event);
    }

    fn on_metrics_snapshot(&self, event: &MetricsSnapshotV2) {
        self.observation().on_metrics_snapshot(event);
    }

    fn on_live_metrics(&self, event: &LiveMetricsV2) {
        self.observation().on_live_metrics(event);
    }

    fn on_worker_status(&self, event: &WorkerStatusV2) {
        self.observation().on_worker_status(event);
    }

    fn on_gpu_telemetry(&self, event: &GpuTelemetryV2) {
        self.observation().on_gpu_telemetry(event);
    }

    fn on_terminal(&self, terminal: ObservedTerminal) {
        self.observation().on_terminal(terminal);
    }

    fn on_observation_loss(&self, loss: ObservationLoss) {
        self.observation().on_observation_loss(loss);
    }

    fn finalize(&self, success: bool) {
        self.observation().finalize(success);
    }
}

/// Maximum bytes in the opaque run identity carried by every live frame.
///
/// Keeping this far below the snapshot frame budget prevents a legal, unbounded
/// benchmark id from making every snapshot frame undeliverable.
const MAX_RUN_IDENTITY_ID_BYTES: usize = 128;

/// The host-owned run identity derived from a benchmark id, shared by the
/// local server and the distributed controller so the same run presents the
/// same identity on both surfaces. Any character outside the URL-unreserved
/// set is replaced so the id is always addressable; it is never a filesystem
/// path. Oversized ids retain a sanitized prefix and a full BLAKE3 digest of
/// the original benchmark id, bounding the identity without making long ids
/// with a common prefix collide by construction.
pub(crate) fn run_identity(benchmark_id: &str) -> LiveIdentity {
    let mut sanitized: String = benchmark_id
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.' | '~') {
                character
            } else {
                '-'
            }
        })
        .collect();
    if sanitized.len() > MAX_RUN_IDENTITY_ID_BYTES {
        let digest = blake3::hash(benchmark_id.as_bytes()).to_hex();
        sanitized.truncate(MAX_RUN_IDENTITY_ID_BYTES - digest.len() - 1);
        sanitized.push('~');
        sanitized.push_str(digest.as_str());
    }
    LiveIdentity {
        subject: SubjectKind::Run,
        id: if sanitized.is_empty() {
            "run".to_owned()
        } else {
            sanitized
        },
        incarnation: aiperf_results::live_view::value::DecimalU64(1),
    }
}

/// The observation-side seam of the projection publisher.
///
/// The local server ([`LiveWebServer`]) and the distributed controller's
/// `/ws` surface both fold validated protocol-v2 observations into one
/// [`Shared`] through this handle and serve subscribers from it; neither
/// duplicates the reducer, the retained window, or the fanout ring.
pub(crate) struct LiveProjection {
    shared: Arc<Shared>,
}

impl LiveProjection {
    /// Creates a projection for `identity` with no subscribers, carrying the
    /// run's `aiperf_info` labels so `GET /metrics` describes the run it
    /// belongs to. A caller with no run to describe passes an empty label set.
    pub(crate) fn new(identity: LiveIdentity, info_labels: prometheus::InfoLabels) -> Self {
        Self {
            shared: Arc::new(Shared::new(identity, info_labels)),
        }
    }

    fn from_shared(shared: &Arc<Shared>) -> Self {
        Self {
            shared: Arc::clone(shared),
        }
    }

    /// The identity this projection serves.
    pub(crate) fn identity(&self) -> &LiveIdentity {
        self.shared.identity()
    }

    /// Install a direct hostile run view for snapshot/refusal integration
    /// tests. Reducer-based tests deliberately cannot reach this error path.
    #[cfg(all(test, unix, feature = "distributed"))]
    pub(crate) fn replace_run_view_for_test(&self, view: aiperf_results::live_view::view::RunView) {
        self.shared.replace_run_view_for_test(view);
    }

    /// How many subscribers currently hold a live receiver.
    pub(crate) fn subscriber_count(&self) -> usize {
        self.shared.subscriber_count()
    }

    /// The reducer's complete run-scope metric rows, as the Prometheus
    /// exposition and the controller metrics adapter render them.
    pub(crate) fn metric_rows(&self) -> Vec<aiperf_results::live_view::view::MetricRow> {
        self.metric_snapshot().1
    }

    /// Whether the rows are a sealed, host-finalized profiling table, plus the
    /// complete rows. Without that provenance the rows are explicitly live.
    pub(crate) fn metric_snapshot(
        &self,
    ) -> (bool, Vec<aiperf_results::live_view::view::MetricRow>) {
        self.shared.run_metric_snapshot()
    }

    /// The retained host clock and complete phase rows from one reducer cut.
    pub(crate) fn phase_snapshot(
        &self,
    ) -> (Option<i64>, Vec<aiperf_results::live_view::view::PhaseRow>) {
        self.shared.run_phase_snapshot()
    }

    /// The ordered `aiperf_info` labels of the served run.
    pub(crate) fn info_labels(&self) -> &prometheus::InfoLabels {
        self.shared.info_labels()
    }

    /// Watches projection changes before a message-stream client reads its
    /// initial metric cut. This shares the bounded fanout, not a second queue.
    pub(crate) fn subscribe_changes(&self) -> LiveSubscription {
        LiveSubscription {
            receiver: self.shared.subscribe_changes(),
        }
    }

    /// Captures a bootstrap plan for a new subscriber.
    ///
    /// Subscribing and cutting happen under the same projection lock, so a
    /// diff published between the two cannot be missed. A base-less join
    /// bootstraps from a fresh paged snapshot; a retained base replays the
    /// exact remaining diff chain; anything else is a typed reset.
    ///
    /// # Errors
    ///
    /// Returns [`LiveViewError`] when the snapshot cut cannot be represented or
    /// paged inside its budget; the caller refuses the subscriber explicitly
    /// rather than shipping a truncated or unbounded snapshot.
    pub(crate) fn join(&self, base: Option<u64>) -> Result<LiveJoin, LiveViewError> {
        match self.shared.subscribe(base) {
            Resume::Bootstrap { receiver, view } => Ok(LiveJoin::Bootstrap {
                frames: self.cut(&view)?.1,
                live: LiveSubscription { receiver },
            }),
            Resume::LiveOnly { receiver } => Ok(LiveJoin::Replay {
                frames: Vec::new(),
                live: LiveSubscription { receiver },
            }),
            Resume::Replay { receiver, frames } => Ok(LiveJoin::Replay {
                // A retained frame's bytes were validated as UTF-8 when it was
                // encoded, so this round-trip is exact.
                frames: frames
                    .iter()
                    .map(|frame| frame.wire.as_str().to_owned())
                    .collect(),
                live: LiveSubscription { receiver },
            }),
            Resume::Reset(reason) => Ok(LiveJoin::Reset(reason)),
        }
    }

    /// Captures a fresh snapshot cut for a base-less client: the cut's
    /// revision and its encoded snapshot frames.
    ///
    /// # Errors
    ///
    /// Returns [`LiveViewError`] when the snapshot cut cannot be represented or
    /// paged inside its budget.
    pub(crate) fn snapshot_cut(&self) -> Result<(u64, Vec<String>), LiveViewError> {
        let (_receiver, view) = self.shared.bootstrap();
        self.cut(&view)
    }

    /// The revision and encoded snapshot frames of one captured view.
    fn cut(&self, view: &SubjectView) -> Result<(u64, Vec<String>), LiveViewError> {
        Ok(match view {
            SubjectView::Run(view) => (view.revision.get(), snapshot_frames(view)?),
            SubjectView::Sweep(view) => (
                view.revision.get(),
                sweep_snapshot_frames(self.shared.identity(), view)?,
            ),
        })
    }
}

impl LiveObservation for LiveProjection {
    fn on_run_started(&self, event: &RunStartedObservation) {
        self.shared
            .apply_event(&RunEventV2::RunStarted(RunStartedV2 {
                protocol_version: PROTOCOL_V2,
                event: RunEventKindV2::RunStarted,
                sequence: event.sequence,
                benchmark_id: event.benchmark_id.clone(),
                started_at_ns: event.started_at_ns,
            }));
    }

    fn on_phase_state(&self, event: &PhaseStateV2) {
        self.shared
            .apply_event(&RunEventV2::PhaseState(event.clone()));
    }

    fn on_phase_progress(&self, event: &PhaseProgressV2) {
        self.shared
            .apply_event(&RunEventV2::PhaseProgress(event.clone()));
    }

    fn on_metrics_snapshot(&self, event: &MetricsSnapshotV2) {
        self.shared
            .apply_event(&RunEventV2::MetricsSnapshot(event.clone()));
    }

    fn on_live_metrics(&self, event: &LiveMetricsV2) {
        self.shared
            .apply_event(&RunEventV2::LiveMetrics(event.clone()));
    }

    fn on_worker_status(&self, event: &WorkerStatusV2) {
        self.shared
            .apply_event(&RunEventV2::WorkerStatus(event.clone()));
    }

    fn on_gpu_telemetry(&self, event: &GpuTelemetryV2) {
        self.shared
            .apply_event(&RunEventV2::GpuTelemetry(event.clone()));
    }

    fn on_terminal(&self, terminal: ObservedTerminal) {
        // The terminal carries its own producer sequence, so coverage includes
        // it rather than stopping at the last pre-terminal observation. The
        // host reports the verified outcome via `finalize`.
        self.shared
            .apply_event(&RunEventV2::RunTerminal(RunTerminalV2 {
                protocol_version: PROTOCOL_V2,
                event: RunEventKindV2::RunTerminal,
                sequence: terminal.sequence,
                benchmark_id: None,
                outcome: terminal.outcome,
                success: terminal.success,
                report_path: None,
                summary_observation: None,
                stage: None,
                errors: Vec::new(),
                diagnostic_artifacts: Vec::new(),
                run_metadata: Default::default(),
            }));
    }

    fn on_observation_loss(&self, _loss: ObservationLoss) {
        self.shared.mark_lossy();
    }

    fn finalize(&self, success: bool) {
        self.shared.finalize(success);
    }
}

/// The versioned snapshot body shared by the local server's
/// `GET .../snapshot` and the distributed controller's `GET /live-view`.
///
/// One shape, one owner: a second hand-rolled assembly of the same JSON would
/// drift from the WS bootstrap the browser installs.
///
/// # Errors
///
/// Returns [`LiveViewError`] when the cut cannot be represented or paged inside
/// its budget, or when the projection requires a resync instead of serving a
/// cut.
pub(crate) fn snapshot_body(projection: &LiveProjection) -> Result<String, LiveViewError> {
    snapshot_body_with_cut(projection, || projection.snapshot_cut())
}

// The capture closure makes the cursor/frame atomicity regression deterministic
// without relying on a background timing race.
fn snapshot_body_with_cut(
    projection: &LiveProjection,
    snapshot_cut: impl FnOnce() -> Result<(u64, Vec<String>), LiveViewError>,
) -> Result<String, LiveViewError> {
    let identity = projection.identity().clone();
    let (cursor, frames) = snapshot_cut()?;
    Ok(format!(
        "{{\"schema\":{schema},\"identity\":{identity},\"cursor\":\"{cursor}\",\"frames\":[{frames}]}}",
        schema = serde_json::Value::from(LIVE_VIEW_SCHEMA),
        identity = serde_json::to_string(&identity).unwrap_or_else(|_| "null".to_owned()),
        cursor = cursor,
        frames = frames.join(","),
    ))
}

/// The Prometheus text exposition of the projection's run metrics.
///
/// This is the body of `GET /metrics`, shared by the local API listener and
/// the distributed controller's API so both serve the same bytes.
pub(crate) fn prometheus_body(projection: &LiveProjection) -> String {
    prometheus::format_as_prometheus(
        &prometheus::visible_rows(&projection.metric_rows()),
        projection.info_labels(),
    )
}

/// The encoded snapshot frames for a sweep view.
///
/// Cells and trials page greedily behind the singleton facts. Only a row that
/// cannot fit even an otherwise empty part is omitted and marked through
/// `coverage.lossy`, matching the run projection. Both the HTTP snapshot and
/// the sweep socket send exactly these frames, so a page installed from either
/// is the same cut.
///
/// # Errors
///
/// [`LiveViewError::Oversize`] when a singleton or encoded frame exceeds the
/// part budget.
pub(crate) fn sweep_snapshot_frames(
    identity: &LiveIdentity,
    view: &aiperf_results::live_view::sweep::SweepView,
) -> Result<Vec<String>, LiveViewError> {
    let cursor = view.revision;
    let parts = pack_sweep_parts(view)?;
    let parts_total = u32::try_from(parts.len()).map_err(|_| LiveViewError::BoundExceeded {
        bound: "snapshot parts",
    })?;
    let mut coverage = view.coverage.clone();
    coverage.lossy |= parts.iter().any(|part| part.coverage.lossy);
    let mut frames = Vec::with_capacity(parts.len() + 2);
    frames.push(LiveFrame::SnapshotBegin(SnapshotBegin {
        schema: LIVE_VIEW_SCHEMA.to_owned(),
        identity: identity.clone(),
        cursor,
        coverage,
        parts_total,
    }));
    for (index, part) in parts.into_iter().enumerate() {
        frames.push(LiveFrame::SnapshotPart(SnapshotPart {
            index: index as u32,
            payload: SnapshotPayload::Sweep {
                view: Box::new(part),
            },
        }));
    }
    frames.push(LiveFrame::SnapshotEnd(SnapshotEnd { cursor }));
    let mut encoded = Vec::with_capacity(frames.len());
    for frame in &frames {
        let bytes = frame.encode()?;
        // The encoder emits JSON, so its bytes are UTF-8 by construction. If
        // that ever stops holding, fail closed: substituting a placeholder
        // would hand the subscriber a frame that decodes as valid JSON meaning
        // "nothing", turning a fault into a silently empty view.
        let text = String::from_utf8(bytes).map_err(|error| LiveViewError::Unrepresentable {
            detail: format!("an encoded live frame is not UTF-8: {error}"),
        })?;
        // The encoder enforces the diff-frame cap; a snapshot frame is held
        // to its own contract cap, as the run projection's frames are.
        if text.len() > MAX_SNAPSHOT_PART_BYTES {
            return Err(LiveViewError::Oversize {
                bytes: text.len(),
                limit: MAX_SNAPSHOT_PART_BYTES,
            });
        }
        encoded.push(text);
    }
    Ok(encoded)
}

/// Pages one sweep view into bounded parts: part 0 carries the singleton
/// facts, then cells and trials pack greedily behind it in deterministic
/// (BTreeMap) order.
///
/// The run projection has paged its snapshot since it had one; the sweep path
/// shipped as a single hard-coded part, so a sweep whose view outgrew one
/// frame could not serve a snapshot at all — and a real sweep outgrows it at a
/// handful of cells, because each cell carries its trial's whole headline
/// (several hundred metric values) and its own aggregate of the same. The
/// client already assembles a multi-part sweep cut
/// (`assembleSweepSnapshot`), so this is the missing half.
fn pack_sweep_parts(view: &SweepView) -> Result<Vec<SweepView>, LiveViewError> {
    let content_budget = MAX_SNAPSHOT_PART_BYTES - SNAPSHOT_PACK_MARGIN_BYTES;
    let mut first = fresh_sweep_part(&view.identity, view.revision);
    first.meta = view.meta.clone();
    first.spec = view.spec.clone();
    first.verdict = view.verdict.clone();
    first.host_observed_best = view.host_observed_best.clone();
    first.params = view.params.clone();
    first.order = view.order.clone();
    first.trials_per_cell = view.trials_per_cell;
    first.finished = view.finished;
    first.cooldown_seconds = view.cooldown_seconds;
    first.coverage = view.coverage.clone();

    let mut parts: Vec<SweepView> = Vec::new();
    let mut current = first;
    let mut current_bytes = encoded_len(&current)?;
    // Every part after the first starts as this identity-and-revision shell,
    // so a row that cannot fit beside it cannot fit any part.
    let fresh_part_bytes = encoded_len(&fresh_sweep_part(&view.identity, view.revision))?;

    macro_rules! pack_section {
        ($field:ident) => {
            for (key, row) in &view.$field {
                let row_bytes = encoded_entry_len(stringify!($field), key, row)?;
                if fresh_part_bytes + row_bytes > content_budget {
                    // Omit only the indivisible row. The snapshot header and
                    // this part both report the loss to the client.
                    current.coverage.lossy = true;
                    continue;
                }
                if current_bytes + row_bytes > content_budget {
                    // The row fits a fresh part, so page rather than omit it;
                    // this also flushes a singleton-only first part.
                    parts.push(std::mem::replace(
                        &mut current,
                        fresh_sweep_part(&view.identity, view.revision),
                    ));
                    current_bytes = fresh_part_bytes;
                }
                current_bytes += row_bytes;
                current.$field.insert(key.clone(), row.clone());
            }
        };
    }
    pack_section!(cells);
    pack_section!(trials);

    parts.push(current);
    if parts.len() > MAX_SNAPSHOT_PARTS as usize {
        return Err(LiveViewError::BoundExceeded {
            bound: "snapshot parts",
        });
    }
    // The parts are encoded into their shipped frames by
    // `sweep_snapshot_frames`, which refuses an oversized part there.
    // Re-encoding a clone of every part here would only repeat that check on a
    // second copy of the same bytes.
    Ok(parts)
}

fn fresh_sweep_part(identity: &LiveIdentity, revision: DecimalU64) -> SweepView {
    let mut part = SweepView::new(identity.clone());
    part.revision = revision;
    part
}

/// What a joining subscriber is owed: the frames to send first, then the live
/// receiver.
pub(crate) enum LiveJoin {
    /// A fresh snapshot (`snapshot_begin` → parts → `snapshot_end`), then live.
    Bootstrap {
        frames: Vec<String>,
        live: LiveSubscription,
    },
    /// The retained diff chain from the client's base cursor, then live. A
    /// client already at the current revision gets an empty chain.
    Replay {
        frames: Vec<String>,
        live: LiveSubscription,
    },
    /// The cursor cannot be served; the client must discard and resnapshot.
    Reset(ResyncReason),
}

/// One subscriber's bounded live receiver. A lagging subscriber is reported,
/// never allowed to stall ingestion.
pub(crate) struct LiveSubscription {
    receiver: tokio::sync::broadcast::Receiver<Arc<Prepared>>,
}

/// The next live receipt for a subscriber.
pub(crate) enum LiveFrameReceipt {
    /// An encoded frame; `is_reset` frames end the subscription after sending.
    ///
    /// The body is handed over as a shared, already-UTF-8 handle, so fanning
    /// one published frame out to every subscriber costs a refcount bump rather
    /// than a copy of a body that can run to the frame budget.
    Frame { wire: Utf8Bytes, is_reset: bool },
    /// The subscriber fell behind the bounded ring; resynchronize it.
    Lagged,
    /// The publisher is gone.
    Closed,
}

impl LiveSubscription {
    pub(crate) async fn recv(&mut self) -> LiveFrameReceipt {
        match self.receiver.recv().await {
            Ok(prepared) => LiveFrameReceipt::Frame {
                wire: prepared.wire.clone(),
                is_reset: prepared.is_reset,
            },
            Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => LiveFrameReceipt::Lagged,
            Err(tokio::sync::broadcast::error::RecvError::Closed) => LiveFrameReceipt::Closed,
        }
    }
}

/// Bound a snapshot-unavailable detail before it reaches either wire surface.
/// Serde applies the final JSON escaping, so a bounded input stays bounded.
pub(crate) fn bounded_snapshot_detail(error: &LiveViewError) -> String {
    let rendered = match error {
        LiveViewError::Unrepresentable { detail } => detail.clone(),
        other => other.to_string(),
    };
    aiperf_results::live_view::value::bounded_diagnostic_text(
        &aiperf_core::model::exchange::redact::redact_diagnostic(rendered),
    )
}

/// Bound the complete user-facing snapshot-unavailable detail, including its
/// explanatory prefix, before it reaches either wire surface.
pub(crate) fn snapshot_unavailable_detail(error: &LiveViewError) -> String {
    let rendered = match error {
        LiveViewError::Unrepresentable { detail } => {
            format!("the snapshot is unavailable: {detail}")
        }
        other => format!("the snapshot is unavailable: {other}"),
    };
    aiperf_results::live_view::value::bounded_diagnostic_text(
        &aiperf_core::model::exchange::redact::redact_diagnostic(rendered),
    )
}

/// The typed refusal a subscriber receives when its snapshot cut cannot be
/// served inside the frame budget, even after bounded degradation.
pub(crate) fn snapshot_unavailable_refusal(error: &LiveViewError) -> LiveFrame {
    LiveFrame::Refusal(RefusalFrame {
        schema: LIVE_VIEW_SCHEMA.to_owned(),
        reason: ResyncReason::SnapshotUnavailable,
        detail: Some(snapshot_unavailable_detail(error)),
    })
}

/// Serves one already-upgraded, subprotocol-negotiated live-view WebSocket:
/// the bootstrap plan (snapshot, replay, or a typed reset), then live diffs
/// until the client leaves, lags, or the publisher stops. The stream is
/// read-only — a client application frame closes it — and a disconnect never
/// affects the run. Shared by the local server and the distributed
/// controller's `/ws` surface.
pub(crate) async fn serve_live_view_websocket(
    projection: &LiveProjection,
    socket: &mut tokio_tungstenite::WebSocketStream<TokioIo<hyper::upgrade::Upgraded>>,
    base: Option<u64>,
) {
    use futures::StreamExt as _;

    let mut subscription = match projection.join(base) {
        Ok(LiveJoin::Bootstrap { frames, live }) | Ok(LiveJoin::Replay { frames, live }) => {
            for frame in frames {
                if send_text(socket, Utf8Bytes::from(frame)).await.is_err() {
                    return;
                }
            }
            live
        }
        Ok(LiveJoin::Reset(reason)) => {
            let reset = LiveFrame::Reset(ResetFrame {
                schema: LIVE_VIEW_SCHEMA.to_owned(),
                identity: projection.identity().clone(),
                reason,
            });
            if let Ok(bytes) = reset.encode() {
                let _ = send_text(
                    socket,
                    Utf8Bytes::from(String::from_utf8_lossy(&bytes).into_owned()),
                )
                .await;
            }
            let _ = tokio::time::timeout(WRITE_TIMEOUT, socket.close(None)).await;
            return;
        }
        Err(error) => {
            // A cut that still cannot be encoded after bounded degradation
            // refuses with its actual cause, never a fictitious cursor expiry.
            tracing::warn!(
                error = bounded_snapshot_detail(&error),
                "the live view snapshot is unavailable"
            );
            let refusal = snapshot_unavailable_refusal(&error);
            if let Ok(bytes) = refusal.encode() {
                let _ = send_text(
                    socket,
                    Utf8Bytes::from(String::from_utf8_lossy(&bytes).into_owned()),
                )
                .await;
            }
            let _ = tokio::time::timeout(WRITE_TIMEOUT, socket.close(None)).await;
            return;
        }
    };

    loop {
        tokio::select! {
            incoming = socket.next() => match incoming {
                None | Some(Ok(Message::Close(_))) => return,
                Some(Ok(Message::Ping(payload))) => {
                    if send(socket, Message::Pong(payload)).await.is_err() {
                        return;
                    }
                }
                // The read-only projection stream admits no client
                // application frames — never a control or a cancel.
                Some(Ok(Message::Text(_)) | Ok(Message::Binary(_))) => {
                    let _ = socket
                        .close(Some(tokio_tungstenite::tungstenite::protocol::CloseFrame {
                            code: tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode::Unsupported,
                            reason: "read-only stream".into(),
                        }))
                        .await;
                    return;
                }
                Some(Ok(_)) => {}
                Some(Err(_)) => return,
            },
            receipt = subscription.recv() => match receipt {
                LiveFrameReceipt::Frame { wire, is_reset } => {
                    if send_text(socket, wire).await.is_err() {
                        return;
                    }
                    if is_reset {
                        let _ = tokio::time::timeout(WRITE_TIMEOUT, socket.close(None)).await;
                        return;
                    }
                }
                LiveFrameReceipt::Lagged => {
                    // A slow subscriber missed frames: resynchronize it
                    // instead of ever letting it stall the reducer.
                    let reset = LiveFrame::Reset(ResetFrame {
                        schema: LIVE_VIEW_SCHEMA.to_owned(),
                        identity: projection.identity().clone(),
                        reason: ResyncReason::CursorExpired,
                    });
                    if let Ok(bytes) = reset.encode() {
                        let _ = send_text(socket, Utf8Bytes::from(String::from_utf8_lossy(&bytes).into_owned())).await;
                    }
                    let _ = tokio::time::timeout(WRITE_TIMEOUT, socket.close(None)).await;
                    return;
                }
                LiveFrameReceipt::Closed => return,
            },
        }
    }
}

/// The id is embedded raw in the served paths, so it must be URL-unreserved:
/// never a path, never a percent-encoded string.
fn validate_served_id(id: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        !id.is_empty()
            && id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '~')),
        "live view identity id must be non-empty and URL-unreserved ([A-Za-z0-9._~-])"
    );
    Ok(())
}

fn collection_of(subject: SubjectKind) -> &'static str {
    match subject {
        SubjectKind::Run => "runs",
        SubjectKind::Sweep => "sweeps",
    }
}

/// Server-thread readiness and lifecycle observation channels.
struct ServeSignals {
    ready: std::sync::mpsc::SyncSender<Result<u16, String>>,
    hold_started: std::sync::mpsc::SyncSender<i64>,
}

/// The server thread's entry point: its own tokio runtime, the exact bind,
/// and the accept loop. Bind/readiness failures travel back over `ready`.
fn serve(options: ServeOptions) {
    let ServeOptions {
        host,
        port,
        shared,
        results,
        completion,
        post_complete_grace,
        stopped,
        signals,
    } = options;
    // This thread and everything it spawns exist only to observe a run that
    // another owner cancels: they must never take SIGINT/SIGTERM's default
    // action. The mask is blocked here, on the server's own thread, rather
    // than in `start_with_info_labels`, because the caller owns its main
    // thread's signal disposition. `profile` starts this server before its
    // first trial installs the cancellation owner, so this block protects that
    // initial window; on later trials it may be idempotent.
    crate::signals::block_shutdown_signals();
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .on_thread_start(crate::signals::block_shutdown_signals)
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            let _ = signals
                .ready
                .send(Err(format!("create the live web runtime: {error}")));
            return;
        }
    };
    runtime.block_on(serve_with_clock(
        ServeOptions {
            host,
            port,
            shared,
            results,
            completion,
            post_complete_grace,
            stopped,
            signals,
        },
        ResultsClock::Real(aiperf_core::clock::RealClock::from_anchor(
            aiperf_core::clock::process_anchor(),
        )),
    ));
    runtime.shutdown_timeout(Duration::ZERO);
}

use aiperf_core::clock::Clock as _;

/// Concrete clock dispatch for the production real clock and the test's
/// simulated clock; the clock traits are intentionally not Rc-erased here.
#[derive(Clone)]
enum ResultsClock {
    Real(std::rc::Rc<aiperf_core::clock::RealClock>),
    #[cfg(test)]
    Sim(std::rc::Rc<aiperf_core::clock::SimClock>),
}

impl ResultsClock {
    fn now_ns(&self) -> i64 {
        match self {
            Self::Real(clock) => clock.now_ns(),
            #[cfg(test)]
            Self::Sim(clock) => clock.now_ns(),
        }
    }

    fn sleep(self, duration_ns: i64) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
        match self {
            Self::Real(clock) => clock.sleep(duration_ns),
            #[cfg(test)]
            Self::Sim(clock) => clock.sleep(duration_ns),
        }
    }

    fn sleep_until(
        self,
        deadline_ns: i64,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
        match self {
            Self::Real(clock) => clock.sleep_until(deadline_ns),
            #[cfg(test)]
            Self::Sim(clock) => clock.sleep_until(deadline_ns),
        }
    }
}

struct ServeOptions {
    host: String,
    port: u16,
    shared: Arc<Shared>,
    results: Option<Arc<crate::local_results::ResultsService>>,
    completion: Arc<ListenerCompletion>,
    post_complete_grace: Duration,
    stopped: tokio::sync::oneshot::Receiver<()>,
    signals: ServeSignals,
}

/// The accept loop parameterized by its clock. Production passes RealClock;
/// tests drive the identical loop with SimClock and explicit deadline events.
async fn serve_with_clock(options: ServeOptions, clock: ResultsClock) {
    let ServeOptions {
        host,
        port,
        shared,
        results,
        completion,
        post_complete_grace,
        mut stopped,
        signals,
    } = options;
    let listener = match tokio::net::TcpListener::bind((host.as_str(), port)).await {
        Ok(listener) => listener,
        Err(error) => {
            let _ = signals.ready.send(Err(format!(
                "bind the live web listener on {host}:{port}: {error}"
            )));
            return;
        }
    };
    let bound_port = match listener.local_addr() {
        Ok(address) => address.port(),
        Err(error) => {
            let _ = signals
                .ready
                .send(Err(format!("inspect the live web listener: {error}")));
            return;
        }
    };
    let ctx = match ServerCtx::new(&host, bound_port, shared, results) {
        Ok(ctx) => Arc::new(ctx),
        Err(error) => {
            let _ = signals
                .ready
                .send(Err(format!("configure the live web server: {error:#}")));
            return;
        }
    };
    let _ = signals.ready.send(Ok(bound_port));
    let mut connections = tokio::task::JoinSet::new();
    let mut stop_seen = false;
    let mut hold_deadline_ns = None;
    let mut hold_sleep: std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> =
        Box::pin(std::future::pending());
    loop {
        let connection = tokio::select! {
            _ = &mut stopped, if !stop_seen => {
                stop_seen = true;
                // Keep accepting new connections through publication grace.
                // An interrupted reporting path never finalized the service
                // and therefore closes immediately instead.
                let remaining_ns = ctx.results.as_ref()
                    .and_then(|results| results.grace_remaining_ns(clock.now_ns(), post_complete_grace))
                    .or_else(|| completion.grace_remaining_ns(clock.now_ns(), post_complete_grace))
                    .unwrap_or(0);
                if remaining_ns > 0 {
                    let deadline = clock.now_ns().saturating_add(remaining_ns);
                    hold_deadline_ns = Some(deadline);
                    hold_sleep = clock.clone().sleep_until(deadline);
                    let _ = signals.hold_started.send(deadline);
                    tracing::info!(
                        grace_seconds = remaining_ns as f64 / 1_000_000_000.0,
                        "holding API listener open for polling clients to observe terminal status"
                    );
                    continue;
                }
                break;
            },
            _ = &mut hold_sleep, if hold_deadline_ns.is_some() => break,
            connection = listener.accept() => connection,
            _ = connections.join_next(), if !connections.is_empty() => continue,
        };
        let (stream, _) = match connection {
            Ok(connection) => connection,
            Err(error) => {
                tracing::warn!(%error, "accept a live web connection");
                continue;
            }
        };
        let ctx = Arc::clone(&ctx);
        connections.spawn(async move {
            let service = hyper::service::service_fn(move |request| {
                let ctx = Arc::clone(&ctx);
                async move { Ok::<_, std::convert::Infallible>(route(ctx, request).await) }
            });
            let _ = hyper::server::conn::http1::Builder::new()
                .serve_connection(TokioIo::new(stream), service)
                .with_upgrades()
                .await;
        });
    }
    // Drain briefly, then abort what is left: the server is not a daemon
    // and must not keep the CLI alive for a lingering browser tab.
    let drain = clock
        .clone()
        .sleep(SHUTDOWN_DRAIN.as_nanos().min(i64::MAX as u128) as i64);
    tokio::pin!(drain);
    tokio::select! {
        _ = drain => {},
        _ = async {
            while connections.join_next().await.is_some() {}
        } => {}
    };
    connections.abort_all();
}

/// The per-server request context: the projection, the admitted Host/Origin
/// sets, and the CSP.
struct ServerCtx {
    shared: Arc<Shared>,
    results: Option<Arc<crate::local_results::ResultsService>>,
    /// The bind the listener actually holds, port resolved: the authority rule
    /// the `Host`/`Origin` guards apply.
    bind: crate::common::web_bind::WebBind,
    /// The restrictive CSP carried on every response.
    csp: hyper::header::HeaderValue,
    /// The run page path (`/runs/<id>` or `/sweeps/<id>`).
    page_path: String,
}

impl ServerCtx {
    fn new(
        host: &str,
        port: u16,
        shared: Arc<Shared>,
        results: Option<Arc<crate::local_results::ResultsService>>,
    ) -> anyhow::Result<Self> {
        let bind = crate::common::web_bind::WebBind {
            host: host.to_owned(),
            port,
        };
        let origins = bind
            .admitted_hosts()
            .iter()
            .map(|host| format!("http://{host}"))
            .collect::<Vec<_>>();
        let csp = content_security_policy(&origins)?;
        let identity = shared.identity().clone();
        let collection = collection_of(identity.subject);
        Ok(Self {
            page_path: format!("/{collection}/{}", identity.id),
            shared,
            results,
            bind,
            csp,
        })
    }

    fn host_allowed(&self, request: &Request<Incoming>) -> bool {
        self.request_host(request)
            .is_some_and(|host| self.bind.admits_authority(host))
    }

    /// The request's `Host` header, when it is present and readable.
    fn request_host<'a>(&self, request: &'a Request<Incoming>) -> Option<&'a str> {
        request
            .headers()
            .get(hyper::header::HOST)
            .and_then(|value| value.to_str().ok())
    }

    /// A browser WebSocket always sends an `Origin`; a foreign one is
    /// refused. An absent origin is a non-browser client and is admitted:
    /// the surface is read-only.
    fn origin_allowed(&self, request: &Request<Incoming>) -> bool {
        websocket_origin_allowed(request, &self.bind)
    }
}

/// Apply the local live Web's Host/Origin admission rule to another read-only
/// WebSocket surface.
///
/// WebSockets are not covered by CORS. A browser can therefore read a
/// localhost stream from a foreign page unless the server checks `Origin`
/// itself. Missing `Origin` remains valid for non-browser clients. A missing,
/// malformed, or repeated `Host`/`Origin` is not treated as missing browser
/// metadata: it fails closed.
pub(crate) fn websocket_origin_allowed<B>(
    request: &Request<B>,
    bind: &crate::common::web_bind::WebBind,
) -> bool {
    let mut hosts = request.headers().get_all(hyper::header::HOST).iter();
    let Some(host) = hosts.next().and_then(|value| value.to_str().ok()) else {
        return false;
    };
    if hosts.next().is_some() {
        return false;
    }
    let mut origins = request.headers().get_all(hyper::header::ORIGIN).iter();
    let Some(origin) = origins.next() else {
        return true;
    };
    if origins.next().is_some() {
        return false;
    }
    origin
        .to_str()
        .ok()
        .is_some_and(|origin| bind.admits_origin(origin, host))
}

/// The restrictive CSP on every response: same-origin everything, WebSocket
/// only to the admitted origins, no framing, no base-tag override. The SPA's
/// one inline `<script type="importmap">` is allowlisted by its exact SHA-256
/// (computed from the embedded bytes at startup, so browser-side asset edits
/// re-hash automatically) rather than `unsafe-inline` for scripts.
pub(crate) fn content_security_policy(
    origins: &[String],
) -> anyhow::Result<hyper::header::HeaderValue> {
    let script_src = match importmap_sha256() {
        Some(hash) => format!("script-src 'self' 'sha256-{hash}'"),
        // The import map is a fixed embedded asset; if it ever stops parsing,
        // fall back to strict 'self' — the page loses its import map loudly
        // in the browser console, never silently insecurely.
        None => "script-src 'self'".to_owned(),
    };
    // CSP's `host-source` grammar has no bracketed IPv6 literal, so a
    // `ws://[::1]:port` source is rejected as malformed and silently ignored:
    // it protects nothing and warns in the browser console on every page load.
    // A page loaded over an IPv6 loopback literal is covered by `'self'`, which
    // matches a WebSocket to the page's own origin. Bracketed hosts stay in the
    // Host/Origin allowlist — they are legitimate spellings when the server is
    // bound to an IPv6 literal — they just cannot be expressed here.
    let connect = origins
        .iter()
        .filter(|origin| !origin.contains("//["))
        .map(|origin| format!(" ws{}", origin.strip_prefix("http").unwrap_or(origin)))
        .collect::<String>();
    let value = format!(
        "default-src 'self'; {script_src}; style-src 'self' 'unsafe-inline'; \
         connect-src 'self'{connect}; img-src 'self' data:; frame-ancestors 'none'; \
         base-uri 'none'"
    );
    hyper::header::HeaderValue::from_str(&value).map_err(|error| {
        anyhow::anyhow!("the computed content-security-policy is not a header value: {error}")
    })
}

/// The base64 SHA-256 of the embedded index page's inline import-map script
/// body, exactly as served (CSP hash sources are byte-exact).
fn importmap_sha256() -> Option<String> {
    use base64::Engine as _;
    use sha2::Digest as _;
    const OPEN: &str = "<script type=\"importmap\">";
    let html = std::str::from_utf8(assets::index_html()).ok()?;
    let start = html.find(OPEN)? + OPEN.len();
    let end = html[start..].find("</script>")? + start;
    let digest = sha2::Sha256::digest(html.as_bytes().get(start..end)?);
    Some(base64::engine::general_purpose::STANDARD.encode(digest))
}

/// The request router: method gate, exact Host guard, then the page/asset,
/// snapshot, WebSocket, and health routes.
async fn route(ctx: Arc<ServerCtx>, request: Request<Incoming>) -> Response<LiveBody> {
    let method = request.method().clone();
    if !matches!(method, hyper::Method::GET | hyper::Method::HEAD) {
        return json_response(
            &ctx,
            Response::builder()
                .status(StatusCode::METHOD_NOT_ALLOWED)
                .header("allow", "GET, HEAD"),
            json_bytes(br#"{"error":"method not allowed"}"#),
        );
    }
    if !ctx.host_allowed(&request) {
        return json_response(
            &ctx,
            Response::builder().status(StatusCode::FORBIDDEN),
            json_bytes(br#"{"error":"forbidden_host"}"#),
        );
    }
    let path = request.uri().path().to_owned();
    let identity_id = ctx.shared.identity().id.clone();

    if let Some(results) = &ctx.results
        && let Some(mut response) = results.respond(&method, &path, request.headers()).await
    {
        response
            .headers_mut()
            .insert(hyper::header::CONTENT_SECURITY_POLICY, ctx.csp.clone());
        return response;
    }

    if path == "/healthz" {
        return json_response(
            &ctx,
            Response::builder().status(StatusCode::OK),
            json_bytes(br#"{"status":"ok"}"#),
        );
    }
    // `GET /metrics`: the Prometheus text exposition of the run's live
    // metrics, the scrape target the oracle's API listener serves. A sweep
    // projection has no run identity to describe, so it stays a 404.
    if path == "/metrics" {
        if ctx.shared.identity().subject != SubjectKind::Run {
            return not_found(&ctx);
        }
        let body = prometheus_body(&LiveProjection::from_shared(&ctx.shared));
        return bytes_response(
            &ctx,
            &method,
            StatusCode::OK,
            "text/plain; charset=utf-8",
            Bytes::from(body),
            true,
        );
    }
    if matches!(path.as_str(), "/" | "/dashboard" | "/dashboard/") {
        return finalize(
            &ctx,
            Response::builder()
                .status(StatusCode::PERMANENT_REDIRECT)
                .header("location", ctx.page_path.clone()),
            Bytes::new(),
        );
    }
    // `/api/live/<runs|sweeps>/<id>/<snapshot|ws>`: the subject is parsed
    // generically so a wrong identity is answered with the *typed* refusal
    // the browser renders terminally, not a bare 404 it would retry forever.
    if let Some(rest) = path.strip_prefix("/api/live/") {
        let parts: Vec<&str> = rest.split('/').collect();
        if let [collection, id, leaf] = parts.as_slice()
            && matches!(*collection, "runs" | "sweeps")
        {
            let subject = if *collection == "runs" {
                SubjectKind::Run
            } else {
                SubjectKind::Sweep
            };
            match *leaf {
                "snapshot" => return snapshot_response(&ctx, &method, subject, id),
                "ws" => return websocket_response(ctx, request, subject, id).await,
                _ => return not_found(&ctx),
            }
        }
        return not_found(&ctx);
    }
    if let Some(rest) = path.strip_prefix("/dashboard/") {
        return asset_response(&ctx, &method, rest);
    }
    for prefix in ["/runs/", "/sweeps/"] {
        if let Some(rest) = path.strip_prefix(prefix) {
            if rest == identity_id {
                return page_response(&ctx, &method);
            }
            if let Some(asset) = assets::find_asset(rest) {
                return asset_bytes_response(&ctx, &method, asset);
            }
            // A well-formed page path for a different id still gets the SPA:
            // its projection WebSocket is then refused with the typed
            // identity_mismatch the browser renders terminally. Anything
            // path-like (a nested or dotted unknown name) is a plain 404.
            if !rest.is_empty() && !rest.contains('/') && !rest.contains('.') {
                return page_response(&ctx, &method);
            }
            return not_found(&ctx);
        }
    }
    not_found(&ctx)
}

/// The SPA entry page.
fn page_response(ctx: &Arc<ServerCtx>, method: &hyper::Method) -> Response<LiveBody> {
    bytes_response(
        ctx,
        method,
        StatusCode::OK,
        "text/html; charset=utf-8",
        Bytes::from_static(assets::index_html()),
        false,
    )
}

/// One embedded asset below `/dashboard/` or below the page's own prefix.
fn asset_response(ctx: &Arc<ServerCtx>, method: &hyper::Method, rest: &str) -> Response<LiveBody> {
    match assets::find_asset(rest) {
        Some(asset) => asset_bytes_response(ctx, method, asset),
        None => not_found(ctx),
    }
}

fn asset_bytes_response(
    ctx: &Arc<ServerCtx>,
    method: &hyper::Method,
    asset: &'static assets::DashboardAsset,
) -> Response<LiveBody> {
    bytes_response(
        ctx,
        method,
        StatusCode::OK,
        asset.content_type,
        Bytes::from_static(asset.bytes),
        false,
    )
}

/// The versioned snapshot GET: the same frame sequence a WebSocket bootstrap
/// sends, as one JSON document with `Cache-Control: no-store`. A subject the
/// server does not project gets a typed refusal body, not a bare 404.
fn snapshot_response(
    ctx: &Arc<ServerCtx>,
    method: &hyper::Method,
    subject: SubjectKind,
    id: &str,
) -> Response<LiveBody> {
    let identity = ctx.shared.identity();
    if identity.subject != subject || identity.id != id {
        let refusal = LiveFrame::Refusal(RefusalFrame {
            schema: LIVE_VIEW_SCHEMA.to_owned(),
            reason: ResyncReason::IdentityMismatch,
            detail: Some("the requested subject is not this server's projection".to_owned()),
        });
        let body = refusal
            .encode()
            .map(Bytes::from)
            .unwrap_or_else(|_| json_bytes(br#"{"error":"identity_mismatch"}"#));
        return finalize(
            ctx,
            Response::builder()
                .status(StatusCode::NOT_FOUND)
                .header(hyper::header::CONTENT_TYPE, "application/json")
                .header(hyper::header::CACHE_CONTROL, "no-store"),
            body,
        );
    }
    let (_receiver, view) = ctx.shared.bootstrap();
    let (identity, cursor, frames) = match &view {
        SubjectView::Run(view) => (
            serde_json::to_string(&view.identity).unwrap_or_else(|_| "null".to_owned()),
            view.revision.get(),
            snapshot_frames(view),
        ),
        SubjectView::Sweep(view) => (
            serde_json::to_string(&view.identity).unwrap_or_else(|_| "null".to_owned()),
            view.revision.get(),
            sweep_snapshot_frames(ctx.shared.identity(), view),
        ),
    };
    let frames = match frames {
        Ok(frames) => frames,
        Err(error) => {
            // A cut that cannot be encoded within its budget and representation
            // contract refuses explicitly rather than shipping a truncated or
            // unbounded snapshot.
            tracing::warn!(
                error = bounded_snapshot_detail(&error),
                "the live view snapshot could not be encoded"
            );
            let body = json_string(&format!(
                "{{\"error\":\"snapshot_unavailable\",\"detail\":{}}}",
                serde_json::to_string(&bounded_snapshot_detail(&error))
                    .unwrap_or_else(|_| "\"unrepresentable\"".to_owned())
            ));
            return finalize(
                ctx,
                Response::builder()
                    .status(StatusCode::SERVICE_UNAVAILABLE)
                    .header(hyper::header::CONTENT_TYPE, "application/json")
                    .header(hyper::header::CACHE_CONTROL, "no-store"),
                body,
            );
        }
    };
    let body = format!(
        "{{\"schema\":{schema},\"identity\":{identity},\"cursor\":\"{cursor}\",\"frames\":[{frames}]}}",
        schema = serde_json::Value::from(LIVE_VIEW_SCHEMA),
        identity = identity,
        cursor = cursor,
        frames = frames.join(","),
    );
    bytes_response(
        ctx,
        method,
        StatusCode::OK,
        "application/json",
        Bytes::from(body),
        true,
    )
}

/// The WebSocket endpoint. Pre-upgrade refusals are typed JSON (the browser
/// cannot read a failed handshake's body, so anything the page must render
/// terminally — an identity mismatch — is sent as a refusal *frame* after the
/// upgrade instead).
async fn websocket_response(
    ctx: Arc<ServerCtx>,
    request: Request<Incoming>,
    subject: SubjectKind,
    id: &str,
) -> Response<LiveBody> {
    if request.method() != hyper::Method::GET {
        return json_response(
            &ctx,
            Response::builder()
                .status(StatusCode::METHOD_NOT_ALLOWED)
                .header("allow", "GET"),
            json_bytes(br#"{"error":"method not allowed"}"#),
        );
    }
    let headers = request.headers();
    let offered = headers
        .get(hyper::header::SEC_WEBSOCKET_PROTOCOL)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    if !offered
        .split(',')
        .any(|token| token.trim() == LIVE_VIEW_SUBPROTOCOL)
    {
        return json_response(
            &ctx,
            Response::builder().status(StatusCode::BAD_REQUEST),
            json_string(&format!(
                "{{\"error\":\"unsupported_subprotocol\",\"required\":{}}}",
                serde_json::Value::from(LIVE_VIEW_SUBPROTOCOL)
            )),
        );
    }
    if !ctx.origin_allowed(&request) {
        return json_response(
            &ctx,
            Response::builder().status(StatusCode::FORBIDDEN),
            json_bytes(br#"{"error":"forbidden_origin"}"#),
        );
    }
    let Some(key) = headers.get(hyper::header::SEC_WEBSOCKET_KEY).cloned() else {
        return json_response(
            &ctx,
            Response::builder().status(StatusCode::BAD_REQUEST),
            json_bytes(br#"{"error":"missing_websocket_key"}"#),
        );
    };
    let base = match request.uri().query() {
        None | Some("") => None,
        Some(query) => match parse_base_cursor(query) {
            Some(base) => base,
            None => {
                return json_response(
                    &ctx,
                    Response::builder().status(StatusCode::BAD_REQUEST),
                    json_bytes(br#"{"error":"invalid_cursor"}"#),
                );
            }
        },
    };
    // The subscriber cap guards the bounded queues and is checked before the
    // upgrade; a refused identity never occupies a slot because its typed
    // refusal is sent and its socket closed immediately after the upgrade.
    if ctx.shared.subscriber_count() >= MAX_SUBSCRIBERS_PER_PROJECTION {
        return json_response(
            &ctx,
            Response::builder()
                .status(StatusCode::SERVICE_UNAVAILABLE)
                .header("cache-control", "no-store"),
            json_string(&format!(
                "{{\"error\":\"subscriber_limit\",\"limit\":{MAX_SUBSCRIBERS_PER_PROJECTION}}}"
            )),
        );
    }
    let mut request = request;
    let upgrade = hyper::upgrade::on(&mut request);
    let id = id.to_owned();
    let task_ctx = Arc::clone(&ctx);
    tokio::spawn(async move {
        let Ok(upgraded) = upgrade.await else { return };
        let mut config = WebSocketConfig::default();
        // Incoming frames are bounded by the same budget as outgoing ones;
        // the read-only stream admits no application data at all.
        config.max_frame_size = Some(aiperf_results::live_view::bounds::MAX_DIFF_FRAME_BYTES);
        config.max_message_size = Some(aiperf_results::live_view::bounds::MAX_DIFF_FRAME_BYTES);
        config.max_write_buffer_size = 4 * 1024 * 1024;
        let mut socket = tokio_tungstenite::WebSocketStream::from_raw_socket(
            TokioIo::new(upgraded),
            Role::Server,
            Some(config),
        )
        .await;
        serve_websocket(&task_ctx, &mut socket, subject, &id, base).await;
    });
    finalize(
        &ctx,
        Response::builder()
            .status(StatusCode::SWITCHING_PROTOCOLS)
            .header(hyper::header::CONNECTION, "Upgrade")
            .header(hyper::header::UPGRADE, "websocket")
            .header(
                hyper::header::SEC_WEBSOCKET_ACCEPT,
                derive_accept_key(key.as_bytes()),
            )
            .header(hyper::header::SEC_WEBSOCKET_PROTOCOL, LIVE_VIEW_SUBPROTOCOL),
        Bytes::new(),
    )
}

/// Parses the optional `base=<decimal-cursor>` query parameter.
pub(crate) fn parse_base_cursor(query: &str) -> Option<Option<u64>> {
    let mut base = None;
    for pair in query.split('&') {
        let (key, value) = pair.split_once('=')?;
        if key == "base" {
            if base.is_some() || value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            base = Some(value.parse::<u64>().ok()?);
        }
    }
    Some(base)
}

/// One WebSocket connection's lifecycle: a typed refusal for a foreign
/// identity, then the shared bootstrap/live serving routine. A disconnect
/// never affects the run.
async fn serve_websocket(
    ctx: &Arc<ServerCtx>,
    socket: &mut tokio_tungstenite::WebSocketStream<TokioIo<hyper::upgrade::Upgraded>>,
    subject: SubjectKind,
    id: &str,
    base: Option<u64>,
) {
    let identity = ctx.shared.identity();
    if identity.subject != subject || identity.id != id {
        let refusal = LiveFrame::Refusal(RefusalFrame {
            schema: LIVE_VIEW_SCHEMA.to_owned(),
            reason: ResyncReason::IdentityMismatch,
            detail: Some("the requested subject is not this server's projection".to_owned()),
        });
        if let Ok(bytes) = refusal.encode() {
            let _ = send_text(
                socket,
                Utf8Bytes::from(String::from_utf8_lossy(&bytes).into_owned()),
            )
            .await;
        }
        let _ = tokio::time::timeout(WRITE_TIMEOUT, socket.close(None)).await;
        return;
    }

    serve_live_view_websocket(&LiveProjection::from_shared(&ctx.shared), socket, base).await;
}

async fn send_text(
    socket: &mut tokio_tungstenite::WebSocketStream<TokioIo<hyper::upgrade::Upgraded>>,
    text: Utf8Bytes,
) -> Result<(), ()> {
    send(socket, Message::Text(text)).await
}

pub(crate) async fn send(
    socket: &mut tokio_tungstenite::WebSocketStream<TokioIo<hyper::upgrade::Upgraded>>,
    message: Message,
) -> Result<(), ()> {
    use futures::SinkExt as _;
    tokio::time::timeout(WRITE_TIMEOUT, socket.send(message))
        .await
        .map_err(|_| ())?
        .map_err(|_| ())
}

/// Adds the CSP and finishes a response builder with a body whose
/// content-length is the body itself.
fn finalize(
    ctx: &Arc<ServerCtx>,
    builder: http::response::Builder,
    body: Bytes,
) -> Response<LiveBody> {
    finalize_sized(ctx, builder, body.clone(), body.len())
}

/// Adds the CSP and finishes a response builder with an explicit
/// content-length (a HEAD response's empty body still reports the GET
/// length).
fn finalize_sized(
    ctx: &Arc<ServerCtx>,
    builder: http::response::Builder,
    body: Bytes,
    content_length: usize,
) -> Response<LiveBody> {
    builder
        .header(hyper::header::CONTENT_SECURITY_POLICY, ctx.csp.clone())
        .header(hyper::header::CONTENT_LENGTH, content_length)
        .body(crate::local_results::full_body(body))
        .or_internal_error("live web response")
}

fn bytes_response(
    ctx: &Arc<ServerCtx>,
    method: &hyper::Method,
    status: StatusCode,
    content_type: &'static str,
    bytes: Bytes,
    no_store: bool,
) -> Response<LiveBody> {
    let mut builder = Response::builder()
        .status(status)
        .header(hyper::header::CONTENT_TYPE, content_type);
    if no_store {
        builder = builder.header(hyper::header::CACHE_CONTROL, "no-store");
    }
    let length = bytes.len();
    let body = if method == hyper::Method::HEAD {
        Bytes::new()
    } else {
        bytes
    };
    finalize_sized(ctx, builder, body, length)
}

fn not_found(ctx: &Arc<ServerCtx>) -> Response<LiveBody> {
    json_response(
        ctx,
        Response::builder().status(StatusCode::NOT_FOUND),
        json_bytes(br#"{"error":"not found"}"#),
    )
}

/// A JSON-bodied response: `application/json` is part of the wire contract, so
/// it is set here once rather than left to each caller. Every JSON response on
/// this surface (the `/healthz` probe, the Host/Origin/method guards, an
/// unknown path, a pre-upgrade WebSocket refusal) must name its media type, or
/// a strict client parses it as an opaque byte stream.
fn json_response(
    ctx: &Arc<ServerCtx>,
    builder: http::response::Builder,
    body: Bytes,
) -> Response<LiveBody> {
    finalize(
        ctx,
        builder.header(hyper::header::CONTENT_TYPE, "application/json"),
        body,
    )
}

fn json_bytes(bytes: &'static [u8]) -> Bytes {
    Bytes::from_static(bytes)
}

fn json_string(text: &str) -> Bytes {
    Bytes::from(text.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::protocol::runner_v2::event::{PhaseKindV2, PhaseProgressStatsV2};
    use aiperf_results::live_view::bounds::MAX_DIFF_FRAME_BYTES;
    use aiperf_results::live_view::sweep::{
        BestTrial, PlannerVerdict, SweepObservation, SweepReducer, SweepRunOutcome,
    };

    fn sweep_identity(id: &str) -> LiveIdentity {
        LiveIdentity {
            subject: SubjectKind::Sweep,
            id: id.to_owned(),
            incarnation: DecimalU64(1),
        }
    }

    #[test]
    fn websocket_origin_guard_distinguishes_absent_from_malformed_metadata() {
        let bind = crate::common::web_bind::WebBind {
            host: "0.0.0.0".to_owned(),
            port: 9000,
        };
        let without_origin = Request::builder()
            .header(hyper::header::HOST, "localhost:9000")
            .body(())
            .expect("request");
        assert!(websocket_origin_allowed(&without_origin, &bind));

        let same_origin = Request::builder()
            .header(hyper::header::HOST, "localhost:9000")
            .header(hyper::header::ORIGIN, "http://localhost:9000")
            .body(())
            .expect("request");
        assert!(websocket_origin_allowed(&same_origin, &bind));

        let foreign = Request::builder()
            .header(hyper::header::HOST, "localhost:9000")
            .header(hyper::header::ORIGIN, "http://evil.example")
            .body(())
            .expect("request");
        assert!(!websocket_origin_allowed(&foreign, &bind));

        let malformed = Request::builder()
            .header(hyper::header::HOST, "localhost:9000")
            .header(
                hyper::header::ORIGIN,
                hyper::header::HeaderValue::from_bytes(b"\xff").expect("opaque header"),
            )
            .body(())
            .expect("request");
        assert!(
            !websocket_origin_allowed(&malformed, &bind),
            "an unreadable Origin is not an absent Origin"
        );

        let repeated = Request::builder()
            .header(hyper::header::HOST, "localhost:9000")
            .header(hyper::header::ORIGIN, "http://localhost:9000")
            .header(hyper::header::ORIGIN, "http://evil.example")
            .body(())
            .expect("request");
        assert!(!websocket_origin_allowed(&repeated, &bind));
    }

    #[test]
    fn run_identity_bounds_long_ids_with_a_stable_digest() {
        let boundary = "b".repeat(MAX_RUN_IDENTITY_ID_BYTES);
        assert_eq!(run_identity(&boundary).id, boundary);

        let first = format!("shared-prefix-{}", "a".repeat(MAX_RUN_IDENTITY_ID_BYTES));
        let second = format!("shared-prefix-{}", "b".repeat(MAX_RUN_IDENTITY_ID_BYTES));
        let identity = run_identity(&first);
        assert_eq!(identity, run_identity(&first));
        assert_eq!(identity.id.len(), MAX_RUN_IDENTITY_ID_BYTES);
        assert!(identity.id.starts_with("shared-prefix-"));
        let digest = blake3::hash(first.as_bytes()).to_hex();
        assert!(identity.id.ends_with(digest.as_str()));
        assert_ne!(identity.id, run_identity(&second).id);
        assert!(validate_served_id(&identity.id).is_ok());
    }

    fn run_progress(sequence: u64, completed: u64) -> PhaseProgressV2 {
        PhaseProgressV2 {
            protocol_version: PROTOCOL_V2,
            event: RunEventKindV2::PhaseProgress,
            sequence,
            benchmark_id: "bench".to_owned(),
            phase_index: 0,
            phase_name: "profiling".to_owned(),
            phase_kind: PhaseKindV2::Profiling,
            revision: sequence,
            observed_at_ns: 1_700_000_000_000_000_000,
            stats: PhaseProgressStatsV2 {
                requests_sent: 10,
                requests_completed: completed,
                total_expected_requests: Some(10),
                ..PhaseProgressStatsV2::default()
            },
        }
    }

    #[test]
    fn snapshot_cursor_tracks_the_captured_cut_across_a_publication() {
        let projection = LiveProjection::new(
            LiveIdentity {
                subject: SubjectKind::Run,
                id: "run-snapshot-race".to_owned(),
                incarnation: DecimalU64(1),
            },
            prometheus::InfoLabels::new(),
        );
        projection.on_phase_progress(&run_progress(1, 1));

        // Publish exactly where the outer revision read and snapshot cut used
        // to race. The body must describe revision 2, including its content.
        let body = snapshot_body_with_cut(&projection, || {
            projection.on_phase_progress(&run_progress(2, 2));
            projection.snapshot_cut()
        })
        .expect("the interleaved snapshot encodes");
        let snapshot: serde_json::Value =
            serde_json::from_str(&body).expect("the snapshot body is JSON");
        let outer = snapshot["cursor"].as_str().expect("outer cursor");
        assert_eq!(outer, "2");
        let frames = snapshot["frames"].as_array().expect("snapshot frames");
        assert_eq!(frames[0]["frame"], "snapshot_begin");
        assert_eq!(frames[0]["cursor"].as_str(), Some(outer));
        assert_eq!(
            frames.last().expect("snapshot_end")["cursor"].as_str(),
            Some(outer)
        );
        assert_eq!(
            frames[1]["payload"]["view"]["phases"]["0"]["stats"]["requests_completed"],
            2
        );

        // Joining from the installed outer base does not replay the already
        // installed 1 -> 2 update.
        let LiveJoin::Replay { frames, .. } = projection
            .join(Some(outer.parse().expect("decimal cursor")))
            .expect("the captured cursor remains joinable")
        else {
            panic!("a current base joins live without bootstrap frames");
        };
        assert!(frames.is_empty(), "the installed diff is not replayed");

        // A later publication replays exactly once, in order, from that base.
        projection.on_phase_progress(&run_progress(3, 3));
        let LiveJoin::Replay { frames, .. } = projection
            .join(Some(outer.parse().expect("decimal cursor")))
            .expect("the next diff remains retained")
        else {
            panic!("a retained base replays without a new bootstrap");
        };
        assert_eq!(frames.len(), 1);
        let diff: serde_json::Value =
            serde_json::from_str(&frames[0]).expect("the replayed diff is JSON");
        assert_eq!(diff["base_cursor"].as_str(), Some(outer));
        assert_eq!(diff["cursor"], "3");
        assert!(
            diff["batch"]["ops"]
                .as_array()
                .expect("diff ops")
                .iter()
                .any(|op| {
                    op["op"] == "replace_phase" && op["row"]["stats"]["requests_completed"] == 3
                })
        );
    }

    async fn recv_sync<T>(receiver: &std::sync::mpsc::Receiver<T>) -> T {
        for _ in 0..1_000 {
            if let Ok(value) = receiver.try_recv() {
                return value;
            }
            tokio::task::yield_now().await;
        }
        panic!("synchronized event was not observed");
    }

    fn drive_grace_case(grace: Duration, expected_deadline_ns: i64) {
        use aiperf_core::clock::Clock as _;

        let directory = tempfile::tempdir().expect("artifact directory");
        let results = Arc::new(crate::local_results::ResultsService::local(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        ));
        results.set_completed_at_ns_for_test(0);
        let shared = Arc::new(Shared::new(
            run_identity("grace-sim"),
            prometheus::InfoLabels::new(),
        ));
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        let (hold_started_tx, hold_started_rx) = std::sync::mpsc::sync_channel(1);
        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel();
        let clock = std::rc::Rc::new(aiperf_core::clock::SimClock::new());
        let driver = clock.clone();
        let advance = clock.clone();
        let body = async move {
            let server = tokio::task::spawn_local(serve_with_clock(
                ServeOptions {
                    host: "127.0.0.1".to_owned(),
                    port: 0,
                    shared,
                    results: Some(results),
                    completion: Arc::new(ListenerCompletion::new()),
                    post_complete_grace: grace,
                    stopped: stop_rx,
                    signals: ServeSignals {
                        ready: ready_tx,
                        hold_started: hold_started_tx,
                    },
                },
                ResultsClock::Sim(clock),
            ));
            let port = recv_sync(&ready_rx).await.expect("listener ready");
            stop_tx.send(()).expect("stop accepted");
            if expected_deadline_ns == 0 {
                server.await.expect("zero-grace server completes");
                assert!(hold_started_rx.try_recv().is_err());
                assert!(
                    std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).is_err()
                );
                return;
            }
            let deadline = recv_sync(&hold_started_rx).await;
            assert_eq!(deadline, expected_deadline_ns);
            advance.advance_to(deadline - 1);
            assert!(
                !server.is_finished(),
                "the listener retired before its simulated deadline"
            );
            advance.advance_to(deadline);
            server.await.expect("deadline closes the listener");
            assert!(std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).is_err());
        };
        let outcome = driver.drive(Box::pin(body));
        assert!(
            !outcome.deadlocked,
            "the simulated grace case deadlocked before its assertions completed"
        );
    }

    #[test]
    fn zero_grace_has_no_hold_sleeper_and_closes_immediately() {
        drive_grace_case(Duration::ZERO, 0);
    }

    #[test]
    fn one_second_grace_uses_the_exact_simulated_deadline() {
        drive_grace_case(Duration::from_secs(1), 1_000_000_000);
    }

    #[test]
    fn unset_grace_uses_the_five_second_default() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                "unset_grace_uses_the_five_second_default"
            ),
            &[("AIPERF_API_SERVER_POST_COMPLETE_GRACE", None)],
        ) {
            return;
        }
        drive_grace_case(Duration::from_secs(5), 5_000_000_000);
    }

    #[tokio::test]
    async fn results_service_lists_and_downloads_only_safe_published_artifacts() {
        use http_body_util::BodyExt as _;

        let directory = tempfile::tempdir().expect("artifact directory");
        std::fs::write(directory.path().join(".aiperf_results_ready.json"), b"{}")
            .expect("ready marker");
        let report = br#"{"summary":{"start_time":1,"end_time":2,"was_cancelled":false},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":1}}]}}}"#;
        std::fs::write(directory.path().join("profile_export_aiperf.json"), report)
            .expect("report");
        std::fs::create_dir(directory.path().join("checkpoints")).expect("checkpoints");
        std::fs::write(
            directory.path().join("checkpoints/phase.json"),
            b"checkpoint",
        )
        .expect("checkpoint");
        std::fs::create_dir(directory.path().join("logs")).expect("logs");
        std::fs::write(directory.path().join("logs/aiperf.log"), b"private").expect("log");
        let service = Arc::new(crate::local_results::ResultsService::local(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        ));

        let response = service
            .respond(
                &hyper::Method::GET,
                "/api/results/list",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("listing route");
        let (parts, body) = response.into_parts();
        assert_eq!(parts.status, StatusCode::OK);
        let body = body.collect().await.expect("listing body").to_bytes();
        let listing: serde_json::Value = serde_json::from_slice(&body).expect("listing JSON");
        let names = listing["files"]
            .as_array()
            .expect("files")
            .iter()
            .map(|entry| entry["name"].as_str().expect("name"))
            .collect::<Vec<_>>();
        assert_eq!(
            names,
            ["checkpoints/phase.json", "profile_export_aiperf.json"]
        );

        let response = service
            .respond(
                &hyper::Method::GET,
                "/api/results/files/profile_export_aiperf.json",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("download route");
        let (parts, body) = response.into_parts();
        assert_eq!(parts.status, StatusCode::OK);
        assert_eq!(parts.headers["content-type"], "application/json");
        assert_eq!(parts.headers["x-filename"], "profile_export_aiperf.json");
        assert_eq!(
            parts.headers["content-disposition"],
            "attachment; filename=\"profile_export_aiperf.json\""
        );
        assert!(!parts.headers.contains_key("content-encoding"));
        assert_eq!(
            body.collect().await.expect("report body").to_bytes(),
            report.as_slice()
        );

        let mut headers = hyper::HeaderMap::new();
        headers.insert(
            hyper::header::ACCEPT_ENCODING,
            "zstd".parse().expect("header"),
        );
        let response = service
            .respond(
                &hyper::Method::GET,
                "/api/results/files/profile_export_aiperf.json",
                &headers,
            )
            .await
            .expect("compressed route");
        let (parts, body) = response.into_parts();
        assert_eq!(parts.headers["content-encoding"], "zstd");
        let compressed = body.collect().await.expect("compressed body").to_bytes();
        let decoded = zstd::stream::decode_all(compressed.as_ref()).expect("zstd decode");
        assert_eq!(decoded, report.as_slice());

        let response = service
            .respond(
                &hyper::Method::HEAD,
                "/api/results/files/profile_export_aiperf.json",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("HEAD route");
        let (parts, body) = response.into_parts();
        assert_eq!(parts.status, StatusCode::OK);
        assert_eq!(parts.headers["content-length"], report.len().to_string());
        assert!(
            body.collect()
                .await
                .expect("HEAD body")
                .to_bytes()
                .is_empty()
        );

        #[cfg(unix)]
        {
            let outside = tempfile::tempdir().expect("outside directory");
            let secret = outside.path().join("secret.json");
            std::fs::write(&secret, b"secret").expect("outside file");
            std::os::unix::fs::symlink(&secret, directory.path().join("escape.json"))
                .expect("symlink");
            let response = service
                .respond(
                    &hyper::Method::GET,
                    "/api/results/files/escape.json",
                    &hyper::HeaderMap::new(),
                )
                .await
                .expect("symlink route");
            assert_eq!(response.status(), StatusCode::NOT_FOUND);
        }

        let response = service
            .respond(
                &hyper::Method::GET,
                "/api/results/files/..%2F..%2Fetc%2Fpasswd",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("traversal route");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);

        service.note_runtime_metadata(Some(0), None, Vec::new(), Vec::new());
        service.finalize(true);
        let response = service
            .respond(
                &hyper::Method::GET,
                "/api/results",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("terminal status route");
        let body = response
            .into_body()
            .collect()
            .await
            .expect("status body")
            .to_bytes();
        let status: serde_json::Value = serde_json::from_slice(&body).expect("status JSON");
        assert_eq!(status["status"], "complete");
        let envelope = status["results"].as_object().expect("ProcessRecordsResult");
        assert_eq!(
            envelope
                .keys()
                .map(String::as_str)
                .collect::<std::collections::BTreeSet<_>>(),
            ["errors", "fatal_errors", "results"].into_iter().collect()
        );
        assert_eq!(status["results"]["errors"], serde_json::json!([]));
        assert_eq!(status["results"]["fatal_errors"], serde_json::json!([]));
        assert_eq!(status["results"]["results"]["records"][0]["avg"], 1.0);
        assert_eq!(status["results"]["results"]["was_cancelled"], false);

        service.note_cancelled();
        let response = service
            .respond(
                &hyper::Method::GET,
                "/api/results",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("cancelled status route");
        let body = response
            .into_body()
            .collect()
            .await
            .expect("cancelled status body")
            .to_bytes();
        let status: serde_json::Value = serde_json::from_slice(&body).expect("status JSON");
        assert_eq!(status["status"], "cancelled");
        assert_eq!(status["results"]["results"]["was_cancelled"], true);
    }

    #[tokio::test]
    async fn local_and_kubernetes_results_keep_zero_accuracy_rates_absent() {
        use http_body_util::BodyExt as _;

        for kubernetes in [false, true] {
            let directory = tempfile::tempdir().expect("accuracy artifact root");
            let rollup = serde_json::json!({
                "n": 0,
                "correct_count": 0,
                "unparsed_count": 0,
                "accuracy": null,
                "unparsed_rate": null,
                "mean_confidence": null,
                "ci": null,
            });
            let report = serde_json::json!({
                "summary": {"start_time": 1, "end_time": 2, "was_cancelled": false},
                "metrics": {},
                "accuracy": {"summary": {"overall": rollup.clone(), "per_task": {"math": rollup}}},
            });
            std::fs::write(
                directory.path().join("profile_export_aiperf.json"),
                serde_json::to_vec(&report).unwrap(),
            )
            .expect("all-zero accuracy report");
            let service = Arc::new(if kubernetes {
                crate::local_results::ResultsService::kubernetes(
                    directory.path().to_path_buf(),
                    "profile_export_aiperf.json".to_owned(),
                )
            } else {
                crate::local_results::ResultsService::local(
                    directory.path().to_path_buf(),
                    "profile_export_aiperf.json".to_owned(),
                )
            });
            service.finalize(true);

            let response = service
                .respond(
                    &hyper::Method::GET,
                    "/api/results",
                    &hyper::HeaderMap::new(),
                )
                .await
                .expect("all-zero accuracy status route");
            assert_eq!(response.status(), StatusCode::OK);
            let body = response
                .into_body()
                .collect()
                .await
                .expect("all-zero accuracy status body")
                .to_bytes();
            let status: serde_json::Value = serde_json::from_slice(&body).expect("status JSON");
            let records = status["results"]["results"]["records"]
                .as_array()
                .expect("accuracy metric records");
            for tag in [
                "accuracy.overall",
                "accuracy.task.math",
                "accuracy.unparsed",
                "accuracy.unparsed.task.math",
            ] {
                let record = records
                    .iter()
                    .find(|record| record["tag"] == tag)
                    .unwrap_or_else(|| panic!("{tag} in {status}"));
                assert_eq!(record["count"], 0, "{tag}.count");
                assert_eq!(record["sum"], 0, "{tag}.sum");
                assert!(
                    record
                        .get("current")
                        .is_some_and(serde_json::Value::is_null),
                    "{tag} must carry explicit null current, not a missing key or rate"
                );
                assert!(
                    record.get("avg").is_some_and(serde_json::Value::is_null),
                    "{tag}.avg must be present-null"
                );
            }
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn results_service_supports_a_symlinked_authorized_root() {
        use http_body_util::BodyExt as _;

        let directory = tempfile::tempdir().expect("artifact parent");
        let root = directory.path().join("real-artifacts");
        std::fs::create_dir(&root).expect("real artifact root");
        let alias = directory.path().join("artifact-alias");
        std::os::unix::fs::symlink(&root, &alias).expect("authorized root alias");
        std::fs::write(root.join(".aiperf_results_ready.json"), b"{}").expect("ready marker");
        let report = br#"{"summary":{"start_time":1,"end_time":2,"was_cancelled":false},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":1}}]}}}"#;
        std::fs::write(root.join("profile_export_aiperf.json"), report).expect("report");
        let service = Arc::new(crate::local_results::ResultsService::kubernetes(
            alias,
            "profile_export_aiperf.json".to_owned(),
        ));
        service.note_runtime_metadata(Some(0), None, Vec::new(), Vec::new());
        service.finalize(true);
        let status = service.status_at(0).expect("status through root alias");
        assert_eq!(status["status"], "complete");
        assert_eq!(status["results"]["results"]["records"][0]["avg"], 1.0);
        let listing = service.listing().expect("listing through root alias");
        assert_eq!(listing["ready"], true);
        assert!(listing["files"].as_array().is_some_and(|files| {
            files
                .iter()
                .any(|file| file["name"] == "profile_export_aiperf.json")
        }));

        let response = service
            .respond(
                &hyper::Method::GET,
                "/api/results/files/profile_export_aiperf.json",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("download route");
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response
                .into_body()
                .collect()
                .await
                .expect("download body")
                .to_bytes()
                .as_ref(),
            report
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn results_service_recovers_a_late_authorized_root_for_status_listing_and_download() {
        use http_body_util::BodyExt as _;

        let directory = tempfile::tempdir().expect("artifact parent");
        let root = directory.path().join("real-artifacts");
        let alias = directory.path().join("artifact-alias");
        std::os::unix::fs::symlink(&root, &alias).expect("authorized root alias");
        let service = Arc::new(crate::local_results::ResultsService::kubernetes(
            alias,
            "profile_export_aiperf.json".to_owned(),
        ));
        assert!(
            service.listing().is_err(),
            "a missing root is an operational error"
        );

        std::fs::create_dir(&root).expect("create the late artifact root");
        std::fs::write(root.join(".aiperf_results_ready.json"), b"{}").expect("ready marker");
        let report = br#"{"summary":{"start_time":1,"end_time":2,"was_cancelled":false},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":1}}]}}}"#;
        std::fs::write(root.join("profile_export_aiperf.json"), report).expect("report");
        service.note_runtime_metadata(Some(0), None, Vec::new(), Vec::new());
        service.finalize(true);
        assert_eq!(
            service.status_at(0).expect("recovered status")["status"],
            "complete"
        );
        let listing = service.listing().expect("recovered listing");
        assert!(listing["files"].as_array().is_some_and(|files| {
            files
                .iter()
                .any(|file| file["name"] == "profile_export_aiperf.json")
        }));
        let response = service
            .respond(
                &hyper::Method::GET,
                "/api/results/files/profile_export_aiperf.json",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("recovered download");
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response
                .into_body()
                .collect()
                .await
                .expect("recovered body")
                .to_bytes()
                .as_ref(),
            report
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn result_download_streams_beyond_the_former_final_artifact_cap() {
        use http_body_util::BodyExt as _;

        let directory = tempfile::tempdir().expect("artifact directory");
        std::fs::write(directory.path().join(".aiperf_results_ready.json"), b"{}")
            .expect("ready marker");
        let expected_length = 2 * 1024 * 1024 * 1024 + 1;
        std::fs::File::create(directory.path().join("profile_export.jsonl"))
            .expect("raw records")
            .set_len(expected_length)
            .expect("sparse large artifact");
        let service = Arc::new(crate::local_results::ResultsService::local(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        ));
        let response = service
            .respond(
                &hyper::Method::GET,
                "/api/results/files/profile_export.jsonl",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("streamed final-artifact route");
        assert_eq!(response.status(), StatusCode::OK);
        let expected_length_text = expected_length.to_string();
        assert_eq!(
            response
                .headers()
                .get(hyper::header::CONTENT_LENGTH)
                .and_then(|value| value.to_str().ok()),
            Some(expected_length_text.as_str())
        );
        let mut body = response.into_body();
        let first = body
            .frame()
            .await
            .expect("first streamed frame")
            .expect("streamed frame succeeds")
            .into_data()
            .expect("data frame");
        assert!(!first.is_empty());
        assert!(
            first.len() <= 64 * 1024,
            "the response streams a bounded prefix instead of buffering the sparse artifact"
        );
    }

    #[tokio::test]
    async fn results_failure_paths_serve_runtime_metadata_instead_of_503() {
        use http_body_util::BodyExt as _;

        let directory = tempfile::tempdir().expect("artifact directory");
        std::fs::write(directory.path().join(".aiperf_results_ready.json"), b"{}")
            .expect("ready marker");
        std::fs::write(
            directory.path().join("profile_export_aiperf.json"),
            br#"{"summary":{"start_time":100,"end_time":200},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":1}}]}}}"#,
        )
        .expect("report");

        let cancelled = Arc::new(crate::local_results::ResultsService::kubernetes(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        ));
        cancelled.note_runtime_metadata(Some(1_000), None, Vec::new(), Vec::new());
        cancelled.note_cancelled();
        cancelled.finalize(false);
        let response = cancelled
            .respond(
                &hyper::Method::GET,
                "/api/results",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("cancelled results route");
        assert_eq!(response.status(), StatusCode::OK);
        let status: serde_json::Value = serde_json::from_slice(
            &response
                .into_body()
                .collect()
                .await
                .expect("cancelled body")
                .to_bytes(),
        )
        .expect("cancelled JSON");
        assert_eq!(status["status"], "cancelled");
        assert_eq!(status["results"]["results"]["start_ns"], 1_100);
        assert_eq!(status["results"]["results"]["end_ns"], 1_200);
        assert_eq!(status["results"]["results"]["is_complete"], false);

        let partial = Arc::new(crate::local_results::ResultsService::local(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        ));
        partial.note_runtime_metadata(
            Some(1_000),
            Some("primary exporter failed".to_owned()),
            Vec::new(),
            Vec::new(),
        );
        partial.finalize(false);
        let response = partial
            .respond(
                &hyper::Method::GET,
                "/api/results",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("partial results route");
        assert_eq!(response.status(), StatusCode::OK);
        let status: serde_json::Value = serde_json::from_slice(
            &response
                .into_body()
                .collect()
                .await
                .expect("partial body")
                .to_bytes(),
        )
        .expect("partial JSON");
        assert_eq!(status["status"], "complete");
        assert_eq!(status["results"]["results"]["is_complete"], false);
        assert_eq!(
            status["results"]["results"]["incomplete_reason"],
            "primary exporter failed"
        );
    }

    #[tokio::test]
    async fn results_warmup_and_profiling_phase_records_are_served_over_http() {
        use http_body_util::BodyExt as _;

        let directory = tempfile::tempdir().expect("artifact directory");
        std::fs::write(directory.path().join(".aiperf_results_ready.json"), b"{}")
            .expect("ready marker");
        let report = br#"{"summary":{"start_time":100,"end_time":200},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":3}}]}}}"#;
        std::fs::write(directory.path().join("profile_export_aiperf.json"), report)
            .expect("root report");
        let phase_report =
            br#"{"request_latency":{"unit":"ms","avg":12.5,"count":2,"sum":25.0,"p50":12.5}}"#;
        for phase in ["warmup", "profiling"] {
            std::fs::create_dir_all(directory.path().join("phases").join(phase))
                .expect("phase directory");
            std::fs::write(
                directory
                    .path()
                    .join("phases")
                    .join(phase)
                    .join("profile_export_aiperf.json"),
                phase_report,
            )
            .expect("v1 phase report");
        }
        std::fs::write(
            directory.path().join("phase_manifest.json"),
            serde_json::to_string(&serde_json::json!({
                "schema_version": 1,
                "phases": [
                    {"phase_index": 0, "profiling_index": null, "phase_name": "warmup",
                     "phase_kind": "warmup", "start_ns": 1_100, "end_ns": 1_200,
                     "was_cancelled": false, "successful_request_count": 1,
                     "error_request_count": 0, "error_summary": [],
                     "metrics_json": "phases/warmup/profile_export_aiperf.json"},
                    {"phase_index": 1, "profiling_index": 0, "phase_name": "profiling",
                     "phase_kind": "profiling", "start_ns": 1_200, "end_ns": 1_300,
                     "was_cancelled": false, "successful_request_count": 2,
                     "error_request_count": 0, "error_summary": [],
                     "metrics_json": "phases/profiling/profile_export_aiperf.json"},
                ],
            }))
            .expect("manifest JSON"),
        )
        .expect("manifest");
        let service = Arc::new(crate::local_results::ResultsService::local(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        ));
        service.note_runtime_metadata(Some(1_000), None, Vec::new(), Vec::new());
        service.finalize(true);
        let response = service
            .respond(
                &hyper::Method::GET,
                "/api/results",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("warmup and profiling results route");
        assert_eq!(response.status(), StatusCode::OK);
        let status: serde_json::Value = serde_json::from_slice(
            &response
                .into_body()
                .collect()
                .await
                .expect("results body")
                .to_bytes(),
        )
        .expect("results JSON");
        assert_eq!(status["status"], "complete");
        let phases = status["results"]["results"]["phase_records"]
            .as_array()
            .expect("phase records");
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[0]["phase_kind"], "warmup");
        assert_eq!(phases[0]["successful_request_count"], 1);
        assert_eq!(phases[1]["phase_kind"], "profiling");
        assert_eq!(phases[1]["successful_request_count"], 2);
        assert_eq!(phases[1]["records"][0]["avg"], 12.5);
        assert_eq!(phases[1]["records"][0]["header"], "Request Latency");
    }

    #[tokio::test]
    async fn results_coverage_failure_serves_profile_fatal_errors_and_downloads() {
        use http_body_util::BodyExt as _;

        let directory = tempfile::tempdir().expect("artifact directory");
        std::fs::write(directory.path().join(".aiperf_results_ready.json"), b"{}")
            .expect("ready marker");
        let report = br#"{"summary":{"start_time":100,"end_time":200},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":2}}]}}}"#;
        std::fs::write(directory.path().join("profile_export_aiperf.json"), report)
            .expect("report");
        let service = Arc::new(crate::local_results::ResultsService::local(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        ));
        let diagnostic = aiperf_core::protocol::runner_v2::DiagnosticV2 {
            code: aiperf_core::model::report::report_view::INSUFFICIENT_PROFILE_METRIC_COVERAGE
                .to_owned(),
            message: "profile metric coverage failed".to_owned(),
            path: None,
        };
        service.note_runtime_metadata(
            Some(1_000),
            Some("profile metric coverage failed".to_owned()),
            vec![diagnostic],
            vec![
                aiperf_core::model::report::report_view::INSUFFICIENT_PROFILE_METRIC_COVERAGE
                    .to_owned(),
            ],
        );
        service.finalize(false);
        let response = service
            .respond(
                &hyper::Method::GET,
                "/api/results",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("coverage failure results route");
        assert_eq!(response.status(), StatusCode::OK);
        let status: serde_json::Value = serde_json::from_slice(
            &response
                .into_body()
                .collect()
                .await
                .expect("coverage results body")
                .to_bytes(),
        )
        .expect("coverage results JSON");
        assert_eq!(status["status"], "complete");
        assert_eq!(
            status["results"]["fatal_errors"][0]["type"],
            "ProfileMetricCoverageError"
        );
        assert_eq!(
            status["results"]["results"]["runtime_submission_invalid_reasons"][0],
            aiperf_core::model::report::report_view::INSUFFICIENT_PROFILE_METRIC_COVERAGE
        );
        assert_eq!(status["results"]["results"]["is_complete"], false);
        assert_eq!(status["results"]["results"]["successful_request_count"], 2);
        assert!(
            status["results"]["errors"]
                .as_array()
                .is_some_and(Vec::is_empty)
        );

        let listing = service
            .respond(
                &hyper::Method::GET,
                "/api/results/list",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("coverage listing");
        assert_eq!(listing.status(), StatusCode::OK);
        let listing: serde_json::Value = serde_json::from_slice(
            &listing
                .into_body()
                .collect()
                .await
                .expect("listing body")
                .to_bytes(),
        )
        .expect("listing JSON");
        assert_eq!(listing["ready"], true);
        assert_eq!(listing["partial"], false);
        assert!(!listing["files"].as_array().is_some_and(Vec::is_empty));
        let download = service
            .respond(
                &hyper::Method::GET,
                "/api/results/files/profile_export_aiperf.json",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("coverage artifact download");
        assert_eq!(download.status(), StatusCode::OK);
        assert_eq!(
            download
                .into_body()
                .collect()
                .await
                .expect("download body")
                .to_bytes()
                .as_ref(),
            report
        );
    }

    #[test]
    fn results_status_treats_a_missing_artifact_root_as_incomplete() {
        let missing = tempfile::tempdir().expect("artifact parent");
        let root = missing.path().join("absent");
        let service = crate::local_results::ResultsService::local(
            root,
            "profile_export_aiperf.json".to_owned(),
        );
        service.finalize(true);
        let status = service
            .status_at(0)
            .expect("missing root is ordinary absence");
        assert_eq!(status["status"], "incomplete");
        assert!(status["results"].is_null());
    }

    #[test]
    fn results_status_distinguishes_local_missing_results_from_the_kubernetes_window() {
        let directory = tempfile::tempdir().expect("artifact directory");
        let local = crate::local_results::ResultsService::local(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        );
        assert_eq!(
            local.status_at(0).expect("initial status")["status"],
            "running"
        );
        local.finalize(false);
        assert_eq!(
            local.status_at(0).expect("local terminal")["status"],
            "incomplete"
        );
        local.note_cancelled();
        assert_eq!(
            local.status_at(0).expect("local cancelled")["status"],
            "cancelled"
        );

        let kubernetes = crate::local_results::ResultsService::kubernetes(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        );
        kubernetes.finalize(false);
        assert_eq!(
            kubernetes.status_at(0).expect("late-results window")["status"],
            "running"
        );
        assert_eq!(
            kubernetes
                .status_at(i64::MAX)
                .expect("expired late-results window")["status"],
            "incomplete"
        );
        kubernetes.note_cancelled();
        assert_eq!(
            kubernetes
                .status_at(i64::MAX)
                .expect("cancelled late-results window")["status"],
            "cancelled"
        );
    }

    #[test]
    fn results_status_ignores_a_malformed_download_readiness_marker() {
        let directory = tempfile::tempdir().expect("artifact directory");
        std::fs::write(
            directory.path().join(".aiperf_results_ready.json"),
            b"not-json",
        )
        .expect("malformed marker");
        let report = br#"{"summary":{"start_time":1,"end_time":2},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":1}}]}}}"#;
        std::fs::write(directory.path().join("profile_export_aiperf.json"), report)
            .expect("committed report");
        let service = crate::local_results::ResultsService::local(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        );
        service.note_runtime_metadata(Some(0), None, Vec::new(), Vec::new());
        service.finalize(false);
        let status = service.status_at(0).expect("committed report status");
        assert_eq!(status["status"], "complete");
        assert!(status["results"].is_object());
        std::fs::remove_file(directory.path().join("profile_export_aiperf.json"))
            .expect("remove immutable source after first poll");
        let cached = service.status_at(0).expect("cached finalized status");
        assert_eq!(cached, status);
        service.note_cancelled();
        let cancelled = service.status_at(0).expect("invalidated cached status");
        assert_eq!(cancelled["status"], "cancelled");
        assert!(cancelled["results"].is_null());
    }

    #[test]
    fn explicit_no_profile_results_suppresses_the_diagnostic_native_report() {
        let directory = tempfile::tempdir().expect("artifact directory");
        let report = br#"{"summary":{"start_time":1,"end_time":2},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":0}}]}}}"#;
        std::fs::write(directory.path().join("profile_export_aiperf.json"), report)
            .expect("diagnostic native report");
        let service = crate::local_results::ResultsService::local(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        );
        service.note_runtime_metadata(Some(0), None, Vec::new(), Vec::new());
        service.note_no_profile_results();
        service.note_cancelled();
        service.finalize(false);
        let status = service.status_at(0).expect("explicit no-results status");
        assert_eq!(status["status"], "cancelled");
        assert!(status["results"].is_null());
    }

    #[test]
    fn failed_committed_results_do_not_depend_on_ready_marker_publication() {
        for (kubernetes, partial_marker) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let directory = tempfile::tempdir().expect("artifact directory");
            let report = br#"{"summary":{"start_time":1,"end_time":2},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":1}}]}}}"#;
            std::fs::write(directory.path().join("profile_export_aiperf.json"), report)
                .expect("committed failed report");
            if partial_marker {
                std::fs::write(
                    directory.path().join(".aiperf_results_ready.json"),
                    br#"{"partial":true,"failed_exporters":["json"]}"#,
                )
                .expect("partial marker");
            }
            let service = if kubernetes {
                crate::local_results::ResultsService::kubernetes(
                    directory.path().to_owned(),
                    "profile_export_aiperf.json".to_owned(),
                )
            } else {
                crate::local_results::ResultsService::local(
                    directory.path().to_owned(),
                    "profile_export_aiperf.json".to_owned(),
                )
            };
            service.note_runtime_metadata(
                Some(40),
                Some("request outcome failed".to_owned()),
                Vec::new(),
                Vec::new(),
            );
            service.note_processing_diagnostics(vec![
                aiperf_core::protocol::runner_v2::DiagnosticV2 {
                    code: "export_failed".to_owned(),
                    message: "json exporter failed".to_owned(),
                    path: None,
                },
            ]);
            service.finalize(false);
            let status = service.status_at(0).expect("failed committed status");
            assert_eq!(status["status"], "complete");
            assert_eq!(status["results"]["results"]["start_ns"], 41);
            assert_eq!(status["results"]["results"]["end_ns"], 42);
            assert_eq!(
                status["results"]["results"]["incomplete_reason"],
                "request outcome failed"
            );
            assert_eq!(status["results"]["errors"][0]["type"], "export_failed");
        }
    }

    #[tokio::test]
    async fn run_scoped_listing_excludes_internal_directories_and_refuses_methods() {
        let directory = tempfile::tempdir().expect("artifact directory");
        std::fs::write(directory.path().join(".aiperf_results_ready.json"), b"{}")
            .expect("ready marker");
        std::fs::write(directory.path().join("profile_export_aiperf.json"), b"{}").expect("report");
        for (path, contents) in [
            ("checkpoints/nested/state.json", "checkpoint"),
            ("raw_records/raw_records_0.jsonl", "internal"),
            ("raw_records/.upload/inflight.jsonl", "internal"),
            ("logs/aiperf.log", "internal"),
            ("phases/first/profile_export_aiperf.json", "internal"),
        ] {
            let path = directory.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).expect("internal directory");
            std::fs::write(path, contents).expect("internal artifact");
        }
        let service = Arc::new(crate::local_results::ResultsService::kubernetes(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        ));
        let listing = service.listing().expect("run-scoped listing");
        let names = listing["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["name"].as_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            names,
            [
                "checkpoints/nested/state.json",
                "profile_export_aiperf.json"
            ]
        );

        for path in ["/api/results", "/api/results/list", "/api/results/files/x"] {
            let response = service
                .respond(&hyper::Method::POST, path, &hyper::HeaderMap::new())
                .await
                .expect("recognized results path");
            assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED);
            assert_eq!(response.headers()[hyper::header::ALLOW], "GET, HEAD");
        }
        assert!(
            service
                .respond(
                    &hyper::Method::POST,
                    "/api/results/upload/x",
                    &hyper::HeaderMap::new(),
                )
                .await
                .is_none(),
            "the retired upload route remains unrecognized"
        );

        #[cfg(unix)]
        {
            let outside = tempfile::tempdir().expect("outside checkpoint root");
            std::fs::write(outside.path().join("secret.json"), b"secret")
                .expect("outside artifact");
            let linked = tempfile::tempdir().expect("linked artifact root");
            std::fs::write(linked.path().join(".aiperf_results_ready.json"), b"{}")
                .expect("ready marker");
            std::fs::write(linked.path().join("profile_export_aiperf.json"), b"{}")
                .expect("report");
            std::os::unix::fs::symlink(outside.path(), linked.path().join("checkpoints"))
                .expect("checkpoint root symlink");
            let linked_service = crate::local_results::ResultsService::local(
                linked.path().to_owned(),
                "profile_export_aiperf.json".to_owned(),
            );
            let names = linked_service.listing().expect("linked listing")["files"]
                .as_array()
                .unwrap()
                .iter()
                .map(|entry| entry["name"].as_str().unwrap().to_owned())
                .collect::<Vec<_>>();
            assert_eq!(names, ["profile_export_aiperf.json"]);
        }
    }

    #[cfg(feature = "test-util")]
    struct ReleaseOnDrop(Arc<crate::local_results::TestStall>);

    #[cfg(feature = "test-util")]
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            self.0.release();
        }
    }

    #[cfg(feature = "test-util")]
    fn run_stalled_live_server_shutdown_case(whole_handler: bool) {
        let (stall, started, dropped) = crate::local_results::TestStall::new();
        let stall = Arc::new(stall);
        let _release = ReleaseOnDrop(stall.clone());
        if whole_handler {
            crate::local_results::install_offload_stall(stall.clone());
        } else {
            crate::local_results::install_reader_stall(stall.clone());
        }
        let directory = tempfile::tempdir().expect("artifact directory");
        std::fs::write(directory.path().join(".aiperf_results_ready.json"), b"{}")
            .expect("ready marker");
        std::fs::write(directory.path().join("profile_export_aiperf.json"), b"{}").expect("report");
        let server = LiveWebServer::start_results_probe(
            "127.0.0.1",
            0,
            run_identity("stalled-results"),
            directory.path().to_owned(),
            Some(Duration::ZERO),
        )
        .expect("start results listener");
        let port = server.port();
        let path = if whole_handler {
            "/api/results/list"
        } else {
            "/api/results/files/profile_export_aiperf.json"
        };
        let client = std::thread::spawn(move || {
            let mut stream = std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port))
                .expect("connect stalled result client");
            use std::io::{Read, Write};
            write!(
                stream,
                "GET {path} HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"
            )
            .expect("write stalled result request");
            let mut response = Vec::new();
            let _ = stream.read_to_end(&mut response);
        });
        started
            .recv_timeout(Duration::from_secs(5))
            .expect("stalled operation started");
        let (shutdown_tx, shutdown_rx) = std::sync::mpsc::sync_channel(1);
        let shutdown = std::thread::spawn(move || {
            server.shutdown();
            let _ = shutdown_tx.send(());
        });
        shutdown_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("server shutdown completes before release");
        stall.release();
        shutdown.join().expect("server shutdown thread");
        client.join().expect("stalled client thread");
        dropped
            .recv_timeout(Duration::from_secs(5))
            .expect("reader or handler dropped after release");
    }

    #[cfg(feature = "test-util")]
    #[test]
    fn stalled_streamed_result_does_not_hold_live_server_shutdown() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                "stalled_streamed_result_does_not_hold_live_server_shutdown"
            ),
            &[],
        ) {
            return;
        }
        run_stalled_live_server_shutdown_case(false);
    }

    #[cfg(feature = "test-util")]
    #[test]
    fn stalled_whole_handler_does_not_hold_live_server_shutdown() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                "stalled_whole_handler_does_not_hold_live_server_shutdown"
            ),
            &[],
        ) {
            return;
        }
        run_stalled_live_server_shutdown_case(true);
    }

    /// A sweep view that outgrows one frame must be **paged**, not refused.
    /// The client already assembles a multi-part sweep cut, and a real sweep
    /// exceeds one frame at a handful of cells because each cell carries its
    /// trial's whole headline and its own aggregate of the same, so the cut is paged.
    #[test]
    fn an_outsized_sweep_snapshot_is_paged_rather_than_refused() {
        const CELLS: u32 = 40;
        const METRICS: usize = 552;
        let identity = sweep_identity("sweep-paged");
        let mut reducer = SweepReducer::new(identity.clone());
        reducer.apply(&SweepObservation::Plan {
            params: vec!["concurrency".to_owned()],
            order: Some("repeated".to_owned()),
            trials_per_cell: Some(1),
        });
        for index in 0..CELLS {
            reducer.apply(&SweepObservation::Cell {
                index,
                label: format!("concurrency={index}"),
                values: [("concurrency".to_owned(), index.to_string())]
                    .into_iter()
                    .collect(),
                trials_planned: 1,
            });
            let id = format!("trial-{index}");
            reducer.apply(&SweepObservation::TrialAdmitted {
                id: id.clone(),
                cell_index: index,
                trial: 0,
            });
            reducer.apply(&SweepObservation::TrialTerminal {
                id: id.clone(),
                cell_index: index,
                trial: 0,
                outcome: SweepRunOutcome::Succeeded,
                ended_at_ns: None,
            });
            reducer.apply(&SweepObservation::TrialHeadline {
                id,
                values: (0..METRICS)
                    .map(|metric| (format!("metric_{metric}.avg"), metric as f64))
                    .collect(),
            });
        }

        let view = reducer.view();
        // The single-part shape this replaced refused exactly here.
        let single = LiveFrame::SnapshotPart(SnapshotPart {
            index: 0,
            payload: SnapshotPayload::Sweep {
                view: Box::new(view.clone()),
            },
        });
        assert!(
            single.encode().is_err(),
            "the fixture must genuinely outgrow one part"
        );

        let frames = sweep_snapshot_frames(&identity, view).expect("pages instead of refusing");
        let begin: serde_json::Value = serde_json::from_str(&frames[0]).expect("begin is JSON");
        let parts_total = begin["parts_total"].as_u64().expect("parts_total");
        assert!(parts_total > 1, "a view this size must page: {parts_total}");
        assert_eq!(frames.len(), parts_total as usize + 2);

        // Every part is within the real frame budget, the singleton facts ride
        // part 0, and cells and trials reassemble across the whole cut.
        let mut cells = std::collections::BTreeSet::new();
        let mut trials = std::collections::BTreeSet::new();
        for frame in &frames[1..frames.len() - 1] {
            assert!(
                frame.len() <= MAX_SNAPSHOT_PART_BYTES,
                "a part exceeded the part budget: {} bytes",
                frame.len()
            );
            let part: serde_json::Value = serde_json::from_str(frame).expect("part is JSON");
            let part_view = &part["payload"]["view"];
            // The client refuses a part whose revision is not the cut's cursor.
            assert_eq!(part_view["revision"], begin["cursor"]);
            if part["index"] == 0 {
                assert_eq!(part_view["params"][0], "concurrency");
                assert_eq!(part_view["meta"]["sweep_id"], "sweep-paged");
            }
            for key in part_view["cells"].as_object().expect("cells").keys() {
                cells.insert(key.clone());
            }
            for key in part_view["trials"].as_object().expect("trials").keys() {
                trials.insert(key.clone());
            }
        }
        assert_eq!(cells.len(), CELLS as usize, "every cell reassembles");
        assert_eq!(trials.len(), CELLS as usize, "every trial reassembles");
    }

    /// The public run and sweep constructors must protect their threads even
    /// when the caller has not installed a signal owner yet. Read the kernel's
    /// per-thread masks rather than inferring them from the spawning thread.
    #[cfg(target_os = "linux")]
    #[test]
    fn live_web_thread_blocks_shutdown_signals_before_profile_installs_its_owner() {
        const TEST: &str = concat!(
            module_path!(),
            "::",
            stringify!(live_web_thread_blocks_shutdown_signals_before_profile_installs_its_owner)
        );
        if aiperf_test_support::isolation::ran_in_child(TEST, &[]) {
            return;
        }
        use nix::sys::signal::Signal;

        fn live_threads() -> std::collections::HashSet<u32> {
            std::fs::read_dir("/proc/self/task")
                .expect("list this process's threads")
                .map(|entry| {
                    entry
                        .expect("read a thread entry")
                        .file_name()
                        .to_string_lossy()
                        .parse::<u32>()
                        .expect("a thread id")
                })
                .collect()
        }

        fn shutdown_signal_mask(tid: u32) -> Option<u64> {
            let status = std::fs::read_to_string(format!("/proc/self/task/{tid}/status")).ok()?;
            status.lines().find_map(|line| {
                line.strip_prefix("SigBlk:")
                    .and_then(|hex| u64::from_str_radix(hex.trim(), 16).ok())
            })
        }

        fn assert_shutdown_signals_blocked(tid: u32, thread_kind: &str) {
            let mask =
                shutdown_signal_mask(tid).expect("read the spawned thread's kernel signal mask");
            for signal in [Signal::SIGINT, Signal::SIGTERM] {
                let bit = 1u64 << (signal as u32 - 1);
                assert!(
                    mask & bit != 0,
                    "{signal:?} must be blocked on {thread_kind} thread {tid} (SigBlk {mask:#x})"
                );
            }
        }

        fn assert_server_threads_blocked(
            server: &LiveWebServer,
            before: &std::collections::HashSet<u32>,
        ) {
            let owner = server.thread.as_ref().expect("the server owns its thread");
            assert!(
                !owner.is_finished(),
                "the ready listener must still be running"
            );
            let owner_name = owner.thread().name().expect("the listener thread is named");
            let tids: Vec<u32> = live_threads().difference(before).copied().collect();
            assert!(
                tids.iter().any(|tid| {
                    std::fs::read_to_string(format!("/proc/self/task/{tid}/comm"))
                        .is_ok_and(|name| name.trim() == owner_name)
                }),
                "the new listener owner must be observable"
            );
            // In this isolated child every new thread belongs to the server.
            // Runtime workers can still carry the owner's inherited kernel name
            // before Tokio renames them; names cannot identify a unique owner.
            // Listener readiness follows runtime construction, so inspect every
            // worker as well as the owner instead of selecting one namesake.
            for tid in tids {
                assert_shutdown_signals_blocked(tid, "live-server");
            }
        }

        crate::signals::unblock_shutdown_signals();
        let before = live_threads();
        let server = LiveWebServer::start("127.0.0.1", 0, run_identity("live-web-mask-probe"))
            .expect("start the real live web server");
        assert_server_threads_blocked(&server, &before);
        drop(server);

        let before = live_threads();
        let server =
            LiveWebServer::start_sweep("127.0.0.1", 0, sweep_identity("live-sweep-mask-probe"))
                .expect("start the real sweep live server");
        // Thread naming and signal-mask installation are separate steps in the
        // new thread. Poll the real kernel state until both have happened; a
        // missing or nonblocking drain still fails after approximately 5s.
        // Count poll intervals instead of reading a clock, as required by the
        // unit-test real-time policy.
        const TIMEOUT: Duration = Duration::from_secs(5);
        const POLL: Duration = Duration::from_millis(10);
        let required_mask = [Signal::SIGINT, Signal::SIGTERM]
            .into_iter()
            .fold(0, |mask, signal| mask | 1u64 << (signal as u32 - 1));
        let mut remaining_polls = TIMEOUT.as_millis() / POLL.as_millis();
        let tid = loop {
            let tids: Vec<u32> = live_threads()
                .difference(&before)
                .copied()
                .filter(|tid| {
                    std::fs::read_to_string(format!("/proc/self/task/{tid}/comm"))
                        .is_ok_and(|name| name.trim().starts_with("aiperf-live-swe"))
                })
                .collect();
            if let [tid] = tids.as_slice()
                && shutdown_signal_mask(*tid)
                    .is_some_and(|mask| mask & required_mask == required_mask)
            {
                break *tid;
            }
            assert!(
                remaining_polls > 0,
                "one sweep drain thread with SIGINT/SIGTERM blocked was not observed within {TIMEOUT:?}"
            );
            remaining_polls -= 1;
            std::thread::park_timeout(POLL);
        };
        assert_shutdown_signals_blocked(tid, "sweep-drain");
        assert_server_threads_blocked(&server, &before);
        drop(server);

        // The drain blocks only its own thread; it never changes the caller's
        // explicitly unblocked disposition.
        let status = std::fs::read_to_string("/proc/thread-self/status").expect("caller status");
        let mask = status
            .lines()
            .find_map(|line| {
                line.strip_prefix("SigBlk:")
                    .map(|hex| u64::from_str_radix(hex.trim(), 16).expect("SigBlk is hexadecimal"))
            })
            .expect("caller SigBlk");
        for signal in [Signal::SIGINT, Signal::SIGTERM] {
            let bit = 1u64 << (signal as u32 - 1);
            assert_eq!(mask & bit, 0, "{signal:?} changed on the caller");
        }
    }

    /// A sweep trial repeats its id in the map key and the row. Two
    /// 40,000-newline trials each fit one part but not one part together, so
    /// they page across parts.
    #[test]
    fn escaped_sweep_trial_keys_page_instead_of_failing_the_snapshot() {
        let identity = sweep_identity("sweep-escaped");
        let mut reducer = SweepReducer::new(identity.clone());
        reducer.apply(&SweepObservation::Plan {
            params: vec!["concurrency".to_owned()],
            order: Some("repeated".to_owned()),
            trials_per_cell: Some(1),
        });
        for (index, prefix) in ["a", "b"].into_iter().enumerate() {
            let id = format!("{prefix}{}", "\n".repeat(40_000));
            let encoded = encoded_len(&id).expect("the key encodes");
            assert!(
                encoded >= id.len() + 40_000,
                "the encoded key is roughly double its raw length: {encoded} vs {}",
                id.len()
            );
            reducer.apply(&SweepObservation::TrialAdmitted {
                id,
                cell_index: u32::try_from(index).expect("small"),
                trial: 0,
            });
        }

        let frames = sweep_snapshot_frames(&identity, reducer.view())
            .expect("escaped trial keys page instead of refusing");
        assert!(
            frames
                .iter()
                .all(|frame| frame.len() <= MAX_SNAPSHOT_PART_BYTES),
            "every frame stays inside the real encoded budget"
        );
        let LiveFrame::SnapshotBegin(begin) =
            LiveFrame::decode(frames[0].as_bytes()).expect("begin decodes")
        else {
            panic!("the first frame opens the snapshot");
        };
        assert!(begin.parts_total > 1, "the two trials must page");
        assert!(!begin.coverage.lossy, "both rows fit once paged");
        let mut retained = 0;
        for frame in &frames[1..frames.len() - 1] {
            let part: serde_json::Value = serde_json::from_str(frame).expect("part is JSON");
            retained += part["payload"]["view"]["trials"]
                .as_object()
                .expect("trials")
                .len();
        }
        assert_eq!(
            retained, 2,
            "both escaped trial keys page rather than being refused"
        );
    }

    /// A 125,000-newline trial id, repeated in the key and the row, cannot fit
    /// any part; only that row is omitted and the loss reaches the header.
    #[test]
    fn escaped_sweep_trial_row_too_large_degrades_with_loss_signal() {
        let identity = sweep_identity("sweep-escaped-degrade");
        let mut reducer = SweepReducer::new(identity.clone());
        reducer.apply(&SweepObservation::Plan {
            params: vec!["concurrency".to_owned()],
            order: Some("repeated".to_owned()),
            trials_per_cell: Some(1),
        });
        for (index, prefix) in ["a", "b"].into_iter().enumerate() {
            let id = format!("{prefix}{}", "\n".repeat(125_000));
            reducer.apply(&SweepObservation::TrialAdmitted {
                id,
                cell_index: u32::try_from(index).expect("small"),
                trial: 0,
            });
        }
        let single = LiveFrame::SnapshotPart(SnapshotPart {
            index: 0,
            payload: SnapshotPayload::Sweep {
                view: Box::new(reducer.view().clone()),
            },
        });
        assert!(
            single.encode().is_err(),
            "the fixture must genuinely outgrow one part"
        );

        let frames = sweep_snapshot_frames(&identity, reducer.view())
            .expect("indivisible escaped rows degrade instead of refusing");
        assert!(
            frames
                .iter()
                .all(|frame| frame.len() <= MAX_SNAPSHOT_PART_BYTES),
            "every frame stays inside the real encoded budget"
        );
        let LiveFrame::SnapshotBegin(begin) =
            LiveFrame::decode(frames[0].as_bytes()).expect("begin decodes")
        else {
            panic!("the first frame opens the snapshot");
        };
        assert!(begin.coverage.lossy, "the header must report the loss");
        let mut retained = 0;
        let mut saw_lossy_part = false;
        for frame in &frames[1..frames.len() - 1] {
            let part: serde_json::Value = serde_json::from_str(frame).expect("part is JSON");
            saw_lossy_part |= part["payload"]["view"]["coverage"]["lossy"] == true;
            retained += part["payload"]["view"]["trials"]
                .as_object()
                .expect("trials")
                .len();
        }
        assert_eq!(retained, 0, "only the indivisible rows are omitted");
        assert!(saw_lossy_part, "the reduced part must report the loss");
    }

    #[test]
    fn an_unavailable_snapshot_refuses_as_snapshot_unavailable_on_the_wire() {
        let error = LiveViewError::Oversize {
            bytes: MAX_SNAPSHOT_PART_BYTES + 1,
            limit: MAX_SNAPSHOT_PART_BYTES,
        };
        let bytes = snapshot_unavailable_refusal(&error)
            .encode()
            .expect("the refusal encodes");
        let text = std::str::from_utf8(&bytes).expect("the refusal is UTF-8");
        assert!(
            text.contains(r#""reason":"snapshot_unavailable""#),
            "{text}"
        );
        assert!(!text.contains("cursor_expired"), "{text}");
        let LiveFrame::Refusal(refusal) = LiveFrame::decode(&bytes).expect("the refusal decodes")
        else {
            panic!("not a refusal: {text}");
        };
        assert_eq!(refusal.reason, ResyncReason::SnapshotUnavailable);
    }

    /// A large but legal plan fills the singleton-only first part; a trial
    /// that does not fit beside it but fits a fresh part must page into the
    /// next part, not be omitted as indivisible.
    #[test]
    fn sweep_row_that_fits_a_fresh_part_pages_past_a_full_singleton_part() {
        let identity = sweep_identity("sweep-full-first-part");
        let mut reducer = SweepReducer::new(identity.clone());
        reducer.apply(&SweepObservation::Plan {
            params: vec!["p".repeat(250_000)],
            order: Some("repeated".to_owned()),
            trials_per_cell: Some(1),
        });
        let first_part_bytes = encoded_len(reducer.view()).expect("the view encodes");
        let id = "t".repeat(10_000);
        reducer.apply(&SweepObservation::TrialAdmitted {
            id: id.clone(),
            cell_index: 0,
            trial: 0,
        });
        let (key, row) = reducer
            .view()
            .trials
            .iter()
            .next()
            .expect("the trial is retained");
        let entry_bytes = encoded_entry_len("trials", key, row).expect("the entry encodes");
        let content_budget = MAX_SNAPSHOT_PART_BYTES - SNAPSHOT_PACK_MARGIN_BYTES;
        assert!(
            first_part_bytes <= content_budget && first_part_bytes + entry_bytes > content_budget,
            "the fixture must fill the first part: {first_part_bytes} + {entry_bytes}"
        );

        let frames = sweep_snapshot_frames(&identity, reducer.view()).expect("the cut pages");
        assert!(
            frames
                .iter()
                .all(|frame| frame.len() <= MAX_SNAPSHOT_PART_BYTES),
            "every frame stays inside the real encoded budget"
        );
        let LiveFrame::SnapshotBegin(begin) =
            LiveFrame::decode(frames[0].as_bytes()).expect("begin decodes")
        else {
            panic!("the first frame opens the snapshot");
        };
        assert_eq!(begin.parts_total, 2, "the trial pages into a second part");
        assert!(!begin.coverage.lossy, "nothing was omitted");
        let first: serde_json::Value = serde_json::from_str(&frames[1]).expect("part is JSON");
        let second: serde_json::Value = serde_json::from_str(&frames[2]).expect("part is JSON");
        assert_eq!(
            first["payload"]["view"]["params"][0].as_str().map(str::len),
            Some(250_000)
        );
        assert_eq!(first["payload"]["view"]["trials"], serde_json::json!({}));
        assert!(second["payload"]["view"]["trials"].get(&id).is_some());
        assert_eq!(second["payload"]["view"]["coverage"]["lossy"], false);
    }

    #[test]
    fn sweep_snapshot_error_names_the_verdict_and_objective_key() {
        let identity = sweep_identity("sweep-nonfinite-objective");
        let mut view = SweepView::new(identity.clone());
        view.verdict = Some(PlannerVerdict {
            best_trials: vec![BestTrial {
                iteration: 0,
                values: std::collections::BTreeMap::new(),
                objectives: std::collections::BTreeMap::from([(
                    "request_latency.p99".to_owned(),
                    f64::INFINITY,
                )]),
                feasible: None,
                feasible_count: None,
            }],
            ..PlannerVerdict::default()
        });

        let error = sweep_snapshot_frames(&identity, &view)
            .expect_err("the direct hostile sweep view must be refused");
        assert!(
            matches!(&error, LiveViewError::Unrepresentable { detail }
                if detail.contains("verdict")
                    && detail.contains("non-finite map key \"request_latency.p99\"")
            ),
            "the production sweep error must name the objective metric and stat: {error}"
        );
    }

    #[test]
    fn oversized_nested_objective_key_keeps_the_typed_refusal_bounded() {
        let identity = sweep_identity("sweep-oversized-objective-key");
        let oversized = "request_latency.p99.".to_owned() + &"x".repeat(300_000);
        let mut view = SweepView::new(identity.clone());
        view.verdict = Some(PlannerVerdict {
            best_trials: vec![BestTrial {
                iteration: 0,
                values: std::collections::BTreeMap::new(),
                objectives: std::collections::BTreeMap::from([(oversized.clone(), f64::NAN)]),
                feasible: None,
                feasible_count: None,
            }],
            ..PlannerVerdict::default()
        });

        let error = sweep_snapshot_frames(&identity, &view)
            .expect_err("the direct hostile nested key must be refused");
        let detail = bounded_snapshot_detail(&error);
        assert!(detail.chars().count() <= 256, "{detail}");
        assert!(!detail.contains(&oversized));
        let bytes = snapshot_unavailable_refusal(&error)
            .encode()
            .expect("the bounded refusal still encodes");
        assert!(bytes.len() <= MAX_DIFF_FRAME_BYTES);
        let LiveFrame::Refusal(refusal) = LiveFrame::decode(&bytes).expect("refusal decodes")
        else {
            panic!("not a refusal");
        };
        assert_eq!(refusal.reason, ResyncReason::SnapshotUnavailable);
    }

    #[test]
    fn an_oversized_sweep_singleton_refuses_before_shipping_a_frame() {
        let identity = sweep_identity("sweep-oversized-singleton");
        let mut view = SweepView::new(identity.clone());
        view.meta.model = Some("m".repeat(MAX_SNAPSHOT_PART_BYTES));

        let error = sweep_snapshot_frames(&identity, &view)
            .expect_err("an indivisible oversized singleton must refuse");
        assert!(matches!(error, LiveViewError::Oversize { .. }));
    }
}
