// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kopf's timer semantics (`kopf.timer` / `_core.engines.daemons._timer`).
//!
//! Each matched (object, timer-handler) pair runs one daemon task:
//!
//! 1. sleep `initial_delay` once;
//! 2. loop until stopped (object deletion or engine shutdown):
//!    1. when the previous run succeeded, reset the retry state;
//!    2. idle gate: while the object changed within the last `idle`
//!       seconds, sleep until the idle period elapses (`idle_reset` moves
//!       with every essential change; sleeps are never shortened);
//!    3. run the handler once through the retry state machine, deliver its
//!       result into `status.<handler-id>`, and apply the daemon's patch;
//!    4. on a non-final outcome sleep the retry delay (overriding the
//!       schedule); otherwise sleep `interval` after the handler exits
//!       (kopf's non-sharp timing); with `idle` but no interval, wait for
//!       the next change; with neither, run once and stop forever.
//!
//! Timer retry state is in-memory only (kopf never persists daemon
//! progress), and the daemon's patch applies on every attempt.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::future::Future;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde_json::Value;
use tracing::{error, warn};

use crate::operator::engine::clock::{self, EngineClock};
use crate::operator::engine::events::EventSink;
use crate::operator::engine::handler::{HandlerArgs, HandlerKind, object_identity};
use crate::operator::engine::patch::Patch;
use crate::operator::engine::progress::{self, State};
use crate::operator::engine::reconcile::{ResourceApi, apply_timer_patch, execute_handler_once};
use crate::operator::engine::registry::TimerHandler;

/// Kopf's `background.cancellation_polling` concept: how often a stopping
/// daemon's shutdown is re-checked (the finalizer release waits for timers
/// to exit). The daemons here wake on a `Notify` at every sleep point
/// (`TimerStop::notified`), so a stopped daemon exits within microseconds
/// unless it is mid-handler — the re-check only has to outlive in-flight
/// handler work, not a sleep cycle. Kopf's 60 s default would hold every
/// in-flight CR's deletion for a full minute after its daemons have already
/// exited (each AIPerfJob carries monitor timers, so EVERY mid-run delete
/// stalled ~60 s).
pub const CANCELLATION_POLLING: Duration = Duration::from_secs(1);

/// Shared per-object timer context.
pub struct TimerHost {
    /// Whether the resource has a `status` subresource (patch routing).
    pub status_subresource: bool,
}

/// A stoppable signal observable both at sleep points and instantly.
#[derive(Clone, Default)]
pub(crate) struct TimerStop {
    stopped: Arc<AtomicBool>,
    notify: Arc<tokio::sync::Notify>,
}

impl TimerStop {
    fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }

    fn notified(&self) -> impl Future<Output = ()> {
        let notify = self.notify.clone();
        async move { notify.notified().await }
    }
}

/// One running timer daemon.
pub struct TimerDaemon {
    stop: TimerStop,
    task: tokio::task::JoinHandle<()>,
    forever_stopped: Rc<Cell<bool>>,
}

impl TimerDaemon {
    /// Signal the daemon to stop (it exits at its next wake).
    pub fn stop(&self) {
        self.stop.stop();
    }

    /// Whether the daemon task exited.
    #[must_use]
    pub fn exited(&self) -> bool {
        self.task.is_finished()
    }

    /// kopf's `forever_stopped`: a timer that exited without a stop request,
    /// including a completed one-shot or an unexpected task failure.
    #[must_use]
    pub fn forever_stopped(&self) -> bool {
        self.forever_stopped.get() || (self.exited() && !self.stop.is_stopped())
    }
}

impl Drop for TimerDaemon {
    /// Dropping the handle must not leave the daemon running. A
    /// `JoinHandle` detaches on drop, and the object's memory — the only
    /// holder of the daemon — is dropped when its worker retires, which
    /// includes the throttled-deletion path that never runs the cycle's own
    /// `stop_timers`. Signal the same cooperative stop `stop_daemons` does;
    /// the daemon exits at its next wake.
    fn drop(&mut self) {
        self.stop.stop();
    }
}

/// Spawn the matched, not-yet-running timers for one object (kopf's
/// `spawn_daemons`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_timers(
    handlers: &[&TimerHandler],
    running: &mut HashMap<String, TimerDaemon>,
    latest_body: Rc<RefCell<Value>>,
    idle_reset: Rc<Cell<i64>>,
    api: Rc<dyn ResourceApi>,
    events: EventSink,
    clock: EngineClock,
    host: &TimerHost,
    shutdown: &crate::operator::engine::runtime::Shutdown,
) {
    // Kopf's runner removes itself on exit. Retain only the one-shot
    // tombstones here: filter-stopped timers may restart on a later event,
    // but never while their previous invocation is still exiting. A daemon
    // that exited WITHOUT a stop request or a natural one-shot completion —
    // a panic in the daemon loop — stays tombstoned too, exactly as kopf's
    // `forever_stopped` intends; [`PanicReportGuard`] is what reports that
    // loss, at the moment it happens.
    running.retain(|_, daemon| !daemon.exited() || daemon.forever_stopped());
    let status_subresource = host.status_subresource;
    for &handler in handlers {
        if running.contains_key(&handler.id) {
            continue;
        }
        let stop = TimerStop::default();
        let forever_stopped = Rc::new(Cell::new(false));
        let daemon = TimerDaemon {
            stop: stop.clone(),
            forever_stopped: forever_stopped.clone(),
            task: tokio::task::spawn_local(timer_loop(
                Rc::new(handler.clone()),
                latest_body.clone(),
                idle_reset.clone(),
                api.clone(),
                events.clone(),
                clock.clone(),
                status_subresource,
                stop,
                forever_stopped,
                shutdown.clone(),
            )),
        };
        running.insert(handler.id.clone(), daemon);
    }
}

/// Re-match running timers after spawning (kopf's `match_daemons`).
/// Timers stop cooperatively, without cancelling an in-flight handler. Give
/// newly signalled tasks kopf's default ten zero-time cycles to exit, then
/// return a polling delay for any that are still releasing their resources.
/// Never-started handlers have no daemon to stop, and completed one-shots
/// retain their tombstones so they cannot be restarted.
pub(crate) async fn match_timers(
    handlers: &[&TimerHandler],
    running: &mut HashMap<String, TimerDaemon>,
) -> Vec<Duration> {
    let mut mismatching: Vec<_> = running
        .keys()
        .filter(|id| !handlers.iter().any(|handler| handler.id == **id))
        .cloned()
        .collect();
    mismatching.sort();
    let mut alive = false;
    for id in mismatching {
        let daemon = &running[&id];
        if daemon.forever_stopped() {
            continue;
        }
        if !daemon.stop.is_stopped() {
            daemon.stop();
            for _ in 0..10 {
                if daemon.exited() {
                    break;
                }
                tokio::task::yield_now().await;
            }
        }
        if daemon.exited() {
            running.remove(&id);
        } else {
            alive = true;
        }
    }
    if alive {
        vec![CANCELLATION_POLLING]
    } else {
        Vec::new()
    }
}

/// Stop all running timers for an object (kopf's `stop_daemons`): signal
/// them, give them kopf's default ten zero-time cycles to exit (the same
/// drain `match_timers` uses — stopped daemons wake on their `Notify` at
/// the next sleep point, so a daemon not caught mid-handler exits here),
/// drop the exited ones, and report the polling delay only while some
/// remain mid-handler — the finalizer release waits for this to drain.
pub(crate) async fn stop_timers(running: &mut HashMap<String, TimerDaemon>) -> Vec<Duration> {
    let mut any_running = false;
    for daemon in running.values() {
        if !daemon.exited() {
            daemon.stop();
            any_running = true;
        }
    }
    if any_running {
        for _ in 0..10 {
            if running.values().all(TimerDaemon::exited) {
                break;
            }
            tokio::task::yield_now().await;
        }
    }
    let mut alive = false;
    running.retain(|_, daemon| {
        if daemon.exited() {
            return false;
        }
        alive = true;
        true
    });
    if alive {
        vec![CANCELLATION_POLLING]
    } else {
        Vec::new()
    }
}

/// The daemon loop's panic reporter.
///
/// A panic anywhere in the loop's own machinery — including the inlined
/// patch application (`apply_timer_patch` → kube/HTTP/serde) — unwinds the
/// daemon task. kopf tombstones such daemons for the object's lifetime
/// (`_runner`'s finally: `stopper.reason is None` adds the handler to
/// `forever_stopped`), and so does this engine: [`TimerDaemon::forever_stopped`]
/// keeps the exit from ever respawning. What must not be tombstoned with it
/// is the EVIDENCE: nothing schedules a wake for a dead daemon, so a quiet
/// object would otherwise lose its timers — timeout enforcement, orphan
/// recovery, monitor snapshots — for the rest of the process's life with
/// only the panic hook's identity-less stderr line. The guard therefore
/// reports WHILE UNWINDING (`std::thread::panicking()` — ordinary exits and
/// task aborts drop it silently), with the object's identity, and posts a
/// Warning event so `kubectl describe` shows the loss.
struct PanicReportGuard {
    handler_id: String,
    body: Rc<RefCell<Value>>,
    events: EventSink,
}

impl Drop for PanicReportGuard {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            return;
        }
        let (namespace, name) = self
            .body
            .try_borrow()
            .map(|body| {
                let (namespace, name) = object_identity(&body);
                (namespace.map(str::to_owned), name.map(str::to_owned))
            })
            .unwrap_or_default();
        let namespace = namespace.as_deref().unwrap_or("");
        let name = name.as_deref().unwrap_or("");
        error!(
            handler = %self.handler_id,
            %namespace,
            %name,
            "timer daemon panicked; it stays tombstoned and will not be \
             restarted for this object"
        );
        // Best-effort on-object visibility; a nested panic while already
        // unwinding (e.g. the event queue is mid-borrow) must never abort
        // the process.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Ok(body) = self.body.try_borrow() {
                self.events.post(
                    &body,
                    crate::operator::engine::events::EventType::Warning,
                    "TimerDaemonPanicked",
                    &format!(
                        "Timer {} panicked; it stays tombstoned and will not be \
                         restarted for this object",
                        self.handler_id
                    ),
                );
            }
        }));
    }
}

/// The daemon loop (kopf's `_timer`).
#[allow(clippy::too_many_arguments)]
async fn timer_loop(
    handler: Rc<TimerHandler>,
    latest_body: Rc<RefCell<Value>>,
    idle_reset: Rc<Cell<i64>>,
    api: Rc<dyn ResourceApi>,
    events: EventSink,
    clock: EngineClock,
    status_subresource: bool,
    stop: TimerStop,
    forever_stopped: Rc<Cell<bool>>,
    shutdown: crate::operator::engine::runtime::Shutdown,
) {
    let _panic_report = PanicReportGuard {
        handler_id: handler.id.clone(),
        body: latest_body.clone(),
        events: events.clone(),
    };
    if let Some(initial_delay) = handler.initial_delay
        && !sleep_or_stopped(&clock, &stop, &shutdown, initial_delay).await
    {
        return;
    }

    let mut state =
        State::new().with_handlers(std::slice::from_ref(&handler.id), clock.now_utc_ns());
    let mut committed_events = std::collections::HashSet::new();
    loop {
        if stop.is_stopped() || shutdown.is_triggered() {
            return;
        }
        // A succeeded timer restarts its retry counters from scratch.
        if state.done() {
            state =
                State::new().with_handlers(std::slice::from_ref(&handler.id), clock.now_utc_ns());
        }

        // Idle gate: wait out any changes younger than `idle`.
        if let Some(idle) = handler.idle {
            loop {
                let elapsed = clock::ns_duration(clock.now_ns() - idle_reset.get());
                if stop.is_stopped() {
                    return;
                }
                if elapsed >= idle {
                    break;
                }
                if !sleep_or_stopped(&clock, &stop, &shutdown, idle - elapsed).await {
                    return;
                }
            }
        }

        let started = clock.now_ns();
        let handler_state = state
            .get(&handler.id)
            .cloned()
            .unwrap_or_else(|| progress::HandlerState::from_scratch(clock.now_utc_ns(), None));
        let body = latest_body.borrow().clone();
        let cell = Rc::new(RefCell::new(Patch::new()));
        let transaction = events.transaction();
        let args = HandlerArgs {
            kind: HandlerKind::Timer,
            body: Rc::new(body),
            patch: cell.clone(),
            old: Rc::new(None),
            new: Rc::new(None),
            diff: Rc::new(Vec::new()),
            initial: false,
            deleted: false,
            event_type: None,
            retry: handler_state.retries,
            started_utc_ns: handler_state.started_utc_ns,
            runtime: handler_state.runtime(clock.now_utc_ns()),
            events: transaction.clone(),
            clock: clock.clone(),
        };
        let outcome = match execute_handler_once(
            handler.handler.as_ref(),
            &handler.id,
            args,
            &handler_state,
            handler.timeout,
            handler.retries,
            handler.backoff,
            handler.errors.unwrap_or_default(),
            &clock,
        )
        .await
        {
            Some(outcome) => outcome,
            // The dispatch is cancelled only by engine shutdown.
            None => return,
        };
        let mut patch = std::mem::take(&mut *cell.borrow_mut());
        let mut outcomes = std::collections::BTreeMap::new();
        outcomes.insert(handler.id.clone(), outcome);
        state = state.with_outcomes(&outcomes, clock.now_utc_ns());
        progress::deliver_results(&outcomes, &mut patch);

        // Observations are recomputed on the next tick; terminal/effect
        // publication is retained independently of handler effects.
        // A retry must not repeat a completion claim or workload deletion.
        let retains_effects = patch
            .overlay
            .pointer("/status/phase")
            .and_then(serde_json::Value::as_str)
            .is_some_and(crate::operator::engine::reconcile::is_terminal_phase)
            || !patch.fns.is_empty();
        let mut publication_failures = 0_u32;
        loop {
            let fresh = latest_body.borrow().clone();
            if patch.fence_uid.as_deref().is_some_and(|uid| {
                fresh
                    .pointer("/metadata/uid")
                    .and_then(serde_json::Value::as_str)
                    != Some(uid)
            }) {
                break; // stale incarnation: discard both patch and Events
            }
            if crate::operator::engine::reconcile::would_regress_terminal_status(
                fresh.get("status"),
                &patch.overlay["status"],
            ) {
                break; // the observation was superseded by terminal authority
            }
            let result =
                apply_timer_patch(&api, &latest_body, &mut patch, status_subresource, &clock).await;
            if result.is_ok() && patch.is_empty() {
                if matches!(result, Ok(true)) {
                    transaction.commit_to(&events, &mut committed_events);
                }
                break;
            }
            if let Err(error) = result {
                let (namespace, name) = object_identity(&fresh);
                warn!(%error, handler = %handler.id, namespace = %namespace.unwrap_or(""),
                    name = %name.unwrap_or(""), "timer publication failed; retaining the batch");
            }
            if !retains_effects {
                break; // recompute observations without stopping timeout/completion detection
            }
            let delay =
                Duration::from_millis(250_u64.saturating_mul(1 << publication_failures.min(7)))
                    .min(Duration::from_secs(30));
            publication_failures = publication_failures.saturating_add(1);
            if !sleep_or_stopped(&clock, &stop, &shutdown, delay).await {
                return;
            }
        }

        if !state.done() {
            let delay = state.delay(clock.now_utc_ns()).unwrap_or(Duration::ZERO);
            if !sleep_or_stopped(&clock, &stop, &shutdown, delay).await {
                return;
            }
        } else if let Some(interval) = handler.interval {
            if !sleep_or_stopped(&clock, &stop, &shutdown, interval).await {
                return;
            }
        } else if let Some(idle) = handler.idle {
            // Idle-only timers wait for the next change (a new essential
            // diff moves idle_reset forward).
            while idle_reset.get() <= started {
                if !sleep_or_stopped(&clock, &stop, &shutdown, idle).await {
                    return;
                }
            }
        } else {
            // Only natural exits suppress future spawning. A filter stop
            // during this invocation must leave even a one-shot restartable.
            forever_stopped.set(!stop.is_stopped() && !shutdown.is_triggered());
            return;
        }
    }
}

/// Sleep unless the stop or shutdown signal fires first; `false` means
/// stopped.
async fn sleep_or_stopped(
    clock: &EngineClock,
    stop: &TimerStop,
    shutdown: &crate::operator::engine::runtime::Shutdown,
    delay: Duration,
) -> bool {
    if stop.is_stopped() || shutdown.is_triggered() {
        return false;
    }
    tokio::select! {
        () = clock.sleep(delay) => !stop.is_stopped() && !shutdown.is_triggered(),
        () = stop.notified() => false,
        () = shutdown.wait() => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::{Arc, Mutex};

    /// A `tracing` capture so the guard tests can assert the exact report
    /// (the integration suites carry their own copy under tests/support).
    #[derive(Clone, Default)]
    struct LogCapture {
        buffer: Arc<Mutex<Vec<u8>>>,
    }

    impl LogCapture {
        fn install(&self) -> tracing::subscriber::DefaultGuard {
            let writer = self.clone();
            let subscriber = tracing_subscriber::fmt()
                .with_writer(move || writer.clone())
                .with_ansi(false)
                .with_max_level(tracing::Level::DEBUG)
                .finish();
            tracing::subscriber::set_default(subscriber)
        }

        fn count(&self, needle: &str) -> usize {
            String::from_utf8_lossy(&self.buffer.lock().expect("log buffer poisoned"))
                .matches(needle)
                .count()
        }
    }

    impl Write for LogCapture {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.buffer.lock().expect("log buffer poisoned").write(buf)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.buffer.lock().expect("log buffer poisoned").flush()
        }
    }

    /// A `ResourceApi` whose writes panic in the caller's task — the
    /// dependency-panic class (kube/HTTP/serde) that runs inline in the
    /// daemon loop via `apply_timer_patch`.
    struct PanickingApi;

    impl ResourceApi for PanickingApi {
        fn patch_merge<'a>(
            &'a self,
            _namespace: Option<&'a str>,
            _name: &'a str,
            _patch: &'a Value,
        ) -> std::pin::Pin<
            Box<
                dyn Future<Output = Result<Value, crate::operator::engine::error::EngineError>>
                    + 'a,
            >,
        > {
            panic!("malformed apiserver response")
        }

        fn patch_merge_status<'a>(
            &'a self,
            _namespace: Option<&'a str>,
            _name: &'a str,
            _patch: &'a Value,
        ) -> std::pin::Pin<
            Box<
                dyn Future<Output = Result<Value, crate::operator::engine::error::EngineError>>
                    + 'a,
            >,
        > {
            panic!("malformed apiserver response")
        }

        fn patch_json<'a>(
            &'a self,
            _namespace: Option<&'a str>,
            _name: &'a str,
            _ops: &'a [Value],
        ) -> std::pin::Pin<
            Box<
                dyn Future<Output = Result<Value, crate::operator::engine::error::EngineError>>
                    + 'a,
            >,
        > {
            panic!("malformed apiserver response")
        }

        fn patch_json_status<'a>(
            &'a self,
            _namespace: Option<&'a str>,
            _name: &'a str,
            _ops: &'a [Value],
        ) -> std::pin::Pin<
            Box<
                dyn Future<Output = Result<Value, crate::operator::engine::error::EngineError>>
                    + 'a,
            >,
        > {
            panic!("malformed apiserver response")
        }
    }

    #[test]
    fn the_panic_guard_reports_with_identity_and_posts_an_event() {
        let capture = LogCapture::default();
        let _default = capture.install();
        let (sink, _drain) =
            EventSink::new(crate::operator::engine::events::PostingSettings::default());
        let body = Rc::new(RefCell::new(serde_json::json!({
            "metadata": {"namespace": "bench-ns", "name": "bench-1"}
        })));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _report = PanicReportGuard {
                handler_id: "heartbeat_watchdog".to_owned(),
                body: body.clone(),
                events: sink.clone(),
            };
            panic!("simulated daemon failure");
        }));
        assert!(result.is_err(), "the test panic unwound");
        assert_eq!(capture.count("timer daemon panicked"), 1);
        assert_eq!(
            capture.count("bench-ns"),
            1,
            "the report carries the namespace"
        );
        assert_eq!(capture.count("bench-1"), 1, "the report carries the name");
        assert_eq!(sink.queued_len(), 1, "a Warning event was posted");
    }

    #[test]
    fn the_panic_guard_is_silent_on_an_ordinary_exit() {
        let capture = LogCapture::default();
        let _default = capture.install();
        let (sink, _drain) =
            EventSink::new(crate::operator::engine::events::PostingSettings::default());
        let body = Rc::new(RefCell::new(serde_json::json!({"metadata": {}})));
        drop(PanicReportGuard {
            handler_id: "watchdog".to_owned(),
            body,
            events: sink.clone(),
        });
        assert_eq!(capture.count("timer daemon panicked"), 0);
        assert_eq!(sink.queued_len(), 0);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn an_unrequested_task_exit_is_forever_stopped() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let daemon = TimerDaemon {
                    stop: TimerStop::default(),
                    task: tokio::task::spawn_local(async { panic!("unexpected timer failure") }),
                    forever_stopped: Rc::new(Cell::new(false)),
                };
                for _ in 0..10 {
                    if daemon.exited() {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
                assert!(daemon.exited());
                assert!(daemon.forever_stopped());
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stop_timers_drains_a_sleeping_daemon_within_the_same_cycle() {
        // Stopped daemons wake on their Notify at the next sleep point, so
        // stop_timers' zero-time re-checks (kopf's ten-cycle drain, same as
        // match_timers) let a daemon that is NOT mid-handler exit before any
        // polling delay is reported: the finalizer release does not wait out
        // a CANCELLATION_POLLING cycle for a daemon that has already exited.
        tokio::task::LocalSet::new()
            .run_until(async {
                let stop = TimerStop::default();
                let task_stop = stop.clone();
                let task = tokio::task::spawn_local(async move {
                    // The daemon's own shape (timer_loop): the flag is checked
                    // at every sleep point, so a stop signalled before the
                    // task first schedules is not a lost wakeup.
                    while !task_stop.is_stopped() {
                        tokio::select! {
                            () = task_stop.notified() => {}
                            () = tokio::task::yield_now() => {}
                        }
                    }
                });
                let mut running = HashMap::from([(
                    "monitor".to_owned(),
                    TimerDaemon {
                        stop,
                        task,
                        forever_stopped: Rc::new(Cell::new(false)),
                    },
                )]);
                let delays = stop_timers(&mut running).await;
                assert!(
                    delays.is_empty(),
                    "a daemon parked at its sleep point drains in-cycle: {delays:?}"
                );
                assert!(running.is_empty());
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stop_timers_reports_the_polling_delay_only_while_a_daemon_is_mid_handler() {
        // A daemon caught mid-handler cannot observe the stop signal until
        // the handler returns, so stop_timers reports the CANCELLATION_POLLING
        // re-check delay for it — the re-check must stay short, or every
        // in-flight CR's deletion stalls long after its timers have exited —
        // and once the handler completes, the next cycle drains the daemon
        // with no further delay.
        tokio::task::LocalSet::new()
            .run_until(async {
                let stop = TimerStop::default();
                let task_stop = stop.clone();
                let handler_gate = Rc::new(tokio::sync::Notify::new());
                let gate = handler_gate.clone();
                let task = tokio::task::spawn_local(async move {
                    // Mid-handler shape: the handler awaits its own gate and
                    // the stop flag is only observed once it returns.
                    gate.notified().await;
                    while !task_stop.is_stopped() {
                        tokio::task::yield_now().await;
                    }
                });
                let mut running = HashMap::from([(
                    "monitor".to_owned(),
                    TimerDaemon {
                        stop,
                        task,
                        forever_stopped: Rc::new(Cell::new(false)),
                    },
                )]);
                let delays = stop_timers(&mut running).await;
                assert_eq!(delays, vec![CANCELLATION_POLLING]);
                assert!(
                    CANCELLATION_POLLING <= Duration::from_secs(1),
                    "the deletion drain re-check must stay prompt: {CANCELLATION_POLLING:?}"
                );
                handler_gate.notify_one();
                for _ in 0..10 {
                    if running["monitor"].exited() {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
                assert!(
                    stop_timers(&mut running).await.is_empty(),
                    "the exited daemon drains on the next cycle with no delay"
                );
                assert!(running.is_empty());
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_panicking_daemon_reports_at_exit_and_stays_tombstoned_across_spawn_passes() {
        let capture = LogCapture::default();
        let _default = capture.install();
        tokio::task::LocalSet::new()
            .run_until(async {
                let api: Rc<dyn ResourceApi> = Rc::new(PanickingApi);
                let (sink, _drain) =
                    EventSink::new(crate::operator::engine::events::PostingSettings::default());
                let body = serde_json::json!({
                    "apiVersion": "aiperf.nvidia.com/v1alpha1",
                    "kind": "AIPerfJob",
                    "metadata": {"namespace": "bench-ns", "name": "bench-1", "uid": "uid-1"},
                    "spec": {"benchmark": {"endpoint": {"urls": ["http://x"]}}},
                });
                let handler = TimerHandler {
                    id: "watchdog".to_owned(),
                    resource: crate::operator::engine::registry::ResourceSelector::aiperf_jobs(),
                    interval: None,
                    initial_delay: None,
                    idle: None,
                    errors: None,
                    timeout: None,
                    retries: None,
                    backoff: None,
                    filters: crate::operator::engine::registry::Filters::default(),
                    // A result stages `status.watchdog` into the daemon's
                    // patch, so the tick reaches `apply_timer_patch` — where
                    // the api's panic unwinds the daemon task.
                    handler: crate::operator::engine::handler::handler_fn(|_| {
                        Box::pin(async { Ok(Some(serde_json::json!({"ok": true}))) })
                    }),
                };
                let clock = EngineClock::simulated(
                    Rc::new(aiperf_core::clock::SimClock::new()),
                    1_792_972_800_000_000_000,
                )
                .expect("sim clock anchors");
                let shutdown = crate::operator::engine::runtime::Shutdown::default();
                let mut running = HashMap::new();
                let spawn = |running: &mut HashMap<String, TimerDaemon>| {
                    spawn_timers(
                        &[&handler],
                        running,
                        Rc::new(RefCell::new(body.clone())),
                        Rc::new(Cell::new(0)),
                        api.clone(),
                        sink.clone(),
                        clock.clone(),
                        &TimerHost {
                            status_subresource: true,
                        },
                        &shutdown,
                    );
                };
                spawn(&mut running);
                for _ in 0..16 {
                    if running["watchdog"].exited() {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
                assert!(
                    running["watchdog"].exited(),
                    "the patch panic killed the daemon"
                );
                assert!(
                    running["watchdog"].forever_stopped(),
                    "kopf parity: the unrequested exit stays tombstoned"
                );
                assert_eq!(
                    capture.count("timer daemon panicked"),
                    1,
                    "the panic is reported at exit, with no wake needed"
                );
                assert_eq!(
                    capture.count("bench-ns"),
                    1,
                    "the report carries the namespace"
                );
                assert_eq!(capture.count("bench-1"), 1, "the report carries the name");
                assert_eq!(sink.queued_len(), 1, "a Warning event was posted");

                // A later spawn pass must neither resurrect the daemon nor
                // repeat the report.
                spawn(&mut running);
                assert_eq!(running.len(), 1, "the tombstone blocks respawning");
                assert_eq!(
                    capture.count("timer daemon panicked"),
                    1,
                    "the report fired exactly once"
                );
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn dropping_the_handle_stops_the_daemon() {
        // A `JoinHandle` detaches on drop, so a worker retired without a
        // deletion cycle (the throttled-deletion path) would leave its timers
        // running forever. The drop itself must signal the cooperative stop.
        tokio::task::LocalSet::new()
            .run_until(async {
                let stop = TimerStop::default();
                let observed = Rc::new(Cell::new(false));
                let task_stop = stop.clone();
                let task_observed = observed.clone();
                let task = tokio::task::spawn_local(async move {
                    // The daemon's own shape: check the flag at every sleep
                    // point, and wake on the notification.
                    while !task_stop.is_stopped() {
                        tokio::select! {
                            () = task_stop.notified() => {}
                            () = tokio::task::yield_now() => {}
                        }
                    }
                    task_observed.set(true);
                });
                let daemon = TimerDaemon {
                    stop,
                    task,
                    forever_stopped: Rc::new(Cell::new(false)),
                };
                drop(daemon);
                for _ in 0..16 {
                    if observed.get() {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
                assert!(
                    observed.get(),
                    "the daemon observed the stop the drop signalled"
                );
            })
            .await;
    }
}
