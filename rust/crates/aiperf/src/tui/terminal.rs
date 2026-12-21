// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The interactive terminal runtime for the dashboard.
//!
//! One dedicated thread owns the terminal: it enters the alternate screen,
//! drains the coalescing [`Inbox`] at the oracle's 10 FPS refresh, draws, and
//! handles input. Producers only touch the inbox, so a slow or blocked TTY can
//! never stall protocol drainage. The terminal is restored on shutdown, on
//! thread exit, and from a panic hook.

pub mod export;
pub mod inbox;
pub mod input;

use std::io::{self, Stdout, Write as _};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crossterm::event::{self, DisableMouseCapture, EnableMouseCapture, Event};
use crossterm::terminal::{
    BeginSynchronizedUpdate, Clear, ClearType, EndSynchronizedUpdate, EnterAlternateScreen,
    LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use crossterm::{execute, queue};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;

use crate::tui::app::{Dashboard, Effect};
use crate::tui::chrome::toast::Severity;
use crate::tui::model::now_ns;
use crate::tui::shell::Shell;
use inbox::Inbox;
use input::{ClickTracker, MouseIntent};

/// Oracle `SPINNER_REFRESH_RATE` / `LOG_REFRESH_INTERVAL`.
const FRAME_INTERVAL: Duration = Duration::from_millis(100);

/// Runtime options.
#[derive(Clone)]
pub struct RuntimeConfig {
    /// Header title (`NVIDIA AIPerf`).
    pub title: String,
    /// Directory for `ctrl+s` screenshots (under the run's artifacts).
    pub screenshot_dir: Option<PathBuf>,
    /// Start in the oracle's preconfigured realtime-dashboard display mode.
    pub is_realtime_dashboard_mode: bool,
    /// Called on the render thread for each host request; must not block.
    pub on_request: Arc<dyn Fn(HostRequest) + Send + Sync>,
}

impl std::fmt::Debug for RuntimeConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RuntimeConfig")
            .field("title", &self.title)
            .field("screenshot_dir", &self.screenshot_dir)
            .field(
                "is_realtime_dashboard_mode",
                &self.is_realtime_dashboard_mode,
            )
            .finish_non_exhaustive()
    }
}

/// Host-facing requests produced by the dashboard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostRequest {
    /// Cancel the benchmark gracefully.
    Cancel,
    /// Stop now (second ctrl+c).
    ForceQuit,
    /// Switch GPU telemetry to live publication.
    EnableLiveGpuTelemetry,
}

/// A running dashboard.
pub struct DashboardRuntime {
    inbox: Arc<Inbox>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<io::Result<()>>>,
    /// Fires when the render thread fully exits (a panic drops it instead).
    done: Option<mpsc::Receiver<()>>,
}

impl DashboardRuntime {
    /// Take over the terminal (stdout) and start drawing.
    ///
    /// # Errors
    /// Returns the terminal setup error when raw mode or the alternate screen cannot be entered.
    pub fn start(config: RuntimeConfig) -> io::Result<Self> {
        let inbox = Arc::new(Inbox::default());
        let stop = Arc::new(AtomicBool::new(false));
        let (ready_tx, ready_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let thread = {
            let inbox = Arc::clone(&inbox);
            let stop = Arc::clone(&stop);
            std::thread::Builder::new()
                .name("aiperf-dashboard".to_owned())
                .spawn(move || {
                    let result = run(&config, &inbox, &stop, &ready_tx);
                    // Signal exit explicitly; a panic drops the sender and the
                    // shutdown waiter reads Disconnected instead.
                    let _ = done_tx.send(());
                    result
                })?
        };
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                inbox,
                stop,
                thread: Some(thread),
                done: Some(done_rx),
            }),
            Ok(Err(err)) => {
                let _ = thread.join();
                Err(err)
            }
            Err(_) => Err(thread
                .join()
                .map_err(|_| io::Error::other("dashboard thread panicked"))?
                .err()
                .unwrap_or_else(|| io::Error::other("dashboard thread exited during setup"))),
        }
    }

    /// The inbox producers write to.
    #[must_use]
    pub fn inbox(&self) -> Arc<Inbox> {
        Arc::clone(&self.inbox)
    }

    /// Stop drawing and restore the terminal.
    ///
    /// # Errors
    /// Returns the render thread's terminal I/O error, if any.
    pub fn shutdown(mut self) -> io::Result<()> {
        self.stop_and_join()
    }

    fn stop_and_join(&mut self) -> io::Result<()> {
        self.stop.store(true, Ordering::Release);
        // Bound the renderer join: a render thread blocked on a wedged TTY
        // write must not hang the run's exit. The done signal fires when the
        // thread has fully exited, so joining after it is immediate; on
        // timeout or a panicked renderer the handle detaches.
        if let Some(done) = self.done.take() {
            match done.recv_timeout(std::time::Duration::from_secs(2)) {
                Ok(()) => {}
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    // A render thread blocked on a wedged TTY write never runs
                    // its TerminalGuard drop, so restore the terminal directly
                    // before detaching. The restore writes to /dev/tty (a
                    // fresh nonblocking handle with a poll deadline), never
                    // the shared stdout the wedged renderer may hold. If it
                    // cannot fully complete, the run is marked degraded so the
                    // caller does not present an ordinary terminal summary
                    // onto an unrestored screen.
                    if !restore_via_tty() {
                        DEGRADED_RESTORE.store(true, Ordering::Release);
                    }
                    let _ = self.thread.take();
                    return Ok(());
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    let _ = self.thread.take();
                    return Err(io::Error::other("dashboard thread panicked"));
                }
            }
        }
        match self.thread.take() {
            Some(thread) => thread
                .join()
                .map_err(|_| io::Error::other("dashboard thread panicked"))?,
            None => Ok(()),
        }
    }
}

impl Drop for DashboardRuntime {
    fn drop(&mut self) {
        let _ = self.stop_and_join();
    }
}

/// Whether a dashboard currently owns the terminal (raw mode + alternate screen).
static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Set only when a restore FULLY completed (all restore bytes written and raw
/// mode off). `ACTIVE == false` alone is not proof: restore_if_active clears
/// it before its writes, so a wedged renderer can leave a claimed-but-
/// unfinished restore. The bounded fallback must not treat a claim as done.
static RESTORE_DONE: AtomicBool = AtomicBool::new(false);

/// Set when a bounded shutdown could not prove full terminal restoration
/// (the restore write did not complete inside its deadline). The caller's
/// summary path must not write an ordinary summary onto an unrestored screen.
/// Reset when a new dashboard session takes the terminal.
static DEGRADED_RESTORE: AtomicBool = AtomicBool::new(false);

/// Whether the last bounded restore completed fully. Read by the summary
/// path to decide between ordinary output and the degraded note.
pub fn restore_was_degraded() -> bool {
    DEGRADED_RESTORE.load(Ordering::Acquire)
}

/// Mark the terminal restore as unproven from outside the restore paths:
/// a caller that could not wait for an in-flight release to finish (the
/// follower's bounded wait expired with completion still unproven) must not
/// let the summary print onto a possibly active alternate screen, so it
/// downgrades the run to the degraded path instead.
pub fn mark_restore_unproven() {
    DEGRADED_RESTORE.store(true, Ordering::Release);
}

/// Report a degraded restore through the bounded channel: a single short
/// write to /dev/tty (nonblocking, deadline-bound), never the shared stdout
/// an unrestored renderer may still hold. No ordinary summary is written by
/// the caller on this path.
#[cfg(unix)]
pub fn report_degraded_restore() {
    let note = b"[dashboard restore incomplete; terminal left as-is]
";
    if let Ok(file) = std::fs::File::options().write(true).open("/dev/tty") {
        use std::os::unix::io::AsRawFd;
        let fd = file.as_raw_fd();
        // SAFETY: fd is valid for this call's lifetime.
        unsafe {
            let flags = libc::fcntl(fd, libc::F_GETFL);
            // Both fcntl calls must succeed: without nonblocking mode the
            // write below could block on a full kernel output queue.
            if flags >= 0 && libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) >= 0 {
                let mut pfd = libc::pollfd {
                    fd,
                    events: libc::POLLOUT,
                    revents: 0,
                };
                if libc::poll(&mut pfd, 1, 200) > 0 {
                    libc::write(fd, note.as_ptr().cast(), note.len());
                }
            }
        }
    }
}

/// Non-Unix: no bounded console-write primitive exists here; the degraded
/// flag is already set and the summary is suppressed, so there is nothing
/// further to report on this path.
#[cfg(not(unix))]
pub fn report_degraded_restore() {}

/// Serializes drawing a frame against restoring the terminal, so a restore
/// from another thread (a caught panic, a signal exit) never interleaves with
/// a frame and the render loop never draws after it.
static TERMINAL: Mutex<()> = Mutex::new(());

/// Longest a restore waits for an in-flight frame; a panic raised while that
/// frame holds the lock must not deadlock the restore.
const RESTORE_WAIT: Duration = Duration::from_millis(200);

/// Restore only if `generation` is still the active session. The check and
/// the restore claim are one synchronized operation: the generation is
/// revalidated inside the terminal critical section, so a stale renderer's
/// guard that passed an earlier check cannot resume and claim a new session.
fn restore_if_current(generation: u64) {
    let deadline = Instant::now() + RESTORE_WAIT;
    let Some(_frame) = (loop {
        match TERMINAL.try_lock() {
            Ok(guard) => break Some(guard),
            Err(std::sync::TryLockError::Poisoned(poisoned)) => break Some(poisoned.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(std::sync::TryLockError::WouldBlock) => break None,
        }
    }) else {
        // Without the lock the generation check proves nothing: a successor
        // can be mid-entry holding it (its generation bump happens inside),
        // so an unlocked check-then-restore could clear the successor's
        // claim. A guard-scoped restore only ever runs under the lock; the
        // wedged-renderer case is recovered by the session's own
        // stop_and_join deadline via restore_via_tty, which needs no lock.
        return;
    };
    // Revalidate the generation INSIDE the critical section, atomically with
    // the restore claim: a successor that entered between the caller's check
    // and this lock already owns the terminal.
    if generation != GENERATION.load(Ordering::Acquire) {
        return;
    }
    restore_locked();
}

/// Restore the terminal if a dashboard owns it; idempotent and safe from any
/// thread. Hosts call this before exiting the process without unwinding
/// (e.g. `std::process::exit` from a signal owner).
pub fn restore_if_active() {
    let deadline = Instant::now() + RESTORE_WAIT;
    let _frame = loop {
        match TERMINAL.try_lock() {
            Ok(guard) => break Some(guard),
            Err(std::sync::TryLockError::Poisoned(poisoned)) => break Some(poisoned.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(std::sync::TryLockError::WouldBlock) => break None,
        }
    };
    restore_locked();
}

/// The restore body, run inside the terminal critical section.
fn restore_locked() {
    if ACTIVE.swap(false, Ordering::AcqRel) {
        let mut out = io::stdout();
        let restored = execute!(
            out,
            DisableMouseCapture,
            LeaveAlternateScreen,
            crossterm::cursor::Show
        )
        .is_ok();
        let raw_off = disable_raw_mode().is_ok();
        // Only a fully completed restore (bytes written AND raw mode off)
        // marks the terminal as done; a partial one leaves it unproven AND
        // degraded — the summary path must not take the ordinary branch.
        if restored && raw_off {
            RESTORE_DONE.store(true, Ordering::Release);
        } else {
            DEGRADED_RESTORE.store(true, Ordering::Release);
        }
    }
}

/// Restore the terminal through a separately opened nonblocking /dev/tty
/// handle, bypassing the shared stdout handle a wedged renderer may be
/// holding. The raw-mode disable is an ioctl, not a stream write, so it
/// never blocks on output; the screen-restore sequence writes with a poll
/// deadline so a full kernel output queue cannot hold the shutdown either.
/// Returns true only when raw mode is off AND the full sequence was written.
/// Falls back to the shared-stdout restore when /dev/tty is unavailable.
#[cfg(unix)]
fn restore_via_tty() -> bool {
    // A claim is not a completion: another thread may have cleared ACTIVE and
    // be mid-restore (or wedged in it). Only a completed restore counts.
    if RESTORE_DONE.load(Ordering::Acquire) {
        return true;
    }
    if !ACTIVE.swap(false, Ordering::AcqRel) {
        // Someone claimed the restore but has not completed it; we cannot
        // prove the screen state, so this path is degraded.
        return false;
    }
    // Disable raw mode FIRST: it is an ioctl on the terminal, never a stream
    // write, so it always completes even when the output queue is wedged.
    let raw_off = disable_raw_mode().is_ok();
    // The full crossterm DisableMouseCapture inverse plus leave-alt-screen and
    // show-cursor: every mode the startup path enables.
    let sequence = b"\x1b[?1006l\x1b[?1015l\x1b[?1003l\x1b[?1002l\x1b[?1000l\x1b[?1049l\x1b[?25h";
    let Ok(tty) = std::fs::File::options().write(true).open("/dev/tty") else {
        return false; // cannot prove the screen was restored
    };
    use std::os::unix::io::AsRawFd;
    let fd = tty.as_raw_fd();
    // SAFETY: fd is valid for the lifetime of this call.
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFL);
        if flags < 0 || libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) < 0 {
            return false; // cannot bound the write without nonblocking mode
        }
        let deadline = Instant::now() + RESTORE_WAIT;
        let mut written = 0;
        while written < sequence.len() {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return false; // deadline exhausted with bytes unwritten
            }
            let mut pfd = libc::pollfd {
                fd,
                events: libc::POLLOUT,
                revents: 0,
            };
            let ms = remaining.as_millis().min(i32::MAX as u128) as i32;
            let ready = libc::poll(&mut pfd, 1, ms);
            if ready <= 0 {
                return false; // timeout or poll error: not fully written
            }
            let n = libc::write(
                fd,
                sequence[written..].as_ptr().cast(),
                sequence.len() - written,
            );
            if n < 0 {
                return false;
            }
            written += n as usize;
        }
    }
    if raw_off {
        // Only a fully completed restore marks the terminal as done — a
        // partial write leaves the claim incomplete for the next caller.
        RESTORE_DONE.store(true, Ordering::Release);
    }
    raw_off
}

/// Non-Unix fallback: no /dev/tty; restore what the platform allows without
/// a blocking stream write. Raw-mode disable is a console API call, not a
/// stream write, so it always completes; the screen content is left to the
/// process exit. Returns whether the terminal mode was restored.
#[cfg(not(unix))]
fn restore_via_tty() -> bool {
    // A claim is not a completion: only a prior full restore counts.
    if RESTORE_DONE.load(Ordering::Acquire) {
        return true;
    }
    if !ACTIVE.swap(false, Ordering::AcqRel) {
        return false; // claimed but unproven
    }
    // Raw-mode disable is a console API call, not a stream write; the
    // alternate-screen content is left to the process exit, so this path is
    // degraded unless the restore fully completed (which it cannot prove
    // without a bounded screen-restore write).
    let _ = disable_raw_mode();
    false
}

/// Restores the terminal when dropped, including during unwinding.
/// Which dashboard session currently owns the terminal. A detached renderer's
/// guard can only restore the session it entered for — a stale drop after a
/// new session entered must not restore (or claim) the new session's screen.
static GENERATION: AtomicU64 = AtomicU64::new(0);

struct TerminalGuard {
    generation: u64,
}

impl TerminalGuard {
    fn enter(out: &mut Stdout) -> io::Result<Self> {
        // Session entry, identity validation, and restoration ownership
        // acquisition all serialize on the same lock: a stale renderer's
        // restore claim can never interleave with a new session's entry.
        let _frame = TERMINAL.lock().unwrap_or_else(PoisonError::into_inner);
        enable_raw_mode()?;
        ACTIVE.store(true, Ordering::Release);
        // A new session owns the terminal: the prior run's degraded-restore
        // state must not leak into this one's summary decision, and the old
        // session's detached renderer must not restore this one's screen.
        RESTORE_DONE.store(false, Ordering::Release);
        DEGRADED_RESTORE.store(false, Ordering::Release);
        let guard = Self {
            generation: GENERATION.fetch_add(1, Ordering::AcqRel) + 1,
        };
        if let Err(err) = execute!(
            out,
            EnterAlternateScreen,
            EnableMouseCapture,
            crossterm::cursor::Hide
        ) {
            // Partial entry (raw mode enabled, ownership claimed, screen write
            // failed): the guard's drop must be able to take the lock for its
            // generation-fenced restore, and locals drop in reverse order —
            // release the entry lock FIRST or the drop times out on the lock
            // this frame still holds and leaves raw mode enabled.
            drop(_frame);
            drop(guard);
            return Err(err);
        }
        Ok(guard)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        // Restore only if this guard's session is still the active one, and
        // check it atomically with the claim: a stale guard resuming after a
        // new session entered must not restore (or claim) that screen.
        restore_if_current(self.generation);
    }
}

/// Install one process-wide panic hook that restores an active dashboard's
/// terminal before the panic message prints; it never stacks across runs.
fn install_panic_hook() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            restore_if_active();
            previous(info);
        }));
    });
}

/// Marks the inbox closed however the render thread ends (return, error, panic),
/// so hosts stop routing output to a dashboard nobody draws.
struct CloseOnExit<'a>(&'a Inbox);

impl Drop for CloseOnExit<'_> {
    fn drop(&mut self) {
        self.0.close();
    }
}

fn run(
    config: &RuntimeConfig,
    inbox: &Inbox,
    stop: &AtomicBool,
    ready: &Sender<io::Result<()>>,
) -> io::Result<()> {
    let _close = CloseOnExit(inbox);
    let mut out = io::stdout();
    let guard = match TerminalGuard::enter(&mut out) {
        Ok(guard) => guard,
        Err(err) => {
            let message = err.to_string();
            let _ = ready.send(Err(err));
            return Err(io::Error::other(message));
        }
    };
    // This session's generation: a detached renderer that outlived its own
    // release must not draw into a later session's terminal.
    let my_generation = guard.generation;
    install_panic_hook();
    let mut terminal = Terminal::new(CrosstermBackend::new(io::stdout()))?;
    // `Terminal::clear` snapshots the cursor with a DSR query (`ESC[6n`) that some
    // terminals and multiplexers never answer; clear the alternate screen directly.
    execute!(io::stdout(), Clear(ClearType::All))?;
    let _ = ready.send(Ok(()));

    let started = Instant::now();
    let mono = || started.elapsed().as_secs_f64();
    let mut shell = Shell::new(config.title.clone());
    shell
        .run_mut()
        .set_live_telemetry_active(config.is_realtime_dashboard_mode);
    let mut clicks = ClickTracker::default();
    while !stop.load(Ordering::Acquire) {
        let frame_start = Instant::now();
        inbox.drain_into(&mut shell, mono());
        let now = now_ns();
        let t = mono();
        let area = {
            let _frame = TERMINAL.lock().unwrap_or_else(PoisonError::into_inner);
            // Another thread restored the terminal (a caught panic) or a new
            // session took it over: stop rather than draw over the main screen
            // or the successor's screen.
            if !ACTIVE.load(Ordering::Acquire)
                || my_generation != GENERATION.load(Ordering::Acquire)
            {
                break;
            }
            draw_frame(&mut terminal, &mut shell, now, t)?
        };
        // Input until the next frame is due, and at least one look even
        // when the frame overran (a loaded host), so keys like ctrl+c are
        // never starved by drawing.
        let mut is_first_poll = true;
        loop {
            let remaining = FRAME_INTERVAL.saturating_sub(frame_start.elapsed());
            if !is_first_poll && remaining.is_zero() {
                break;
            }
            is_first_poll = false;
            if stop.load(Ordering::Acquire)
                || !ACTIVE.load(Ordering::Acquire)
                || my_generation != GENERATION.load(Ordering::Acquire)
                || !event::poll(remaining)?
            {
                break;
            }
            let effects = match event::read()? {
                Event::Key(key) => {
                    input::key(key).map_or_else(Vec::new, |k| shell.on_key(k, mono()))
                }
                Event::Mouse(mouse) => match clicks.intent(mouse, mono()) {
                    Some(MouseIntent::Scroll { x, y, dx, dy }) => {
                        shell.scroll_at(area, x, y, dx, dy);
                        Vec::new()
                    }
                    Some(MouseIntent::Click { x, y, is_chained }) => {
                        shell.on_click(area, x, y, is_chained, mono())
                    }
                    None => Vec::new(),
                },
                // `terminal.draw` autoresizes on the next frame.
                _ => Vec::new(),
            };
            for effect in effects {
                match effect {
                    Effect::Cancel => {
                        // Cancellation can finish before the next periodic frame.
                        // Publish its UI state before giving the host that action.
                        let _frame = TERMINAL.lock().unwrap_or_else(PoisonError::into_inner);
                        let presentation = if ACTIVE.load(Ordering::Acquire)
                            && my_generation == GENERATION.load(Ordering::Acquire)
                        {
                            draw_frame(&mut terminal, &mut shell, now_ns(), mono()).map(|_| ())
                        } else {
                            Ok(())
                        };
                        drop(_frame);
                        // A broken terminal must never swallow the user's cancel.
                        (config.on_request)(HostRequest::Cancel);
                        presentation?;
                    }
                    Effect::ForceQuit => {
                        (config.on_request)(HostRequest::ForceQuit);
                    }
                    Effect::EnableLiveGpuTelemetry => {
                        (config.on_request)(HostRequest::EnableLiveGpuTelemetry);
                    }
                    Effect::CopyToClipboard(text) => {
                        // Like a frame: never interleave with a restore.
                        let _frame = TERMINAL.lock().unwrap_or_else(PoisonError::into_inner);
                        if ACTIVE.load(Ordering::Acquire)
                            && my_generation == GENERATION.load(Ordering::Acquire)
                        {
                            let mut out = io::stdout();
                            let _ = out.write_all(export::osc52(&text).as_bytes());
                            let _ = out.flush();
                        }
                    }
                    // Page switches never leave the shell.
                    Effect::SwitchPage => {}
                    Effect::Screenshot => {
                        // Render the screen once more on demand rather than
                        // keeping a copy of every frame.
                        let mut frame = Buffer::empty(area);
                        shell.render(area, &mut frame, now_ns(), mono());
                        save_screenshot(config, &mut shell, &frame, mono());
                    }
                }
            }
        }
    }
    // Shutdown joins this thread: drain already-admitted external cancellation
    // before restoring the screen, even when stop won the periodic-frame race.
    inbox.drain_into(&mut shell, mono());
    {
        let _frame = TERMINAL.lock().unwrap_or_else(PoisonError::into_inner);
        if ACTIVE.load(Ordering::Acquire) && my_generation == GENERATION.load(Ordering::Acquire) {
            draw_frame(&mut terminal, &mut shell, now_ns(), mono())?;
            drop(terminal);
        } else {
            // A successor owns the terminal: the backend's destructor writes a
            // cursor-show onto whatever screen is current, so a stale renderer
            // must not run it — forget the terminal instead. This session's
            // restore already happened (or its guard will no-op).
            std::mem::forget(terminal);
        }
    }
    drop(guard);
    Ok(())
}

/// Something drawable as a whole screen.
trait Screen {
    fn render(&mut self, area: Rect, buf: &mut Buffer, now_ns: i64, mono: f64);
}

impl Screen for Shell {
    fn render(&mut self, area: Rect, buf: &mut Buffer, now_ns: i64, mono: f64) {
        Self::render(self, area, buf, now_ns, mono);
    }
}

impl Screen for Dashboard {
    fn render(&mut self, area: Rect, buf: &mut Buffer, now_ns: i64, mono: f64) {
        Self::render(self, area, buf, now_ns, mono);
    }
}

/// Draw one frame as a partial update.
///
/// ratatui diffs against the previous frame and writes only changed cells
/// (Textual's partial refresh), and the frame is wrapped in synchronized
/// output (DEC 2026, as Textual does) so terminals present it atomically.
fn draw_frame<W: io::Write>(
    terminal: &mut Terminal<CrosstermBackend<W>>,
    screen: &mut impl Screen,
    now_ns: i64,
    mono: f64,
) -> io::Result<Rect> {
    queue!(terminal.backend_mut(), BeginSynchronizedUpdate)?;
    let mut area = Rect::default();
    terminal.draw(|frame| {
        area = frame.area();
        screen.render(area, frame.buffer_mut(), now_ns, mono);
    })?;
    execute!(terminal.backend_mut(), EndSynchronizedUpdate)?;
    Ok(area)
}

/// Create a new file without following a symlink at the final component.
fn write_no_follow(path: &std::path::Path, bytes: &[u8]) -> io::Result<()> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // `create_new` refuses an existing path; O_NOFOLLOW also refuses a
        // dangling symlink planted at the screenshot name.
        options.custom_flags(libc::O_NOFOLLOW);
    }
    options.open(path)?.write_all(bytes)
}

/// Create the screenshot directory, refusing it when its last component is a
/// symlink (a planted `screenshots` link would otherwise redirect every new
/// file). Parent components are trusted (the run's own artifact directory),
/// and the check is not atomic with the later write.
fn screenshot_dir(dir: &std::path::Path) -> io::Result<()> {
    std::fs::create_dir_all(dir)?;
    if std::fs::symlink_metadata(dir)?.file_type().is_symlink() {
        return Err(io::Error::other(format!(
            "{} is a symbolic link; refusing to write a screenshot through it",
            dir.display()
        )));
    }
    Ok(())
}

fn save_screenshot(
    config: &RuntimeConfig,
    dashboard: &mut Shell,
    buffer: &ratatui::buffer::Buffer,
    mono: f64,
) {
    let dir = config
        .screenshot_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from("."));
    let stamp = chrono::Local::now().format("%Y-%m-%dT%H_%M_%S%.6f");
    let path = dir.join(format!("{} {stamp}.svg", config.title));
    let result = screenshot_dir(&dir)
        .and_then(|()| write_no_follow(&path, export::svg(buffer, &config.title).as_bytes()));
    match result {
        Ok(()) => dashboard.notify(
            Some("Screenshot Saved"),
            path.display().to_string(),
            Severity::Information,
            mono,
        ),
        Err(err) => dashboard.notify(
            Some("Screenshot Failed"),
            err.to_string(),
            Severity::Error,
            mono,
        ),
    }
}

/// Hold the production frame gate and inspect its restore-wait budget.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub fn probe_frame_gate() -> (std::sync::MutexGuard<'static, ()>, Duration) {
    (
        TERMINAL.lock().unwrap_or_else(PoisonError::into_inner),
        RESTORE_WAIT,
    )
}

#[cfg(test)]
mod tests {
    use ratatui::{Terminal, TerminalOptions, Viewport};

    use super::*;
    use crate::tui::model::{MetricRow, PhaseKind, PhaseStats};

    /// A screenshot is only ever a new file; an existing file or a
    /// planted (even dangling) symlink at its name is refused.
    #[cfg(unix)]
    #[test]
    fn screenshots_never_follow_or_overwrite() {
        let dir = std::env::temp_dir().join(format!("aiperf-tui-d14-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let new = dir.join("new.svg");
        write_no_follow(&new, b"svg").expect("a new file is written");
        assert_eq!(std::fs::read(&new).expect("read back"), b"svg");
        assert!(write_no_follow(&new, b"again").is_err(), "existing file");
        assert_eq!(std::fs::read(&new).expect("read back"), b"svg");
        let target = dir.join("target");
        let link = dir.join("link.svg");
        std::os::unix::fs::symlink(&target, &link).expect("symlink");
        assert!(write_no_follow(&link, b"x").is_err(), "dangling symlink");
        assert!(!target.exists(), "nothing written through the link");
        // A symlinked screenshot directory is refused too.
        let elsewhere = dir.join("elsewhere");
        std::fs::create_dir(&elsewhere).expect("dir");
        let linked = dir.join("screenshots");
        std::os::unix::fs::symlink(&elsewhere, &linked).expect("symlink");
        assert!(screenshot_dir(&linked).is_err(), "symlinked directory");
        assert!(
            screenshot_dir(&dir.join("real")).is_ok(),
            "a real directory"
        );
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    /// A cloneable sink that counts what the backend writes.
    #[derive(Clone, Default)]
    struct Sink(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl io::Write for Sink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().expect("sink").extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Sink {
        fn take(&self) -> usize {
            self.take_bytes().len()
        }

        fn take_bytes(&self) -> Vec<u8> {
            std::mem::take(&mut *self.0.lock().expect("sink"))
        }
    }

    /// Text left after removing CSI escape sequences.
    fn strip_csi(bytes: &[u8]) -> String {
        let text = String::from_utf8_lossy(bytes);
        let mut out = String::new();
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\x1b' && chars.peek() == Some(&'[') {
                chars.next();
                for c in chars.by_ref() {
                    if c.is_ascii_alphabetic() {
                        break;
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    }

    fn metric(avg: f64) -> MetricRow {
        MetricRow {
            tag: "time_to_first_token".to_owned(),
            label: "TTFT (ms)".to_owned(),
            display_order: Some(100),
            values: [
                Some(avg),
                Some(1.0),
                Some(9.0),
                Some(8.0),
                Some(7.0),
                Some(5.0),
                Some(1.5),
            ],
        }
    }

    #[test]
    fn unchanged_frames_resend_nothing_and_updates_send_only_changed_cells() {
        let area = Rect::new(0, 0, 240, 100);
        let sink = Sink::default();
        let backend = CrosstermBackend::new(sink.clone());
        let mut terminal = Terminal::with_options(
            backend,
            TerminalOptions {
                viewport: Viewport::Fixed(area),
            },
        )
        .expect("terminal");
        let mut dashboard = Dashboard::new("NVIDIA AIPerf");
        let stats = PhaseStats {
            start_ns: Some(0),
            requests_sent: 10,
            requests_completed: 5,
            total_expected_requests: Some(100),
            ..PhaseStats::default()
        };
        dashboard.on_phase_progress(PhaseKind::Profiling, stats, 1_000_000_000);
        dashboard.on_realtime_metrics(vec![metric(12.34)]);

        draw_frame(&mut terminal, &mut dashboard, 1_000_000_000, 0.0).expect("draw");
        let full = sink.take();
        assert!(
            full > 20_000,
            "first frame paints the screen ({full} bytes)"
        );

        // Same state, same spinner frame: only the synchronized-update markers.
        draw_frame(&mut terminal, &mut dashboard, 1_000_000_000, 0.0).expect("draw");
        let idle_bytes = sink.take_bytes();
        let idle = idle_bytes.len();
        let idle_text = String::from_utf8_lossy(&idle_bytes)
            .escape_debug()
            .to_string();
        // Only control overhead: sync markers, style reset, cursor hide. No cell is
        // repositioned or rewritten.
        let printable: String = strip_csi(&idle_bytes);
        assert!(
            printable.is_empty() && !idle_text.contains('H'),
            "unchanged frame rewrote cells ({idle} bytes): {idle_text}"
        );

        // One metric value changes: a handful of cells, not the frame.
        dashboard.on_realtime_metrics(vec![metric(99.99)]);
        draw_frame(&mut terminal, &mut dashboard, 1_000_000_000, 0.0).expect("draw");
        let delta = sink.take();
        assert!(
            delta < full / 50,
            "one-value update wrote {delta} of {full} bytes"
        );
    }
}
