// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A pseudo-terminal harness for full-screen `aiperf` e2e tests: spawn the
//! binary on a 240x100 truecolor PTY, emulate its screen with `vt100`, press
//! keys, signal it, and collect the raw output.
#![allow(dead_code)]

#[cfg(unix)]
use crate::common::exec_binary;

/// The last 4000 bytes of `text` (on a character boundary), for failure output.
pub(crate) fn tail(text: &str) -> &str {
    let mut start = text.len().saturating_sub(4000);
    while !text.is_char_boundary(start) {
        start += 1;
    }
    &text[start..]
}

/// Retain bounded completed dashboard frames, not console text after restore.
#[cfg(unix)]
fn record_completed_frames(
    parser: &mut vt100::Parser,
    consumed: &mut usize,
    frames: &mut std::collections::VecDeque<String>,
    bytes: &[u8],
) {
    let mut start = *consumed;
    for end in *consumed..bytes.len() {
        if bytes[..=end].ends_with(b"\x1b[?2026l") {
            parser.process(&bytes[start..=end]);
            start = end + 1;
            if parser.screen().alternate_screen() {
                if frames.len() == 64 {
                    frames.pop_front();
                }
                frames.push_back(parser.screen().contents());
            }
        }
    }
    parser.process(&bytes[start..]);
    *consumed = bytes.len();
}

#[cfg(unix)]
fn screen_matches(
    current: &str,
    frames: &std::collections::VecDeque<String>,
    text: &str,
    include_presented: bool,
) -> bool {
    if include_presented {
        frames.iter().any(|frame| frame.contains(text))
    } else {
        current.contains(text)
    }
}

/// The notice's own bytes in the raw terminal stream, split into `drawn` by a
/// full-screen view inside a synchronized update while it owned the alternate
/// screen, and `raw` written straight to the terminal instead.
///
/// The view repaints only the cells it believes changed, so a raw write while
/// it owns the screen is permanent corruption rather than a transient flicker —
/// `raw` must stay zero.
///
/// One interleaving is invisible here: a raw write that lands between the
/// render thread's begin and end of a synchronized update reads as drawn. That
/// window is one frame's body, so the guard is not exhaustive — but it never
/// false-fails, and every other interleaving is caught.
pub(crate) fn notice_writes(output: &str, marker: &str) -> (usize, usize) {
    let occurrences = notice_occurrences(output, marker);
    let drawn = occurrences.iter().filter(|(drawn, _)| *drawn).count();
    (drawn, occurrences.len() - drawn)
}

/// What the terminal was doing when the first notice was written raw, for a
/// failure message: the bytes around it, so the offending write is visible
/// rather than merely counted.
pub(crate) fn first_raw_notice_context(output: &str, marker: &str) -> Option<String> {
    let (_, offset) = *notice_occurrences(output, marker)
        .iter()
        .find(|(drawn, _)| !drawn)?;
    let mut start = offset.saturating_sub(160);
    while start > 0 && !output.is_char_boundary(start) {
        start -= 1;
    }
    let mut end = (offset + marker.len() + 160).min(output.len());
    while end < output.len() && !output.is_char_boundary(end) {
        end += 1;
    }
    Some(format!("{:?}", &output[start..end]))
}

/// Every notice occurrence in `output`, as `(drawn, offset)`: `drawn` is true
/// when it arrived inside a synchronized update while a full-screen view owned
/// the alternate screen.
fn notice_occurrences(output: &str, marker: &str) -> Vec<(bool, usize)> {
    const ENTER_ALTERNATE: &str = "\x1b[?1049h";
    const LEAVE_ALTERNATE: &str = "\x1b[?1049l";
    const BEGIN_SYNC: &str = "\x1b[?2026h";
    const END_SYNC: &str = "\x1b[?2026l";
    let mut owns_screen = false;
    let mut is_synced = false;
    let mut occurrences = Vec::new();
    let mut offset = 0;
    while offset < output.len() {
        let rest = &output[offset..];
        if let Some(tail) = rest.strip_prefix(ENTER_ALTERNATE) {
            owns_screen = true;
            offset = output.len() - tail.len();
        } else if let Some(tail) = rest.strip_prefix(LEAVE_ALTERNATE) {
            owns_screen = false;
            offset = output.len() - tail.len();
        } else if let Some(tail) = rest.strip_prefix(BEGIN_SYNC) {
            is_synced = true;
            offset = output.len() - tail.len();
        } else if let Some(tail) = rest.strip_prefix(END_SYNC) {
            is_synced = false;
            offset = output.len() - tail.len();
        } else if let Some(tail) = rest.strip_prefix(marker) {
            occurrences.push((owns_screen && is_synced, offset));
            offset = output.len() - tail.len();
        } else {
            offset += rest.chars().next().map_or(1, char::len_utf8);
        }
    }
    occurrences
}

#[cfg(unix)]
#[test]
fn notice_writes_tells_a_drawn_notice_from_a_written_one() {
    const MARKER: &str = "eval web viewer: ";
    // Drawn: the view owns the screen and the notice arrives inside one of its
    // synchronized updates.
    assert_eq!(
        notice_writes(
            "\x1b[?1049h\x1b[?2026heval web viewer: http://x\x1b[?2026l\x1b[?1049l",
            MARKER
        ),
        (1, 0)
    );
    // Written: the same notice while the view owns the screen but outside any
    // synchronized update — the corruption this guards.
    assert_eq!(
        notice_writes("\x1b[?1049heval web viewer: http://x\x1b[?1049l", MARKER),
        (0, 1)
    );
    // Written before the view ever opened is still not drawn.
    assert_eq!(notice_writes("eval web viewer: http://x", MARKER), (0, 1));
    // A different marker is not this notice.
    assert_eq!(
        notice_writes(
            "\x1b[?1049heval web viewer: http://x\x1b[?1049l",
            "aiperf live view: "
        ),
        (0, 0)
    );
}

#[cfg(unix)]
#[test]
fn completed_frame_survives_restore_in_the_same_or_split_read() {
    let bytes = b"\x1b[?1049h\x1b[?2026hCancelling Benchmark\x1b[?2026l\x1b[?1049lresults";
    for split in 0..=bytes.len() {
        let mut parser = vt100::Parser::new(100, 240, 0);
        let mut consumed = 0;
        let mut frames = std::collections::VecDeque::new();
        record_completed_frames(&mut parser, &mut consumed, &mut frames, &bytes[..split]);
        record_completed_frames(&mut parser, &mut consumed, &mut frames, bytes);
        assert!(!parser.screen().alternate_screen());
        assert!(!parser.screen().contents().contains("Cancelling Benchmark"));
        assert_eq!(frames.len(), 1);
        assert!(screen_matches(
            &parser.screen().contents(),
            &frames,
            "Cancelling Benchmark",
            true
        ));
    }
}

#[cfg(unix)]
#[test]
fn console_only_match_never_qualifies_as_a_presented_dashboard_frame() {
    for bytes in [
        b"Cancelling Benchmark".as_slice(),
        b"\x1b[?1049h\x1b[?2026hRunning\x1b[?2026l\x1b[?1049lCancelling Benchmark".as_slice(),
        b"\x1b[?2026hCancelling Benchmark\x1b[?2026l".as_slice(),
        b"\x1b[?1049h\x1b[?2026hCancelling Benchmark".as_slice(),
    ] {
        for split in 0..=bytes.len() {
            let mut parser = vt100::Parser::new(100, 240, 0);
            let mut consumed = 0;
            let mut frames = std::collections::VecDeque::new();
            record_completed_frames(&mut parser, &mut consumed, &mut frames, &bytes[..split]);
            record_completed_frames(&mut parser, &mut consumed, &mut frames, bytes);
            let current = parser.screen().contents();
            assert!(screen_matches(
                &current,
                &frames,
                "Cancelling Benchmark",
                false
            ));
            assert!(!screen_matches(
                &current,
                &frames,
                "Cancelling Benchmark",
                true
            ));
        }
    }
}

#[cfg(unix)]
#[test]
fn completed_frame_history_evicts_oldest_at_sixty_four_frames() {
    let mut bytes = b"\x1b[?1049h".to_vec();
    for index in 0..65 {
        bytes.extend_from_slice(
            format!("\x1b[?2026h\x1b[2J\x1b[Hframe-{index:03}\x1b[?2026l").as_bytes(),
        );
    }
    let mut parser = vt100::Parser::new(100, 240, 0);
    let mut consumed = 0;
    let mut frames = std::collections::VecDeque::new();
    record_completed_frames(&mut parser, &mut consumed, &mut frames, &bytes);
    assert_eq!(frames.len(), 64);
    assert!(!screen_matches("", &frames, "frame-000", true));
    assert!(frames.front().unwrap().contains("frame-001"));
    assert!(frames.back().unwrap().contains("frame-064"));
    // ASCII fixture rows may also contribute a newline between screen rows.
    assert!(frames.iter().all(|frame| frame.len() <= 100 * 240 + 99));
}

#[cfg(unix)]
pub(crate) struct PtyRun {
    pub(crate) child: std::process::Child,
    keys: std::fs::File,
    output: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
    reader: Option<std::thread::JoinHandle<()>>,
    /// One terminal emulator fed only new bytes per look, so every wait sees
    /// the screen as it is now, however fast it redraws.
    emulator: std::cell::RefCell<(vt100::Parser, usize, std::collections::VecDeque<String>)>,
}

#[cfg(unix)]
impl PtyRun {
    /// Spawn `aiperf <args>` on a 240x100 truecolor PTY.
    pub(crate) fn spawn(args: &str) -> Self {
        Self::spawn_binary(std::path::Path::new(&exec_binary()), args)
    }

    /// Spawn `binary <args>` on a 240x100 truecolor PTY.
    pub(crate) fn spawn_binary(binary: &std::path::Path, args: &str) -> Self {
        Self::spawn_binary_with_env(binary, args, &[])
    }

    /// Spawn `aiperf <args>` with extra environment `env` on a 240x100 truecolor PTY.
    pub(crate) fn spawn_with_env(args: &str, env: &[(&str, &str)]) -> Self {
        Self::spawn_binary_with_env(std::path::Path::new(&exec_binary()), args, env)
    }

    /// Spawn `binary <args>` with extra environment `env` on a 240x100 truecolor PTY.
    pub(crate) fn spawn_binary_with_env(
        binary: &std::path::Path,
        args: &str,
        env: &[(&str, &str)],
    ) -> Self {
        use std::io::Read;
        use std::os::fd::{FromRawFd, OwnedFd};
        use std::process::{Command, Stdio};

        let (mut master, mut slave) = (0, 0);
        let mut size = libc::winsize {
            ws_row: 100,
            ws_col: 240,
            ws_xpixel: 0,
            ws_ypixel: 0,
        };
        // SAFETY: openpty writes two fresh descriptors on success; the window
        // size pointer is valid for the call. BSD (macOS) signatures take
        // mutable termios/winsize pointers; *mut coerces to *const on Linux.
        let rc = unsafe {
            libc::openpty(
                &raw mut master,
                &raw mut slave,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &raw mut size,
            )
        };
        assert_eq!(rc, 0, "openpty failed");
        // SAFETY: both descriptors were just created by openpty and are owned here.
        let (master, slave) =
            unsafe { (OwnedFd::from_raw_fd(master), OwnedFd::from_raw_fd(slave)) };
        let tty = |fd: &OwnedFd| Stdio::from(fd.try_clone().expect("dup pty slave"));
        let mut command = Command::new(binary);
        command
            .args(args.split_whitespace())
            .env("TERM", "xterm-256color")
            .env("COLORTERM", "truecolor")
            .envs(env.iter().copied())
            .stdin(tty(&slave))
            .stdout(tty(&slave))
            .stderr(tty(&slave));
        // A harness started in the background inherits ignored SIGINT/SIGTERM,
        // which would hide how aiperf handles them in a real terminal.
        // SAFETY: only async-signal-safe calls between fork and exec.
        unsafe {
            use std::os::unix::process::CommandExt;
            command.pre_exec(|| {
                libc::signal(libc::SIGINT, libc::SIG_DFL);
                libc::signal(libc::SIGTERM, libc::SIG_DFL);
                // A new session without a controlling terminal: the child
                // sizes its screen from the PTY on its stdout, never from the
                // harness's own terminal (`/dev/tty`, e.g. a tmux pane).
                libc::setsid();
                Ok(())
            });
        }
        let child = command.spawn().expect("spawn aiperf in a pty");
        drop(slave);
        let output = std::sync::Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
        let reader = {
            let output = std::sync::Arc::clone(&output);
            let mut master = std::fs::File::from(master.try_clone().expect("dup pty master"));
            std::thread::spawn(move || {
                let mut chunk = [0u8; 65536];
                while let Ok(n) = master.read(&mut chunk) {
                    if n == 0 {
                        break;
                    }
                    output
                        .lock()
                        .expect("pty output")
                        .extend_from_slice(&chunk[..n]);
                }
            })
        };
        Self {
            child,
            keys: std::fs::File::from(master),
            output,
            reader: Some(reader),
            emulator: std::cell::RefCell::new((
                vt100::Parser::new(100, 240, 0),
                0,
                std::collections::VecDeque::new(),
            )),
        }
    }

    pub(crate) fn contains(&self, needle: &[u8]) -> bool {
        let bytes = self.output.lock().expect("pty output");
        bytes.windows(needle.len()).any(|w| w == needle)
    }

    pub(crate) fn wait_for(&self, needle: &[u8], what: &str) {
        let deadline = std::time::Instant::now()
            + crate::common::scaled_deadline(std::time::Duration::from_secs(90));
        while !self.contains(needle) {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for {what}"
            );
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }

    /// The emulated screen now, and whether it is the alternate (dashboard)
    /// screen. Frames are partial updates, so on-screen text need not appear
    /// contiguously in the byte stream.
    pub(crate) fn screen(&self) -> (String, bool) {
        let mut emulator = self.emulator.borrow_mut();
        let (parser, consumed, frames) = &mut *emulator;
        {
            let bytes = self.output.lock().expect("pty output");
            record_completed_frames(parser, consumed, frames, &bytes);
        }
        (
            parser.screen().contents(),
            parser.screen().alternate_screen(),
        )
    }

    /// Wait until the dashboard itself (the alternate screen) shows `text`;
    /// text in the console output after the dashboard exits does not count.
    /// A failure reports the last dashboard frame seen, so a dashboard that
    /// rendered something other than `text` is distinguishable from one that
    /// never rendered at all.
    pub(crate) fn wait_for_dashboard(&self, text: &str) {
        let deadline = std::time::Instant::now()
            + crate::common::scaled_deadline(std::time::Duration::from_secs(90));
        let mut has_opened = false;
        let mut last_dashboard: Option<String> = None;
        loop {
            let (screen, is_dashboard) = self.screen();
            if is_dashboard && screen.contains(text) {
                return;
            }
            has_opened |= is_dashboard;
            if is_dashboard {
                last_dashboard = Some(screen);
            }
            assert!(
                is_dashboard || !has_opened,
                "the dashboard closed before showing {text:?}; last dashboard frame:\n{}",
                last_dashboard.as_deref().unwrap_or("(never rendered)")
            );
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for {text:?} on the dashboard; last dashboard frame:\n{}",
                last_dashboard.as_deref().unwrap_or("(never rendered)")
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }

    /// Wait until some line of the dashboard (alternate screen) satisfies
    /// `predicate`. A failure reports the last dashboard frame seen, and a
    /// dashboard that closed fails at once.
    pub(crate) fn wait_for_line(&self, what: &str, predicate: impl Fn(&str) -> bool) {
        let deadline = std::time::Instant::now()
            + crate::common::scaled_deadline(std::time::Duration::from_secs(90));
        let mut last_dashboard: Option<String> = None;
        loop {
            let (screen, is_dashboard) = self.screen();
            if is_dashboard && screen.lines().any(&predicate) {
                return;
            }
            if is_dashboard {
                last_dashboard = Some(screen);
            } else if let Some(frame) = &last_dashboard {
                panic!(
                    "the dashboard closed before showing {what}; last dashboard frame:\n{frame}"
                );
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for {what} on the dashboard; last dashboard frame:\n{}",
                last_dashboard
                    .as_deref()
                    .unwrap_or("(the dashboard never opened)")
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }

    /// Wait until the emulated screen shows `text`. A failure reports the
    /// screen and the raw output tail, and an `aiperf` that already exited (the
    /// reader thread ends once every slave descriptor closes) fails at once
    /// instead of after the full deadline.
    pub(crate) fn wait_for_screen(&self, text: &str) {
        self.wait_for_screen_inner(text, false);
    }

    /// Observe a completed dashboard frame even if restoration immediately follows.
    pub(crate) fn wait_for_presented_screen(&self, text: &str) {
        self.wait_for_screen_inner(text, true);
    }

    fn wait_for_screen_inner(&self, text: &str, include_presented: bool) {
        let deadline = std::time::Instant::now()
            + crate::common::scaled_deadline(std::time::Duration::from_secs(90));
        loop {
            // Sample before reading: bytes written before the reader thread
            // ended are already buffered, so the screen below includes them.
            let has_exited = self
                .reader
                .as_ref()
                .is_some_and(std::thread::JoinHandle::is_finished);
            let (screen, _) = self.screen();
            if screen_matches(&screen, &self.emulator.borrow().2, text, include_presented) {
                return;
            }
            let is_timed_out = std::time::Instant::now() >= deadline;
            if has_exited || is_timed_out {
                let raw =
                    String::from_utf8_lossy(&self.output.lock().expect("pty output")).into_owned();
                let why = if has_exited {
                    "aiperf exited before"
                } else {
                    "timed out waiting for"
                };
                panic!(
                    "{why} {text:?} appeared on screen; screen:\n{screen}\noutput tail: {}",
                    tail(&raw)
                );
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }

    /// Send SIGINT as a terminal ctrl+c would (the PTY is not the child's
    /// controlling terminal, so a written `^C` only reaches raw-mode readers).
    pub(crate) fn interrupt(&self) {
        let pid = libc::pid_t::try_from(self.child.id()).expect("pid");
        // SAFETY: signalling our own live child process.
        assert_eq!(unsafe { libc::kill(pid, libc::SIGINT) }, 0, "SIGINT");
    }

    pub(crate) fn press(&mut self, key: &[u8]) {
        use std::io::Write;
        self.keys.write_all(key).expect("write key to pty");
    }

    /// Wait for exit; return the exit code and the full raw output.
    pub(crate) fn finish(mut self) -> (Option<i32>, String) {
        let deadline = std::time::Instant::now()
            + crate::common::scaled_deadline(std::time::Duration::from_secs(90));
        let status = loop {
            if let Some(status) = self.child.try_wait().expect("poll child") {
                break status;
            }
            assert!(std::time::Instant::now() < deadline, "aiperf did not exit");
            std::thread::sleep(std::time::Duration::from_millis(50));
        };
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
        let bytes = self.output.lock().expect("pty output").clone();
        (status.code(), String::from_utf8_lossy(&bytes).into_owned())
    }
}
