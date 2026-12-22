// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Final-console encoding, never applied to the internal diagnostic pipe or log file.

use std::io::{self, Write};

use encoding_rs::{Encoder, EncoderResult, Encoding};
use tracing_subscriber::fmt::MakeWriter;

// Verified CPython byte-parity codecs: ASCII, Latin-1, cp1252 (including its
// undefined five bytes), and UTF-8. Other legacy codecs use the ruled WHATWG
// repertoire from encoding_rs, which is not Python's complete codec catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SinkEncoding {
    Utf8,
    Ascii,
    Latin1,
    Legacy(&'static Encoding),
}

impl SinkEncoding {
    fn from_label(label: Option<&str>) -> Self {
        let Some(label) = label else {
            return Self::Ascii;
        };
        let normalized: String = label
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .flat_map(char::to_lowercase)
            .collect();
        match normalized.as_str() {
            "utf8" | "utf" | "u8" | "utf8ucs2" | "utf8ucs4" | "cp65001" => Self::Utf8,
            "ascii" | "usascii" | "646" | "ansix341968" | "ansix341986" | "iso646us" | "isoir6"
            | "ibm367" | "cp367" | "csascii" => Self::Ascii,
            // WHATWG labels alias ASCII and Latin-1 to Windows-1252. Python does not.
            "latin1" | "l1" | "iso88591" | "iso8859" | "8859" | "cp819" | "ibm819" | "isoir100"
            | "csisolatin1" => Self::Latin1,
            "cp1252" | "1252" | "windows1252" => Self::Legacy(encoding_rs::WINDOWS_1252),
            "cp932" | "ms932" | "mskanji" | "windows31j" => Self::Legacy(encoding_rs::SHIFT_JIS),
            "cp936" | "ms936" => Self::Legacy(encoding_rs::GBK),
            "cp949" | "ms949" => Self::Legacy(encoding_rs::EUC_KR),
            "cp950" | "ms950" => Self::Legacy(encoding_rs::BIG5),
            "cp874" => Self::Legacy(encoding_rs::WINDOWS_874),
            _ => {
                // Keep punctuation for WHATWG labels; only Python's cp125x
                // aliases need the alphanumeric-normalized spelling.
                let lookup_label = normalized
                    .strip_prefix("cp")
                    .filter(|suffix| suffix.starts_with("125"))
                    .map(|suffix| format!("windows-{suffix}"))
                    .unwrap_or_else(|| label.trim().to_ascii_lowercase());
                Encoding::for_label_no_replacement(lookup_label.as_bytes())
                    .or_else(|| {
                        Encoding::for_label_no_replacement(
                            lookup_label.replace('_', "-").as_bytes(),
                        )
                    })
                    .filter(|encoding| encoding.is_ascii_compatible())
                    .map(Self::Legacy)
                    .unwrap_or(Self::Ascii)
            }
        }
    }
}

/// A separate writer per source retains split UTF-8 scalars without combining
/// partial child diagnostics with a concurrently formatted parent event.
pub(crate) struct ConsoleWriter<W: Write> {
    inner: W,
    encoding: SinkEncoding,
    encoder: Option<Encoder>,
    pending: Vec<u8>,
    output: Vec<u8>,
    finished: bool,
}

impl<W: Write> ConsoleWriter<W> {
    #[cfg(test)]
    pub(crate) fn with_encoding(inner: W, label: Option<&str>) -> Self {
        Self::new(inner, SinkEncoding::from_label(label))
    }

    fn new(inner: W, encoding: SinkEncoding) -> Self {
        Self {
            inner,
            encoding,
            encoder: match encoding {
                SinkEncoding::Legacy(encoding) => Some(encoding.new_encoder()),
                _ => None,
            },
            pending: Vec::new(),
            output: Vec::new(),
            finished: false,
        }
    }

    fn ensure_open(&self) -> io::Result<()> {
        if self.finished {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "console writer is finished",
            ));
        }
        Ok(())
    }

    fn write_text(&mut self, text: &str) -> io::Result<()> {
        self.ensure_open()?;
        match self.encoding {
            // write()/write_all() bypass framing/transcoding for UTF-8 sinks.
            SinkEncoding::Utf8 => {
                self.output.extend_from_slice(text.as_bytes());
                Ok(())
            }
            SinkEncoding::Ascii | SinkEncoding::Latin1 => {
                let max = if self.encoding == SinkEncoding::Ascii {
                    0x7f
                } else {
                    0xff
                };
                self.output.extend(
                    text.chars()
                        .map(|ch| if u32::from(ch) <= max { ch as u8 } else { b'?' }),
                );
                Ok(())
            }
            SinkEncoding::Legacy(encoding) => {
                // Python's cp1252 codec leaves these five bytes undefined, unlike WHATWG.
                if encoding == encoding_rs::WINDOWS_1252
                    && text.chars().any(|ch| {
                        matches!(ch, '\u{81}' | '\u{8d}' | '\u{8f}' | '\u{90}' | '\u{9d}')
                    })
                {
                    let text: String = text
                        .chars()
                        .map(|ch| match ch {
                            '\u{81}' | '\u{8d}' | '\u{8f}' | '\u{90}' | '\u{9d}' => '?',
                            ch => ch,
                        })
                        .collect();
                    return self.encode_legacy(&text, false);
                }
                self.encode_legacy(text, false)
            }
        }
    }

    fn encode_legacy(&mut self, mut text: &str, last: bool) -> io::Result<()> {
        let encoder = self.encoder.as_mut().ok_or_else(|| {
            io::Error::new(io::ErrorKind::BrokenPipe, "console encoder is finished")
        })?;
        let mut output = [0_u8; 4096];
        loop {
            let (result, read, written) =
                encoder.encode_from_utf8_without_replacement(text, &mut output, last);
            self.output.extend_from_slice(&output[..written]);
            text = &text[read..];
            match result {
                EncoderResult::InputEmpty => return Ok(()),
                EncoderResult::OutputFull => {}
                EncoderResult::Unmappable(_) => {
                    // encode() emits HTML references, not Python's errors="replace".
                    // Feed '?' through the same encoder to preserve stateful codecs.
                    let (_, _, written) =
                        encoder.encode_from_utf8_without_replacement("?", &mut output, false);
                    self.output.extend_from_slice(&output[..written]);
                }
            }
        }
    }

    fn write_input(&mut self, mut bytes: &[u8]) -> io::Result<()> {
        while !bytes.is_empty() {
            match std::str::from_utf8(bytes) {
                Ok(text) => {
                    self.write_text(text)?;
                    break;
                }
                Err(error) => {
                    let valid = error.valid_up_to();
                    let prefix = std::str::from_utf8(&bytes[..valid])
                        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
                    self.write_text(prefix)?;
                    bytes = &bytes[valid..];
                    match error.error_len() {
                        Some(invalid) => {
                            self.write_text("?")?;
                            bytes = &bytes[invalid..];
                        }
                        None => {
                            self.pending.extend_from_slice(bytes);
                            break;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn finish(&mut self) -> io::Result<()> {
        if self.finished {
            return Ok(());
        }
        self.output.clear();
        if !self.pending.is_empty() {
            self.pending.clear();
            self.write_text("?")?;
        }
        if let Some(mut encoder) = self.encoder.take() {
            let mut output = [0_u8; 4096];
            loop {
                let (result, _, written) =
                    encoder.encode_from_utf8_without_replacement("", &mut output, true);
                self.output.extend_from_slice(&output[..written]);
                if result == EncoderResult::InputEmpty {
                    break;
                }
            }
        }
        self.finished = true;
        if !self.output.is_empty() {
            self.inner.write_all(&self.output)?;
        }
        self.inner.flush()
    }
}

impl<W: Write> Write for ConsoleWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.ensure_open()?;
        if self.encoding == SinkEncoding::Utf8 {
            return self.inner.write(bytes);
        }
        // Stderr locks per write_all call: assemble the entire encoded event
        // before acquiring that lock, including every '?' replacement.
        self.output.clear();
        if self.pending.is_empty() {
            self.write_input(bytes)?;
        } else {
            let mut joined = std::mem::take(&mut self.pending);
            joined.extend_from_slice(bytes);
            self.write_input(&joined)?;
        }
        if !self.output.is_empty() {
            self.inner.write_all(&self.output)?;
        }
        Ok(bytes.len())
    }

    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.ensure_open()?;
        if self.encoding == SinkEncoding::Utf8 {
            // Preserve Stderr::write_all's single lock even for partial writes.
            return self.inner.write_all(bytes);
        }
        self.write(bytes).map(|_| ())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

impl<W: Write> Drop for ConsoleWriter<W> {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

/// A child-console sink with bounded waits. Linux reopens the inherited fd
/// rather than duplicating it: O_NONBLOCK must not alter the parent's stdio
/// open-file description. Each record gets a short drain budget and explicit
/// cancellation; failure stops this sink while durable file capture continues.
#[cfg(target_os = "linux")]
pub(crate) struct BoundedConsoleSink {
    file: std::fs::File,
    is_socket: bool,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    budget: std::time::Duration,
}

#[cfg(target_os = "linux")]
impl BoundedConsoleSink {
    fn open(fd: i32, stop: std::sync::Arc<std::sync::atomic::AtomicBool>) -> io::Result<Self> {
        use std::os::fd::FromRawFd;
        use std::os::unix::fs::OpenOptionsExt;
        let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: fd is borrowed from process stdio (or an owned test file),
        // and fstat writes this suitably aligned uninitialized stat buffer.
        if unsafe { libc::fstat(fd, stat.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: successful fstat initialized the entire stat output.
        let kind = unsafe { stat.assume_init() }.st_mode & libc::S_IFMT;
        let is_regular = kind == libc::S_IFREG;
        let is_socket = kind == libc::S_IFSOCK;
        let file = if is_regular || is_socket {
            // A regular redirected file must share stdio's offset and O_APPEND;
            // reopening /proc would reset its offset and overwrite prior output.
            // O_NONBLOCK has no useful effect for regular files. Like the durable
            // artifact log, regular-file writes retain the filesystem's semantics.
            // SAFETY: duplicate a live borrowed fd atomically with CLOEXEC.
            let duplicate = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
            if duplicate < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: this successful duplicate is adopted exactly once.
            unsafe { std::fs::File::from_raw_fd(duplicate) }
        } else {
            std::fs::OpenOptions::new()
                .write(true)
                .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
                .open(format!("/proc/self/fd/{fd}"))?
        };
        Ok(Self {
            file,
            is_socket,
            stop,
            budget: std::time::Duration::from_secs(2),
        })
    }
}

/// Open the actual bounded sink with an optional integration drain budget.
#[cfg(all(feature = "test-util", target_os = "linux"))]
pub(super) fn probe_bounded_console_sink(
    fd: i32,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    budget: Option<std::time::Duration>,
) -> io::Result<impl Write> {
    let mut sink = BoundedConsoleSink::open(fd, stop)?;
    if let Some(budget) = budget {
        sink.budget = budget;
    }
    Ok(sink)
}

#[cfg(target_os = "linux")]
impl Write for BoundedConsoleSink {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if !self.is_socket {
            return self.file.write(bytes);
        }
        use std::os::fd::AsRawFd;
        // SAFETY: the owned socket and borrowed input buffer remain valid for
        // send; per-call DONTWAIT avoids changing shared stdio descriptor flags.
        let count = unsafe {
            libc::send(
                self.file.as_raw_fd(),
                bytes.as_ptr().cast(),
                bytes.len(),
                libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL,
            )
        };
        if count < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(count as usize)
        }
    }

    fn write_all(&mut self, mut bytes: &[u8]) -> io::Result<()> {
        use std::sync::atomic::Ordering;
        let deadline = std::time::Instant::now() + self.budget;
        while !bytes.is_empty() {
            if self.stop.load(Ordering::Acquire) || std::time::Instant::now() >= deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "child console drain cancelled or timed out",
                ));
            }
            match self.write(bytes) {
                Ok(0) => return Err(io::Error::from(io::ErrorKind::WriteZero)),
                Ok(count) => bytes = &bytes[count..],
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Final encoded child-console writer. Non-Linux platforms retain their
/// existing writer; the Linux execution proof exercises the bounded fd sink.
#[cfg(target_os = "linux")]
pub(crate) fn child_writer(
    fd: i32,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> io::Result<ConsoleWriter<BoundedConsoleSink>> {
    Ok(ConsoleWriter::new(
        BoundedConsoleSink::open(fd, stop)?,
        sink_encoding(),
    ))
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn child_writer(
    fd: i32,
    _: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> io::Result<ConsoleWriter<ConsoleSink>> {
    let sink = if fd == 1 {
        ConsoleSink::Stdout(io::stdout())
    } else {
        ConsoleSink::Stderr(io::stderr())
    };
    Ok(ConsoleWriter::new(sink, sink_encoding()))
}

/// Best-effort bounded startup mirror, using the same final encoding as stdout.
pub(crate) fn write_stderr_bounded(record: &str) {
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    if let Ok(mut writer) = child_writer(2, stop) {
        let _ = writer.write_all(record.as_bytes());
        let _ = writer.finish();
    }
}

/// Receives whole console log events while a full-screen view owns the terminal.
pub(crate) type ConsoleDivert = std::sync::Arc<dyn Fn(&[u8]) + Send + Sync>;

static CONSOLE_DIVERT: std::sync::Mutex<Option<ConsoleDivert>> = std::sync::Mutex::new(None);

/// Route console log events to `divert` (e.g. the dashboard log pane) instead of
/// stderr, or restore stderr with `None`. The log file layer is unaffected.
pub(crate) fn set_console_divert(divert: Option<ConsoleDivert>) {
    *CONSOLE_DIVERT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = divert;
}

/// Restore stderr only if `divert` is still the installed redirect, so a
/// finished view cannot remove a newer view's redirect.
pub(crate) fn clear_console_divert_if(divert: &ConsoleDivert) {
    let mut slot = CONSOLE_DIVERT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if slot
        .as_ref()
        .is_some_and(|current| std::sync::Arc::ptr_eq(current, divert))
    {
        *slot = None;
    }
}

/// Whether console events currently go to a full-screen view's pane.
pub(crate) fn is_diverted() -> bool {
    console_divert().is_some()
}

/// Whether stderr writes land on the same terminal a full-screen view owns.
///
/// A view takes the alternate screen on **stdout**, so a write to stderr
/// corrupts it only when both descriptors are the *same* terminal. A stderr that
/// is a pipe, or a different pty, is a separate stream that nothing corrupts —
/// and the echo that would otherwise be dropped is that stream's only record.
#[cfg(unix)]
pub(crate) fn stderr_is_the_view_terminal() -> bool {
    let device = |fd: i32| {
        // SAFETY: `fstat` writes only into the zeroed `stat` passed to it, and
        // the descriptor is a live standard stream.
        let mut stat: libc::stat = unsafe { std::mem::zeroed() };
        (unsafe { libc::fstat(fd, &raw mut stat) } == 0).then_some(stat.st_rdev)
    };
    // SAFETY: `isatty` only reads the descriptor.
    let is_tty = |fd: i32| unsafe { libc::isatty(fd) } == 1;
    if !(is_tty(libc::STDOUT_FILENO) && is_tty(libc::STDERR_FILENO)) {
        return false;
    }
    match (device(libc::STDOUT_FILENO), device(libc::STDERR_FILENO)) {
        (Some(stdout), Some(stderr)) => stdout == stderr,
        _ => false,
    }
}

/// No device comparison exists off Unix, so this cannot prove stderr and
/// stdout are the same console. The dashboard is **not** Unix-only (`crate::tui`
/// builds and runs on Windows with a degraded terminal restore), so a diverted
/// view there still owns the screen; callers that only need "would a stderr
/// write corrupt a live view" use [`stderr_write_corrupts_view`].
#[cfg(not(unix))]
pub(crate) fn stderr_is_the_view_terminal() -> bool {
    false
}

/// Whether a stderr write now would land on a live full-screen view's screen.
///
/// On Unix that is a diverted view whose alternate screen is on the same
/// terminal stderr writes to. Off Unix the device comparison is unavailable, so
/// any diverted view is assumed to own the screen: diverting the write is always
/// safe, while a raw stderr write may corrupt it. This is the predicate every
/// console-print seam should use; [`stderr_is_the_view_terminal`] alone answers
/// only the narrower Unix question.
pub(crate) fn stderr_write_corrupts_view() -> bool {
    is_diverted() && (cfg!(not(unix)) || stderr_is_the_view_terminal())
}

/// Forward console bytes that came from another process's diagnostics: to the
/// installed full-screen view's divert when one owns the terminal, otherwise to
/// stderr.
///
/// A raw `io::stderr()` write while a full-screen view owns the terminal lands
/// on the screen at the cursor and corrupts the view, which repaints only the
/// cells it believes changed — so the damage is permanent, and every constant
/// cell (a panel title, a border) stays wrong for the rest of the run. Every
/// path that forwards another process's console output must go through here
/// rather than writing to `io::stderr()` directly.
pub(crate) fn forward_console_bytes(bytes: &[u8]) -> io::Result<()> {
    if let Some(divert) = console_divert() {
        divert(bytes);
        return Ok(());
    }
    let mut sink = io::stderr().lock();
    sink.write_all(bytes)
}

/// How much of an unterminated console record is held before it is forwarded as
/// it stands, so a stream that never writes a newline cannot grow the buffer
/// without limit. The profile route bounds its own child-stderr tail the same
/// way (`dashboard_view::STDERR_TAIL_LIMIT`).
#[cfg(feature = "eval")]
const CONSOLE_RECORD_LIMIT: usize = 64 * 1024;

/// A bounded framer for console bytes that arrive in arbitrary chunks.
///
/// A pipe read boundary is not a record boundary, and the console's divert
/// decodes and parses each buffer it is handed: a UTF-8 character split between
/// reads would decode to replacement characters, and a `timestamp LEVEL` prefix
/// split before its severity would parse as an unstructured record — losing the
/// warning classification the dashboard's console replay filters on. Hold the
/// unterminated tail until its record completes, and forward a record that never
/// terminates rather than buffering without bound.
#[cfg(feature = "eval")]
#[derive(Debug, Default)]
pub(crate) struct ConsoleFramer {
    /// Bytes received since the last complete record.
    pending: Vec<u8>,
}

#[cfg(feature = "eval")]
impl ConsoleFramer {
    /// Buffer `bytes` and forward every complete record to the console.
    ///
    /// # Errors
    ///
    /// The console's own write error, which ends the drain: a stream nobody
    /// reads is worse than a lost diagnostic.
    pub(crate) fn extend(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.pending.extend_from_slice(bytes);
        self.forward_complete()
    }

    /// Forward the last unterminated record: the stream ended, so a record
    /// without its newline is still a record.
    ///
    /// # Errors
    ///
    /// The console's own write error, as for [`Self::extend`].
    pub(crate) fn finish(&mut self) -> io::Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        forward_console_bytes(&std::mem::take(&mut self.pending))
    }

    /// Forward every complete record, keeping the unterminated tail.
    fn forward_complete(&mut self) -> io::Result<()> {
        if let Some(last_newline) = self.pending.iter().rposition(|byte| *byte == b'\n') {
            let complete: Vec<u8> = self.pending.drain(..=last_newline).collect();
            forward_console_bytes(&complete)?;
        }
        if self.pending.len() > CONSOLE_RECORD_LIMIT {
            forward_console_bytes(&std::mem::take(&mut self.pending))?;
        }
        Ok(())
    }
}

fn console_divert() -> Option<ConsoleDivert> {
    CONSOLE_DIVERT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Where a console log event goes.
pub(crate) enum ConsoleSink {
    /// The process stdout (`aiperf profile`, like the oracle's handler).
    #[cfg(not(target_os = "linux"))]
    Stdout(io::Stdout),
    /// The process stderr.
    Stderr(io::Stderr),
    /// A full-screen view's log pane.
    Divert(ConsoleDivert),
    /// Bounded profile-parent logging, including deferred handoff callbacks.
    #[cfg(target_os = "linux")]
    Bounded(BoundedConsoleSink),
    /// An unavailable console; the file sink still receives the event.
    #[cfg(target_os = "linux")]
    Unavailable,
}

impl Write for ConsoleSink {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Stdout(stdout) => stdout.write(bytes),
            Self::Stderr(stderr) => stderr.write(bytes),
            #[cfg(target_os = "linux")]
            Self::Bounded(sink) => sink.write(bytes),
            #[cfg(target_os = "linux")]
            Self::Unavailable => Ok(bytes.len()),
            Self::Divert(divert) => {
                divert(bytes);
                Ok(bytes.len())
            }
        }
    }

    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Stdout(stdout) => stdout.write_all(bytes),
            Self::Stderr(stderr) => stderr.write_all(bytes),
            #[cfg(target_os = "linux")]
            Self::Bounded(sink) => sink.write_all(bytes),
            #[cfg(target_os = "linux")]
            Self::Unavailable => Ok(()),
            Self::Divert(divert) => {
                divert(bytes);
                Ok(())
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            #[cfg(not(target_os = "linux"))]
            Self::Stdout(stdout) => stdout.flush(),
            Self::Stderr(stderr) => stderr.flush(),
            Self::Divert(_) => Ok(()),
            #[cfg(target_os = "linux")]
            Self::Bounded(sink) => sink.flush(),
            #[cfg(target_os = "linux")]
            Self::Unavailable => Ok(()),
        }
    }
}

pub(super) struct ConsoleMakeWriter {
    encoding: SinkEncoding,
    is_stdout: bool,
}

impl ConsoleMakeWriter {
    pub(super) fn for_argv(argv: &[String]) -> Self {
        if crate::execute_mode::is_execution_mode(argv) {
            // This stderr is a UTF-8 transport consumed by the parent before its
            // console/file fork. Locale conversion belongs to the final sink.
            return Self {
                encoding: SinkEncoding::Utf8,
                is_stdout: false,
            };
        }
        Self {
            encoding: sink_encoding(),
            is_stdout: logs_to_stdout(argv),
        }
    }
}

/// One terminal input for profile presentation: the oracle's console owns
/// stdout, independently of whether stderr is redirected.
pub(crate) fn stdout_is_terminal() -> bool {
    use std::io::IsTerminal;
    io::stdout().is_terminal()
}

/// Whether the command logs on stdout: `aiperf profile`, whose console log
/// handler is the oracle's stdout `Console()`. Other commands keep stdout for
/// their own output.
/// `argv` excludes the executable name.
pub(crate) fn logs_to_stdout(argv: &[String]) -> bool {
    argv.iter()
        .find(|arg| !arg.starts_with('-'))
        .is_some_and(|command| command == "profile")
}

impl<'a> MakeWriter<'a> for ConsoleMakeWriter {
    type Writer = ConsoleWriter<ConsoleSink>;
    fn make_writer(&'a self) -> Self::Writer {
        match console_divert() {
            // The pane decodes UTF-8 itself; locale conversion is a terminal concern.
            Some(divert) => ConsoleWriter::new(ConsoleSink::Divert(divert), SinkEncoding::Utf8),
            None if self.is_stdout => {
                #[cfg(target_os = "linux")]
                let sink = BoundedConsoleSink::open(
                    1,
                    std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
                )
                .map(ConsoleSink::Bounded)
                .unwrap_or(ConsoleSink::Unavailable);
                #[cfg(not(target_os = "linux"))]
                let sink = ConsoleSink::Stdout(io::stdout());
                ConsoleWriter::new(sink, self.encoding)
            }
            None => ConsoleWriter::new(ConsoleSink::Stderr(io::stderr()), self.encoding),
        }
    }
}

fn sink_encoding() -> SinkEncoding {
    let env = |key: &str| std::env::var(key).ok();
    encoding_for_environment(&env, is_windows_console(), || platform_encoding(&env))
}

/// Whether the final console sink carries every message as-is (oracle
/// `is_utf8_encoding`). The sweep table's box-style rule
/// (`SIMPLE_HEAVY` on UTF-8 sinks, `ASCII2` otherwise) reads the same sink
/// encoding as the console writer so the two cannot drift.
pub(crate) fn sink_reports_utf8() -> bool {
    matches!(sink_encoding(), SinkEncoding::Utf8)
}

fn encoding_for_environment(
    env: &impl Fn(&str) -> Option<String>,
    windows_console: bool,
    default: impl FnOnce() -> SinkEncoding,
) -> SinkEncoding {
    if windows_console {
        return SinkEncoding::Utf8;
    }
    let override_encoding = env("PYTHONIOENCODING");
    if let Some(label) = override_encoding
        .as_deref()
        .and_then(|value| value.split(':').next())
        .filter(|label| !label.is_empty())
    {
        return SinkEncoding::from_label(Some(label));
    }
    if env("PYTHONUTF8").as_deref() == Some("1") {
        return SinkEncoding::Utf8;
    }
    default()
}

#[cfg(windows)]
fn is_windows_console() -> bool {
    use windows_sys::Win32::System::Console::{GetConsoleMode, GetStdHandle, STD_ERROR_HANDLE};
    let mut mode = 0;
    // SAFETY: only querying the current process's standard handle and a live output value.
    unsafe { GetConsoleMode(GetStdHandle(STD_ERROR_HANDLE), &mut mode) != 0 }
}

#[cfg(not(windows))]
fn is_windows_console() -> bool {
    false
}

#[cfg(windows)]
fn platform_encoding(_: &impl Fn(&str) -> Option<String>) -> SinkEncoding {
    // SAFETY: GetACP has no arguments or pointer lifetime requirements.
    let codepage = unsafe { windows_sys::Win32::Globalization::GetACP() };
    SinkEncoding::from_label(Some(&format!("cp{codepage}")))
}

#[cfg(unix)]
fn platform_encoding(env: &impl Fn(&str) -> Option<String>) -> SinkEncoding {
    let locale = selected_locale(env);
    // An unavailable locale leaves CPython in its startup C locale, rather
    // than adopting the codeset spelled in an uninstalled locale's name.
    let locale = locale_codeset(&locale).unwrap_or_else(|| ("C".to_owned(), "ascii".to_owned()));
    if matches!(locale.0.as_str(), "C" | "POSIX") {
        if env("PYTHONUTF8").as_deref() != Some("0") {
            return SinkEncoding::Utf8;
        }
        // CPython preserves an explicit LC_ALL even when UTF-8 mode is off;
        // disabling PYTHONUTF8 does not otherwise disable locale coercion.
        let can_coerce = env("LC_ALL").is_none_or(|value| value.is_empty())
            && env("PYTHONCOERCECLOCALE").as_deref() != Some("0");
        if can_coerce
            && ["C.UTF-8", "C.utf8", "UTF-8"]
                .iter()
                .any(|locale| locale_codeset(locale).is_some())
        {
            return SinkEncoding::Utf8;
        }
    }
    SinkEncoding::from_label(Some(&locale.1))
}

#[cfg(unix)]
fn selected_locale(env: &impl Fn(&str) -> Option<String>) -> String {
    ["LC_ALL", "LC_CTYPE", "LANG"]
        .into_iter()
        .filter_map(env)
        .find(|value| !value.is_empty())
        .unwrap_or_else(|| "C".to_owned())
}

#[cfg(unix)]
fn locale_codeset(name: &str) -> Option<(String, String)> {
    use std::ffi::{CStr, CString};
    let name_c = CString::new(name).ok()?;
    // SAFETY: a private locale object avoids mutating the process-global locale.
    let locale =
        unsafe { libc::newlocale(libc::LC_CTYPE_MASK, name_c.as_ptr(), std::ptr::null_mut()) };
    if locale.is_null() {
        return None;
    }
    // SAFETY: use a private thread-local locale (also available on macOS),
    // copy CODESET before restoring the previous locale and freeing this one.
    let codeset = unsafe {
        let previous = libc::uselocale(locale);
        if previous.is_null() {
            libc::freelocale(locale);
            return None;
        }
        let codeset = CStr::from_ptr(libc::nl_langinfo(libc::CODESET))
            .to_string_lossy()
            .into_owned();
        libc::uselocale(previous);
        libc::freelocale(locale);
        codeset
    };
    Some((
        name.to_owned(),
        if codeset.is_empty() {
            "utf-8".to_owned()
        } else {
            codeset
        },
    ))
}

#[cfg(not(any(unix, windows)))]
fn platform_encoding(_: &impl Fn(&str) -> Option<String>) -> SinkEncoding {
    SinkEncoding::Ascii
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_profile_logs_on_stdout() {
        let argv = |args: &[&str]| args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>();
        assert!(super::logs_to_stdout(&argv(&["profile", "--model", "m"])));
        assert!(super::logs_to_stdout(&argv(&["-v", "profile"])));
        assert!(!super::logs_to_stdout(&argv(&["config", "validate"])));
        assert!(!super::logs_to_stdout(&argv(&["--execute-v2"])));
    }

    use super::*;

    #[cfg(feature = "kube")]
    #[test]
    fn private_kube_roles_keep_logs_off_protocol_stdout() {
        for role in crate::kube::roles::registered_role_flags() {
            let mut argv = vec![role.to_owned()];
            if role == "--kube-eval-engine" {
                argv.push("42".to_owned());
                argv.push("a".repeat(64));
            }
            let writer = ConsoleMakeWriter::for_argv(&argv);
            assert!(
                !writer.is_stdout,
                "{role} must route any console logs to stderr"
            );
        }
    }

    const MESSAGE: &str = "café ━ tail";

    fn bytes(label: Option<&str>, message: &str) -> Vec<u8> {
        let mut result = Vec::new();
        {
            let mut writer = ConsoleWriter::new(&mut result, SinkEncoding::from_label(label));
            writer.write_all(message.as_bytes()).unwrap();
            writer.finish().unwrap();
        }
        result
    }

    #[derive(Default)]
    struct CountingWriter {
        bytes: Vec<u8>,
        writes: usize,
        write_alls: usize,
    }

    impl Write for CountingWriter {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.writes += 1;
            let count = bytes.len().min(1);
            self.bytes.extend_from_slice(&bytes[..count]);
            Ok(count)
        }

        fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
            self.write_alls += 1;
            self.bytes.extend_from_slice(bytes);
            Ok(())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn legacy_event_is_one_inner_write_all_even_with_replacements() {
        let mut inner = CountingWriter::default();
        {
            let mut writer = ConsoleWriter::with_encoding(&mut inner, Some("cp1252"));
            writer.write_all(MESSAGE.as_bytes()).unwrap();
            writer.finish().unwrap();
        }
        assert_eq!(inner.bytes, b"caf\xe9 ? tail"); // codespell:ignore caf
        assert_eq!(inner.write_alls, 1);
        assert_eq!(inner.writes, 0);
    }

    #[test]
    fn long_legacy_event_is_one_inner_write_all_across_encoder_buffers() {
        let message = format!("{} ━ tail", "é".repeat(10_000));
        let mut inner = CountingWriter::default();
        {
            let mut writer = ConsoleWriter::with_encoding(&mut inner, Some("cp1252"));
            writer.write_all(message.as_bytes()).unwrap();
            writer.finish().unwrap();
        }
        let mut expected = vec![0xe9; 10_000];
        expected.extend_from_slice(b" ? tail");
        assert_eq!(inner.bytes, expected);
        assert_eq!(inner.write_alls, 1);
    }

    #[test]
    fn finish_writes_one_replacement_and_is_idempotent() {
        let mut inner = CountingWriter::default();
        {
            let mut writer = ConsoleWriter::with_encoding(&mut inner, Some("cp1252"));
            writer.write_all(&[0xe2, 0x94]).unwrap();
            writer.finish().unwrap();
            writer.finish().unwrap();
        }
        assert_eq!(inner.bytes, b"?");
        assert_eq!(inner.write_alls, 1);
    }

    #[test]
    fn utf8_write_all_forwards_to_inner_write_all_not_partial_write() {
        let mut inner = CountingWriter::default();
        {
            let mut writer = ConsoleWriter::with_encoding(&mut inner, Some("utf-8"));
            writer.write_all(MESSAGE.as_bytes()).unwrap();
            writer.finish().unwrap();
        }
        assert_eq!(inner.bytes, MESSAGE.as_bytes());
        assert_eq!(inner.write_alls, 1);
        assert_eq!(inner.writes, 0);
    }

    #[test]
    fn finished_writer_rejects_further_text_and_bytes() {
        let mut writer = ConsoleWriter::with_encoding(Vec::new(), Some("cp1252"));
        writer.finish().unwrap();
        assert_eq!(
            writer.write_text(MESSAGE).unwrap_err().kind(),
            io::ErrorKind::BrokenPipe
        );
        assert_eq!(
            writer.write_all(MESSAGE.as_bytes()).unwrap_err().kind(),
            io::ErrorKind::BrokenPipe
        );
    }

    #[test]
    fn cp1252_replaces_without_html_references_and_emits_cp1252_bytes() {
        for alias in ["cp1252", "windows-1252", "1252"] {
            assert_eq!(bytes(Some(alias), MESSAGE), b"caf\xe9 ? tail"); // codespell:ignore caf
        }
        assert_eq!(bytes(Some("cp1252"), "\u{81} €"), b"? \x80");
    }

    #[test]
    fn legacy_labels_preserve_codec_punctuation() {
        // A loaded ja_JP.sjis locale reports the sjis/SHIFT_JIS codeset, not
        // the full locale name, at the codec lookup seam. These legacy alias
        // expectations use the ruled WHATWG repertoire, not CPython parity.
        for (label, expected) in [
            ("sjis", encoding_rs::SHIFT_JIS),
            ("SHIFT_JIS", encoding_rs::SHIFT_JIS),
            ("shift-jis", encoding_rs::SHIFT_JIS),
            ("EUC-JP", encoding_rs::EUC_JP),
            ("EUC_KR", encoding_rs::EUC_KR),
            ("KOI8-R", encoding_rs::KOI8_R),
            ("TIS-620", encoding_rs::WINDOWS_874),
            ("Big5-HKSCS", encoding_rs::BIG5),
            ("windows-1251", encoding_rs::WINDOWS_1251),
            ("cp1251", encoding_rs::WINDOWS_1251),
        ] {
            assert_eq!(
                SinkEncoding::from_label(Some(label)),
                SinkEncoding::Legacy(expected),
                "{label}"
            );
        }
        assert_eq!(bytes(Some("SHIFT_JIS"), "あ"), b"\x82\xa0");
    }

    #[test]
    fn unknown_missing_and_ascii_metadata_use_ascii() {
        for label in [
            None,
            Some(""),
            Some("unknown-codec"),
            Some("ASCII"),
            Some("ANSI_X3.4-1968"),
        ] {
            assert_eq!(bytes(label, MESSAGE), b"caf? ? tail"); // codespell:ignore caf
        }
    }

    #[test]
    fn utf8_aliases_preserve_original_bytes() {
        for alias in ["utf-8", "UTF_8", "u8", "cp65001"] {
            assert_eq!(bytes(Some(alias), MESSAGE), MESSAGE.as_bytes());
        }
    }

    #[test]
    fn latin1_is_not_whatwg_windows1252() {
        assert_eq!(
            bytes(Some("iso-8859-1"), "café € \u{81}"),
            b"caf\xe9 ? \x81" // codespell:ignore caf
        );
    }

    #[test]
    fn child_mode_always_keeps_utf8_transport() {
        assert_eq!(
            ConsoleMakeWriter::for_argv(&["--execute-v2".to_owned()]).encoding,
            SinkEncoding::Utf8
        );
    }

    #[test]
    fn split_scalars_and_incomplete_tail_are_bounded() {
        let mut result = Vec::new();
        {
            let mut writer =
                ConsoleWriter::new(&mut result, SinkEncoding::from_label(Some("cp1252")));
            for byte in MESSAGE.as_bytes() {
                writer.write_all(&[*byte]).unwrap();
                assert!(writer.pending.len() <= 3);
            }
            writer.write_all(&[0xe2, 0x94]).unwrap();
            writer.finish().unwrap();
        }
        assert_eq!(result, b"caf\xe9 ? tail?"); // codespell:ignore caf
    }

    #[test]
    fn python_io_encoding_overrides_locale_and_utf8_mode_but_not_windows_console() {
        let env = |key: &str| match key {
            "PYTHONIOENCODING" => Some("cp1252:backslashreplace".to_owned()),
            "PYTHONUTF8" => Some("1".to_owned()),
            _ => None,
        };
        assert_eq!(
            encoding_for_environment(&env, false, || SinkEncoding::Ascii),
            SinkEncoding::Legacy(encoding_rs::WINDOWS_1252)
        );
        assert_eq!(
            encoding_for_environment(&env, true, || SinkEncoding::Ascii),
            SinkEncoding::Utf8
        );
        let env = |key: &str| (key == "PYTHONIOENCODING").then(|| ":strict".to_owned());
        assert_eq!(
            encoding_for_environment(&env, false, || SinkEncoding::Latin1),
            SinkEncoding::Latin1
        );
    }

    #[cfg(unix)]
    #[test]
    fn locale_precedence_ignores_empty_overrides() {
        for (all, ctype, lang, expected) in [
            ("C", "C.UTF-8", "en_US.ISO-8859-1", "C"),
            ("", "C.UTF-8", "en_US.ISO-8859-1", "C.UTF-8"),
            ("", "", "en_US.ISO-8859-1", "en_US.ISO-8859-1"),
            ("", "", "", "C"),
        ] {
            let env = |key: &str| match key {
                "LC_ALL" => Some(all.to_owned()),
                "LC_CTYPE" => Some(ctype.to_owned()),
                "LANG" => Some(lang.to_owned()),
                _ => None,
            };
            assert_eq!(selected_locale(&env), expected);
        }
    }

    #[cfg(unix)]
    #[test]
    fn unavailable_locale_does_not_imply_its_declared_codeset() {
        let env = |key: &str| match key {
            "LC_ALL" => Some("nonexistent_LOCALE.cp1252".to_owned()),
            _ => None,
        };
        assert_eq!(platform_encoding(&env), SinkEncoding::Utf8);
    }

    #[cfg(unix)]
    #[test]
    fn locale_coercion_respects_explicit_lc_all_and_opt_out() {
        let mut env = std::collections::BTreeMap::from([
            ("LC_CTYPE", "C".to_owned()),
            ("PYTHONUTF8", "0".to_owned()),
            ("PYTHONCOERCECLOCALE", "1".to_owned()),
        ]);
        let available = ["C.UTF-8", "C.utf8", "UTF-8"]
            .iter()
            .any(|locale| locale_codeset(locale).is_some());
        assert_eq!(
            platform_encoding(&|key| env.get(key).cloned()),
            if available {
                SinkEncoding::Utf8
            } else {
                SinkEncoding::Ascii
            }
        );
        env.insert("LC_ALL", "C".to_owned());
        assert_eq!(
            platform_encoding(&|key| env.get(key).cloned()),
            SinkEncoding::Ascii
        );
        env.remove("LC_ALL");
        env.insert("PYTHONCOERCECLOCALE", "0".to_owned());
        assert_eq!(
            platform_encoding(&|key| env.get(key).cloned()),
            SinkEncoding::Ascii
        );
    }

    #[cfg(unix)]
    #[test]
    fn legacy_locale_python_utf8_mode_and_coercion() {
        let env = |key: &str| match key {
            "LC_ALL" => Some("C".to_owned()),
            _ => None,
        };
        assert_eq!(platform_encoding(&env), SinkEncoding::Utf8);
        let env = |key: &str| match key {
            "LC_ALL" => Some("C".to_owned()),
            "PYTHONUTF8" => Some("0".to_owned()),
            _ => None,
        };
        assert_eq!(platform_encoding(&env), SinkEncoding::Ascii);
    }

    /// The eval parent forwards the engine child's stderr through
    /// [`forward_console_bytes`], so a full-screen view's pane receives the
    /// child's diagnostics instead of the terminal the view owns. In a fresh
    /// process, because the divert is process-global.
    #[test]
    fn forwarded_console_bytes_reach_the_installed_divert() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(forwarded_console_bytes_reach_the_installed_divert)
            ),
            &[],
        ) {
            return;
        }
        let seen: std::sync::Arc<std::sync::Mutex<Vec<u8>>> = std::sync::Arc::default();
        let captured = std::sync::Arc::clone(&seen);
        super::set_console_divert(Some(std::sync::Arc::new(move |bytes: &[u8]| {
            captured
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .extend_from_slice(bytes);
        })));
        super::forward_console_bytes(b"21:00:00.000 INFO child line\n").unwrap();
        super::set_console_divert(None);
        assert_eq!(
            &seen
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)[..],
            b"21:00:00.000 INFO child line\n"
        );
    }

    /// No divert means no view can be corrupted, on every platform.
    #[test]
    fn stderr_write_corrupts_view_is_false_without_a_divert() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(stderr_write_corrupts_view_is_false_without_a_divert)
            ),
            &[],
        ) {
            return;
        }
        super::set_console_divert(None);
        assert!(!super::stderr_write_corrupts_view());
    }

    /// Off Unix there is no device comparison, so a diverted view is assumed to
    /// own the screen and a console print must be diverted rather than written
    /// to stderr. This is the gap the banner and log echo would otherwise have.
    #[cfg(not(unix))]
    #[test]
    fn stderr_write_corrupts_view_assumes_a_diverted_view_owns_the_screen() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(stderr_write_corrupts_view_assumes_a_diverted_view_owns_the_screen)
            ),
            &[],
        ) {
            return;
        }
        super::set_console_divert(Some(std::sync::Arc::new(|_: &[u8]| {})));
        let corrupts = super::stderr_write_corrupts_view();
        super::set_console_divert(None);
        assert!(corrupts);
    }
}
