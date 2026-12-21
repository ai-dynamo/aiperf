// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The oracle's log line formats.
//!
//! - Console: `HH:MM:SS.mmm LEVEL    message (file:line)` — the oracle's
//!   non-TTY `_BASIC_LOG_FORMAT`, level left-justified to eight columns.
//! - File (`logs/aiperf.log`): `YYYY-mm-dd HH:MM:SS.mmm - name - LEVEL - message`,
//!   where the logger name is the callsite's source file stem.
//!
//! Native events keep their structured fields after the message
//! (` key=value`). An event carrying the
//! [`NOTICE_FIELD`](aiperf_core::model::report::oracle_log::NOTICE_FIELD) (`notice = true`,
//! set by `aiperf_core::oracle_log!`) reports at the oracle's `NOTICE` level
//! (between INFO and WARNING), which `tracing` lacks.
//!
//! The console line has three renderings ([`ConsoleStyle`]): the plain
//! format above (a non-TTY stdout, other commands' stderr), the oracle's
//! `CustomRichHandler` on a TTY stdout ([`super::rich_line`]), and the
//! execution child's transport — one bounded JSON-object frame containing the
//! complete plain record and separate trusted oracle phase metadata. The
//! parent decodes before scrubbing secrets or rendering a sink; the frame
//! itself never reaches user output.

use std::fmt::{self, Write as _};
use std::path::Path;
use std::sync::OnceLock;

use aiperf_core::model::report::oracle_log::ALREADY_REDACTED_FIELD;
use aiperf_core::model::report::oracle_log::BOOTSTRAP_LOGGER_FIELD;
use aiperf_core::model::report::oracle_log::NOTICE_FIELD;
use regex::Regex;
use tracing::field::{Field, Visit};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::fmt::format::Writer;
use tracing_subscriber::fmt::{FmtContext, FormatEvent, FormatFields};
use tracing_subscriber::registry::LookupSpan;

/// Separates trusted decoded metadata from text. The decoder appends exactly
/// one marker to every frame (native records included); only the rightmost
/// validated marker is metadata, never an authored control byte in the body.
pub(crate) const BOOTSTRAP_TOKEN: char = '\u{1e}';
const NATIVE_PHASE: &str = "N";
const POST_HANDOFF_PHASE: &str = "O";
const PRE_HANDOFF_PHASE: &str = "P";

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TransportRecord {
    text: String,
    bootstrap: TransportBootstrap,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(tag = "phase", rename_all = "snake_case", deny_unknown_fields)]
enum TransportBootstrap {
    Native {},
    PreHandoff { logger: String },
    PostHandoff {},
}

fn valid_bootstrap_logger(logger: &str) -> bool {
    !logger.is_empty()
        && logger
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.'))
}

/// One physical stderr line transports one complete UTF-8 record. JSON
/// escaping preserves embedded newlines without making them pipe delimiters.
pub(crate) const TRANSPORT_PREFIX: &str = "\u{1e}AIPERF_LOG_V1 ";
/// Maximum frame size, including its final newline.
pub(crate) const MAX_TRANSPORT_FRAME_BYTES: usize = 64 * 1024;
const OMITTED_RECORD_JSON: &str = r#"{"text":"native execution child log record omitted: transport limit or encoding failure\n","bootstrap":{"phase":"native"}}"#;

/// A malformed private frame is replaced by this fixed, credential-free
/// diagnostic. Never include the frame or serde's source excerpt in errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TransportDecodeError {
    Invalid,
    Oversized,
}

impl fmt::Display for TransportDecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Invalid => "native execution child log frame was invalid; record omitted",
            Self::Oversized => "native execution child log frame exceeded 64 KiB; record omitted",
        })
    }
}

impl std::error::Error for TransportDecodeError {}

/// Encode a native record. Bootstrap identity is never inferred from authored
/// text: the console formatter passes its trusted phase to the encoder below.
pub(crate) fn encode_transport_record(record: &str) -> String {
    encode_record_with_phase(record, None)
}

/// An oversized record is replaced, not partially forwarded (partial
/// forwarding could expose an unsanitized credential).
fn encode_record_with_phase(record: &str, oracle: Option<OracleLine<'_>>) -> String {
    let json = if record.len() <= MAX_TRANSPORT_FRAME_BYTES {
        let bootstrap = match oracle {
            None => TransportBootstrap::Native {},
            Some(OracleLine::PostHandoff) => TransportBootstrap::PostHandoff {},
            Some(OracleLine::PreHandoff(logger)) => TransportBootstrap::PreHandoff {
                logger: logger.to_owned(),
            },
        };
        serde_json::to_string(&TransportRecord {
            text: record.to_owned(),
            bootstrap,
        })
        .ok()
        .filter(|json| json.len() + TRANSPORT_PREFIX.len() < MAX_TRANSPORT_FRAME_BYTES)
    } else {
        None
    };
    format!(
        "{TRANSPORT_PREFIX}{}\n",
        json.as_deref().unwrap_or(OMITTED_RECORD_JSON)
    )
}

/// Decode before secret scrubbing, preserving the full record. Non-frame
/// foreign stderr returns `None`; a leading private marker with invalid
/// version/JSON is an error, never a raw-text fallback.
pub(crate) fn decode_transport_record(line: &str) -> Result<Option<String>, TransportDecodeError> {
    if !line.starts_with(BOOTSTRAP_TOKEN) {
        return Ok(None);
    }
    if line.len() + usize::from(!line.ends_with('\n')) > MAX_TRANSPORT_FRAME_BYTES {
        return Err(TransportDecodeError::Oversized);
    }
    let physical = line.strip_suffix('\n').unwrap_or(line);
    let physical = physical.strip_suffix('\r').unwrap_or(physical);
    let json = physical
        .strip_prefix(TRANSPORT_PREFIX)
        .ok_or(TransportDecodeError::Invalid)?;
    let mut record: TransportRecord =
        serde_json::from_str(json).map_err(|_| TransportDecodeError::Invalid)?;
    let marker = match record.bootstrap {
        TransportBootstrap::Native {} => NATIVE_PHASE.to_owned(),
        TransportBootstrap::PostHandoff {} => POST_HANDOFF_PHASE.to_owned(),
        TransportBootstrap::PreHandoff { logger } if valid_bootstrap_logger(&logger) => {
            format!("{PRE_HANDOFF_PHASE}{logger}")
        }
        TransportBootstrap::PreHandoff { .. } => return Err(TransportDecodeError::Invalid),
    };
    let has_newline = record.text.ends_with('\n');
    if has_newline {
        record.text.pop();
    }
    record.text.push(BOOTSTRAP_TOKEN);
    record.text.push_str(&marker);
    if has_newline {
        record.text.push('\n');
    }
    Ok(Some(record.text))
}

/// Where an oracle line falls relative to the oracle's logging handoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OracleLine<'a> {
    /// Logged before the handoff, under this Python logger.
    PreHandoff(&'a str),
    /// Logged after the handoff.
    PostHandoff,
}

impl<'a> OracleLine<'a> {
    /// From the [`BOOTSTRAP_LOGGER_FIELD`] value: empty after the handoff.
    fn from_logger(logger: &'a str) -> Self {
        if logger.is_empty() {
            Self::PostHandoff
        } else {
            Self::PreHandoff(logger)
        }
    }
}

/// The event's message and its remaining structured fields.
#[derive(Default)]
pub(super) struct EventText {
    message: String,
    has_message: bool,
    fields: String,
    is_notice: bool,
    is_success: bool,
    is_critical: bool,
    /// The emitter declared its payload already sanitised, so this formatter
    /// must not redact it a second time (see [`EventText::body`]).
    is_already_redacted: bool,
    /// The [`BOOTSTRAP_LOGGER_FIELD`] of an `oracle_log!` event.
    oracle_logger: Option<String>,
}

impl Visit for EventText {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == BOOTSTRAP_LOGGER_FIELD {
            self.oracle_logger = Some(value.to_owned());
        } else {
            self.record_debug(field, &value);
        }
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        match field.name() {
            NOTICE_FIELD => self.is_notice = value,
            "success" => self.is_success = value,
            "critical" => self.is_critical = value,
            ALREADY_REDACTED_FIELD => self.is_already_redacted = value,
            _ => self.record_debug(field, &value),
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        // The format-args message is recorded first. A structured field also
        // named `message` (`message = %x` beside a format string) must not
        // run into it, so any later value renders as an ordinary field.
        if field.name() == "message" && !self.has_message {
            self.has_message = true;
            let _ = write!(self.message, "{value:?}");
        } else {
            let _ = write!(self.fields, " {}={value:?}", field.name());
        }
    }
}

impl EventText {
    pub(super) fn of(event: &Event<'_>) -> Self {
        let mut text = Self::default();
        event.record(&mut text);
        text
    }

    pub(super) fn body(&self) -> String {
        let text = format!("{}{}", self.message, self.fields);
        // Dependencies can log remote bodies before the caller receives an
        // error. Scrub the complete body (including structured field names)
        // before any console, file, dashboard or transport sink sees it.
        //
        // An emitter whose payload is already the classified, sanitised text
        // opts out. The second pass is not idempotent once a message has been
        // flattened to one line: a whole-header value (`cookie`,
        // `authorization`) only ends at a next field across a PHYSICAL line
        // break, so on the flattened line it runs to end-of-string and rewrites
        // the message the report carries (the log must show it).
        if self.is_already_redacted {
            return text;
        }
        aiperf_core::model::exchange::redact::redact_diagnostic(text)
    }

    /// Console projection for the SDK target that logs raw gateway bodies.
    /// Direct file output keeps `body()` bytes; transported copies use this projection.
    /// Local multiline log events are unchanged.
    pub(super) fn console_body(&self, target: &str, level: Level) -> String {
        const KUBE_CLIENT_TARGET: &str = "kube_client::client";
        let is_sdk = target == KUBE_CLIENT_TARGET;
        if is_sdk && matches!(level, Level::DEBUG | Level::TRACE) {
            // The SDK's Debug formatting can hide credential token boundaries.
            // Do not attempt to decode arbitrary escaped remote payloads.
            return "Kubernetes SDK diagnostic payload omitted from console output".to_owned();
        }
        let body = self.body();
        if is_sdk {
            aiperf_core::fsio::text::terminal_safe(&body)
        } else {
            body
        }
    }

    /// Oracle severity for the numeric gate and all rendered sinks. Markers
    /// only raise their matching tracing level, never an unrelated severity.
    pub(super) fn level(&self, level: Level) -> super::LogLevel {
        match level {
            Level::TRACE => super::LogLevel::Trace,
            Level::DEBUG => super::LogLevel::Debug,
            Level::INFO if self.is_notice => super::LogLevel::Notice,
            Level::INFO => super::LogLevel::Info,
            Level::WARN if self.is_success => super::LogLevel::Success,
            Level::WARN => super::LogLevel::Warning,
            Level::ERROR if self.is_critical => super::LogLevel::Critical,
            Level::ERROR => super::LogLevel::Error,
        }
    }

    /// Whether and where an `oracle_log!` event falls in the oracle's
    /// logging phases; `None` for a native-only event.
    pub(super) fn oracle(&self) -> Option<OracleLine<'_>> {
        self.oracle_logger.as_deref().map(OracleLine::from_logger)
    }
}

/// The callsite's file name (`profile.rs`), as the oracle's `%(filename)s`.
pub(super) fn file_name(path: &str) -> &str {
    Path::new(path)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(path)
}

/// The logger name for an event: its callsite's file stem.
pub(super) fn logger_name<'a>(file: Option<&'a str>, target: &'a str) -> &'a str {
    file.map(file_name)
        .map(|name| name.strip_suffix(".rs").unwrap_or(name))
        .unwrap_or(target)
}

/// How a console line is rendered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ConsoleStyle {
    /// The oracle's non-TTY `_BASIC_LOG_FORMAT`.
    Plain,
    /// The oracle's TTY `CustomRichHandler` ([`super::rich_line`]).
    Rich,
    /// The execution child's transport to its parent: [`Self::Plain`] plus
    /// the bootstrap logger token.
    Transport,
}

/// The console style for a process: the execution child of `aiperf profile`
/// writes the transport (other execution children write plain lines);
/// `aiperf profile` renders like the oracle's handler choice
/// (the oracle's `is_tty`: stdout is a terminal); other commands log
/// plain lines on stderr.
pub(super) fn console_style_for_argv(argv: &[String]) -> ConsoleStyle {
    if crate::execute_mode::is_execution_mode(argv) {
        let parsed_by_parent = std::env::var(super::LOG_TRANSPORT_ENV)
            .is_ok_and(|value| value == super::LOG_TRANSPORT_ORACLE);
        if parsed_by_parent {
            ConsoleStyle::Transport
        } else {
            ConsoleStyle::Plain
        }
    } else if super::console::logs_to_stdout(argv) && super::console::stdout_is_terminal() {
        ConsoleStyle::Rich
    } else {
        ConsoleStyle::Plain
    }
}

/// Console lines: `HH:MM:SS.mmm LEVEL    message (file:line)`, rendered in
/// the process's [`ConsoleStyle`].
pub(super) struct OracleConsoleFormat {
    pub(super) style: ConsoleStyle,
}

impl<S, N> FormatEvent<S, N> for OracleConsoleFormat
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
{
    fn format_event(
        &self,
        _ctx: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        let metadata = event.metadata();
        let text = EventText::of(event);
        let time = chrono::Local::now().format("%H:%M:%S%.3f").to_string();
        let body = text.console_body(metadata.target(), *metadata.level());
        let line = ConsoleLine {
            time: &time,
            level: text.level(*metadata.level()).name(),
            message: &body,
            file: metadata.file().map(file_name),
            line: metadata.line(),
            oracle: text.oracle(),
        };
        // A dashboard pane parses diverted lines itself: keep them plain.
        let style = match self.style {
            ConsoleStyle::Rich if super::console::is_diverted() => ConsoleStyle::Plain,
            style => style,
        };
        writer.write_str(&render_console_line(&line, style))
    }
}

/// Render `line` (with its trailing newline) in `style`.
pub(super) fn render_console_line(line: &ConsoleLine<'_>, style: ConsoleStyle) -> String {
    match style {
        ConsoleStyle::Plain => plain_console_line(line),
        ConsoleStyle::Rich => super::rich_line::RichLogLine::from_environment().render(line),
        ConsoleStyle::Transport => {
            let rendered = plain_console_line(line);
            match line.oracle {
                None => encode_transport_record(&rendered),
                oracle => encode_record_with_phase(&rendered, oracle),
            }
        }
    }
}

/// The oracle's `_BASIC_LOG_FORMAT` line.
fn plain_console_line(line: &ConsoleLine<'_>) -> String {
    let mut rendered = format!("{} {:<8} {}", line.time, line.level, line.message);
    if let (Some(file), Some(number)) = (line.file, line.line) {
        let _ = write!(rendered, " ({file}:{number})");
    }
    rendered.push('\n');
    rendered
}

/// `logs/aiperf.log` lines: `YYYY-mm-dd HH:MM:SS.mmm - name - LEVEL - message`.
pub(super) struct OracleFileFormat;

impl<S, N> FormatEvent<S, N> for OracleFileFormat
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
{
    fn format_event(
        &self,
        _ctx: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        let metadata = event.metadata();
        let text = EventText::of(event);
        let time = chrono::Local::now().format("%Y-%m-%d %H:%M:%S%.3f");
        writeln!(
            writer,
            "{time} - {} - {} - {}",
            logger_name(metadata.file(), metadata.target()),
            text.level(*metadata.level()).name(),
            text.body()
        )
    }
}

/// A console line's parts (rendered by [`render_console_line`], parsed by
/// [`parse_console_line`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ConsoleLine<'a> {
    pub time: &'a str,
    pub level: &'a str,
    pub message: &'a str,
    pub file: Option<&'a str>,
    pub line: Option<u32>,
    /// The oracle phase of an oracle line; `None` for a native-only line.
    /// Carried only by the execution child's transport.
    pub oracle: Option<OracleLine<'a>>,
}

fn console_line_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        crate::literal_regex::literal_regex(
            r"(?s)^(\d{2}:\d{2}:\d{2}\.\d{3}) (TRACE|DEBUG|INFO|NOTICE|WARNING|SUCCESS|ERROR|CRITICAL) +(.*?)(?: \(([^\s():]+):(\d+)\))?$",
        )
    })
}

/// Remove only the rightmost validated decoder marker. Every framed record
/// has one, even native records, so authored RS bytes remain ordinary text.
/// Unframed foreign diagnostics keep the existing best-effort text parser.
pub(crate) fn split_bootstrap_token(line: &str) -> (&str, Option<OracleLine<'_>>) {
    match line.rsplit_once(BOOTSTRAP_TOKEN) {
        Some((plain, NATIVE_PHASE)) => (plain, None),
        Some((plain, POST_HANDOFF_PHASE)) => (plain, Some(OracleLine::PostHandoff)),
        Some((plain, marker)) => match marker.strip_prefix(PRE_HANDOFF_PHASE) {
            Some(logger) if valid_bootstrap_logger(logger) => {
                (plain, Some(OracleLine::PreHandoff(logger)))
            }
            _ => (line, None),
        },
        None => (line, None),
    }
}

/// Parse one console line ([`OracleConsoleFormat`]) without its newline,
/// in the plain or transport style.
pub(crate) fn parse_console_line(line: &str) -> Option<ConsoleLine<'_>> {
    let (line, oracle) = split_bootstrap_token(line);
    let caps = console_line_regex().captures(line)?;
    Some(ConsoleLine {
        time: caps.get(1)?.as_str(),
        level: caps.get(2)?.as_str(),
        message: caps.get(3)?.as_str(),
        file: caps.get(4).map(|file| file.as_str()),
        line: caps.get(5).and_then(|line| line.as_str().parse().ok()),
        oracle,
    })
}

/// Re-render an execution child's console line in the file format, dated
/// `date` (`YYYY-mm-dd`). Other lines (continuations, panics) stay verbatim.
pub(crate) fn child_line_for_file(line: &str, date: &str) -> String {
    let trimmed = line.strip_suffix('\n').unwrap_or(line);
    let trimmed = trimmed.strip_suffix('\r').unwrap_or(trimmed);
    match parse_console_line(trimmed) {
        Some(parsed) if !super::child_level_enabled(parsed.level) => String::new(),
        Some(parsed) => format!(
            "{date} {} - {} - {} - {}\n",
            parsed.time,
            logger_name(parsed.file, "aiperf"),
            parsed.level,
            parsed.message
        ),
        None => split_bootstrap_token(trimmed).0.to_owned() + &line[trimmed.len()..],
    }
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::sync::{Arc, Mutex};

    use super::*;

    #[derive(Clone)]
    struct Capture(Arc<Mutex<Vec<u8>>>);

    impl io::Write for Capture {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// Every private execution mode gets the protocol-child logging posture
    /// from `is_execution_mode` alone: the eval child's stderr is a transport
    /// the parent drains, so it must be plain UTF-8 lines and never the
    /// oracle's TTY style. Both `console_style_for_argv` and
    /// `ConsoleMakeWriter::for_argv` branch on exactly this predicate, so
    /// pinning the predicate on the new flag is what proves the posture is
    /// inherited rather than assumed.
    #[test]
    fn the_eval_execution_child_gets_the_protocol_child_logging_posture() {
        let argv = vec![crate::execute_mode::EXECUTE_EVAL_V2_FLAG.to_owned()];
        assert!(crate::execute_mode::is_execution_mode(&argv));
        assert_eq!(console_style_for_argv(&argv), ConsoleStyle::Plain);
    }

    #[test]
    fn console_line_round_trips_into_the_file_format() {
        let line = "23:15:49.761 NOTICE   Phase profiling (profiling) started | target: 40 requests (phase_runtime.rs:1046)\n";
        let parsed = parse_console_line(line.trim_end()).expect("console line");
        assert_eq!(parsed.level, "NOTICE");
        assert_eq!(parsed.file, Some("phase_runtime.rs"));
        assert_eq!(parsed.line, Some(1046));
        assert_eq!(
            parsed.message,
            "Phase profiling (profiling) started | target: 40 requests"
        );
        assert_eq!(
            child_line_for_file(line, "2026-10-12"),
            "2026-10-12 23:15:49.761 - phase_runtime - NOTICE - Phase profiling (profiling) started | target: 40 requests\n"
        );
    }

    #[test]
    fn a_gpu_telemetry_refusal_line_survives_the_child_to_file_pipeline() {
        // The AMD SMI ABI refusal is the operator's only clue which ROCm is
        // installed, and it carries parentheses that must not be mistaken for
        // the console line's `(file:line)` trailer.
        let message = "GPU telemetry skipped unavailable native source reason=\"worker_failed\" error=\"unsupported AMD SMI ABI 25.3.0, expected major 26 (ROCm 7.0-7.2)\" collector=\"amdsmi\"";
        let line = ConsoleLine {
            time: "23:15:49.761",
            level: "WARNING",
            message,
            file: Some("gpu_telemetry.rs"),
            line: Some(374),
            oracle: None,
        };
        let rendered = render_console_line(&line, ConsoleStyle::Plain);
        let parsed = parse_console_line(rendered.trim_end()).expect("console line");
        assert_eq!(parsed.message, message);
        assert_eq!(parsed.file, Some("gpu_telemetry.rs"));
        assert_eq!(parsed.line, Some(374));
        let file = child_line_for_file(&rendered, "2026-11-03");
        assert!(
            file.contains("unsupported AMD SMI ABI 25.3.0, expected major 26 (ROCm 7.0-7.2)"),
            "the refusal text must reach logs/aiperf.log: {file}"
        );
    }

    #[test]
    fn transport_lines_carry_and_strip_the_bootstrap_logger() {
        let line = ConsoleLine {
            time: "23:15:49.761",
            level: "INFO",
            message: "Starting AIPerf System",
            file: Some("profile.rs"),
            line: Some(7),
            oracle: Some(OracleLine::PreHandoff("aiperf.cli_runner._single_run")),
        };
        let frame = render_console_line(&line, ConsoleStyle::Transport);
        let transport = decode_transport_record(&frame).unwrap().unwrap();
        assert_eq!(
            transport,
            "23:15:49.761 INFO     Starting AIPerf System (profile.rs:7)\u{1e}Paiperf.cli_runner._single_run\n"
        );
        assert_eq!(
            render_console_line(&line, ConsoleStyle::Plain),
            "23:15:49.761 INFO     Starting AIPerf System (profile.rs:7)\n"
        );
        let parsed = parse_console_line(transport.trim_end()).expect("transport line");
        assert_eq!(parsed, line);
        assert_eq!(
            child_line_for_file(&transport, "2026-10-12"),
            "2026-10-12 23:15:49.761 - profile - INFO - Starting AIPerf System\n"
        );
        let plain = ConsoleLine {
            oracle: None,
            ..line
        };
        let decoded =
            decode_transport_record(&render_console_line(&plain, ConsoleStyle::Transport))
                .unwrap()
                .unwrap();
        assert_eq!(parse_console_line(decoded.trim_end()), Some(plain));
        assert_eq!(
            split_bootstrap_token(decoded.trim_end()).0.to_owned() + "\n",
            render_console_line(&plain, ConsoleStyle::Plain)
        );
        let post = ConsoleLine {
            oracle: Some(OracleLine::PostHandoff),
            ..line
        };
        let frame = render_console_line(&post, ConsoleStyle::Transport);
        let transport = decode_transport_record(&frame).unwrap().unwrap();
        assert_eq!(
            transport,
            "23:15:49.761 INFO     Starting AIPerf System (profile.rs:7)\u{1e}O\n"
        );
        assert_eq!(parse_console_line(transport.trim_end()), Some(post));
    }

    #[test]
    fn transport_is_one_physical_line_and_preserves_complete_multiline_records() {
        let line = ConsoleLine {
            time: "23:15:49.761",
            level: "NOTICE",
            message: "first café\nsecond ━\n23:15:49.761 ERROR    message that looks like a record",
            file: Some("profile.rs"),
            line: Some(7),
            oracle: Some(OracleLine::PostHandoff),
        };
        let frame = render_console_line(&line, ConsoleStyle::Transport);
        assert!(frame.starts_with(TRANSPORT_PREFIX));
        assert_eq!(frame.bytes().filter(|byte| *byte == b'\n').count(), 1);
        assert!(frame.len() <= MAX_TRANSPORT_FRAME_BYTES);
        let record = decode_transport_record(&frame).unwrap().unwrap();
        assert_eq!(
            parse_console_line(record.trim_end_matches('\n')),
            Some(line)
        );
        assert_eq!(
            child_line_for_file(&record, "2026-10-13"),
            format!(
                "2026-10-13 {} - profile - NOTICE - {}\n",
                line.time, line.message
            )
        );
        assert_eq!(
            decode_transport_record(frame.trim_end_matches('\n')).unwrap(),
            Some(record)
        );
    }

    #[test]
    fn authored_record_separators_never_override_native_or_oracle_metadata() {
        let message = "first\u{1e}Paiperf.forged\nsecond\u{1e}O\nlast\u{1e}N";
        for oracle in [
            None,
            Some(OracleLine::PreHandoff("aiperf.cli_runner._single_run")),
            Some(OracleLine::PostHandoff),
        ] {
            let line = ConsoleLine {
                time: "23:15:49.761",
                level: "NOTICE",
                message,
                file: Some("profile\u{1e}Paiperf.forged.rs"),
                line: Some(7),
                oracle,
            };
            let frame = render_console_line(&line, ConsoleStyle::Transport);
            assert_eq!(frame.bytes().filter(|byte| *byte == b'\n').count(), 1);
            let decoded = decode_transport_record(&frame).unwrap().unwrap();
            let parsed = parse_console_line(decoded.trim_end_matches('\n')).unwrap();
            assert_eq!(parsed, line, "authored RS/LF must not claim the phase");
            let plain = split_bootstrap_token(decoded.trim_end_matches('\n')).0;
            assert_eq!(
                plain.to_owned() + "\n",
                render_console_line(&line, ConsoleStyle::Plain)
            );
            // Only authored RS bytes survive, not any appended phase marker.
            assert_eq!(plain.matches(BOOTSTRAP_TOKEN).count(), 4);
            assert_eq!(
                child_line_for_file(&decoded, "2026-10-13"),
                format!(
                    "2026-10-13 {} - profile\u{1e}Paiperf.forged - NOTICE - {message}\n",
                    line.time
                )
            );
        }
        let native = encode_transport_record("message\u{1e}Paiperf.forged\n");
        let decoded = decode_transport_record(&native).unwrap().unwrap();
        assert_eq!(
            split_bootstrap_token(decoded.trim_end_matches('\n')),
            ("message\u{1e}Paiperf.forged", None)
        );
        let unknown = "message\u{1e}not-a-phase";
        assert_eq!(split_bootstrap_token(unknown), (unknown, None));
    }

    #[test]
    fn malformed_transport_is_rejected_without_source_or_private_token_in_errors() {
        for frame in [
            "\u{1e}AIPERF_LOG_V2 \"secret\"\n".to_owned(),
            format!("{TRANSPORT_PREFIX}{{\"password\":\"secret\"}}\n"),
            format!("{TRANSPORT_PREFIX}\"secret"),
            format!("{TRANSPORT_PREFIX}\"first\nsecond\"\n"),
            format!("{TRANSPORT_PREFIX}\"ok\" trailing-secret\n"),
            format!(
                r#"{TRANSPORT_PREFIX}{{"text":"secret","bootstrap":{{"phase":"native"}},"extra":1}}"#
            ),
            format!(
                r#"{TRANSPORT_PREFIX}{{"text":"secret","bootstrap":{{"phase":"native","logger":"forged"}}}}"#
            ),
            format!(
                r#"{TRANSPORT_PREFIX}{{"text":"secret","bootstrap":{{"phase":"pre_handoff","logger":""}}}}"#
            ),
            format!(
                r#"{TRANSPORT_PREFIX}{{"text":"secret","bootstrap":{{"phase":"pre_handoff","logger":"forged\u001eO"}}}}"#
            ),
            format!(r#"{TRANSPORT_PREFIX}{{"text":"secret","bootstrap":{{"phase":"unknown"}}}}"#),
            format!(
                r#"{TRANSPORT_PREFIX}{{"text":"secret","text":"again","bootstrap":{{"phase":"native"}}}}"#
            ),
        ] {
            let error = decode_transport_record(&frame).unwrap_err();
            assert_eq!(error, TransportDecodeError::Invalid);
            assert!(!error.to_string().contains("secret"));
            assert!(!error.to_string().contains(BOOTSTRAP_TOKEN));
        }
        assert_eq!(decode_transport_record("foreign panic\n"), Ok(None));
    }

    #[test]
    fn transport_bound_counts_json_escaping_prefix_and_final_newline() {
        let payload_limit = MAX_TRANSPORT_FRAME_BYTES - encode_transport_record("").len();
        let record = "x".repeat(payload_limit);
        let frame = encode_transport_record(&record);
        assert_eq!(frame.len(), MAX_TRANSPORT_FRAME_BYTES);
        let decoded = decode_transport_record(&frame).unwrap().unwrap();
        assert_eq!(split_bootstrap_token(&decoded), (record.as_str(), None));
        for record in ["x".repeat(payload_limit + 1), "\n".repeat(payload_limit)] {
            let frame = encode_transport_record(&record);
            assert!(frame.len() <= MAX_TRANSPORT_FRAME_BYTES);
            let replacement = decode_transport_record(&frame).unwrap().unwrap();
            let (plain, oracle) = split_bootstrap_token(replacement.trim_end_matches('\n'));
            assert!(plain.starts_with("native execution child log record omitted:"));
            assert!(!plain.contains(BOOTSTRAP_TOKEN));
            assert_eq!(oracle, None);
        }
        let oversized_json = serde_json::to_string(&TransportRecord {
            text: "x".repeat(payload_limit + 1),
            bootstrap: TransportBootstrap::Native {},
        })
        .unwrap();
        let oversized = format!("{TRANSPORT_PREFIX}{oversized_json}\n");
        assert_eq!(
            decode_transport_record(&oversized),
            Err(TransportDecodeError::Oversized)
        );
        assert_eq!(
            decode_transport_record(oversized.trim_end_matches('\n')),
            Err(TransportDecodeError::Oversized)
        );
    }

    #[test]
    fn foreign_lines_stay_verbatim() {
        for line in ["thread 'main' panicked at x.rs:1:2\n", "  continuation\n"] {
            assert_eq!(child_line_for_file(line, "2026-10-12"), line);
        }
    }

    /// Render one event through [`EventText`] as the console body.
    fn body_of(emit: impl FnOnce()) -> String {
        use std::sync::{Arc, Mutex};
        use tracing_subscriber::layer::{Context, SubscriberExt as _};

        struct Capture(Arc<Mutex<Vec<String>>>);
        impl<S: Subscriber> tracing_subscriber::Layer<S> for Capture {
            fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
                let text = EventText::of(event);
                self.0
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(format!(
                        "{}|notice={}|oracle={:?}",
                        text.body(),
                        text.is_notice,
                        text.oracle()
                    ));
            }
        }
        let bodies = Arc::new(Mutex::new(Vec::new()));
        let subscriber = tracing_subscriber::registry().with(Capture(bodies.clone()));
        tracing::subscriber::with_default(subscriber, emit);
        let bodies = bodies.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(bodies.len(), 1, "{bodies:?}");
        bodies[0].clone()
    }

    #[test]
    fn sdk_console_projection_keeps_other_targets_and_stored_bytes_unchanged() {
        let text = EventText {
            message: "gateway \x1b[2J\u{202e}\u{2028}\napi_key=projection-secret".to_owned(),
            ..EventText::default()
        };
        let stored = text.body();
        assert!(!stored.contains("projection-secret"));
        for control in ['\x1b', '\u{202e}', '\u{2028}', '\n'] {
            assert!(
                stored.contains(control),
                "stored payload changed: {stored:?}"
            );
        }
        for target in [
            "another_dependency",
            "kube_client",
            "kube_client::client_extra",
        ] {
            assert_eq!(text.console_body(target, Level::WARN), stored);
        }
        let console = text.console_body("kube_client::client", Level::WARN);
        assert_eq!(console, aiperf_core::fsio::text::terminal_safe(&stored));
        assert!(!console.contains(['\x1b', '\u{202e}', '\u{2028}', '\n']));
        assert!(console.contains("<redacted>"));
    }

    #[test]
    fn sdk_transport_copy_persists_the_escaped_console_projection() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::sdk_transport_copy_persists_the_escaped_console_projection"
            ),
            &[],
        ) {
            return;
        }
        let text = EventText {
            message: "gateway-control \x1b[2J\u{202e}\u{2028}\napi_key=transport-secret".to_owned(),
            ..EventText::default()
        };
        let safe = text.console_body("kube_client::client", Level::WARN);
        let frame = render_console_line(
            &ConsoleLine {
                time: "23:15:49.761",
                level: "WARNING",
                message: &safe,
                file: None,
                line: None,
                oracle: None,
            },
            ConsoleStyle::Transport,
        );
        let decoded = decode_transport_record(frame.trim_end_matches('\n'))
            .unwrap()
            .unwrap();
        let persisted = child_line_for_file(&decoded, "2026-12-17");
        assert!(persisted.contains("gateway-control"));
        assert!(
            persisted.ends_with(&format!(" - WARNING - {safe}\n")),
            "{persisted:?}"
        );
        assert!(!persisted.contains(['\x1b', '\u{202e}', '\u{2028}']));
        assert!(!persisted.contains("transport-secret"));
        assert_eq!(persisted.matches('\n').count(), 1);
    }

    #[test]
    fn sdk_debug_console_payload_is_omitted_without_decoding_or_changing_file_body() {
        let payload = r#"ErrorResponse { message: "gateway\napi_key=debug-projection-canary" }"#;
        let text = EventText {
            message: payload.to_owned(),
            ..EventText::default()
        };
        let stored = text.body();
        for level in [Level::DEBUG, Level::TRACE] {
            let console = text.console_body("kube_client::client", level);
            assert!(console.contains("payload omitted"));
            assert!(!console.contains("gateway"));
            assert!(!console.contains("debug-projection-canary"));
            assert_eq!(text.console_body("another_dependency", level), stored);
        }
        assert_eq!(text.body(), stored);
    }

    #[test]
    fn dependency_warnings_are_redacted_before_all_formatted_sinks() {
        assert_dependency_warning_sinks(
            &[
                (
                    "Authorization: Bearer warning-header-369",
                    "warning-header-369",
                ),
                (
                    "Rejected credential: Bearer warning-bare-369",
                    "warning-bare-369",
                ),
                (
                    "Rejected credential: Basic d2FybmluZzpwYXNz",
                    "d2FybmluZzpwYXNz",
                ),
                (r#"{"token":"warning-json-369"}"#, "warning-json-369"),
                ("https://user:warning-url-369@host.test/", "warning-url-369"),
                (
                    "X-Tenant-Credential: warning-tenant-369",
                    "warning-tenant-369",
                ),
            ],
            true,
        );
    }

    #[test]
    fn sdk_gateway_warning_controls_are_redacted_before_all_formatted_sinks() {
        // The SDK emits its raw gateway body through Display, not a structured
        // Debug field. Keep this real emission boundary separate from the
        // generic structured-field defect pinned by the known-residual test.
        assert_dependency_warning_sinks(
            &[(
                "gateway \x1b[2J\u{202e}\u{2028}\napi_key=warning-control-369",
                "warning-control-369",
            )],
            false,
        );
    }

    fn assert_dependency_warning_sinks(cases: &[(&str, &str)], include_other_dependency: bool) {
        let console_time = Regex::new(r"\d{2}:\d{2}:\d{2}\.\d{3}").unwrap();
        for &(body, secret) in cases {
            // Check the security property on the complete pre-layout body.
            // Searching rendered bytes is insufficient: wrapping can split a
            // leaked secret, and indentation can split the redaction marker or
            // ordinary prose. Neither is a contiguous rendered substring contract.
            let canonical = body_of(|| {
                tracing::warn!(target: "kube_client::client", "Unsuccessful data error parse: {}", body);
            });
            let canonical = canonical.strip_suffix("|notice=false|oracle=None").unwrap();
            assert!(!canonical.contains(secret), "{canonical}");
            assert!(canonical.contains("<redacted>"), "{canonical}");
            assert!(canonical.starts_with("Unsuccessful data error parse: "));
            let console_body = aiperf_core::fsio::text::terminal_safe(canonical);

            for style in [
                ConsoleStyle::Plain,
                ConsoleStyle::Rich,
                ConsoleStyle::Transport,
            ] {
                let bytes = Arc::new(Mutex::new(Vec::new()));
                let sink = Capture(bytes.clone());
                let subscriber = tracing_subscriber::fmt()
                    .event_format(OracleConsoleFormat { style })
                    .with_writer(move || sink.clone())
                    .finish();
                let source_line = tracing::subscriber::with_default(subscriber, || {
                    // Same target/message as kube-client's non-JSON API error
                    // warning. No CLI helper is involved in this emission.
                    let source_line = line!() + 1;
                    tracing::warn!(target: "kube_client::client", "Unsuccessful data error parse: {}", body);
                    source_line
                });
                let captured = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
                // Compare the entire sink against rendering the independently
                // checked, already-redacted body. Only the observed timestamp
                // is variable; layout (including cropping at narrow widths),
                // ANSI, transport framing and source metadata remain intact.
                let time = console_time
                    .find(&captured)
                    .expect("console timestamp")
                    .as_str();
                let expected = render_console_line(
                    &ConsoleLine {
                        time,
                        level: "WARNING",
                        message: &console_body,
                        file: Some(file_name(file!())),
                        line: Some(source_line),
                        oracle: None,
                    },
                    style,
                );
                assert_eq!(captured, expected, "{style:?}");
                // Keep the direct leak check width-independent as well: the
                // rich console wraps at the ambient width, and above its
                // indented-wrap threshold it also pads the continuation, so a
                // marker or the secret can be split by a break plus padding at
                // one width and not at another. Removing all whitespace
                // rejoins a split token, and for the secret — which contains no
                // whitespace — it can only make the check stricter, never laxer.
                let flat: String = captured.chars().filter(|c| !c.is_whitespace()).collect();
                assert!(!flat.contains(secret), "{style:?}: {captured}");
            }
            // The original fixtures cover both emitters. Raw SDK gateway
            // controls have their own test; generic Debug-field controls are
            // explicitly reproduced as an unfixed credential defect below.
            let file_targets: &[bool] = if include_other_dependency {
                &[false, true]
            } else {
                &[true]
            };
            for &sdk_target in file_targets {
                let bytes = Arc::new(Mutex::new(Vec::new()));
                let sink = Capture(bytes.clone());
                let subscriber = tracing_subscriber::fmt()
                    .event_format(OracleFileFormat)
                    .with_writer(move || sink.clone())
                    .finish();
                tracing::subscriber::with_default(subscriber, || {
                    if sdk_target {
                        tracing::warn!(target: "kube_client::client", "Unsuccessful data error parse: {}", body);
                    } else {
                        tracing::warn!(target: "another_dependency", response = body, "remote failure");
                    }
                });
                let captured = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
                assert!(!captured.contains(secret), "{captured}");
                assert!(captured.contains("<redacted>"), "{captured}");
                if sdk_target {
                    assert!(
                        captured.contains(canonical),
                        "stored body bytes must stay unchanged: {captured:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn known_residual_generic_warn_debug_fields_expose_escaped_credentials() {
        // Known default-WARN structured-field credential defect.
        // WARN is enabled by default. This reproduces an UNFIXED leak, not a
        // secure output contract. When fixed, invert these canary assertions
        // to require absence; do not ignore or remove this regression.
        for console in [true, false] {
            let bytes = Arc::new(Mutex::new(Vec::new()));
            let sink = Capture(bytes.clone());
            let writer = move || sink.clone();
            let emit = || {
                let body = "gateway\napi_key=generic-warn-canary";
                tracing::warn!(target: "another_dependency", response = body, "remote failure");
            };
            if console {
                let subscriber = tracing_subscriber::fmt()
                    .event_format(OracleConsoleFormat {
                        style: ConsoleStyle::Plain,
                    })
                    .with_writer(writer)
                    .finish();
                tracing::subscriber::with_default(subscriber, emit);
            } else {
                let subscriber = tracing_subscriber::fmt()
                    .event_format(OracleFileFormat)
                    .with_writer(writer)
                    .finish();
                tracing::subscriber::with_default(subscriber, emit);
            }
            let captured = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
            assert!(captured.contains("generic-warn-canary"), "{captured:?}");
            assert!(
                captured.contains(r"\napi_key=generic-warn-canary"),
                "{captured:?}"
            );
            assert!(captured.contains("WARNING"), "{captured:?}");
        }
    }

    #[test]
    fn already_redacted_events_skip_the_second_pass_and_hide_the_field() {
        // Emit through `tracing` rather than setting the struct field: the
        // field name is stringified from the identifier, so only a real event
        // exercises the formatter's matching. This pins the FORMATTER's
        // spelling; the emitter's spelling is pinned end-to-end by
        // `e2e::test_error_fidelity` (a wrong flag truncates the message it
        // asserts on). A flattened header list is the shape that was truncated.
        struct Sink(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for Sink {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let flattened = "inference server failed: Cookie: <redacted> Set-Cookie: <redacted> Authorization <redacted>";
        let capture = |flagged: bool| {
            let bytes = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let subscriber = tracing_subscriber::fmt()
                .event_format(OracleFileFormat)
                .with_writer({
                    let bytes = bytes.clone();
                    move || Sink(bytes.clone())
                })
                .finish();
            tracing::subscriber::with_default(subscriber, || {
                if flagged {
                    tracing::warn!(
                        target: "report_view",
                        already_redacted = true,
                        error_message = %flattened,
                        "request error group"
                    );
                } else {
                    tracing::warn!(
                        target: "report_view",
                        error_message = %flattened,
                        "request error group"
                    );
                }
            });
            String::from_utf8(bytes.lock().unwrap().clone()).unwrap()
        };

        let flagged = capture(true);
        assert!(flagged.contains("Set-Cookie"), "{flagged}");
        assert!(flagged.contains("Authorization"), "{flagged}");
        assert!(!flagged.contains("already_redacted"), "{flagged}");

        // Without the flag the same body is still redacted.
        let unflagged = capture(false);
        assert!(
            !unflagged.contains("Authorization <redacted>"),
            "{unflagged}"
        );
    }

    #[test]
    fn a_structured_message_field_never_runs_into_the_message() {
        let body = body_of(|| {
            let text = "TCP connect to 127.0.0.1:1 failed";
            tracing::warn!(count = 2, message = %text, "request error group");
        });
        assert_eq!(
            body,
            "request error group count=2 message=TCP connect to 127.0.0.1:1 failed|notice=false|oracle=None"
        );
    }

    #[test]
    fn oracle_log_notice_events_report_notice() {
        let body = body_of(|| {
            aiperf_core::oracle_log!(
                aiperf_core::model::report::oracle_log::phase::AllCreditsCompleted
            );
        });
        assert_eq!(
            body,
            "All credits completed|notice=true|oracle=Some(PostHandoff)"
        );
        let body = body_of(|| {
            aiperf_core::oracle_log!(
                aiperf_core::model::report::oracle_log::system::SystemStarting
            );
        });
        assert_eq!(
            body,
            "Starting AIPerf System|notice=false|oracle=Some(PreHandoff(\"aiperf.cli_runner._single_run\"))"
        );
    }

    #[test]
    fn levels_use_the_oracle_names() {
        let text = EventText::default();
        assert_eq!(text.level(Level::WARN).name(), "WARNING");
        assert_eq!(
            format!("{:<8}|", text.level(Level::INFO).name()),
            "INFO    |"
        );
        let marked = EventText {
            is_notice: true,
            is_success: true,
            is_critical: true,
            ..EventText::default()
        };
        for (native, expected) in [
            (Level::TRACE, "TRACE"),
            (Level::DEBUG, "DEBUG"),
            (Level::INFO, "NOTICE"),
            (Level::WARN, "SUCCESS"),
            (Level::ERROR, "CRITICAL"),
        ] {
            assert_eq!(marked.level(native).name(), expected);
        }
    }
}
