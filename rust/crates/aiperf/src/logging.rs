// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Structured `tracing` setup for the `aiperf-engine` binary.
//!
//! - The default level is INFO. `--extra-verbose` selects TRACE,
//!   `--verbose`/`-v` selects DEBUG, and `--log-level <lvl>` selects an explicit
//!   level. `AIPERF_LOG` overrides these flags.
//! - Bare severities suppress AWS SDK events below WARN, including credential
//!   providers and signing diagnostics that format credential identities, and
//!   cap the noisy dependencies `tokenizers`, `rustls`, `h2`, `hyper` and
//!   `reqwest` at WARN so `AIPERF_LOG=trace` stays usable. Scoped `AIPERF_LOG`
//!   directives retain full diagnostic control (`trace,tokenizers=trace` opts a
//!   target back in).
//! - Lines use the oracle's formats ([`format`]). `aiperf profile` logs to
//!   stdout like the oracle's console handler — its `CustomRichHandler`
//!   rendering (`rich_line`) when stdout is a TTY — and, until the oracle's
//!   logging handoff, also echoes to stderr (`bootstrap`); other commands
//!   keep stdout for their own output and log to stderr. An execution child
//!   logs to stderr, its transport to the parent (its stdout is the protocol
//!   channel), which the parent re-renders for its console.
//! - **File**: every line is also written to `<artifact_dir>/logs/aiperf.log`
//!   after [`set_log_file`] is called. The parent owns the file and writes the
//!   bounded child-stderr transcript directly, re-rendered in the file format.
//! - `AIPERF_LOG` propagates the resolved directive to the re-exec child.

use aiperf_core::config::logging::LogLevel;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

use tracing_subscriber::EnvFilter;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::layer::Layer as _;
use tracing_subscriber::prelude::*;

pub mod bootstrap;
pub(crate) mod console;
pub(crate) mod format;
pub(crate) mod rich_line;

/// Open the production inherited-descriptor sink for native integration proofs.
#[cfg(all(feature = "test-util", target_os = "linux"))]
#[doc(hidden)]
pub fn probe_bounded_console_sink(
    fd: i32,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    budget: Option<std::time::Duration>,
) -> io::Result<impl Write> {
    console::probe_bounded_console_sink(fd, stop, budget)
}

/// Environment variable carrying the `tracing` filter directive.
pub const LOG_ENV: &str = "AIPERF_LOG";

/// Set (to [`LOG_TRANSPORT_ORACLE`]) by `aiperf profile` on its execution
/// child, whose stderr it parses: the child then marks oracle lines on its
/// transport (`format::ConsoleStyle::Transport`). Every other execution
/// child (inherited stderr, pod logs) writes plain lines.
pub const LOG_TRANSPORT_ENV: &str = "AIPERF_LOG_TRANSPORT";
/// See [`LOG_TRANSPORT_ENV`].
pub const LOG_TRANSPORT_ORACLE: &str = "oracle";

/// The run log, relative to the artifact directory: `logs/aiperf.log`.
pub(crate) const LOG_DIR: &str = "logs";
/// See [`LOG_DIR`].
pub(crate) const LOG_FILE_NAME: &str = "aiperf.log";

/// Tracing target of records every run must show, whatever the authored level.
///
/// Neither the numeric threshold ([`ThresholdPolicy`]) nor the global
/// `EnvFilter` (wrapped in [`MandatoryFilter`]) can suppress a WARN-or-above
/// event on this target: the console
/// (or a full-screen view's log pane) and `logs/aiperf.log` always receive it.
/// It is not part of the oracle's pre-handoff stderr echo
/// ([`bootstrap::BootstrapLayer`]), which reproduces only records the oracle
/// itself logs there. Records below WARN on this target keep ordinary
/// filtering.
pub(crate) const MANDATORY_TARGET: &str = "aiperf::mandatory_notice";

/// Whether `metadata` is a [`MANDATORY_TARGET`] record at WARN or above.
fn is_mandatory(metadata: &tracing::Metadata<'_>) -> bool {
    metadata.target() == MANDATORY_TARGET && *metadata.level() <= tracing::Level::WARN
}

/// The global filter with the [`MANDATORY_TARGET`] exemption.
///
/// A directive injected into `EnvFilter` cannot guarantee the exemption: a
/// field-qualified authored directive (`aiperf::mandatory_notice[message]=off`)
/// sorts as more specific than any plain target directive. This wrapper admits
/// mandatory records before the inner filter sees them and defers everything
/// else to it unchanged, including span tracking for span-scoped directives.
/// Its hint is at least WARN, so the `log` bridge's bound never drops below
/// the mandatory level.
struct MandatoryFilter<L> {
    inner: L,
}

impl<S, L> tracing_subscriber::Layer<S> for MandatoryFilter<L>
where
    S: tracing::Subscriber,
    L: tracing_subscriber::Layer<S>,
{
    fn on_register_dispatch(&self, subscriber: &tracing::Dispatch) {
        self.inner.on_register_dispatch(subscriber);
    }

    fn on_layer(&mut self, subscriber: &mut S) {
        self.inner.on_layer(subscriber);
    }

    fn register_callsite(
        &self,
        metadata: &'static tracing::Metadata<'static>,
    ) -> tracing::subscriber::Interest {
        if is_mandatory(metadata) {
            tracing::subscriber::Interest::always()
        } else {
            self.inner.register_callsite(metadata)
        }
    }

    fn enabled(
        &self,
        metadata: &tracing::Metadata<'_>,
        ctx: tracing_subscriber::layer::Context<'_, S>,
    ) -> bool {
        is_mandatory(metadata) || self.inner.enabled(metadata, ctx)
    }

    fn on_new_span(
        &self,
        attrs: &tracing::span::Attributes<'_>,
        id: &tracing::span::Id,
        ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        self.inner.on_new_span(attrs, id, ctx);
    }

    fn on_record(
        &self,
        span: &tracing::span::Id,
        values: &tracing::span::Record<'_>,
        ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        self.inner.on_record(span, values, ctx);
    }

    fn on_follows_from(
        &self,
        span: &tracing::span::Id,
        follows: &tracing::span::Id,
        ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        self.inner.on_follows_from(span, follows, ctx);
    }

    fn event_enabled(
        &self,
        event: &tracing::Event<'_>,
        ctx: tracing_subscriber::layer::Context<'_, S>,
    ) -> bool {
        is_mandatory(event.metadata()) || self.inner.event_enabled(event, ctx)
    }

    fn on_event(&self, event: &tracing::Event<'_>, ctx: tracing_subscriber::layer::Context<'_, S>) {
        self.inner.on_event(event, ctx);
    }

    fn on_enter(&self, id: &tracing::span::Id, ctx: tracing_subscriber::layer::Context<'_, S>) {
        self.inner.on_enter(id, ctx);
    }

    fn on_exit(&self, id: &tracing::span::Id, ctx: tracing_subscriber::layer::Context<'_, S>) {
        self.inner.on_exit(id, ctx);
    }

    fn on_close(&self, id: tracing::span::Id, ctx: tracing_subscriber::layer::Context<'_, S>) {
        self.inner.on_close(id, ctx);
    }

    fn on_id_change(
        &self,
        old: &tracing::span::Id,
        new: &tracing::span::Id,
        ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        self.inner.on_id_change(old, new, ctx);
    }

    fn max_level_hint(&self) -> Option<tracing::level_filters::LevelFilter> {
        with_mandatory_hint(self.inner.max_level_hint())
    }
}

/// `hint` raised to at least WARN; no hint stays no hint.
fn with_mandatory_hint(
    hint: Option<tracing::level_filters::LevelFilter>,
) -> Option<tracing::level_filters::LevelFilter> {
    hint.map(|hint| hint.max(tracing::level_filters::LevelFilter::WARN))
}

/// Process-local monotonic checkpoints for native terminalization and reaping.
pub(crate) fn native_teardown(stage: &'static str) {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let start = START.get_or_init(std::time::Instant::now);
    tracing::debug!(
        pid = std::process::id(),
        elapsed_ms = start.elapsed().as_millis(),
        stage,
        "native teardown checkpoint"
    );
}

static RESOLVED_DIRECTIVE: OnceLock<std::sync::RwLock<String>> = OnceLock::new();
static THRESHOLD_POLICY: OnceLock<ThresholdPolicy> = OnceLock::new();
static UPDATE_ENV_FILTER: OnceLock<Box<dyn Fn(EnvFilter) + Send + Sync>> = OnceLock::new();
static ARGV_LOGGING_AUTHORED: OnceLock<bool> = OnceLock::new();

/// The oracle's numeric threshold, separate from tracing's coarse callsite
/// filter. Native target/span directives retain EnvFilter's own semantics.
#[derive(Debug)]
struct ThresholdPolicy {
    /// Zero delegates to EnvFilter; every numeric severity is positive. The
    /// subscriber and child sinks borrow this same policy, without a hot-path
    /// lock. Relaxed accesses suffice: this scalar publishes no other data.
    minimum: AtomicU8,
}

impl ThresholdPolicy {
    fn resolve(directive: &str) -> (Self, EnvFilter, String) {
        // A bare level is either a `--log-level` name or the seam spelling
        // that [`LogLevel::directive`] publishes to children (`warn`).
        let trimmed = directive.trim();
        let bare_level = trimmed
            .parse::<LogLevel>()
            .ok()
            .or_else(|| LogLevel::from_directive(trimmed));
        if let Some(level) = bare_level {
            // Providers log credential identities at INFO, and signers include
            // them in TRACE parameters. Cover the AWS target prefix so moving
            // diagnostics between SDK crates cannot bypass the safety floor.
            // The same floor caps the dependencies whose TRACE/DEBUG output
            // drowns a run (see [`NOISY_DEPENDENCY_TARGETS`]).
            let env_filter = if level.number() < LogLevel::Warning.number() {
                EnvFilter::new(bare_level_directive(level.tracing_directive()))
            } else {
                EnvFilter::new(level.tracing_directive())
            };
            return (
                Self {
                    minimum: AtomicU8::new(level.number()),
                },
                env_filter,
                level.directive().to_owned(),
            );
        }
        match EnvFilter::try_new(directive) {
            Ok(filter) => (
                Self {
                    minimum: AtomicU8::new(0),
                },
                filter,
                directive.to_owned(),
            ),
            // Resolve the fallback before propagating to execution children.
            Err(_) => Self::resolve(DEFAULT_LEVEL),
        }
    }

    fn update(&self, next: Self) {
        self.minimum
            .store(next.minimum.into_inner(), Ordering::Relaxed);
    }

    fn allows(&self, level: LogLevel) -> bool {
        level.number() >= self.minimum.load(Ordering::Relaxed)
    }

    fn allows_name(&self, level: &str) -> bool {
        level
            .parse::<LogLevel>()
            .is_ok_and(|level| self.allows(level))
    }
}

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for &'static ThresholdPolicy {
    fn event_enabled(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) -> bool {
        is_mandatory(event.metadata())
            || self.allows(format::EventText::of(event).level(*event.metadata().level()))
    }
}

/// Whether a parsed execution-child record meets the authored numeric level.
/// The child already applies target/span directives before transport; this
/// recheck is shared by every parent sink, including dashboard forwarding.
pub(crate) fn child_level_enabled(level: &str) -> bool {
    THRESHOLD_POLICY
        .get()
        .is_none_or(|policy| policy.allows_name(level))
}

static CONSOLE_STYLE: OnceLock<format::ConsoleStyle> = OnceLock::new();

/// The run-log sink: absent, buffering until a run directory is created, or
/// bound to `logs/aiperf.log`. One mutex covers all three so a writer can never
/// observe the handoff half-done.
struct LogSink {
    file: Option<File>,
    pending: Option<PendingLog>,
    /// Canonical root the bound `file` was opened under, so a failed re-open of
    /// the same root can keep that handle instead of discarding the run's log.
    bound_root: Option<PathBuf>,
}

static LOG_SINK: Mutex<LogSink> = Mutex::new(LogSink {
    file: None,
    pending: None,
    bound_root: None,
});

/// Install the process-wide `tracing` subscriber before dispatch.
pub fn init(argv: &[String]) {
    let directive = std::env::var(LOG_ENV)
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| level_directive_from_argv(argv));
    let (policy, env_filter, directive) = ThresholdPolicy::resolve(&directive);
    let _ = RESOLVED_DIRECTIVE.set(std::sync::RwLock::new(directive));
    let policy = THRESHOLD_POLICY.get_or_init(|| policy);
    let _ = ARGV_LOGGING_AUTHORED.set(argv_logging_authored(argv));
    let (env_filter, update_env_filter) = tracing_subscriber::reload::Layer::new(env_filter);
    let _ = UPDATE_ENV_FILTER.set(Box::new(move |next| {
        let _ = update_env_filter.modify(|current| *current = next);
    }));

    let style = format::console_style_for_argv(argv);
    let _ = CONSOLE_STYLE.set(style);
    let console_layer = tracing_subscriber::fmt::layer()
        .with_writer(console::ConsoleMakeWriter::for_argv(argv))
        .event_format(format::OracleConsoleFormat { style })
        .with_filter(tracing_subscriber::filter::filter_fn(|metadata| {
            metadata.target() != aiperf_core::config::logging::FILE_ONLY_TARGET
        }));
    // Only `aiperf profile`'s parent has the oracle's pre-handoff stderr
    // handler; planner placeholder warnings also echo before its window opens.
    let bootstrap_layer = console::logs_to_stdout(argv).then_some(bootstrap::BootstrapLayer);

    let file_layer = tracing_subscriber::fmt::layer()
        .with_writer(LogFileMakeWriter)
        .event_format(format::OracleFileFormat)
        // The streaming sweep table owns its full-block file at the sweep
        // artifact root; per-run logs must not receive its console-truncated
        // form (the oracle's console/file sink split). Only the
        // table-block INFO events are diverted: observer warnings still
        // reach the per-run log exactly like the oracle's callback-guard
        // `logger.warning("cell_callback raised; suppressing")`.
        .with_filter(tracing_subscriber::filter::filter_fn(|metadata| {
            !(metadata.target() == crate::sweep::table::LOG_TARGET
                && *metadata.level() == tracing::Level::INFO)
        }));

    tracing_subscriber::registry()
        .with(policy)
        .with(bootstrap_layer)
        .with(console_layer)
        .with(file_layer)
        // Keep the global filter outermost: per-sink filters have no maximum
        // level hint, which would hide this bound from the log bridge.
        .with(MandatoryFilter { inner: env_filter })
        .init();
}

/// Render an execution child's console line (`raw`, its transport line
/// without the newline, and `parsed`) for this process's console: the
/// oracle's TTY rendering, or the plain line without its transport token.
pub(crate) fn render_child_console_line(raw: &str, parsed: &format::ConsoleLine<'_>) -> String {
    if !child_level_enabled(parsed.level) {
        return String::new();
    }
    match CONSOLE_STYLE.get() {
        Some(format::ConsoleStyle::Rich) if !console::is_diverted() => {
            format::render_console_line(parsed, format::ConsoleStyle::Rich)
        }
        _ => format!("{}\n", format::split_bootstrap_token(raw).0),
    }
}

/// Return the resolved filter directive for execution children.
pub fn current_directive() -> String {
    RESOLVED_DIRECTIVE
        .get()
        .map(|directive| {
            directive
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone()
        })
        .unwrap_or_else(|| DEFAULT_LEVEL.to_owned())
}

/// Apply a resolved run's YAML logging level through the existing subscriber.
/// `AIPERF_LOG` and every argv verbosity control outrank YAML. Update the shared
/// numeric gate and coarse filter before publishing the directive for children;
/// callers apply this before spawning execution or starting the next run.
pub(crate) fn apply_run_level(level: aiperf_core::config::logging::LogLevel) {
    if std::env::var(LOG_ENV).is_ok_and(|value| !value.trim().is_empty())
        || ARGV_LOGGING_AUTHORED.get().copied().unwrap_or(false)
    {
        return;
    }
    let (policy, env_filter, directive) = ThresholdPolicy::resolve(level.directive());
    if let Some(current) = THRESHOLD_POLICY.get() {
        current.update(policy);
    }
    if let Some(update) = UPDATE_ENV_FILTER.get() {
        update(env_filter);
    }
    if let Some(resolved) = RESOLVED_DIRECTIVE.get() {
        *resolved
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = directive;
    }
}

fn argv_logging_authored(argv: &[String]) -> bool {
    argv.iter().any(|argument| {
        matches!(
            argument.as_str(),
            "--extra-verbose" | "-vv" | "--vv" | "--verbose" | "-v"
        )
    }) || option_value(argv, "--log-level").is_some()
}

/// Bind logging to `<artifact_dir>/logs/aiperf.log` for the current native run.
///
/// Matrix leaves execute serially, so replacing the active sink gives every leaf
/// its own durable log rather than leaving every later leaf attached to the first.
pub fn set_log_file(artifact_dir: &Path) {
    bind_log_file(artifact_dir, LogAccess::Shared);
}

/// [`set_log_file`] for an existing eval run directory: the log is owner-only,
/// and neither `logs/` nor the leaf is opened through a symlink. The run
/// directory itself may be an operator-chosen alias, resolved once before the
/// canonical target is pinned.
pub fn set_private_log_file(artifact_dir: &Path) {
    bind_log_file(artifact_dir, LogAccess::Private);
}

fn bind_log_file(artifact_dir: &Path, access: LogAccess) {
    let log_path = artifact_dir.join(LOG_DIR).join(LOG_FILE_NAME);
    match open_log_file(artifact_dir, access) {
        Ok((file, root)) => {
            if let Ok(mut sink) = log_sink().lock() {
                sink.file = Some(file);
                sink.pending = None;
                sink.bound_root = Some(root);
            }
            tracing::debug!(path = %log_path.display(), "file logging initialized");
        }
        Err(error) => {
            // A failed rebind must detach the previous run's sink *before* the
            // warning below: otherwise this run's diagnostics are appended to
            // the previous run's log. Matrix leaves execute serially, so a
            // stale sink would attribute one leaf's failure to another's.
            //
            // The one exception is a failed re-open of the root already bound:
            // that is the same run (a degraded-restore diversion, or a retried
            // seam), and dropping a working handle there would silently discard
            // every later record instead of isolating a different leaf. Only a
            // resolved root equal to the bound canonical root qualifies; when
            // the failure also prevents resolving the root, detach.
            let canonical = fs::canonicalize(artifact_dir).ok();
            if let Ok(mut sink) = log_sink().lock()
                && !is_bound_root(canonical.as_deref(), sink.bound_root.as_deref())
            {
                sink.file = None;
                sink.pending = None;
                sink.bound_root = None;
            }
            tracing::warn!(path = %log_path.display(), %error, "could not open log file");
        }
    }
}

/// Whether a failed bind named the root this sink is already bound to.
fn is_bound_root(canonical: Option<&Path>, bound: Option<&Path>) -> bool {
    matches!((canonical, bound), (Some(target), Some(bound)) if target == bound)
}

/// How `logs/aiperf.log` is created.
#[derive(Clone, Copy)]
enum LogAccess {
    /// Operator-authored artifact root (`aiperf profile`): resolve its alias,
    /// then pin the canonical target no-follow.
    Shared,
    /// Existing eval run directory created by the engine: resolve its alias,
    /// then pin the canonical target without creating it. Mode 0700 `logs/`,
    /// mode 0600 file, and no symlink below the pinned root (eval run
    /// directories hold untrusted-provider error text).
    Private,
}

/// Open the run log, returning the file and the canonical root it was pinned
/// under so a failed re-open of that root can be recognized as the same run.
fn open_log_file(artifact_dir: &Path, access: LogAccess) -> io::Result<(File, PathBuf)> {
    match access {
        LogAccess::Shared => open_shared_log_file(artifact_dir),
        LogAccess::Private => open_private_log_file(artifact_dir),
    }
}

fn open_shared_log_file(artifact_dir: &Path) -> io::Result<(File, PathBuf)> {
    // Preserve creation of a previously absent artifact root. The root is
    // operator-authored, so a symlink alias is legitimate: resolve it and pin
    // the canonical target. Descendants (`logs` and its leaf) remain no-follow
    // through the pin, so a pre-planted link inside the root still fails.
    fs::create_dir_all(artifact_dir)?;
    let canonical = fs::canonicalize(artifact_dir)?;
    Ok((open_pinned_log_file(&canonical)?, canonical))
}

fn open_private_log_file(artifact_dir: &Path) -> io::Result<(File, PathBuf)> {
    // The engine created this run directory, so never create it here. Resume,
    // regrade, and the engine's own retained owner accept an operator-chosen
    // run-directory alias, so resolve it once and pin the canonical target.
    // Pinning replaces the previous check-then-open, whose `symlink_metadata`
    // and leaf `open` let a `logs` symlink planted between them redirect the
    // write; descendants stay no-follow through the pin.
    let canonical = fs::canonicalize(artifact_dir)?;
    Ok((open_pinned_log_file(&canonical)?, canonical))
}

/// Open `logs/aiperf.log` under retained no-follow custody: the root is pinned
/// once and both descendants are opened relative to it. On Unix this creates
/// `logs` with mode 0700 and the leaf with mode 0600; on Windows the NT layer
/// refuses a reparse point at either component.
fn open_pinned_log_file(artifact_dir: &Path) -> io::Result<File> {
    let artifacts = crate::sweep::artifacts::PinnedArtifactRoot::open(artifact_dir)
        .map_err(io::Error::other)?;
    crate::sweep::artifacts::open_or_create_sweep_log(&artifacts)
        .map(|(file, _created)| file)
        .map_err(io::Error::other)
}

/// The most log text held while waiting for a run directory to exist.
const PENDING_LOG_CAP: usize = 256 * 1024;

/// Log text produced before the run directory exists.
struct PendingLog {
    buffered: Vec<u8>,
    is_truncated: bool,
}

/// Buffer log lines until the engine creates the run directory, then bind
/// `<run_dir>/logs/aiperf.log` and write the buffer first.
///
/// `eval` runs require a run directory that does not yet exist (the engine
/// creates it), so the log cannot be opened up front. The engine reports the
/// directory it actually created through a typed hook, independent of log
/// verbosity, so a refused run (the directory already existed, or another
/// process created it) never writes into someone else's directory.
#[cfg(feature = "eval")]
pub fn set_log_file_when_run_dir_created() {
    aiperf_eval::model::wire::log_target::set_run_dir_created_hook(bind_created_run_dir);
    if let Ok(mut sink) = log_sink().lock() {
        sink.file = None;
        sink.bound_root = None;
        sink.pending = Some(PendingLog {
            buffered: Vec::new(),
            is_truncated: false,
        });
    }
}

/// The engine's run-directory-created hook: opens the log, writing the buffer
/// first. A no-op unless [`set_log_file_when_run_dir_created`] armed the sink.
#[cfg(feature = "eval")]
fn bind_created_run_dir(run_dir: &Path) {
    let failure = {
        let Ok(mut sink) = log_sink().lock() else {
            return;
        };
        let Some(pending) = sink.pending.take() else {
            return;
        };
        match open_log_file(run_dir, LogAccess::Private) {
            Ok((mut file, root)) => {
                let _ = file.write_all(&pending.buffered);
                if pending.is_truncated {
                    let _ = file.write_all(b"[log lines were dropped here: pre-run buffer full]\n");
                }
                sink.file = Some(file);
                sink.bound_root = Some(root);
                None
            }
            Err(error) => Some(error),
        }
    };
    // Logged after the sink lock is released: the writer takes the same lock.
    if let Some(error) = failure {
        tracing::warn!(dir = %run_dir.display(), %error, "could not open the run log");
    }
}

/// Persist a bounded native execution child's original stderr bytes once.
///
/// This bypasses the parent's tracing filter: child warnings and errors remain
/// durable even when the parent runs at `warn` or `error` verbosity.
pub fn write_child_stderr(bytes: &[u8]) {
    if let Ok(mut sink) = log_sink().lock()
        && let Some(file) = sink.file.as_mut()
    {
        let _ = file.write_all(bytes);
        let _ = file.flush();
    }
}

fn log_sink() -> &'static Mutex<LogSink> {
    &LOG_SINK
}

const DEFAULT_LEVEL: &str = "info";

/// Dependency targets a bare `AIPERF_LOG=<level>` caps at WARN.
///
/// A bare `trace`/`debug` is global. `tokenizers` then logs per-character
/// alignment events for every prompt, so synthetic-dataset construction over the
/// ~5 MB corpus emitted tens of millions of lines (a CI log reached 4.16 GB); the
/// others dump per-handshake-field or per-frame transport detail. These match
/// what the `-v`/`--log-level` scoping already pins at [`DEP_LEVEL`], so the two
/// entry points agree. EnvFilter target matching is by prefix, hence `hyper`
/// also covers `hyper_util`. `aws_` is separate: it is a credential-safety floor.
///
/// Only a bare level gets this cap. A directive that names targets is taken
/// literally ("explicit wins"): `trace,tokenizers=trace` keeps tokenizer traces,
/// and `trace,aiperf=debug` gets no implicit caps because the operator wrote the
/// whole filter and we cannot tell an omitted target from an intended one.
const NOISY_DEPENDENCY_TARGETS: [&str; 5] = ["tokenizers", "rustls", "h2", "hyper", "reqwest"];

/// A bare `level` directive plus the AWS safety floor and the noisy-dependency cap.
fn bare_level_directive(level: &str) -> String {
    let mut directive = format!("{level},aws_={DEP_LEVEL}");
    for target in NOISY_DEPENDENCY_TARGETS {
        directive.push(',');
        directive.push_str(target);
        directive.push('=');
        directive.push_str(DEP_LEVEL);
    }
    directive
}

/// Targets the verbose flags raise, leaving dependencies at [`DEP_LEVEL`].
///
/// A bare `trace`/`debug` directive is global, and some dependencies are
/// pathologically verbose at those levels: `rustls` dumps every handshake message
/// field-by-field and `tokenizers` logs per-character alignment for every prompt it
/// encodes. The native child may emit that output while the parent drains its
/// bounded stderr transcript, so verbose dependency logs can otherwise consume
/// the retained diagnostic budget without helping an operator diagnose AIPerf.
/// Operators who do want dependency traces set a scoped `AIPERF_LOG` that names
/// the target, such as `trace,tokenizers=trace`; a bare level keeps the
/// noisiest dependencies capped.
const VERBOSE_TARGETS: [&str; 3] = ["aiperf", "aiperf_engine", "aiperf_e2e_tests"];

/// The level dependencies keep when a verbose flag raises AIPerf's own targets.
const DEP_LEVEL: &str = "warn";

/// A directive setting dependencies to [`DEP_LEVEL`] and AIPerf targets to `level`.
fn scoped_directive(level: &str) -> String {
    let mut directive = String::from(DEP_LEVEL);
    for target in VERBOSE_TARGETS {
        directive.push(',');
        directive.push_str(target);
        directive.push('=');
        directive.push_str(level);
    }
    directive
}

fn level_directive_from_argv(argv: &[String]) -> String {
    if argv
        .iter()
        .any(|arg| arg == "--extra-verbose" || arg == "-vv" || arg == "--vv")
    {
        return scoped_directive("trace");
    }
    if argv.iter().any(|arg| arg == "--verbose" || arg == "-v") {
        return scoped_directive("debug");
    }
    if let Some(level) = option_value(argv, "--log-level") {
        let level = map_log_level(&level);
        // `--log-level trace|debug` is the same request as the verbose flags and
        // carries the same dependency-flood risk; scope it identically.
        return match level {
            "trace" | "debug" => scoped_directive(level),
            _ => level.to_owned(),
        };
    }
    DEFAULT_LEVEL.to_owned()
}

fn option_value(argv: &[String], flag: &str) -> Option<String> {
    let mut iter = argv.iter();
    while let Some(arg) = iter.next() {
        if arg == flag {
            return iter.next().cloned();
        }
        if let Some(value) = arg
            .strip_prefix(flag)
            .and_then(|rest| rest.strip_prefix('='))
        {
            return Some(value.to_owned());
        }
    }
    None
}

/// Best-effort mapping for the pre-parse argv scan in
/// [`level_directive_from_argv`], which runs before clap so the subscriber can
/// be installed first. Unknown values fall back to INFO here; clap then
/// rejects them against [`LogLevel`] with a usage error (exit 2) listing the
/// valid values before any command dispatches, so the fallback is never the
/// level a command runs at. The scan and the typed flag share one mapping:
/// the enum's own parser (case-insensitive, oracle level names only).
fn map_log_level(level: &str) -> &'static str {
    level
        .trim()
        .parse::<LogLevel>()
        .map(LogLevel::directive)
        .unwrap_or(DEFAULT_LEVEL)
}

/// Writer factory that discards events until the log file is bound.
struct LogFileMakeWriter;

impl<'a> MakeWriter<'a> for LogFileMakeWriter {
    type Writer = LogFileWriter;

    fn make_writer(&'a self) -> Self::Writer {
        LogFileWriter
    }
}

struct LogFileWriter;

impl Write for LogFileWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if let Ok(mut sink) = log_sink().lock() {
            if let Some(file) = sink.file.as_mut() {
                let _ = file.write_all(buf);
            } else if let Some(pending) = sink.pending.as_mut() {
                if !pending.is_truncated && pending.buffered.len() + buf.len() <= PENDING_LOG_CAP {
                    pending.buffered.extend_from_slice(buf);
                } else {
                    pending.is_truncated = true;
                }
            }
        }
        // The optional file sink must not fail the tracing subscriber.
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if let Ok(mut sink) = log_sink().lock()
            && let Some(file) = sink.file.as_mut()
        {
            let _ = file.flush();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEVELS: [LogLevel; 8] = [
        LogLevel::Trace,
        LogLevel::Debug,
        LogLevel::Info,
        LogLevel::Notice,
        LogLevel::Warning,
        LogLevel::Success,
        LogLevel::Error,
        LogLevel::Critical,
    ];

    #[test]
    fn bare_trace_caps_noisy_dependencies_and_aws() {
        let (_, filter, directive) = ThresholdPolicy::resolve("trace");
        assert_eq!(directive, "trace");
        let text = filter.to_string();
        for target in ["aws_", "tokenizers", "rustls", "h2", "hyper", "reqwest"] {
            assert!(text.contains(&format!("{target}=warn")), "{target}: {text}");
        }
        assert_eq!(
            bare_level_directive("debug"),
            "debug,aws_=warn,tokenizers=warn,rustls=warn,h2=warn,hyper=warn,reqwest=warn"
        );
    }

    #[test]
    fn explicit_target_directive_keeps_named_dependency_traces() {
        let (_, filter, directive) = ThresholdPolicy::resolve("trace,tokenizers=trace");
        assert_eq!(directive, "trace,tokenizers=trace");
        let text = filter.to_string();
        assert!(text.contains("tokenizers=trace"), "{text}");
        assert!(!text.contains("warn"), "no implicit floor: {text}");
    }

    #[test]
    fn numeric_threshold_matrix_matches_oracle_for_child_and_native_records() {
        for threshold in LEVELS {
            let (policy, _, directive) = ThresholdPolicy::resolve(threshold.directive());
            assert_eq!(directive, threshold.directive());
            for level in LEVELS {
                let expected = level.number() >= threshold.number();
                assert_eq!(policy.allows(level), expected, "{threshold:?}/{level:?}");
                assert_eq!(policy.allows_name(level.name()), expected);
            }
        }
        for directive in ["warn,aiperf=trace", "info,aiperf_runtime=debug"] {
            let (policy, _, resolved) = ThresholdPolicy::resolve(directive);
            assert_eq!(resolved, directive);
            assert_eq!(
                policy.minimum.load(Ordering::Relaxed),
                0,
                "EnvFilter owns scoped directives"
            );
        }
        let (policy, _, resolved) = ThresholdPolicy::resolve("aiperf=not-a-level");
        assert_eq!(resolved, "info");
        assert!(!policy.allows(LogLevel::Debug));
        assert!(policy.allows(LogLevel::Info));
    }

    #[test]
    fn env_filter_hint_fixture() {
        let Ok(artifact) = std::env::var("TEST_LOG_FILTER_ARTIFACT") else {
            return;
        };
        let child = std::env::var("TEST_LOG_FILTER_CHILD").is_ok();
        init(&[if child { "--execute-v2" } else { "profile" }.to_owned()]);
        let expected = std::env::var("TEST_LOG_FILTER_HINT")
            .unwrap()
            .parse::<tracing::level_filters::LevelFilter>()
            .unwrap();
        assert_eq!(tracing::level_filters::LevelFilter::current(), expected);
        assert_eq!(
            current_directive(),
            std::env::var(LOG_ENV).unwrap_or_else(|_| DEFAULT_LEVEL.to_owned())
        );
        set_log_file(Path::new(&artifact));
        bootstrap::open();
        tracing::info!("filter-record-INFO");
        tracing::info!(target: "aws_config::profile::credentials", "filter-record-AWS-CONFIG-INFO");
        tracing::info!(target: "aws_credential_types::credentials_impl", "filter-record-AWS-CREDENTIALS-INFO");
        tracing::warn!(target: "aws_config::profile::credentials", "filter-record-AWS-CONFIG-WARNING");
        tracing::warn!(target: "aws_credential_types::credentials_impl", "filter-record-AWS-CREDENTIALS-WARNING");
        tracing::debug!(target: "logging_dependency_probe", "filter-record-DEBUG-OUTSIDE");
        tracing::trace!(target: "logging_dependency_probe", "filter-record-TRACE-OUTSIDE");
        {
            let span = tracing::trace_span!("logging_filter_scope", selected = true);
            let _entered = span.enter();
            tracing::debug!(target: "logging_dependency_probe", "filter-record-DEBUG-INSIDE");
            tracing::trace!(target: "logging_dependency_probe", "filter-record-TRACE-INSIDE");
        }
        {
            let span = tracing::trace_span!("logging_filter_scope", selected = false);
            let _entered = span.enter();
            tracing::debug!(target: "logging_dependency_probe", "filter-record-DEBUG-NONMATCH");
        }
        tracing::trace!(target: "tokenizers::tokenizer", "dep-record-TOKENIZERS-TRACE");
        tracing::debug!(target: "tokenizers::tokenizer", "dep-record-TOKENIZERS-DEBUG");
        tracing::warn!(target: "tokenizers::tokenizer", "dep-record-TOKENIZERS-WARN");
        tracing::trace!(target: "hyper_util::client::legacy::pool", "dep-record-HYPER-UTIL-TRACE");
        tracing::debug!(target: "hyper_util::client::legacy::pool", "dep-record-HYPER-UTIL-DEBUG");
        tracing::trace!(target: "aiperf::probe", "dep-record-AIPERF-TRACE");
        tracing::debug!(target: "aiperf::probe", "dep-record-AIPERF-DEBUG");
        tracing::info!(target: aiperf_core::config::logging::FILE_ONLY_TARGET, "filter-record-FILE-ONLY");
        crate::sweep::table::emit_sink_filter_probe();
    }

    #[test]
    fn global_filter_hint_preserves_targets_span_values_and_sink_filters() {
        for (directive, hint, outside_debug, inside_debug, inside_trace, credential_info) in [
            // No override: exercise the argv default with inherited AIPERF_LOG removed.
            (None, "info", false, false, false, false),
            (Some("info"), "info", false, false, false, false),
            (
                Some("info,logging_dependency_probe=debug"),
                "debug",
                true,
                true,
                false,
                true,
            ),
            (
                Some("info,[logging_filter_scope{selected=true}]=trace"),
                "trace",
                false,
                true,
                true,
                true,
            ),
            (
                Some("info,[logging_filter_scope{selected=true}]=debug"),
                "trace",
                false,
                true,
                false,
                true,
            ),
            (
                Some("info,aws_config=warn,aws_credential_types=warn"),
                "info",
                false,
                false,
                false,
                false,
            ),
        ] {
            let directory = tempfile::tempdir().unwrap();
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command
                .args([
                    "--exact",
                    "logging::tests::env_filter_hint_fixture",
                    "--nocapture",
                ])
                .env("TEST_LOG_FILTER_ARTIFACT", directory.path())
                .env("TEST_LOG_FILTER_HINT", hint)
                .env_remove(LOG_ENV)
                .env_remove(LOG_TRANSPORT_ENV)
                .env("NO_COLOR", "1")
                .env("CLICOLOR_FORCE", "0")
                .env("PYTHONIOENCODING", "utf-8");
            if let Some(directive) = directive {
                command.env(LOG_ENV, directive);
            }
            let output = command.output().unwrap();
            assert!(output.status.success(), "fixture {directive:?}: {output:?}");
            let stdout = String::from_utf8(output.stdout).unwrap();
            let stderr = String::from_utf8(output.stderr).unwrap();
            let file = std::fs::read_to_string(directory.path().join("logs/aiperf.log")).unwrap();
            for (sink, text) in [
                ("console", &stdout),
                ("bootstrap", &stderr),
                ("file", &file),
            ] {
                for (label, expected) in [
                    ("filter-record-INFO", true),
                    ("filter-record-AWS-CONFIG-INFO", credential_info),
                    ("filter-record-AWS-CREDENTIALS-INFO", credential_info),
                    ("filter-record-AWS-CONFIG-WARNING", true),
                    ("filter-record-AWS-CREDENTIALS-WARNING", true),
                    ("filter-record-DEBUG-OUTSIDE", outside_debug),
                    ("filter-record-TRACE-OUTSIDE", false),
                    ("filter-record-DEBUG-INSIDE", inside_debug),
                    ("filter-record-TRACE-INSIDE", inside_trace),
                    ("filter-record-DEBUG-NONMATCH", outside_debug),
                    ("filter-record-FILE-ONLY", sink == "file"),
                    ("filter-record-SWEEP-INFO", sink != "file"),
                    ("filter-record-SWEEP-WARNING", true),
                ] {
                    assert_eq!(
                        text.contains(label),
                        expected,
                        "{directive:?}/{sink}/{label}: {text}"
                    );
                }
            }
        }
    }

    /// A bare `trace`/`debug` caps the noisy dependency targets at WARN in every
    /// sink (console, bootstrap, retained log, execution child); naming a target
    /// opts it back in, and AIPerf's own targets plus dependency WARN are the
    /// positive controls. Run in subprocesses on the real global subscriber.
    #[test]
    fn bare_level_dependency_caps_reach_console_bootstrap_file_and_execution_child() {
        // (directive, hint, tokenizers trace+debug, hyper_util trace+debug,
        //  aiperf trace, aiperf debug)
        for (directive, hint, tokenizers, hyper_util, aiperf_trace, aiperf_debug) in [
            ("trace", "trace", false, false, true, true),
            ("debug", "debug", false, false, false, true),
            // Explicit opt-in restores only the named target; the directive is
            // otherwise literal, so unnamed dependencies get no implicit floor.
            ("trace,tokenizers=trace", "trace", true, true, true, true),
            (
                "trace,tokenizers=warn,hyper=trace",
                "trace",
                false,
                true,
                true,
                true,
            ),
        ] {
            for child in [false, true] {
                let directory = tempfile::tempdir().unwrap();
                let mut command = std::process::Command::new(std::env::current_exe().unwrap());
                command
                    .args([
                        "--exact",
                        "logging::tests::env_filter_hint_fixture",
                        "--nocapture",
                    ])
                    .env("TEST_LOG_FILTER_ARTIFACT", directory.path())
                    .env("TEST_LOG_FILTER_HINT", hint)
                    .env(LOG_ENV, directive)
                    .env_remove(LOG_TRANSPORT_ENV)
                    .env_remove("TEST_LOG_FILTER_CHILD")
                    .env("NO_COLOR", "1")
                    .env("CLICOLOR_FORCE", "0")
                    .env("PYTHONIOENCODING", "utf-8");
                if child {
                    command
                        .env("TEST_LOG_FILTER_CHILD", "1")
                        .env(LOG_TRANSPORT_ENV, LOG_TRANSPORT_ORACLE);
                }
                let output = command.output().unwrap();
                assert!(output.status.success(), "{directive}/{child}: {output:?}");
                let stdout = String::from_utf8(output.stdout).unwrap();
                let stderr = String::from_utf8(output.stderr).unwrap();
                let file =
                    std::fs::read_to_string(directory.path().join("logs/aiperf.log")).unwrap();
                let mut sinks = vec![("console", if child { &stderr } else { &stdout })];
                sinks.push(("file", &file));
                if !child {
                    sinks.push(("bootstrap", &stderr));
                }
                for (sink, text) in sinks {
                    for (label, expected) in [
                        ("dep-record-TOKENIZERS-TRACE", tokenizers),
                        ("dep-record-TOKENIZERS-DEBUG", tokenizers),
                        ("dep-record-TOKENIZERS-WARN", true),
                        ("dep-record-HYPER-UTIL-TRACE", hyper_util),
                        ("dep-record-HYPER-UTIL-DEBUG", hyper_util),
                        ("dep-record-AIPERF-TRACE", aiperf_trace),
                        ("dep-record-AIPERF-DEBUG", aiperf_debug),
                    ] {
                        assert_eq!(
                            text.contains(label),
                            expected,
                            "{directive}/child={child}/{sink}/{label}: {text}"
                        );
                    }
                }
            }
        }
    }

    /// Separate processes exercise the real global subscriber and all sinks,
    /// without sharing OnceLocks or bootstrap windows between matrix cases.
    #[test]
    fn threshold_sink_fixture() {
        let Ok(artifact) = std::env::var("TEST_LOG_THRESHOLD_ARTIFACT") else {
            return;
        };
        let threshold = std::env::var("TEST_LOG_THRESHOLD").unwrap();
        let child = std::env::var("TEST_LOG_THRESHOLD_CHILD").is_ok();
        let mut argv = vec![if child { "--execute-v2" } else { "profile" }.to_owned()];
        if std::env::var("TEST_LOG_THRESHOLD_EQUALS").is_ok() {
            argv.push(format!("--log-level={threshold}"));
        } else {
            argv.extend(["--log-level".to_owned(), threshold]);
        }
        init(&argv);
        let (_, filter, _) = ThresholdPolicy::resolve(&current_directive());
        assert_eq!(
            Some(tracing::level_filters::LevelFilter::current()),
            with_mandatory_hint(filter.max_level_hint()),
            "numeric thresholds retain their coarse callsite bound, raised only to the \
             mandatory WARN"
        );
        set_log_file(Path::new(&artifact));
        bootstrap::open();
        tracing::trace!("threshold-record-TRACE");
        tracing::debug!("threshold-record-DEBUG");
        tracing::info!("threshold-record-INFO");
        tracing::info!(notice = true, "threshold-record-NOTICE");
        tracing::warn!("threshold-record-WARNING");
        tracing::warn!(success = true, "threshold-record-SUCCESS");
        tracing::error!("threshold-record-ERROR");
        tracing::error!(critical = true, "threshold-record-CRITICAL");
        tracing::warn!(target: MANDATORY_TARGET, "mandatory-record-WARNING");
        assert_eq!(
            current_directive(),
            ThresholdPolicy::resolve(&std::env::var(LOG_ENV).unwrap_or_else(|_| {
                map_log_level(&std::env::var("TEST_LOG_THRESHOLD").unwrap()).to_owned()
            }))
            .2
        );
    }

    #[test]
    fn authored_threshold_matrix_reaches_console_bootstrap_file_and_execution_child() {
        for threshold in LEVELS {
            // TRACE/DEBUG are intentionally scoped only by argv; override via
            // AIPERF_LOG for the matrix so all eight have a scalar threshold.
            for (child, equals, override_env) in [
                (false, false, false),
                (false, true, true),
                (true, false, true),
                (true, true, false),
            ] {
                let directory = tempfile::tempdir().unwrap();
                let mut command = std::process::Command::new(std::env::current_exe().unwrap());
                command
                    .args([
                        "--exact",
                        "logging::tests::threshold_sink_fixture",
                        "--nocapture",
                    ])
                    .env("TEST_LOG_THRESHOLD_ARTIFACT", directory.path())
                    .env("TEST_LOG_THRESHOLD", threshold.value_name())
                    .env("NO_COLOR", "1")
                    .env("CLICOLOR_FORCE", "0")
                    .env("PYTHONIOENCODING", "utf-8")
                    .env(LOG_TRANSPORT_ENV, LOG_TRANSPORT_ORACLE)
                    .env_remove(LOG_ENV)
                    .env_remove("TEST_LOG_THRESHOLD_CHILD")
                    .env_remove("TEST_LOG_THRESHOLD_EQUALS");
                if child {
                    command.env("TEST_LOG_THRESHOLD_CHILD", "1");
                }
                if equals {
                    command.env("TEST_LOG_THRESHOLD_EQUALS", "1");
                }
                if override_env || matches!(threshold, LogLevel::Trace | LogLevel::Debug) {
                    command
                        .env("TEST_LOG_THRESHOLD", "critical")
                        .env(LOG_ENV, threshold.directive());
                }
                let output = command.output().unwrap();
                assert!(output.status.success(), "fixture {threshold:?}: {output:?}");
                let stdout = String::from_utf8(output.stdout).unwrap();
                let stderr = String::from_utf8(output.stderr).unwrap();
                let file =
                    std::fs::read_to_string(directory.path().join("logs/aiperf.log")).unwrap();
                for level in LEVELS {
                    let label = format!("threshold-record-{}", level.name());
                    let expected = level.number() >= threshold.number();
                    for (sink, text) in [
                        ("console", if child { &stderr } else { &stdout }),
                        ("file", &file),
                    ] {
                        assert_eq!(
                            text.contains(&label),
                            expected,
                            "{sink}/{threshold:?}/{level:?}: {text}"
                        );
                    }
                    if !child {
                        assert_eq!(
                            stderr.contains(&label),
                            expected,
                            "bootstrap/{threshold:?}/{level:?}: {stderr}"
                        );
                    }
                    if expected {
                        assert!(
                            file.contains(&format!(" - {} - {label}", level.name())),
                            "{file}"
                        );
                    }
                }
                // The mandatory target ignores every threshold, and stays out
                // of the parent's pre-handoff stderr echo.
                let mandatory = "mandatory-record-WARNING";
                for (sink, text) in [
                    ("console", if child { &stderr } else { &stdout }),
                    ("file", &file),
                ] {
                    assert_eq!(
                        text.matches(mandatory).count(),
                        1,
                        "{sink}/{threshold:?}: {text}"
                    );
                }
                if !child {
                    assert!(
                        !stderr.contains(mandatory),
                        "bootstrap/{threshold:?}: {stderr}"
                    );
                }
            }
        }
    }

    /// Records what reaches a sink behind the global filter.
    struct Recorded(std::sync::Arc<Mutex<Vec<String>>>);

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Recorded {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            self.0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(event.metadata().target().to_owned());
        }
    }

    /// No authored filter hides a mandatory WARN, including a field-qualified
    /// directive that outranks every plain target directive; every other
    /// target still obeys the authored filter, and a mandatory record below
    /// WARN gets no exemption.
    #[test]
    fn mandatory_target_survives_every_authored_filter() {
        for directive in [
            "off",
            "error",
            "critical",
            "aiperf=off",
            "aiperf::mandatory_notice=off",
            "aiperf::mandatory_notice[message]=off",
            "error,aiperf::mandatory_notice[message]=off",
        ] {
            let (_, filter, _) = ThresholdPolicy::resolve(directive);
            let recorded = std::sync::Arc::new(Mutex::new(Vec::new()));
            let subscriber = tracing_subscriber::registry()
                .with(Recorded(recorded.clone()))
                .with(MandatoryFilter { inner: filter });
            tracing::subscriber::with_default(subscriber, || {
                tracing::warn!(target: MANDATORY_TARGET, "mandatory");
                tracing::info!(target: MANDATORY_TARGET, "mandatory below warn");
                tracing::warn!(target: "aiperf::other", "other");
            });
            assert_eq!(*recorded.lock().unwrap(), [MANDATORY_TARGET], "{directive}");
        }
    }

    /// The pending/active sinks are process-global; tests that bind them in
    /// process take this lock.
    #[cfg(feature = "eval")]
    static SINK_TESTS: Mutex<()> = Mutex::new(());

    #[cfg(feature = "eval")]
    fn reset_sink() {
        let mut sink = log_sink().lock().unwrap();
        sink.file = None;
        sink.pending = None;
        sink.bound_root = None;
    }

    #[cfg(feature = "eval")]
    #[test]
    fn pending_log_binds_on_the_created_hook_and_never_creates_the_directory() {
        let _serial = SINK_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let parent = tempfile::tempdir().unwrap();
        let run_dir = parent.path().join("eval-run");
        set_log_file_when_run_dir_created();
        let mut writer = LogFileWriter;
        writer.write_all(b"before\n").unwrap();
        assert!(
            !run_dir.exists(),
            "the sink must not create the run directory"
        );
        fs::create_dir(&run_dir).unwrap();
        // Polling would bind here; only the engine's hook may.
        writer.write_all(b"unbound\n").unwrap();
        assert!(!run_dir.join(LOG_DIR).exists());
        bind_created_run_dir(&run_dir);
        writer.write_all(b"after\n").unwrap();
        let log = fs::read_to_string(run_dir.join(LOG_DIR).join(LOG_FILE_NAME)).unwrap();
        assert_eq!(log, "before\nunbound\nafter\n");
        reset_sink();
    }

    #[cfg(all(unix, feature = "eval"))]
    #[test]
    fn private_run_log_is_owner_only_and_refuses_symlinks() {
        use std::os::unix::fs::{PermissionsExt as _, symlink};
        let _serial = SINK_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let parent = tempfile::tempdir().unwrap();

        // A fresh run directory yields a 0700 logs/ and a 0600 file.
        let run_dir = parent.path().join("fresh");
        set_log_file_when_run_dir_created();
        LogFileWriter.write_all(b"early\n").unwrap();
        fs::create_dir(&run_dir).unwrap();
        bind_created_run_dir(&run_dir);
        let logs = run_dir.join(LOG_DIR);
        let file = logs.join(LOG_FILE_NAME);
        assert_eq!(fs::read_to_string(&file).unwrap(), "early\n");
        assert_eq!(
            fs::metadata(&logs).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(&file).unwrap().permissions().mode() & 0o777,
            0o600
        );
        reset_sink();

        // Rebinding a pre-existing log tightens a permissive old mode instead
        // of leaving child diagnostics world-readable.
        let existing = parent.path().join("existing");
        let existing_logs = existing.join(LOG_DIR);
        fs::create_dir_all(&existing_logs).unwrap();
        let existing_file = existing_logs.join(LOG_FILE_NAME);
        fs::write(&existing_file, b"prior\n").unwrap();
        fs::set_permissions(&existing_file, fs::Permissions::from_mode(0o644)).unwrap();
        let rebound = open_log_file(&existing, LogAccess::Private).unwrap();
        assert_eq!(
            rebound.0.metadata().unwrap().permissions().mode() & 0o777,
            0o600
        );
        drop(rebound);

        // A symlinked logs/ or aiperf.log is refused, not followed.
        let target = parent.path().join("elsewhere");
        fs::create_dir(&target).unwrap();
        let linked = parent.path().join("linked");
        fs::create_dir(&linked).unwrap();
        symlink(&target, linked.join(LOG_DIR)).unwrap();
        assert!(open_log_file(&linked, LogAccess::Private).is_err());
        let linked_file = parent.path().join("linked_file");
        fs::create_dir_all(linked_file.join(LOG_DIR)).unwrap();
        symlink(
            target.join("victim"),
            linked_file.join(LOG_DIR).join(LOG_FILE_NAME),
        )
        .unwrap();
        assert!(open_log_file(&linked_file, LogAccess::Private).is_err());
        assert!(!target.join("victim").exists());
    }

    /// Resume/regrade accept an operator-chosen run-directory alias. The
    /// private log resolves that alias once and writes into the target.
    #[cfg(all(unix, feature = "eval"))]
    #[test]
    fn private_run_log_follows_a_run_directory_alias() {
        use std::os::unix::fs::symlink;
        let _serial = SINK_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let parent = tempfile::tempdir().unwrap();
        let run_dir = parent.path().join("run");
        fs::create_dir(&run_dir).unwrap();
        let alias = parent.path().join("alias");
        symlink(&run_dir, &alias).unwrap();

        set_log_file_when_run_dir_created();
        LogFileWriter.write_all(b"alias-run\n").unwrap();
        bind_created_run_dir(&alias);
        assert_eq!(
            fs::read_to_string(run_dir.join(LOG_DIR).join(LOG_FILE_NAME)).unwrap(),
            "alias-run\n"
        );
        reset_sink();
    }

    /// A failed rebind must not leave the previous run's sink attached: the
    /// next leaf's diagnostics would otherwise be appended to the earlier
    /// leaf's log.
    #[cfg(feature = "eval")]
    #[test]
    fn failed_rebind_to_a_non_directory_detaches_the_previous_run_log() {
        let _serial = SINK_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let parent = tempfile::tempdir().unwrap();
        let first = parent.path().join("first");
        set_log_file(&first);
        LogFileWriter.write_all(b"first-run\n").unwrap();

        // A regular file cannot become the second artifact root.
        let second = parent.path().join("second");
        fs::write(&second, b"not a directory").unwrap();
        set_log_file(&second);

        assert!(
            log_sink().lock().unwrap().file.is_none(),
            "a failed bind must detach the previous sink"
        );
        LogFileWriter.write_all(b"second-run\n").unwrap();
        let first_log = fs::read_to_string(first.join(LOG_DIR).join(LOG_FILE_NAME)).unwrap();
        assert_eq!(first_log, "first-run\n");
        reset_sink();
    }

    /// A failed re-open of the root already bound is the same run, not a new
    /// leaf: it must keep the working handle rather than silently discarding
    /// every later record. A failed bind to a *different* root still detaches.
    #[cfg(all(unix, feature = "eval"))]
    #[test]
    fn failed_rebind_of_the_bound_root_keeps_the_working_sink() {
        let _serial = SINK_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let parent = tempfile::tempdir().unwrap();
        let bound = parent.path().join("bound");
        set_log_file(&bound);
        LogFileWriter.write_all(b"before\n").unwrap();

        // Make the bound root's `logs` entry unopenable while the root itself
        // still resolves to the canonical path the sink recorded.
        fs::remove_file(bound.join(LOG_DIR).join(LOG_FILE_NAME)).unwrap();
        fs::remove_dir(bound.join(LOG_DIR)).unwrap();
        fs::write(bound.join(LOG_DIR), b"not a directory").unwrap();
        set_log_file(&bound);

        assert!(
            log_sink().lock().unwrap().file.is_some(),
            "a failed re-open of the bound root must keep the working sink"
        );
        LogFileWriter.write_all(b"after\n").unwrap();

        let other = parent.path().join("other");
        fs::write(&other, b"not a directory").unwrap();
        set_log_file(&other);
        assert!(
            log_sink().lock().unwrap().file.is_none(),
            "a failed bind to a different root must detach the previous sink"
        );
        reset_sink();
    }

    /// The same detach through the pinned no-follow walk: a pre-planted
    /// `logs` symlink inside the second root is refused, and the second run's
    /// diagnostics stay out of the first run's log.
    #[cfg(all(unix, feature = "eval"))]
    #[test]
    fn failed_rebind_to_a_symlinked_logs_directory_detaches_the_previous_run_log() {
        use std::os::unix::fs::symlink;
        let _serial = SINK_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let parent = tempfile::tempdir().unwrap();
        let first = parent.path().join("first");
        set_log_file(&first);
        LogFileWriter.write_all(b"first-run\n").unwrap();

        let second = parent.path().join("second");
        fs::create_dir(&second).unwrap();
        let elsewhere = parent.path().join("elsewhere");
        fs::create_dir(&elsewhere).unwrap();
        symlink(&elsewhere, second.join(LOG_DIR)).unwrap();
        set_log_file(&second);

        assert!(
            log_sink().lock().unwrap().file.is_none(),
            "a failed bind must detach the previous sink"
        );
        LogFileWriter.write_all(b"second-run\n").unwrap();
        let first_log = fs::read_to_string(first.join(LOG_DIR).join(LOG_FILE_NAME)).unwrap();
        assert_eq!(first_log, "first-run\n");
        assert!(
            !elsewhere.join(LOG_FILE_NAME).exists(),
            "the pre-planted link must not receive the run log"
        );
        reset_sink();
    }

    /// An operator-authored symlinked artifact root is a legitimate alias: the
    /// log lands in the canonical target, while a pre-planted link inside the
    /// root is still refused.
    #[cfg(all(unix, feature = "eval"))]
    #[test]
    fn symlinked_artifact_root_is_followed_but_inner_symlinks_are_refused() {
        use std::os::unix::fs::symlink;
        let _serial = SINK_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let parent = tempfile::tempdir().unwrap();
        let target = parent.path().join("target");
        fs::create_dir(&target).unwrap();
        let alias = parent.path().join("alias");
        symlink(&target, &alias).unwrap();

        set_log_file(&alias);
        LogFileWriter.write_all(b"through-alias\n").unwrap();
        assert_eq!(
            fs::read_to_string(target.join(LOG_DIR).join(LOG_FILE_NAME)).unwrap(),
            "through-alias\n"
        );

        // The canonical root is pinned, so `logs` inside it remains no-follow.
        let other = parent.path().join("other");
        fs::create_dir_all(other.join(LOG_DIR)).unwrap();
        symlink(
            target.join(LOG_DIR).join(LOG_FILE_NAME),
            other.join(LOG_DIR).join(LOG_FILE_NAME),
        )
        .unwrap();
        assert!(open_log_file(&other, LogAccess::Shared).is_err());
        reset_sink();
    }

    #[test]
    fn console_pipe_fixture() {
        let Ok(artifact) = std::env::var("TEST_CONSOLE_PIPE_ARTIFACT") else {
            return;
        };
        let argv = if std::env::var("TEST_CONSOLE_PIPE_CHILD").is_ok() {
            vec!["--execute-v2".to_owned()]
        } else {
            vec!["profile".to_owned()]
        };
        init(&argv);
        set_log_file(Path::new(&artifact));
        if std::env::var("TEST_CONSOLE_PIPE_STRESS").is_ok() {
            std::thread::scope(|scope| {
                for _ in 0..8 {
                    scope.spawn(|| {
                        for _ in 0..2_000 {
                            tracing::info!("café ━ tail");
                        }
                    });
                }
            });
        } else {
            tracing::info!("café ━ tail");
        }
    }

    /// A console line's text from its message on: exactly `message`, then the
    /// oracle's ` (file:line)` callsite suffix.
    fn assert_message(text: &[u8], message: &[u8]) {
        assert!(
            text.starts_with(message),
            "{:?}",
            String::from_utf8_lossy(text)
        );
        assert!(
            text[message.len()..].starts_with(b" (logging.rs:") && text.ends_with(b")"),
            "{:?}",
            String::from_utf8_lossy(text)
        );
    }

    #[test]
    fn concurrent_legacy_console_events_never_interleave() {
        let directory = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "logging::tests::console_pipe_fixture",
                "--nocapture",
            ])
            .env("TEST_CONSOLE_PIPE_ARTIFACT", directory.path())
            .env("TEST_CONSOLE_PIPE_STRESS", "1")
            .env_remove("TEST_CONSOLE_PIPE_CHILD")
            .env("PYTHONIOENCODING", "cp1252:strict")
            .env("NO_COLOR", "1")
            .env("CLICOLOR_FORCE", "0")
            .env(LOG_ENV, "info")
            .output()
            .unwrap();
        assert!(output.status.success(), "stress fixture failed: {output:?}");
        // `aiperf profile` logs on stdout, like the oracle's console handler.
        let lines: Vec<_> = output
            .stdout
            .split(|byte| *byte == b'\n')
            .filter(|line| line.windows(3).any(|part| part == b"caf")) // codespell:ignore caf
            .filter(|line| !line.is_empty())
            .collect();
        assert_eq!(lines.len(), 16_000);
        // The timestamp/severity prefix is dynamic; each normalized suffix
        // must be exactly one complete message, never another event's prefix.
        for line in lines {
            let start = line.windows(3).position(|part| part == b"caf").unwrap(); // codespell:ignore caf
            assert_message(&line[start..], b"caf\xe9 ? tail"); // codespell:ignore caf
        }
    }

    #[test]
    fn console_encoding_policy_reaches_pipe_and_preserves_utf8_file() {
        for (label, child, expected) in [
            ("cp1252", false, &b"caf\xe9 ? tail"[..]), // codespell:ignore caf
            ("unknown-codec", false, &b"caf? ? tail"[..]), // codespell:ignore caf
            ("UTF_8", false, "café ━ tail".as_bytes()),
            ("cp1252", true, "café ━ tail".as_bytes()),
        ] {
            let directory = tempfile::tempdir().unwrap();
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command
                .args([
                    "--exact",
                    "logging::tests::console_pipe_fixture",
                    "--nocapture",
                ])
                .env("TEST_CONSOLE_PIPE_ARTIFACT", directory.path())
                .env("PYTHONIOENCODING", format!("{label}:strict"))
                .env("LC_ALL", "C")
                .env("PYTHONUTF8", "0")
                .env("NO_COLOR", "1")
                .env("CLICOLOR_FORCE", "0")
                .env(LOG_ENV, "info")
                .env_remove("TEST_CONSOLE_PIPE_CHILD")
                .env_remove("TEST_CONSOLE_PIPE_STRESS");
            if child {
                command.env("TEST_CONSOLE_PIPE_CHILD", "1");
            }
            let output = command.output().unwrap();
            assert!(output.status.success(), "fixture failed: {:?}", output);
            // Normalize timestamp/level by checking only the message suffix.
            // The parent logs on stdout; the execution child on its stderr
            // transport.
            let stream = if child {
                &output.stderr
            } else {
                &output.stdout
            };
            let line = stream
                .split(|byte| *byte == b'\n')
                .find(|line| line.windows(3).any(|part| part == b"caf")) // codespell:ignore caf
                .unwrap();
            let start = line.windows(3).position(|part| part == b"caf").unwrap(); // codespell:ignore caf
            assert_message(&line[start..], expected);
            let log = std::fs::read(directory.path().join("logs/aiperf.log")).unwrap();
            assert!(
                log.windows("café ━ tail".len())
                    .any(|part| part == "café ━ tail".as_bytes())
            );
            assert!(std::str::from_utf8(&log).is_ok());
        }
    }

    #[test]
    fn extra_verbose_outranks_verbose_and_log_level() {
        let argv = vec![
            "profile".to_owned(),
            "--verbose".to_owned(),
            "--extra-verbose".to_owned(),
            "--log-level".to_owned(),
            "error".to_owned(),
        ];
        assert_eq!(level_directive_from_argv(&argv), scoped_directive("trace"));
    }

    #[test]
    fn verbose_outranks_log_level() {
        let argv = vec![
            "profile".to_owned(),
            "--log-level".to_owned(),
            "error".to_owned(),
            "-v".to_owned(),
        ];
        assert_eq!(level_directive_from_argv(&argv), scoped_directive("debug"));
    }

    #[test]
    fn log_level_named_and_equals_forms() {
        let spaced = vec![
            "profile".to_owned(),
            "--log-level".to_owned(),
            "warning".to_owned(),
        ];
        assert_eq!(level_directive_from_argv(&spaced), "warn");
        let equals = vec!["profile".to_owned(), "--log-level=debug".to_owned()];
        assert_eq!(
            level_directive_from_argv(&equals),
            scoped_directive("debug")
        );
    }

    /// The verbose flags must not raise dependency crates.
    ///
    /// `rustls` and `tokenizers` at TRACE emit millions of lines for a handful of
    /// requests, and the parent duplicates every forwarded child line, which is enough
    /// to stall a run past any timeout. Asserting the shape of the directive is the
    /// cheap proxy for that behavior.
    #[test]
    fn verbose_flags_leave_dependencies_at_warn() {
        let directive = scoped_directive("trace");
        assert!(
            directive.starts_with("warn,"),
            "dependencies must stay at warn: {directive}"
        );
        // Every listed target is raised; none of them may name a retired crate.
        for target in VERBOSE_TARGETS {
            assert!(
                directive.contains(&format!("{target}=trace")),
                "{target} missing from {directive}"
            );
        }
        assert!(
            !directive.split(',').any(|part| part == "trace"),
            "no bare global trace directive: {directive}"
        );
    }

    #[test]
    fn default_is_info() {
        let argv = vec!["profile".to_owned(), "--model".to_owned(), "m".to_owned()];
        assert_eq!(level_directive_from_argv(&argv), "info");
    }

    #[test]
    fn authored_thresholds_do_not_collapse_to_tracing_levels() {
        assert_eq!(map_log_level("NOTICE"), "notice");
        assert_eq!(map_log_level("success"), "success");
        assert_eq!(map_log_level("critical"), "critical");
        // The pre-parse scan tolerates unknown values; clap rejects them
        // against `LogLevel` before dispatch (tested at the CLI surface).
        assert_eq!(map_log_level("bogus"), "info");
    }

    #[test]
    fn log_level_directive_is_exhaustive_and_matches_scan() {
        for (level, expected) in [
            (LogLevel::Trace, "trace"),
            (LogLevel::Debug, "debug"),
            (LogLevel::Info, "info"),
            (LogLevel::Notice, "notice"),
            (LogLevel::Warning, "warn"),
            (LogLevel::Success, "success"),
            (LogLevel::Error, "error"),
            (LogLevel::Critical, "critical"),
        ] {
            assert_eq!(level.directive(), expected);
            assert_eq!(map_log_level(format!("{level:?}").as_str()), expected);
        }
    }

    #[test]
    fn log_level_value_parser_accepts_only_oracle_names() {
        for (input, expected) in [
            ("trace", LogLevel::Trace),
            ("DEBUG", LogLevel::Debug),
            ("Info", LogLevel::Info),
            ("NOTICE", LogLevel::Notice),
            ("warning", LogLevel::Warning),
            ("SUCCESS", LogLevel::Success),
            ("error", LogLevel::Error),
            ("Critical", LogLevel::Critical),
        ] {
            assert_eq!(
                input.parse::<LogLevel>().unwrap().directive(),
                expected.directive(),
                "{input}"
            );
        }
        assert!("bogus".parse::<LogLevel>().is_err());
        assert!(
            "warn".parse::<LogLevel>().is_err(),
            "no hidden `warn` alias"
        );
    }

    fn emit_run_level_records(stage: &str) {
        tracing::info!(target: "aws_config::profile::credentials", "{stage}-aws-config-INFO");
        tracing::info!(target: "aws_credential_types::credentials_impl", "{stage}-aws-credentials-INFO");
        tracing::trace!(target: "aws_sigv4::http_request::sign", "{stage}-aws-signer-TRACE");
        tracing::debug!(target: "aws_runtime::auth", "{stage}-aws-runtime-DEBUG");
        tracing::info!(target: "aws_smithy_runtime::client", "{stage}-aws-smithy-INFO");
        tracing::info!(target: "aws_sdk_sts::client", "{stage}-aws-sdk-INFO");
        tracing::trace!("{stage}-record-TRACE");
        tracing::debug!("{stage}-record-DEBUG");
        tracing::info!("{stage}-record-INFO");
        tracing::info!(notice = true, "{stage}-record-NOTICE");
        tracing::warn!("{stage}-record-WARNING");
        tracing::warn!(success = true, "{stage}-record-SUCCESS");
        tracing::error!("{stage}-record-ERROR");
        tracing::error!(critical = true, "{stage}-record-CRITICAL");
    }

    #[test]
    fn resolved_run_level_sink_fixture() {
        let Ok(artifact) = std::env::var("TEST_RUN_LEVEL_ARTIFACT") else {
            return;
        };
        let child = std::env::var_os("TEST_RUN_LEVEL_CHILD").is_some();
        let mut argv = vec![if child { "--execute-v2" } else { "profile" }.to_owned()];
        if !child {
            argv.extend(
                std::env::var("TEST_RUN_LEVEL_ARGV")
                    .unwrap()
                    .split_whitespace()
                    .map(str::to_owned),
            );
        }
        init(&argv);
        set_log_file(Path::new(&artifact));
        bootstrap::open();
        // Reuse callsites across the reload: both cached admission and cached
        // rejection must change when YAML changes the startup INFO threshold.
        emit_run_level_records("before");
        apply_run_level(std::env::var("TEST_RUN_LEVEL").unwrap().parse().unwrap());
        emit_run_level_records("after");
        for level in LEVELS {
            let (expected, _, _) = ThresholdPolicy::resolve(&current_directive());
            assert_eq!(child_level_enabled(level.name()), expected.allows(level));
        }
        if child {
            return;
        }
        let child_artifact = Path::new(&artifact).join("child");
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "logging::tests::resolved_run_level_sink_fixture",
                "--nocapture",
            ])
            .env("TEST_RUN_LEVEL_CHILD", "1")
            .env("TEST_RUN_LEVEL_ARTIFACT", &child_artifact)
            .env(LOG_ENV, current_directive())
            .env(LOG_TRANSPORT_ENV, LOG_TRANSPORT_ORACLE)
            .output()
            .unwrap();
        assert!(output.status.success(), "execution fixture: {output:?}");
        fs::write(child_artifact.join("stdout"), output.stdout).unwrap();
        fs::write(child_artifact.join("stderr"), output.stderr).unwrap();
    }

    #[test]
    fn resolved_yaml_level_preserves_env_and_argv_precedence() {
        for (case, yaml, argv, environment, expected) in [
            ("yaml-trace", "trace", "", None, LogLevel::Trace),
            ("yaml-debug", "debug", "", None, LogLevel::Debug),
            ("yaml-notice", "notice", "", None, LogLevel::Notice),
            ("env", "debug", "", Some("info"), LogLevel::Info),
            (
                "env-over-argv",
                "notice",
                "--log-level critical",
                Some("debug"),
                LogLevel::Debug,
            ),
            (
                "argv",
                "debug",
                "--log-level notice",
                None,
                LogLevel::Notice,
            ),
            (
                "argv-debug",
                "notice",
                "--log-level=debug",
                None,
                LogLevel::Debug,
            ),
            (
                "verbose",
                "notice",
                "--extra-verbose",
                None,
                LogLevel::Trace,
            ),
            (
                "argv-critical",
                "debug",
                "--log-level critical",
                None,
                LogLevel::Critical,
            ),
        ] {
            let directory = tempfile::tempdir().unwrap();
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command
                .args([
                    "--exact",
                    "logging::tests::resolved_run_level_sink_fixture",
                    "--nocapture",
                ])
                .env("TEST_RUN_LEVEL_ARTIFACT", directory.path())
                .env("TEST_RUN_LEVEL", yaml)
                .env("TEST_RUN_LEVEL_ARGV", argv)
                .env_remove("TEST_RUN_LEVEL_CHILD")
                .env_remove(LOG_ENV)
                .env_remove(LOG_TRANSPORT_ENV)
                .env("NO_COLOR", "1")
                .env("CLICOLOR_FORCE", "0")
                .env("PYTHONIOENCODING", "utf-8");
            if let Some(directive) = environment {
                command.env(LOG_ENV, directive);
            }
            let output = command.output().unwrap();
            assert!(output.status.success(), "{case}: {output:?}");
            let stdout = String::from_utf8(output.stdout).unwrap();
            let stderr = String::from_utf8(output.stderr).unwrap();
            let file = fs::read_to_string(directory.path().join("logs/aiperf.log")).unwrap();
            let child = directory.path().join("child");
            let child_stdout = fs::read_to_string(child.join("stdout")).unwrap();
            let child_stderr = fs::read_to_string(child.join("stderr")).unwrap();
            let child_file = fs::read_to_string(child.join("logs/aiperf.log")).unwrap();
            for (sink, text) in [
                ("console", &stdout),
                ("bootstrap", &stderr),
                ("file", &file),
                ("child transport", &child_stderr),
                ("child file", &child_file),
            ] {
                for marker in [
                    "after-aws-config-INFO",
                    "after-aws-credentials-INFO",
                    "after-aws-signer-TRACE",
                    "after-aws-runtime-DEBUG",
                    "after-aws-smithy-INFO",
                    "after-aws-sdk-INFO",
                ] {
                    assert!(!text.contains(marker), "{case}/{sink}: {text}");
                }
            }
            assert!(!child_stdout.contains("after-record-"), "{child_stdout}");
            assert!(
                child_stderr.contains("\u{1e}AIPERF_LOG_V1 "),
                "{child_stderr}"
            );
            for level in LEVELS {
                let label = format!("after-record-{}", level.name());
                for (sink, text) in [
                    ("console", &stdout),
                    ("bootstrap", &stderr),
                    ("file", &file),
                    ("child transport", &child_stderr),
                    ("child file", &child_file),
                ] {
                    assert_eq!(
                        text.contains(&label),
                        level.number() >= expected.number(),
                        "{case}/{sink}/{level:?}: {text}"
                    );
                }
            }
        }
    }
}
