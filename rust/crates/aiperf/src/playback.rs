// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Native, offline `aiperf playback` command boundary.
//!
//! `build` renders a deterministic self-contained HTML page; `inspect` writes
//! one canonical JSON document (default) or a human text summary to stdout;
//! `verify` writes a short human summary
//! to stdout and returns nonzero on any contract, digest, ordering, or
//! path-safety failure. All three accept only a local directory and perform no
//! network, execution, Docker, tokenizer, or Python I/O.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use aiperf_results::playback::{build_view, read_bundle, render_html};
use anyhow::Context;
use clap::{Args, Parser, Subcommand};

/// The playback clap command for shell-completion generation.
pub(crate) fn cli_command() -> clap::Command {
    <PlaybackCli as clap::CommandFactory>::command()
}

/// Entry point for `aiperf playback ...`.
pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let full: Vec<String> = crate::common::clap_output::invocation_argv("aiperf playback", args);
    let cli = match PlaybackCli::try_parse_from(&full) {
        Ok(cli) => cli,
        Err(error) => {
            return Ok(crate::common::clap_output::clap_namespace_outcome(
                &cli_command(),
                &full,
                error,
            ));
        }
    };
    match cli.command {
        PlaybackCommand::Build(build) => run_build(build),
        PlaybackCommand::Inspect(inspect) => run_inspect(inspect),
        PlaybackCommand::Verify(verify) => run_verify(verify),
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "playback",
    disable_help_subcommand = true,
    subcommand_required = true,
    arg_required_else_help = true
)]
struct PlaybackCli {
    #[command(subcommand)]
    command: PlaybackCommand,
}

#[derive(Debug, Subcommand)]
enum PlaybackCommand {
    /// Render a deterministic self-contained HTML page.
    Build(BuildArgs),
    /// Write a canonical JSON document (default) or a human text summary to stdout.
    Inspect(InspectArgs),
    /// Validate the bundle and print a short human summary.
    Verify(VerifyArgs),
}

#[derive(Debug, Args)]
struct BuildArgs {
    /// Local bundle directory.
    #[arg(long, value_name = "DIR")]
    input: PathBuf,
    /// Output HTML file (atomically replaced; must not resolve inside the bundle).
    #[arg(long, value_name = "FILE")]
    output: PathBuf,
}

#[derive(Debug, Args)]
struct InspectArgs {
    /// Local bundle directory.
    #[arg(long, value_name = "DIR")]
    input: PathBuf,
    /// Select human text or a JSON document.
    #[arg(long, value_enum, default_value = "json")]
    output_format: InspectFormat,
}

#[derive(Debug, Args)]
struct VerifyArgs {
    /// Local bundle directory.
    #[arg(long, value_name = "DIR")]
    input: PathBuf,
}

#[derive(Clone, Copy, Debug, Default, clap::ValueEnum)]
enum InspectFormat {
    /// Canonical JSON document.
    #[default]
    Json,
    /// Human-readable text summary.
    Text,
}

fn run_build(args: BuildArgs) -> anyhow::Result<i32> {
    let bundle =
        read_bundle(&args.input).map_err(|error| anyhow::anyhow!(escape(&error.to_string())))?;
    let view = build_view(&bundle);
    let html = render_html(&view);

    refuse_output_in_input(&args.input, &args.output)?;
    publish_atomic(&args.output, &html)?;
    Ok(0)
}

fn run_inspect(args: InspectArgs) -> anyhow::Result<i32> {
    let bundle =
        read_bundle(&args.input).map_err(|error| anyhow::anyhow!(escape(&error.to_string())))?;
    let view = build_view(&bundle);
    match args.output_format {
        InspectFormat::Json => {
            let json = inspect_json(&view)?;
            aiperf_core::terminal::output::emit(&json)?;
            aiperf_core::terminal::output::emit("\n")?;
        }
        InspectFormat::Text => {
            print_text_summary(&view)?;
        }
    }
    Ok(0)
}

fn run_verify(args: VerifyArgs) -> anyhow::Result<i32> {
    match read_bundle(&args.input) {
        Ok(bundle) => {
            let view = build_view(&bundle);
            aiperf_core::terminal::output::emit(&render_verify_line(&view))?;
            Ok(0)
        }
        Err(error) => {
            // A bundle that cannot be read or does not verify is a runtime
            // failure — the outcome depends on inspecting the filesystem, not
            // on argv — so it exits 1 under the documented exit-code policy
            // (docs/rust/reference/cli-exit-codes.md: the `2` class is decided from
            // argv alone). `inspect` and `build` already report the same
            // unreadable bundle through the dispatch boundary at 1; `verify`
            // must not reclassify it as a usage error. The distinct
            // `verification failed:` line stays: it is the conspicuous
            // diagnostic the playback contract asks for, not the exit code.
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "verification failed: {}\n",
                escape(&error.to_string())
            ));
            Ok(1)
        }
    }
}

/// Canonical JSON projection of the same sorted view model the HTML uses.
fn inspect_json(view: &aiperf_results::playback::BundleView) -> anyhow::Result<String> {
    serde_json::to_string_pretty(view).context("serializing the playback view model")
}

/// The `verify` success line, with every bundle-derived value escaped.
fn render_verify_line(view: &aiperf_results::playback::BundleView) -> String {
    format!(
        "ok: bundle {} execution {} ({}) — {} events, {} artifacts, comparable: {}\n",
        escape(&view.summary.bundle_id),
        escape(&view.summary.execution_id),
        escape(&view.summary.source_kind),
        view.summary.event_count,
        view.artifacts.len(),
        view.summary.comparability,
    )
}

/// Escape one bundle-derived display value before it reaches a terminal.
///
/// A bundle identity is bounded in length but not in characters:
/// `aiperf_results::playback::bundle::validate_identity` rejects only a blank or an
/// over-long value, so `bundle_id`, `execution_id`, and every detail label may
/// carry `\n`, `\r`, or an ANSI escape. The bundle is a report that can be
/// carried outside the execution environment, so a raw newline would split a
/// timeline row — and, in `verify`, forge a second `ok:` line in the report
/// that exists to say whether the bundle verified. `compare` and
/// `speed-bench-report` escape an artifact-derived cell with
/// `aiperf::tui::text::escape_control` (called from both those surfaces),
/// which delegates to the same shared terminal policy these surfaces use
/// directly: `terminal_safe` (`aiperf_core::fsio::text`), which escapes C0/DEL/C1
/// and the bidi, zero-width, and tag format characters.
fn escape(value: &str) -> String {
    aiperf_core::fsio::text::terminal_safe(value)
}

fn print_text_summary(view: &aiperf_results::playback::BundleView) -> anyhow::Result<()> {
    aiperf_core::terminal::output::emit(&render_text_summary(view))?;
    Ok(())
}

/// The `inspect --output-format text` report, with every bundle-derived value
/// escaped before it is laid out in fixed-width columns.
fn render_text_summary(view: &aiperf_results::playback::BundleView) -> String {
    use std::fmt::Write as _;
    let mut rendered = String::new();
    // `String`'s `fmt::Write` never fails.
    let _ = writeln!(
        rendered,
        "bundle {} execution {} source {} result {} integrity {} comparable {}",
        escape(&view.summary.bundle_id),
        escape(&view.summary.execution_id),
        escape(&view.summary.source_kind),
        escape(&view.summary.result_state),
        escape(&view.summary.integrity_state),
        view.summary.comparability,
    );
    for row in &view.rows {
        let _ = writeln!(
            rendered,
            "  {}  {:>12}  {:<22} {}",
            row.event.sequence,
            row.event.offset_ns,
            row.kind_label,
            escape(&row.summary),
        );
    }
    rendered
}

/// Refuse an output path that resolves within the input bundle.
fn refuse_output_in_input(input: &Path, output: &Path) -> anyhow::Result<()> {
    let input_root = input
        .canonicalize()
        .with_context(|| format!("cannot canonicalize input bundle {}", input.display()))?;
    // The output may not exist yet; canonicalize its parent, then join the name.
    let output_parent = output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let output_parent = output_parent.canonicalize().with_context(|| {
        format!(
            "cannot canonicalize output parent {}",
            output_parent.display()
        )
    })?;
    let file_name = output.file_name().context("output path has no file name")?;
    let resolved_output = output_parent.join(file_name);
    if resolved_output.starts_with(&input_root) {
        anyhow::bail!(
            "output {} resolves inside the input bundle {}",
            output.display(),
            input.display()
        );
    }
    Ok(())
}

/// Write-once atomic publication: a private adjacent temporary file is fully
/// written and fsynced before an atomic rename; failures remove only the temp.
fn publish_atomic(output: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    let parent = output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = output.file_name().context("output path has no file name")?;
    // The create is exclusive: a temporary another process holds is skipped, never reused.
    let (temporary_name, mut file) =
        aiperf_core::fsio::staging_name::create_staged(&file_name.to_string_lossy(), |name| {
            File::create_new(parent.join(name))
        })
        .with_context(|| format!("create temporary output beside {}", output.display()))?;
    let temporary = parent.join(temporary_name);

    let result = (|| -> anyhow::Result<()> {
        file.write_all(bytes)
            .with_context(|| format!("write temporary output {}", temporary.display()))?;
        file.sync_all()
            .with_context(|| format!("sync temporary output {}", temporary.display()))?;
        drop(file);
        std::fs::rename(&temporary, output).with_context(|| {
            format!(
                "publish output {} from {}",
                output.display(),
                temporary.display()
            )
        })?;
        Ok(())
    })();

    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::publish_atomic;

    fn names(directory: &std::path::Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(directory)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    /// Concurrent publications to different outputs in one directory stage under
    /// distinct exclusive temporaries and leave only their outputs.
    #[test]
    fn concurrent_publications_leave_only_their_outputs() {
        let directory = tempfile::tempdir().unwrap();
        std::thread::scope(|scope| {
            for worker in 0..8 {
                let directory = directory.path();
                scope.spawn(move || {
                    for round in 0..8 {
                        let output = directory.join(format!("out-{worker}-{round}.html"));
                        publish_atomic(&output, format!("{worker}-{round}").as_bytes()).unwrap();
                    }
                });
            }
        });
        let published = names(directory.path());
        assert_eq!(published.len(), 64, "{published:?}");
        assert!(published.iter().all(|name| name.starts_with("out-")));
        assert_eq!(
            std::fs::read(directory.path().join("out-3-5.html")).unwrap(),
            b"3-5"
        );
    }

    /// A staged name another writer holds at the exact forced ordinals is
    /// skipped and left untouched.
    #[test]
    fn a_staged_name_held_by_another_writer_is_skipped_not_truncated() {
        use aiperf_core::fsio::staging_name::{force_ordinals_from, staging_name};
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("report.html");
        let pid = std::process::id();
        for ordinal in 20..23 {
            std::fs::write(
                directory
                    .path()
                    .join(staging_name("report.html", pid, ordinal)),
                b"foreign",
            )
            .unwrap();
        }
        let forced = force_ordinals_from(20);
        publish_atomic(&output, b"html").unwrap();
        assert_eq!(forced.next_ordinal(), 24, "three held names, one free");
        drop(forced);
        assert_eq!(std::fs::read(&output).unwrap(), b"html");
        assert_eq!(
            std::fs::read(directory.path().join(staging_name("report.html", pid, 21))).unwrap(),
            b"foreign"
        );
        assert_eq!(names(directory.path()).len(), 4);
    }

    /// A refused rename removes only the staged temporary.
    #[test]
    fn a_refused_publication_removes_its_temporary() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("report.html");
        std::fs::create_dir_all(output.join("occupied")).unwrap();
        assert!(publish_atomic(&output, b"html").is_err());
        assert_eq!(names(directory.path()), ["report.html"]);
        assert_eq!(names(&output), ["occupied"]);
    }
}
