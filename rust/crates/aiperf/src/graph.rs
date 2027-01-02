// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Native local-only graph inspection command boundary.

mod explain;
pub mod report;
mod validate;
mod visualize;

use std::io::{self, Write};
use std::path::{Path, PathBuf};

use aiperf_core::config::model::dataset::RecordedAgentSourceFormat;
use aiperf_engine::kernel::preparation::load_local_tokenizer;
use aiperf_workloads::input::local_tokenizer::LocalTokenizerError;
use clap::builder::PossibleValuesParser;
use clap::{Args, CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
use tokio::runtime::Builder;
use tokio::task::LocalSet;
use {
    aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver,
    aiperf_workloads::input::graph_input::GraphInputAdapterResolver,
    aiperf_workloads::input::graph_input::PreparedRunnerGraphInput,
    aiperf_workloads::input::graph_input::prepare_local_graph_inspection_input,
};

use self::report::{GraphCommandError, GraphCommandErrorCode, GraphOperation};
use crate::generated_agent_plan::{self, GENERATED_AGENT_FORMAT};

#[derive(Debug, Parser)]
#[command(
    name = "graph",
    disable_help_subcommand = true,
    subcommand_required = true,
    arg_required_else_help = true
)]
struct GraphCli {
    #[command(subcommand)]
    command: GraphCommand,
}

#[derive(Debug, Subcommand)]
enum GraphCommand {
    /// Validate a graph input after lowering it once.
    Validate(ValidateArgs),
    /// Explain a graph input after lowering it once.
    Explain(ExplainArgs),
    /// Visualize a graph input after lowering it once.
    Visualize(VisualizeArgs),
    /// Export a generated-agent profile's plan (summary and per-tree rows).
    ExportPlan(ExportPlanArgs),
}

#[derive(Debug, Args)]
struct CommonArgs {
    /// Existing local file or directory containing the graph input.
    path: PathBuf,
    /// Supported built-in graph format.
    #[arg(long, required = true, value_parser = graph_format_parser(), help = "Supported built-in graph formats")]
    graph_format: String,
    /// Built-in tokenizer name or existing local tokenizer directory.
    #[arg(long, default_value = "builtin")]
    tokenizer: String,
    /// Endpoint type used to validate graph-input compatibility; applies only
    /// to `--graph-format agent_recording`, where it defaults to `chat`.
    #[arg(long)]
    endpoint_type: Option<String>,
    /// Imported recorded-agent source format; applies only to
    /// `--graph-format agent_recording`.
    #[arg(long)]
    source_format: Option<RecordedAgentSourceFormat>,
    /// Deterministic graph lowering seed, 0 when omitted; refused for
    /// `--graph-format generated_agent`, whose profile `seed` decides the plan.
    // `None` means the flag was not passed, which is how an explicit `--seed 0`
    // is told apart from the default and refused for that format too. A plain
    // comment, not a doc comment: clap would render it into the user-facing help.
    #[arg(long)]
    seed: Option<u64>,
}

#[derive(Debug, Args)]
struct ValidateArgs {
    #[command(flatten)]
    common: CommonArgs,
    /// Require authored profiling-plan arrival offsets.
    #[arg(long, value_enum)]
    pace: Option<Pace>,
    /// Select human text or a JSON report.
    #[arg(long, value_enum, default_value = "text")]
    output_format: TextJsonFormat,
}

#[derive(Debug, Args)]
struct ExplainArgs {
    #[command(flatten)]
    common: CommonArgs,
    /// Select human text or a JSON report.
    ///
    /// For `--graph-format generated_agent` the JSON document is the plan
    /// summary itself, byte-equal to the `plan-summary.json` that
    /// `graph export-plan` writes. That document is Python AIPerf's own artifact
    /// and carries no AIPerf schema token, unlike the `aiperf.graph.error.v1`
    /// envelope this command emits for a failure.
    #[arg(long, value_enum, default_value = "text")]
    output_format: TextJsonFormat,
}

#[derive(Debug, Args)]
struct VisualizeArgs {
    #[command(flatten)]
    common: CommonArgs,
    /// Select a retained trace by identifier.
    #[arg(long)]
    trace: Option<String>,
    /// Write rendered output to this path.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Select Markdown or raw Mermaid output.
    #[arg(long, value_enum, default_value = "markdown")]
    output_format: VisualizeFormat,
    /// Render best-effort topology even when validation reports errors.
    #[arg(long)]
    no_validate: bool,
}

#[derive(Debug, Args)]
struct ExportPlanArgs {
    /// Existing local generated-agent profile (TOML).
    profile: PathBuf,
    /// Directory receiving `plan-summary.json` and `trees.jsonl`. Created if
    /// missing; the two files are written create-new, so a directory that
    /// already holds an export is refused rather than overwritten.
    #[arg(long)]
    output: PathBuf,
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum TextJsonFormat {
    /// Human-readable text.
    #[default]
    Text,
    /// Versioned JSON report.
    Json,
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum VisualizeFormat {
    /// Complete Markdown document.
    #[default]
    Markdown,
    /// Standalone Mermaid source.
    Mermaid,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Pace {
    /// Require authored arrival offsets.
    Arrival,
}

/// One local source retained after exactly one adapter load.
pub(crate) struct LoadedGraphInput {
    /// Canonical source passed to the adapter.
    pub(crate) source: PathBuf,
    /// Retained graph input for later inspection renderers.
    pub(crate) prepared: PreparedRunnerGraphInput,
}

/// The graph clap command for shell-completion generation.
pub(crate) fn cli_command() -> clap::Command {
    <GraphCli as clap::CommandFactory>::command()
}

/// Run `aiperf graph <args>` without Python delegation.
pub fn run(argv: &[String]) -> anyhow::Result<i32> {
    let full: Vec<String> = crate::common::clap_output::invocation_argv("aiperf graph", argv);
    let command = graph_cli_command();
    let cli = match parse_graph_cli(&command, &full) {
        Ok(cli) => cli,
        Err(error) => {
            // A help request is not an argument-parse failure. Only a
            // *parse failure* is reported as an `aiperf.graph.error.v1`
            // document, and `docs/rust/reference/cli-exit-codes.md` requires every
            // `-h`/`--help` to print its help on stdout with exit 0 and no
            // side effects. Testing the clap kind before the JSON arm keeps a
            // help flag that shares a command line with `--output-format json`
            // (`graph validate --output-format json --help`) from being
            // swallowed into an error document the reader never asked for.
            let is_help = error.kind() == clap::error::ErrorKind::DisplayHelp;
            if !is_help && requested_json(argv) {
                let failure = GraphCommandError::new(
                    GraphCommandErrorCode::InvalidArguments,
                    format!("invalid arguments: {}", error.kind()),
                    None,
                );
                // The exit code is already decided, and the shared policy
                // (`crate::common::clap_output::outcome_for_print`) keeps it: a clap usage
                // error is 2, and a failed delivery of the JSON document must
                // not replace it with the runtime-failure code 1.
                let printed =
                    write_error(operation_from_argv(argv), &failure, true).map_err(|cause| {
                        match cause.downcast::<io::Error>() {
                            Ok(io_error) => io_error,
                            Err(cause) => io::Error::other(cause),
                        }
                    });
                return Ok(crate::common::clap_output::outcome_for_print(
                    error.exit_code(),
                    printed,
                ));
            }
            return Ok(crate::common::clap_output::clap_namespace_outcome(
                &command, &full, error,
            ));
        }
    };
    match cli.command {
        GraphCommand::Validate(args) => run_validate(args),
        GraphCommand::Explain(args) => run_explain(args),
        GraphCommand::Visualize(args) => run_visualize(args),
        GraphCommand::ExportPlan(args) => run_export_plan(args),
    }
}

/// The `aiperf graph` command tree, including the `after_help` that lists the
/// built-in formats. Shared by the parser and the bare-namespace help arm so
/// both render the same surface.
fn graph_cli_command() -> clap::Command {
    GraphCli::command().after_help(graph_format_help())
}

fn parse_graph_cli(command: &clap::Command, argv: &[String]) -> Result<GraphCli, clap::Error> {
    let matches = command.clone().try_get_matches_from(argv)?;
    GraphCli::from_arg_matches(&matches)
}

fn graph_format_help() -> String {
    format!(
        "Supported built-in graph formats: {}",
        BuiltinRunnerGraphInputAdapterResolver::new()
            .supported_formats()
            .join(", ")
    )
}

fn run_validate(args: ValidateArgs) -> anyhow::Result<i32> {
    let requires_arrival_offsets = matches!(args.pace, Some(Pace::Arrival));
    match load(args.common) {
        Ok(input) => match validate::run(input, args.output_format, requires_arrival_offsets) {
            Ok(status) => Ok(status),
            Err(error) => {
                // The exit code is the failure class's own (an output I/O
                // failure is a runtime failure, exit 1); a failed delivery of
                // the report must not change it.
                let _ = write_error(
                    GraphOperation::Validate,
                    &error,
                    matches!(args.output_format, TextJsonFormat::Json),
                );
                Ok(error.code.exit_code())
            }
        },
        Err(error) => {
            let _ = write_error(
                GraphOperation::Validate,
                &error,
                matches!(args.output_format, TextJsonFormat::Json),
            );
            Ok(error.code.exit_code())
        }
    }
}

fn run_explain(args: ExplainArgs) -> anyhow::Result<i32> {
    let is_json = matches!(args.output_format, TextJsonFormat::Json);
    if args.common.graph_format == GENERATED_AGENT_FORMAT {
        // This branch prints its summary and returns before `load`, and `load`
        // is where the recorded-agent-only options are resolved. Resolve them
        // here as well, so an option this format cannot consume is refused
        // rather than accepted and silently dropped — and refused before the
        // summary reaches stdout in either mode.
        if let Err(error) = resolve_recorded_agent_options(&args.common) {
            return Ok(write_explain_error(&error, is_json));
        }
        // The plan summary is a pure planner output, byte-equal to
        // `generated_agent_plan_summary.json`. It is the whole JSON document;
        // text mode follows it with the lowering explanation.
        if let Err(error) = print_generated_agent_summary(&args.common, is_json) {
            return Ok(write_explain_error(&error, is_json));
        }
        if is_json {
            return Ok(0);
        }
    }
    match load(args.common) {
        Ok(input) => match explain::run(input, args.output_format) {
            Ok(()) => Ok(0),
            Err(error) => Ok(write_explain_error(&error, is_json)),
        },
        Err(error) => Ok(write_explain_error(&error, is_json)),
    }
}

/// Print the generated-agent plan summary to stdout.
///
/// The summary is the whole JSON document in `--output-format json`, so the
/// label line is written in text mode only: emitting it there would leave the
/// caller that asked for JSON with a document no parser accepts. The newline
/// that separates the summary from the lowering explanation is text mode's
/// too — JSON mode's stdout stays byte-equal to the `plan-summary.json` that
/// `graph export-plan` writes.
fn print_generated_agent_summary(
    args: &CommonArgs,
    is_json: bool,
) -> Result<(), GraphCommandError> {
    refuse_generated_agent_seed(args)?;
    let source = validate_local_source(&args.path)?;
    let source_text = source.display().to_string();
    let planner = aiperf_workloads::input::graph_input::load_generated_agent_planner(
        profile_read_path(&args.graph_format, &args.path, &source),
        None,
        None,
    )
    .map_err(|cause| planner_load_error(source_text.clone(), cause))?;
    // Inspection is a full plan, so it charges the same run-wide eager bounds
    // the run does. `PlanSummary::sample` reads at most 1,000 trees and charges
    // nothing, so without this a summary would report a profile the run refuses
    // as runnable — and in text mode the summary would reach stdout before the
    // adapter load refused the same profile.
    planner.plan_all().map_err(|cause| {
        GraphCommandError::with_cause(
            GraphCommandErrorCode::InputLoweringFailed,
            "generated-agent plan could not be built",
            Some(source_text.clone()),
            cause.into(),
        )
    })?;
    let bytes = generated_agent_plan::summary_bytes(&planner).map_err(|cause| {
        GraphCommandError::with_cause(
            GraphCommandErrorCode::InputLoweringFailed,
            "generated-agent plan summary could not be computed",
            Some(source_text.clone()),
            cause,
        )
    })?;
    let mut stdout = io::stdout().lock();
    let written = if is_json {
        // The document is the whole output and stays byte-equal to the
        // exported `plan-summary.json`, so nothing follows it — not even a
        // trailing newline.
        stdout.write_all(&bytes)
    } else {
        generated_agent_plan::write_summary_text(&mut stdout, &bytes)
    };
    written.map_err(|cause| {
        GraphCommandError::with_cause(
            GraphCommandErrorCode::OutputWriteFailed,
            "could not write the plan summary",
            Some(source_text),
            anyhow::Error::new(cause),
        )
    })
}

/// Build the command error for a generated-agent profile that could not be
/// loaded into a planner.
///
/// A malformed `AIPERF_GENERATED_AGENT_*` limit override is the operator's own
/// environment, not the profile: it is classified `environment-invalid` so the
/// envelope does not blame the profile with a decode failure, and the
/// envelope's `details` name the variable from the same retained cause the
/// console reason renders. Every other load failure is the profile's own
/// decode failure.
fn planner_load_error(source_text: String, cause: anyhow::Error) -> GraphCommandError {
    if is_environment_refusal(&cause) {
        GraphCommandError::with_cause(
            GraphCommandErrorCode::EnvironmentInvalid,
            "a generated-agent limit override could not be read",
            Some(source_text),
            cause,
        )
    } else {
        GraphCommandError::with_cause(
            GraphCommandErrorCode::InputDecodeFailed,
            "generated-agent profile could not be loaded",
            Some(source_text),
            cause,
        )
    }
}

/// The profile's own seed decides a generated-agent plan, so any `--seed` —
/// `--seed 0` included — would be silently ignored; refuse it instead.
fn refuse_generated_agent_seed(args: &CommonArgs) -> Result<(), GraphCommandError> {
    if args.graph_format == GENERATED_AGENT_FORMAT && args.seed.is_some() {
        return Err(GraphCommandError::new(
            GraphCommandErrorCode::OptionNotApplicable,
            format!(
                "--seed does not apply to --graph-format {GENERATED_AGENT_FORMAT}; the profile's own `seed` decides the plan"
            ),
            None,
        ));
    }
    Ok(())
}

fn write_explain_error(error: &GraphCommandError, is_json: bool) -> i32 {
    if is_json {
        let stdout = io::stdout();
        let mut output = stdout.lock();
        explain_error_status(error, true, &mut output)
    } else {
        let stderr = io::stderr();
        let mut output = stderr.lock();
        explain_error_status(error, false, &mut output)
    }
}

fn explain_error_status<W: Write>(error: &GraphCommandError, is_json: bool, output: &mut W) -> i32 {
    let _ = write_error_to(GraphOperation::Explain, error, is_json, output);
    error.code.exit_code()
}

fn run_export_plan(args: ExportPlanArgs) -> anyhow::Result<i32> {
    match export_plan(&args) {
        Ok(()) => Ok(0),
        Err(error) => {
            let _ = write_error(GraphOperation::ExportPlan, &error, false);
            Ok(error.code.exit_code())
        }
    }
}

/// Render the `export-plan` completion line for one export.
///
/// `--output` is an operator-supplied directory path, and on Unix a directory
/// name may legitimately contain an ESC, a BEL or a newline. Echoing it raw
/// would drive the reader's terminal and could forge a completion line, which
/// is the same hazard `write_error_to` neutralizes for authored error fields, so
/// the path rides the same single-line field sanitizer. The exported files keep
/// the exact authored path; only the console echo is neutralized.
fn export_completion_line(tree_count: usize, output: &Path) -> String {
    format!(
        "exported {tree_count} trees to {}\n",
        aiperf_core::fsio::text::terminal_safe_path(output)
    )
}

fn export_plan(args: &ExportPlanArgs) -> Result<(), GraphCommandError> {
    let source = validate_local_source(&args.profile)?;
    let source_text = source.display().to_string();
    let planner = aiperf_workloads::input::graph_input::load_generated_agent_planner(
        profile_read_path(GENERATED_AGENT_FORMAT, &args.profile, &source),
        None,
        None,
    )
    .map_err(|cause| planner_load_error(source_text.clone(), cause))?;
    if planner.tree_count().is_none() {
        return Err(GraphCommandError::new(
            GraphCommandErrorCode::InputLoweringFailed,
            "cannot export a duration-bounded stream; set load.num_sessions or use an arrival schedule",
            Some(source_text),
        ));
    }
    let tree_count =
        generated_agent_plan::export_plan(&planner, &args.output).map_err(|cause| {
            GraphCommandError::with_cause(
                GraphCommandErrorCode::OutputWriteFailed,
                "could not export the plan",
                Some(source_text.clone()),
                cause,
            )
        })?;
    // The completion line is a bounded stdout report, so it rides the shared
    // quiet-EPIPE emitter like every other command-surface printer: a closed
    // reader (`aiperf graph export-plan … | head -0`) ends the command quietly
    // instead of panicking. A raw `println!` here aborts with exit 101 and a
    // `failed printing to stdout: Broken pipe` panic, which is the one outcome
    // the surface contract forbids. A genuine write failure (ENOSPC,
    // EAGAIN) is still an `OutputWriteFailed` refusal, the same class the
    // export itself reports.
    aiperf_core::terminal::output::emit(&export_completion_line(tree_count, &args.output))
        .map_err(|cause| {
            GraphCommandError::with_cause(
                GraphCommandErrorCode::OutputWriteFailed,
                "could not report the export",
                Some(source_text),
                cause.into(),
            )
        })?;
    Ok(())
}

fn run_visualize(args: VisualizeArgs) -> anyhow::Result<i32> {
    match load(args.common) {
        Ok(input) => match visualize::run(
            input,
            args.trace.as_deref(),
            args.output.as_deref(),
            args.output_format,
            args.no_validate,
        ) {
            Ok(status) => Ok(status),
            Err(error) => {
                let _ = write_error(GraphOperation::Visualize, &error, false);
                Ok(error.code.exit_code())
            }
        },
        Err(error) => {
            let _ = write_error(GraphOperation::Visualize, &error, false);
            Ok(error.code.exit_code())
        }
    }
}

fn load(args: CommonArgs) -> Result<LoadedGraphInput, GraphCommandError> {
    refuse_generated_agent_seed(&args)?;
    let (endpoint_type, source_format) = resolve_recorded_agent_options(&args)?;
    let source = validate_local_source(&args.path)?;
    let read_path = profile_read_path(&args.graph_format, &args.path, &source);
    let source_text = source.display().to_string();
    let tokenizer = load_local_tokenizer(Some(&args.tokenizer)).map_err(|error| {
        let code = match error {
            LocalTokenizerError::Unsupported { .. } => GraphCommandErrorCode::TokenizerUnsupported,
            LocalTokenizerError::Load { .. } => GraphCommandErrorCode::TokenizerLoadFailed,
        };
        let message = match code {
            GraphCommandErrorCode::TokenizerUnsupported => {
                "tokenizer must be a built-in encoding or an existing local directory"
            }
            _ => "local tokenizer could not be loaded",
        };
        GraphCommandError::with_cause(
            code,
            message,
            Some(source_text.clone()),
            anyhow::Error::new(error),
        )
    })?;
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let runtime = Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| {
            GraphCommandError::with_cause(
                GraphCommandErrorCode::InputLoweringFailed,
                "could not initialize local graph inspection runtime",
                Some(source_text.clone()),
                anyhow::Error::new(error),
            )
        })?;
    let local = LocalSet::new();
    let prepared = local.block_on(
        &runtime,
        prepare_local_graph_inspection_input(
            &resolver,
            read_path,
            &args.graph_format,
            tokenizer.as_ref(),
            &endpoint_type,
            source_format,
            args.seed.unwrap_or(0),
        ),
    );
    let prepared = prepared.map_err(|error| {
        if is_environment_refusal(&error) {
            // A malformed limit override is the operator's environment, not
            // the input — the same classification the planner-load paths use.
            return GraphCommandError::with_cause(
                GraphCommandErrorCode::EnvironmentInvalid,
                "a generated-agent limit override could not be read",
                Some(source_text),
                error,
            );
        }
        let code = if is_input_decode_error(&error) {
            GraphCommandErrorCode::InputDecodeFailed
        } else {
            GraphCommandErrorCode::InputLoweringFailed
        };
        let message = if matches!(code, GraphCommandErrorCode::InputDecodeFailed) {
            "graph input could not be decoded"
        } else {
            "graph input could not be lowered"
        };
        GraphCommandError::with_cause(code, message, Some(source_text), error)
    })?;
    Ok(LoadedGraphInput { source, prepared })
}

/// The one built-in graph format whose adapter consumes the recorded-agent
/// options.
///
/// `agent_recording` forwards `--endpoint-type` to its per-imported-source
/// endpoint guards (Harbor ATIF and `aiperf_trajectory` require `chat`, a Claude
/// Code session requires `messages`) and reads `--source-format` as
/// `dataset.graph.source_format`. Every other built-in adapter lowers its source
/// without an endpoint id or a source format, so accepting either option would
/// silently drop it.
const RECORDED_AGENT_GRAPH_FORMAT: &str = "agent_recording";

/// Resolve the recorded-agent-only options for the selected graph format.
///
/// Both options are consumed only by `agent_recording`. Supplying either for a
/// format that cannot consume it is refused (`option-not-applicable`) instead of
/// accepted and silently ignored, matching the repository's fail-closed rule.
/// `--endpoint-type` carries no clap default. When the option is omitted this
/// function substitutes `chat` itself (see the literal below) rather than
/// deferring to the adapter: the recorded-agent adapter's own `chat` default
/// lives in `RecordedAgentRunnerGraphInputAdapter::load`, and that `load` is
/// never called on the graph-inspection path, which reaches the adapter through
/// `load_for_endpoint`. The refusal therefore fires only on an explicit value
/// that the selected format would otherwise have dropped.
fn resolve_recorded_agent_options(
    args: &CommonArgs,
) -> Result<(String, Option<RecordedAgentSourceFormat>), GraphCommandError> {
    if args.graph_format != RECORDED_AGENT_GRAPH_FORMAT {
        if args.endpoint_type.is_some() {
            return Err(GraphCommandError::new(
                GraphCommandErrorCode::OptionNotApplicable,
                format!(
                    "--endpoint-type applies only to --graph-format {RECORDED_AGENT_GRAPH_FORMAT}; \
                     --graph-format {} cannot consume it",
                    args.graph_format
                ),
                None,
            ));
        }
        if args.source_format.is_some() {
            return Err(GraphCommandError::new(
                GraphCommandErrorCode::OptionNotApplicable,
                format!(
                    "--source-format applies only to --graph-format {RECORDED_AGENT_GRAPH_FORMAT}; \
                     --graph-format {} cannot consume it",
                    args.graph_format
                ),
                None,
            ));
        }
    }
    Ok((
        // This literal, not the adapter's `load` default, decides the endpoint
        // id on the graph-inspection path. It must stay in step with
        // `RecordedAgentRunnerGraphInputAdapter::load` in
        // the workloads graph-input module; `default_endpoint_type` in
        // the workloads canonical-options endpoint module is a third, separate
        // `chat` literal for the config schema.
        args.endpoint_type
            .clone()
            .unwrap_or_else(|| "chat".to_owned()),
        args.source_format,
    ))
}

/// Whether the chain carries the generated-agent planner's environment
/// refusal: a malformed `AIPERF_GENERATED_AGENT_*` limit override is the
/// operator's own environment, not the input, so it classifies separately from
/// both decode and lowering failures wherever a planner is loaded.
fn is_environment_refusal(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        matches!(
            cause.downcast_ref::<aiperf_workloads::graph::generated_agent::Error>(),
            Some(aiperf_workloads::graph::generated_agent::Error::Environment { .. })
        )
    })
}

fn is_input_decode_error(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        if cause.downcast_ref::<serde_json::Error>().is_some() {
            return true;
        }
        if cause.downcast_ref::<serde_yaml::Error>().is_some() {
            return true;
        }
        // A generated-agent profile is decoded by the planner's own strict
        // schema, not by serde directly, and its `Decode` variant is the one
        // that means "these bytes are not a valid profile" — invalid TOML, or
        // an unknown or removed key. The planner stringifies the underlying
        // `toml::de::Error` into that variant's message, so the typed cause is
        // the planner error and not the TOML one; matching on the variant keeps
        // the classification independent of the decoder's wording. The other
        // planner variants are refusals about a profile that did decode, so
        // they stay lowering failures.
        if let Some(aiperf_workloads::graph::generated_agent::Error::Decode { .. }) =
            cause.downcast_ref::<aiperf_workloads::graph::generated_agent::Error>()
        {
            return true;
        }
        let text = cause.to_string().to_ascii_lowercase();
        text.contains("decoding direct")
            || text.contains("decoding otlp json")
            || text.contains("invalid json:")
    })
}

/// The path a generated-agent profile is read from: the one the user gave.
///
/// The profile is untrusted input and is opened no-follow, so the refusal for
/// a symlink has to happen at the open, on the path the user typed. Handing
/// the reader a canonicalized path moves that guarantee out of the reader and
/// leaves a check-then-use window between the check and the resolution, and it
/// makes the reader's `O_NOFOLLOW` unreachable — it would always be looking at
/// an already-resolved regular file. Keeping the read on the user's path also
/// means the refusal is the reader's, so a new graph entry point cannot forget
/// to make it.
///
/// Only the profile is read this way. An omitted-format dataset path may
/// legitimately be a symlink (`graph_dataset_autodetect.rs`), and the
/// recorded-agent source is a directory the adapter opens itself.
fn profile_read_path<'a>(format: &str, user_path: &'a Path, canonical: &'a Path) -> &'a Path {
    if format == GENERATED_AGENT_FORMAT {
        user_path
    } else {
        canonical
    }
}

/// Validate a local graph source and return its canonical path.
///
/// The canonical path is what the error envelope reports and what an
/// omitted-format dataset is read from. It is **not** the path to hand a
/// reader that opens no-follow: canonicalizing resolves a symlink before the
/// reader's `O_NOFOLLOW` can refuse it, so a symlinked generated-agent profile
/// would be accepted here while `aiperf profile` refuses it. Those call sites
/// pass the user's own path to the reader instead — see
/// [`profile_read_path`].
///
/// `aiperf profile` refuses it on both of its authoring paths: `--config` is
/// never canonicalized, and `--input-file` keeps the authored path for this
/// format (`keeps_authored_input_path`), so the
/// profile reader's no-follow open is what refuses the symlink there too. The
/// graph commands and the run agree, and the refusal is the reader's in all
/// three.
fn validate_local_source(path: &Path) -> Result<PathBuf, GraphCommandError> {
    let raw = path.to_string_lossy();
    let normalized = raw.to_ascii_lowercase();
    if raw == "-"
        || ["http://", "https://", "hf://", "huggingface://"]
            .iter()
            .any(|scheme| normalized.starts_with(scheme))
    {
        return Err(GraphCommandError::new(
            GraphCommandErrorCode::SourceNotLocal,
            "graph source must be an existing local file or directory",
            None,
        ));
    }
    match std::fs::metadata(path) {
        Ok(metadata) if metadata.is_file() || metadata.is_dir() => {}
        Ok(_) => {
            // The path exists but names a special file — a FIFO, a socket, a
            // device. This verdict comes from `fs::metadata`, not from the
            // argument's spelling, so it is a runtime failure (exit 1), not
            // the argv-only `source-not-local` usage refusal above.
            return Err(GraphCommandError::new(
                GraphCommandErrorCode::SourceKindUnsupported,
                "graph source must be a regular file or directory",
                Some(path.display().to_string()),
            ));
        }
        Err(error) => {
            return Err(GraphCommandError::with_cause(
                GraphCommandErrorCode::SourceNotFound,
                "graph source does not exist locally",
                Some(path.display().to_string()),
                anyhow::Error::new(error),
            ));
        }
    }
    path.canonicalize().map_err(|error| {
        GraphCommandError::with_cause(
            GraphCommandErrorCode::SourceNotFound,
            "graph source could not be canonicalized",
            Some(path.display().to_string()),
            anyhow::Error::new(error),
        )
    })
}

fn graph_format_parser() -> PossibleValuesParser {
    PossibleValuesParser::new(
        BuiltinRunnerGraphInputAdapterResolver::new()
            .supported_formats()
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>(),
    )
}

fn requested_json(argv: &[String]) -> bool {
    argv.windows(2)
        .any(|window| window[0] == "--output-format" && window[1].eq_ignore_ascii_case("json"))
        || argv
            .iter()
            .any(|argument| argument.eq_ignore_ascii_case("--output-format=json"))
}

fn operation_from_argv(argv: &[String]) -> GraphOperation {
    match argv.first().map(String::as_str) {
        Some("explain") => GraphOperation::Explain,
        Some("visualize") => GraphOperation::Visualize,
        Some("export-plan") => GraphOperation::ExportPlan,
        _ => GraphOperation::Validate,
    }
}

/// Make one retained error cause safe for the console: replace every control
/// character but the newline with U+FFFD so authored graph content cannot
/// smuggle terminal escape sequences onto the reader's screen. The newline is
/// structural, not a terminal hazard — it cannot start an escape sequence or
/// alter a line already written — and a decoder's refusal is multi-line by
/// design (the TOML parser's span block and expected-field list), so
/// replacing it would corrupt exactly the text the reader needs. A cause is
/// not truncated on its own: the joined `reason:` text is bounded once, as a
/// whole, by [`report::bound_message`] — a per-cause cap was observed to cut
/// a decoder's expected-field list off mid-list.
///
/// The formatting rule is owned by [`aiperf_core::fsio::text`], not restated here.
/// It includes the complete Cf/Zl/Zp table and the unassigned default-ignorables
/// guarded by fsio's secret-normalization boundary. A path or other
/// authored single value must be neutralized where it is interpolated: this
/// cause renderer cannot tell an authored newline from a structural one.
fn sanitize_console_cause(cause: &str) -> String {
    aiperf_core::fsio::text::terminal_safe_cause(cause)
}

/// Make one single-line console field safe: every control character (the
/// newline included) and every Cf/Zl/Zp character becomes U+FFFD.
///
/// A field is one line of a line-oriented report, so an authored newline has no
/// structural meaning there and would forge a new line — including a line that
/// reads like a passing verdict. The JSON envelope is untouched and keeps the
/// exact authored value. The `explain`, `validate` and terminal-bound
/// `visualize` renderers share this rule for authored fields; the
/// `visualize --output` artifact deliberately stops after syntax escaping.
/// The rule and its table live in [`aiperf_core::fsio::text`].
pub(crate) fn sanitize_console_field(field: &str) -> String {
    aiperf_core::fsio::text::terminal_safe_field(field)
}

fn write_error(
    operation: GraphOperation,
    error: &GraphCommandError,
    is_json: bool,
) -> anyhow::Result<()> {
    if is_json {
        let stdout = io::stdout();
        let mut output = stdout.lock();
        write_error_to(operation, error, true, &mut output)
    } else {
        let stderr = io::stderr();
        let mut output = stderr.lock();
        write_error_to(operation, error, false, &mut output)
    }
}

fn write_error_to<W: Write>(
    operation: GraphOperation,
    error: &GraphCommandError,
    is_json: bool,
    output: &mut W,
) -> anyhow::Result<()> {
    if is_json {
        let mut report = serde_json::to_vec(&error.report(operation))?;
        report.push(b'\n');
        output.write_all(&report)?;
    } else {
        writeln!(
            output,
            "aiperf graph {}: {}",
            operation.as_str(),
            sanitize_console_field(&error.message)
        )?;
        // The console reader needs the reason, not just the
        // error class. The retained chain is adapter-composed diagnostic text
        // that can embed authored DAG content (node names, source fields), so
        // each cause is sanitized for the console: control characters are
        // replaced (an authored `\x1b[` would otherwise escape into the
        // reader's terminal) while structural newlines pass through, and the
        // joined text is bounded once, as a whole. The JSON envelope keeps its
        // stable, cause-free shape for machine consumers.
        use std::error::Error as _;
        let reasons: Vec<String> = std::iter::successors(error.source(), |cause| (*cause).source())
            .map(|cause| sanitize_console_cause(&cause.to_string()))
            .collect();
        if !reasons.is_empty() {
            let detail = report::bound_message(reasons.join(": "));
            writeln!(output, "reason: {detail}")?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::{self, Write};
    use std::path::PathBuf;

    use aiperf_core::config::model::dataset::RecordedAgentSourceFormat;

    use super::{
        CommonArgs, ExportPlanArgs, GraphOperation, TextJsonFormat, explain_error_status,
        export_completion_line, export_plan, is_input_decode_error, refuse_generated_agent_seed,
        resolve_recorded_agent_options, validate, write_error_to,
    };
    use crate::graph::report::{
        GraphCommandError, GraphCommandErrorCode, GraphErrorReport, GraphIssueReport,
        GraphIssueSeverityReport, GraphIssueSummary, GraphValidateReport,
    };

    fn common_args(graph_format: &str) -> CommonArgs {
        CommonArgs {
            path: PathBuf::from("/tmp/input.graph"),
            graph_format: graph_format.to_owned(),
            tokenizer: "builtin".to_owned(),
            endpoint_type: None,
            source_format: None,
            seed: None,
        }
    }

    #[test]
    fn recorded_agent_options_are_refused_for_formats_that_cannot_consume_them() {
        // Omitting both options is always accepted, and the endpoint id is the
        // `chat` this function substitutes itself (the adapter's own default is
        // never reached on this path).
        for format in [
            "dag_jsonl",
            "conditional_graph",
            "weka_trace",
            "agent_recording",
        ] {
            let (endpoint, source_format) = resolve_recorded_agent_options(&common_args(format))
                .expect("omitted recorded-agent options are accepted");
            assert_eq!(endpoint, "chat", "{format}");
            assert!(source_format.is_none(), "{format}");
        }

        // An explicit `--endpoint-type` is refused for every format whose
        // adapter never reads it.
        for format in ["dag_jsonl", "conditional_graph", "weka_trace"] {
            let mut args = common_args(format);
            args.endpoint_type = Some("messages".to_owned());
            let error = resolve_recorded_agent_options(&args)
                .expect_err("an unconsumed endpoint type is refused");
            assert_eq!(error.code, GraphCommandErrorCode::OptionNotApplicable);
            assert!(
                error.message.contains("--endpoint-type applies only to"),
                "{format}: {}",
                error.message
            );
        }

        // An explicit `--source-format` is refused for the same formats.
        let mut args = common_args("dag_jsonl");
        args.source_format = Some(RecordedAgentSourceFormat::Codex);
        let error = resolve_recorded_agent_options(&args)
            .expect_err("an unconsumed source format is refused");
        assert_eq!(error.code, GraphCommandErrorCode::OptionNotApplicable);
        assert!(
            error.message.contains("--source-format applies only to"),
            "{}",
            error.message
        );

        // `agent_recording` consumes both options unchanged.
        let mut args = common_args("agent_recording");
        args.endpoint_type = Some("messages".to_owned());
        args.source_format = Some(RecordedAgentSourceFormat::ClaudeCode);
        let (endpoint, source_format) =
            resolve_recorded_agent_options(&args).expect("agent_recording consumes both");
        assert_eq!(endpoint, "messages");
        assert_eq!(source_format, Some(RecordedAgentSourceFormat::ClaudeCode));
    }

    struct FailFirstWriter {
        writes: usize,
        bytes: Vec<u8>,
    }

    impl Write for FailFirstWriter {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            self.writes += 1;
            if self.writes == 1 {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "test broken pipe",
                ));
            }
            self.bytes.extend_from_slice(buffer);
            Ok(buffer.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    struct PersistentFailWriter;

    impl Write for PersistentFailWriter {
        fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "persistent test failure",
            ))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn validation_report() -> GraphValidateReport {
        GraphValidateReport {
            schema_version: "aiperf.graph.validate.v1".to_owned(),
            source: "/tmp/input.graph".to_owned(),
            format: "dag_jsonl".to_owned(),
            root_count: 1,
            node_count: 1,
            issues: vec![GraphIssueReport {
                code: "test".to_owned(),
                severity: GraphIssueSeverityReport::Error,
                trace_id: None,
                phase: None,
                location: None,
                message: "test issue".to_owned(),
                context: BTreeMap::new(),
            }],
            summary: GraphIssueSummary {
                errors: 1,
                warnings: 0,
            },
        }
    }

    #[test]
    fn decode_named_lowering_error_is_not_an_input_decode_error() {
        let error = anyhow::anyhow!("tokenizer decode_lossy failed")
            .context("lowering recorded graph materialization");

        assert!(!is_input_decode_error(&error));
    }

    #[test]
    fn a_generated_agent_profile_decode_error_is_an_input_decode_error() {
        // The planner stringifies the TOML decoder's own error into this
        // variant, so the typed cause in the chain is the planner error. The
        // classification has to reach it, or an unknown key in a profile is
        // reported as a lowering failure.
        let error = anyhow::Error::new(aiperf_workloads::graph::generated_agent::Error::Decode {
            message: "unknown field `agent`".to_owned(),
        })
        .context("reading generated_agent profile");

        assert!(is_input_decode_error(&error));
    }

    #[test]
    fn a_generated_agent_profile_limit_refusal_is_not_an_input_decode_error() {
        // A profile that decoded and then declared a value past an AIPerf cap
        // is a refusal about a profile this build understood, so it keeps the
        // lowering classification.
        let error = anyhow::Error::new(aiperf_workloads::graph::generated_agent::Error::Limit {
            limit: "tokens.block_size".to_owned(),
            cap: 65_536,
            declared: 65_537,
        });

        assert!(!is_input_decode_error(&error));
    }

    #[test]
    fn json_validation_write_failure_emits_only_one_fatal_document() {
        let report = validation_report();
        let mut writer = FailFirstWriter {
            writes: 0,
            bytes: Vec::new(),
        };
        let error = validate::emit_report(&report, TextJsonFormat::Json, &mut writer)
            .expect_err("first write rejects validation JSON");

        assert_eq!(error.code.as_str(), "output-write-failed");
        write_error_to(GraphOperation::Validate, &error, true, &mut writer)
            .expect("second write emits fatal document");
        let fatal: GraphErrorReport =
            serde_json::from_slice(&writer.bytes).expect("one parseable fatal JSON document");
        assert_eq!(fatal.schema_version, "aiperf.graph.error.v1");
        assert_eq!(fatal.code.as_str(), "output-write-failed");
        assert_eq!(fatal.source.as_deref(), Some("/tmp/input.graph"));
    }

    #[test]
    fn persistent_explain_output_failure_returns_runtime_failure_one_without_fallback_error() {
        let error = GraphCommandError::new(
            GraphCommandErrorCode::OutputWriteFailed,
            "could not write graph explanation report",
            Some("/tmp/canonical.graph".to_owned()),
        );
        let mut writer = PersistentFailWriter;

        // An output I/O failure is a runtime failure, not a usage error: the
        // command surface's exit-code policy reserves 2 for argv-only refusals.
        assert_eq!(explain_error_status(&error, true, &mut writer), 1);
    }

    #[test]
    fn console_error_headline_sanitizes_message_while_json_preserves_it() {
        let message =
            "[trace-not-found] available traces: trace\u{1b}]0;title\u{7}\nforged\u{2028}line";
        let error = GraphCommandError::new(GraphCommandErrorCode::TraceNotFound, message, None);
        let mut text = Vec::new();
        write_error_to(GraphOperation::Visualize, &error, false, &mut text).unwrap();
        let text = String::from_utf8(text).unwrap();
        assert_eq!(text.lines().count(), 1, "{text:?}");
        assert_eq!(
            text,
            "aiperf graph visualize: [trace-not-found] available traces: trace\u{fffd}]0;title\u{fffd}\u{fffd}forged\u{fffd}line\n"
        );
        let mut json = Vec::new();
        write_error_to(GraphOperation::Visualize, &error, true, &mut json).unwrap();
        let value: serde_json::Value = serde_json::from_slice(&json).unwrap();
        assert_eq!(value["schema_version"], "aiperf.graph.error.v1");
        assert_eq!(value["message"], message);
    }

    #[test]
    fn console_reason_sanitizes_control_characters_but_keeps_structure() {
        // The retained chain can embed authored DAG content; the console text
        // must not pass terminal escapes through. Newlines are structural, not
        // a terminal hazard: a decoder's refusal is a multi-line block, and
        // replacing its newlines would corrupt exactly the text the reader
        // needs.
        let long_leaf = "x".repeat(1500);
        let middle = anyhow::anyhow!(long_leaf).context("adapter stage\nsecond line");
        let error = GraphCommandError::with_cause(
            GraphCommandErrorCode::InputLoweringFailed,
            "graph input could not be lowered",
            Some("/tmp/input.graph".to_owned()),
            middle.context("node \u{1b}[31mbad\u{1b}[0m failed"),
        );
        let mut bytes = Vec::new();

        write_error_to(GraphOperation::Validate, &error, false, &mut bytes)
            .expect("console write succeeds");
        let text = String::from_utf8(bytes).expect("console output is UTF-8");

        // The reason continues past its first line when a cause is multi-line.
        let reason = text
            .split_once("reason: ")
            .map(|(_, rest)| rest)
            .expect("console output carries a reason");
        assert!(!reason.contains('\u{1b}'), "no escape survives: {reason}");
        assert!(
            !reason.chars().any(|c| c != '\n' && c.is_control()),
            "no control character but the newline survives: {reason:?}"
        );
        assert!(reason.contains("node \u{fffd}[31mbad\u{fffd}[0m failed"));
        assert!(
            reason.contains("adapter stage\nsecond line"),
            "a multi-line cause keeps its newlines: {reason:?}"
        );
        // No per-cause cap: a single long cause keeps going past 240
        // scalars, and the joined reason is bounded once, as a whole.
        assert!(
            reason.contains(&"x".repeat(500)),
            "one cause is not truncated on its own: {reason}"
        );
        assert!(
            reason.trim_end().ends_with('…'),
            "the overall bound caps the joined reason: {reason}"
        );
        assert!(
            reason.chars().count() <= 1024 + 1,
            "overall reason stays bounded"
        );

        // The JSON envelope is unchanged: stable shape, no cause material.
        let mut json_bytes = Vec::new();
        write_error_to(GraphOperation::Validate, &error, true, &mut json_bytes)
            .expect("JSON write succeeds");
        let json: serde_json::Value =
            serde_json::from_slice(&json_bytes).expect("JSON document parses");
        assert_eq!(json["schema_version"], "aiperf.graph.error.v1");
        assert!(json.get("reason").is_none(), "JSON keeps no reason field");
        assert!(json.get("cause").is_none(), "JSON keeps no cause field");
    }

    #[test]
    fn missing_parent_write_failure_names_the_destination_on_the_console() {
        // The sink context changes the rendered text for a *missing* output
        // directory too: the reason line carries the destination ahead of
        // the errno. The unit test in `visualize` stops at the cause chain, and
        // text mode prints neither the `source` field nor any cause the chain
        // omits, so pin the real console line here.
        let directory = tempfile::tempdir().expect("create output directory");
        let destination = directory.path().join("missing/graph.mmd");
        let error = super::visualize::write_output_atomically(&destination, b"rendered graph")
            .expect_err("a missing output directory must refuse the output");
        assert!(matches!(
            error.code,
            GraphCommandErrorCode::OutputWriteFailed
        ));

        let mut bytes = Vec::new();
        write_error_to(GraphOperation::Visualize, &error, false, &mut bytes)
            .expect("console write succeeds");
        let text = String::from_utf8(bytes).expect("console output is UTF-8");
        let reason = text
            .split_once("reason: ")
            .map(|(_, rest)| rest)
            .expect("console output carries a reason");
        assert!(
            reason.contains(&format!(
                "writing graph visualization output {}",
                destination.display()
            )),
            "the console reason must name the destination, got: {reason}"
        );
        #[cfg(unix)]
        assert!(
            reason.contains("No such file or directory"),
            "the console reason keeps the errno detail, got: {reason}"
        );
    }

    #[test]
    fn sanitize_console_cause_replaces_every_control_character_but_the_newline() {
        use super::sanitize_console_cause;
        let input = "a\u{0}\u{7}\u{8}\u{b}\u{c}\r\n\t\u{1b}\u{7f}z";
        let sanitized = sanitize_console_cause(input);
        assert_eq!(
            sanitized,
            "a\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\n\u{fffd}\u{fffd}\u{fffd}z",
            "the newline is structural and passes through; every other control character is replaced"
        );
        assert_eq!(
            sanitize_console_cause("short"),
            "short",
            "plain text passes through"
        );
        assert_eq!(
            sanitize_console_cause(&"y".repeat(1500)),
            "y".repeat(1500),
            "a cause is not capped on its own; the joined reason is bounded as a whole"
        );
    }

    #[test]
    fn sanitize_console_cause_replaces_format_and_separator_characters() {
        use super::sanitize_console_cause;
        // Zero-width, bidi, and separator characters are invisible or
        // layout-hostile on a terminal but are not Cc control characters.
        let input = "a\u{200B}\u{202E}\u{2066}\u{2028}\u{2029}\u{00AD}\u{FEFF}\u{E0001}z";
        let sanitized = sanitize_console_cause(input);
        assert_eq!(
            sanitized,
            "a\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}z"
        );
        // Ordinary printable text — including non-Latin scripts and normal
        // punctuation — passes through untouched.
        assert_eq!(
            sanitize_console_cause("héllo 世界 — «quoted»"),
            "héllo 世界 — «quoted»"
        );
    }

    #[test]
    fn sanitize_console_cause_replaces_guarded_unassigned_default_ignorables() {
        for value in std::iter::once(0x2065).chain(0xE0000..=0xE001F) {
            let character = char::from_u32(value).expect("valid scalar");
            assert_eq!(
                super::sanitize_console_cause(&format!("a{character}b")),
                "a\u{fffd}b"
            );
        }
    }

    /// The profile's own `seed` is the plan's root, so the graph `--seed` flag
    /// has nothing to steer for this source. It is refused rather than
    /// silently ignored — a run that looked seeded but was not would be a
    /// reproducibility claim the artifact cannot support.
    #[test]
    fn an_explicit_graph_seed_is_refused_for_generated_agent_only() {
        let mut args = common_args("generated_agent");
        refuse_generated_agent_seed(&args).expect("an omitted seed is accepted");

        // `--seed 0` is the lowering default's value but still an explicit
        // request the profile would silently override, so it is refused too.
        args.seed = Some(0);
        refuse_generated_agent_seed(&args).expect_err("an explicit --seed 0 is refused");

        args.seed = Some(42);
        let error = refuse_generated_agent_seed(&args).expect_err("a non-default seed is refused");
        assert_eq!(error.code, GraphCommandErrorCode::OptionNotApplicable);
        assert!(
            error.message.contains("--seed does not apply"),
            "{}",
            error.message
        );
        assert!(
            error.message.contains("generated_agent"),
            "the refusal names the format: {}",
            error.message
        );
        assert!(
            error.message.contains("`seed`"),
            "the refusal names the profile's own field instead of leaving the user \
             with no way to seed the plan: {}",
            error.message
        );

        // Every other format keeps the flag: `--seed` is how those plans are
        // made reproducible, so this is the source's refusal and not the
        // command's.
        for format in [
            "dag_jsonl",
            "conditional_graph",
            "weka_trace",
            "agent_recording",
        ] {
            let mut args = common_args(format);
            args.seed = Some(42);
            refuse_generated_agent_seed(&args)
                .unwrap_or_else(|error| panic!("{format}: {}", error.message));
        }
    }

    #[test]
    fn export_plan_refuses_a_duration_bounded_profile_before_writing() {
        let dir = tempfile::tempdir().unwrap();
        let profile = dir.path().join("duration.toml");
        std::fs::write(
            &profile,
            "schema_version = 5\n[load]\nconcurrent_sessions = 2\nduration_minutes = 1.0\n",
        )
        .unwrap();
        let output = dir.path().join("plan");
        let error = export_plan(&ExportPlanArgs {
            profile,
            output: output.clone(),
        })
        .expect_err("a duration-bounded profile has no finite plan to export");
        assert_eq!(error.code, GraphCommandErrorCode::InputLoweringFailed);
        assert!(
            error
                .message
                .contains("cannot export a duration-bounded stream"),
            "{}",
            error.message
        );
        assert!(!output.exists(), "nothing is written for a refused plan");
    }

    #[test]
    fn export_plan_refuses_an_existing_export_as_an_output_write_failure() {
        let dir = tempfile::tempdir().unwrap();
        let profile = dir.path().join("streams.toml");
        std::fs::write(
            &profile,
            "schema_version = 5\n[load]\nnum_sessions = 2\nconcurrent_sessions = 1\n",
        )
        .unwrap();
        let args = ExportPlanArgs {
            profile,
            output: dir.path().join("plan"),
        };
        export_plan(&args).expect("the first export succeeds");
        let summary = std::fs::read(args.output.join("plan-summary.json")).unwrap();
        let error = export_plan(&args).expect_err("a second export must not overwrite the first");
        assert_eq!(error.code, GraphCommandErrorCode::OutputWriteFailed);
        assert_eq!(
            std::fs::read(args.output.join("plan-summary.json")).unwrap(),
            summary
        );
    }

    /// `--output` is an operator-supplied directory path, and a Unix directory
    /// name may contain an ESC, a BEL or a newline. The completion line is one
    /// line of a line-oriented report, so the echo must not drive the reader's
    /// terminal or forge a second line — including one that reads like a
    /// passing verdict. The authored path is still named, with the hazard
    /// replaced, so the operator can tell which directory was written.
    #[test]
    fn export_completion_line_neutralizes_an_authored_output_directory() {
        const AUTHORED: &str = "plan\u{1b}[2J\u{1b}]0;pwned\u{7}\nOK: 0 errors, 0 warning(s).";
        let line = export_completion_line(3, std::path::Path::new(AUTHORED));

        assert!(
            !line.contains('\u{1b}'),
            "an authored escape sequence reached the console: {line:?}"
        );
        assert!(
            !line.contains('\u{7}'),
            "an authored BEL reached the console: {line:?}"
        );
        assert!(
            !line.lines().any(|printed| printed.starts_with("OK:")),
            "an authored newline forged a verdict line: {line:?}"
        );
        assert_eq!(
            line.lines().count(),
            1,
            "the completion report must stay one line: {line:?}"
        );
        assert!(
            line.contains("plan\u{FFFD}[2J"),
            "the authored directory must still be named with the hazard replaced: {line:?}"
        );
        assert!(
            line.ends_with('\n'),
            "the completion line keeps its trailing newline: {line:?}"
        );
    }

    #[test]
    fn export_completion_line_names_an_ordinary_directory_verbatim() {
        let line = export_completion_line(2, std::path::Path::new("/tmp/plan"));
        assert_eq!(line, "exported 2 trees to /tmp/plan\n");
    }
}
