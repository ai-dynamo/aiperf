// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-command canonical option declarations for the commands this host
//! owns (`chat`, `speed-bench-report`, `analyze-trace`, `compare`, `metrics`,
//! `plugins` and the controller's private surface); the generated
//! `Canonical<Command>Args` fragment is what the command parses. `synthesize`
//! and `validate` declare theirs in `crate::tools::canonical_options`, beside their parsers.

use std::path::PathBuf;

use aiperf_core::canonical_options;

canonical_options! {
    owner = chat;
    about = "Chat with an OpenAI-compatible endpoint";

    /// `--model`: Model name to request (required).
    #[option(
        cli(
            long = "model",
            order = 1,
            short = 'm',
            help = "Model name to request (required)",
        ),
    )]
    model: String;

    /// `--url`: Endpoint base URL [default: http://localhost:8000].
    #[option(
        cli(
            long = "url",
            order = 2,
            short = 'u',
            help = "Endpoint base URL [default: http://localhost:8000]",
        ),
    )]
    url: String;

    /// `--quick`: Send one message and exit (default: interactive).
    #[option(
        cli(
            long = "quick",
            allow_hyphen_values = true,
            order = 3,
            short = 'q',
            value_name = "MESSAGE",
            help = "Send one message and exit (default: interactive)",
        ),
    )]
    quick: String;

    /// `--system-prompt`: System prompt prepended to the conversation.
    #[option(
        cli(
            long = "system-prompt",
            allow_hyphen_values = true,
            order = 4,
            value_name = "PROMPT",
            help = "System prompt prepended to the conversation",
        ),
    )]
    system_prompt: String;

    /// `--history`: Keep conversation history across turns (default).
    #[option(
        cli(
            long = "history",
            order = 5,
            shape = switch,
            negation = "no-history",
            negation_overrides = true,
            negation_help = "Send every turn without conversation history",
            help = "Keep conversation history across turns (default)",
        ),
    )]
    history: bool;

    /// `--api-key`: Bearer token (default: OPENAI_API_KEY, if set).
    #[option(
        cli(
            long = "api-key",
            allow_hyphen_values = true,
            order = 6,
            value_name = "KEY",
            help = "Bearer token (default: OPENAI_API_KEY, if set)",
        ),
    )]
    api_key: String;

    /// `--tokenizer`: Tokenizer for token counting (default: the model name).
    #[option(
        cli(
            long = "tokenizer",
            allow_hyphen_values = true,
            order = 7,
            help = "Tokenizer for token counting (default: the model name)",
        ),
    )]
    tokenizer: String;
}

canonical_options! {
    owner = speed_bench_report;
    about = "Build a SPEED-Bench report from aiperf run directories";

    /// `--paths`: Run directories (or parent directories) to scan.
    #[option(
        cli(
            long = "paths",
            order = 1,
            positional = true,
            shape = repeated,
            value_name = "PATHS",
            help = "Run directories (or parent directories) to scan; also bindable by name: --paths PATH (one value per occurrence, repeatable, = form accepted, a JSON list of strings contributes every element) or --empty-paths (explicit empty list, =true/=false accepted); named and positional forms do not mix",
        ),
    )]
    paths: Vec<PathBuf>;

    /// `--output`: CSV output path [default: speed_bench_report.csv].
    #[option(
        cli(
            long = "output",
            order = 2,
            value_name = "PATH",
            help = "CSV output path [default: speed_bench_report.csv]",
        ),
    )]
    output: PathBuf;

    /// `--format`: Output format: csv, table, or both [default: both].
    #[option(
        cli(
            long = "format",
            order = 3,
            help = "Output format: csv, table, or both [default: both]",
        ),
    )]
    format: String;

    /// `--metric`: Metric to report: accept_length, accept_rate, or throughput [default: accept_length].
    #[option(
        cli(
            long = "metric",
            order = 4,
            help = "Metric to report: accept_length, accept_rate, or throughput [default: accept_length]",
        ),
    )]
    metric: String;

    /// `--source`: Acceptance evidence source: auto, records, summary, or server [default: auto].
    #[option(
        cli(
            long = "source",
            order = 5,
            help = "Acceptance evidence source: auto, records, summary, or server [default: auto]",
        ),
    )]
    source: String;
}

canonical_options! {
    owner = analyze_trace;
    about = "Analyze a recorded request trace";
    after_help = "Positional arguments bind in declaration order, skipping keyword-specified slots; a positional bound past a keyword-specified slot (or with no slot left) is rejected.";

    /// `--positionals`: INPUT_FILE, then optional BLOCK_SIZE and OUTPUT_FILE; positionals bind in order, skipping keyword-specified slots.
    #[option(
        cli(
            long = "positionals",
            order = 1,
            positional = true,
            shape = repeated,
            value_name = "INPUT_FILE [BLOCK_SIZE] [OUTPUT_FILE]",
            help = "INPUT_FILE, then optional BLOCK_SIZE and OUTPUT_FILE; positionals bind in order, skipping keyword-specified slots",
        ),
    )]
    positionals: Vec<String>;

    /// `--input-file`: Recorded trace file to analyze (long form of the first positional).
    #[option(
        cli(
            long = "input-file",
            order = 2,
            help = "Recorded trace file to analyze (long form of the first positional)",
        ),
    )]
    input_file: PathBuf;

    /// `--block-size`: Token count per trace hash block; scales prefix-reuse statistics from blocks to tokens [default: 512].
    #[option(
        cli(
            long = "block-size",
            allow_hyphen_values = true,
            order = 3,
            value_name = "N",
            value_parser = crate::analyze_trace::parse_block_size_flag,
            help = "Token count per trace hash block; scales prefix-reuse statistics from blocks to tokens [default: 512]",
        ),
    )]
    block_size: i64;

    /// `--output-file`: Also write the analysis report as JSON to this path (long form of the third positional).
    #[option(
        cli(
            long = "output-file",
            order = 4,
            help = "Also write the analysis report as JSON to this path (long form of the third positional)",
        ),
    )]
    output_file: PathBuf;
}

canonical_options! {
    owner = compare;
    about = "Compare two AIPerf result summaries metric by metric";
    after_help = "Verdicts follow each metric's catalog direction (larger- or\nsmaller-is-better). A performance verdict is emitted only when the two\nsummaries establish equivalent work. Proved workload differences report\n\"workload mismatch\"; missing, sparse, or content-unbound evidence reports\n\"workload unknown\". Directional \"better\"/\"worse\" rows become\n\"run incomplete\" for cancelled, incomplete, or unverifiable runs, or\n\"run invalid\" when runtime submission-invalid reasons are declared. \"same\",\nneutral (blank), \"not comparable\", \"unavailable\", and \"unit mismatch\" rows\nsurvive unchanged. Run status and metrics that cannot be compared are disclosed\nafter the table. Raw values, deltas, and percent changes remain visible.\nRun-level bookkeeping metrics (durations, request counts, token/energy\ntotals, concurrency) and the run-volume stats (--stat sum, --stat count)\nreport \"not comparable\": their magnitudes reflect the run's load, not its\nquality. Workload-shape metrics (images per request, audio duration, input\nsequence length, byte and chunk counts, GPU power) report no verdict: they\ndescribe what the run asked for, not how well it was served.";

    /// `--files`: AIPerf summary export files (profile_export_aiperf.json) or run artifact directories containing one.
    #[option(
        cli(
            long = "files",
            order = 1,
            positional = true,
            shape = repeated,
            value_name = "SUMMARY",
            help = "AIPerf summary export files (profile_export_aiperf.json) or run artifact directories containing one",
        ),
    )]
    files: Vec<PathBuf>;

    /// `--stat`: Summary stat key to diff (for example avg, min, max, p90, p99) [default: avg].
    #[option(
        cli(
            long = "stat",
            order = 2,
            help = "Summary stat key to diff (for example avg, min, max, p90, p99) [default: avg]",
        ),
    )]
    stat: String;
}

canonical_options! {
    owner = metrics_list;
    about = "List every registered metric definition";

    /// `--markdown`: Emit a docs-ready Markdown table.
    #[option(
        cli(
            long = "markdown",
            order = 1,
            shape = switch,
            help = "Emit a docs-ready Markdown table",
        ),
    )]
    markdown: bool;
}

canonical_options! {
    owner = metrics_describe;
    about = "Print one metric definition's fields";

    /// `--id`: Metric id to describe: a namespaced id, a bare aiperf id, or a
    /// row name the dataset-analysis CSV emits.
    #[option(
        cli(
            long = "id",
            order = 1,
            positional = true,
            value_name = "ID",
            help = "Metric id to describe: a namespaced id (for example aiperf.time_to_first_token or analyzer.isl), a bare aiperf id (request_latency), or a row name the dataset-analysis CSV emits (isl, turn0_isl, conv[a]_osl), with or without the analyzer. prefix",
        ),
    )]
    id: String;
}

canonical_options! {
    owner = plugins_list;
    about = "List registered plugins, optionally restricted to one category";

    /// `--category`: Restrict the listing to one plugin category (singular or
    /// plural, case- and dash/underscore-insensitive).
    #[option(
        cli(
            long = "category",
            order = 1,
            positional = true,
            value_name = "CATEGORY",
            help = "Restrict the listing to one plugin category (singular or plural, \
                    case- and dash/underscore-insensitive)",
        ),
    )]
    category: String;

    /// `--markdown`: Emit a docs-ready Markdown table.
    #[option(
        cli(
            long = "markdown",
            order = 2,
            shape = switch,
            help = "Emit a docs-ready Markdown table",
        ),
    )]
    markdown: bool;
}

canonical_options! {
    owner = controller;
    about = "Run the distributed controller role (internal)";
    after_help = "This role is launched by the Kubernetes operator or `aiperf slurm run`.";

    /// `--benchmark-run`: Mounted canonical BenchmarkRun JSON for this run.
    #[option(
        cli(
            long = "benchmark-run",
            order = 1,
            value_name = "PATH",
            help = "Mounted canonical BenchmarkRun JSON for this run",
        ),
    )]
    benchmark_run: PathBuf;

    /// Direct-mode terminal API retention window, supplied by the native renderer.
    #[option(cli(long = "retain-results-seconds", order = 2, hidden = true,
        help = "Retain the terminal controller API until shutdown or this deadline"))]
    retain_results_seconds: u64;

    /// Private lifecycle volume, separate from user-authored result artifacts.
    #[option(cli(long = "direct-results-root", order = 3, hidden = true,
        help = "Private direct-results lifecycle volume"))]
    direct_results_root: PathBuf;

    /// Downward-API Pod UID used to fence post-collection shutdown requests.
    #[option(cli(long = "controller-pod-uid", order = 4, hidden = true,
        help = "Controller Pod incarnation for shutdown fencing"))]
    controller_pod_uid: String;
}
