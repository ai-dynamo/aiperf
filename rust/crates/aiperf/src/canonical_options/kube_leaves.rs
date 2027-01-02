// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf kube` leaf canonical option declarations.
//!
//! Each `kube_<leaf>` block declares one management subcommand's flags; the
//! generated `CanonicalKube<Leaf>Args` fragment is what `crate::kube` parses.

use aiperf_core::canonical_options;

use crate::kube::deploy::ImagePullPolicy;

canonical_options! {
    owner = kube_shutdown;

    /// Positional benchmark job ID.
    #[option(cli(long = "job", positional = true, value_name = "JOB_ID", conflicts_with = "job_id", order = 0, help = "Benchmark job ID"))]
    job: String;

    /// `--job-id`: Benchmark job to shut down.
    #[option(
        cli(long = "job-id", order = 1, help = "Benchmark job ID (defaults to the last Kubernetes benchmark)"),
    )]
    job_id: String;

    /// `--namespace`: Namespace of the job.
    #[option(
        cli(long = "namespace", short = 'n', order = 2, help = "Kubernetes namespace of the job"),
    )]
    namespace: String;

    /// `--ignore-not-found`: Succeed when no controller pod exists.
    #[option(
        cli(long = "ignore-not-found", order = 3, shape = switch, help = "Succeed when the job has no controller pod"),
    )]
    ignore_not_found: bool;

    /// `--kubeconfig`: Path to the kubeconfig file.
    #[option(
        cli(
            long = "kubeconfig",
            order = 4,
            help = "Path to the kubeconfig file",
        ),
    )]
    kubeconfig: String;

    /// `--kube-context`: Kubeconfig context to use.
    #[option(
        cli(
            long = "kube-context",
            order = 5,
            help = "Kubeconfig context to use",
        ),
    )]
    kube_context: String;

    /// `--local-port`: Local forwarding port; only 0 is accepted (native
    /// shutdown sends the request over the Kubernetes API and binds no local
    /// socket, so every non-zero value is refused).
    ///
    /// The oracle declares this flag (`shutdown.py`: `--local-port`, default
    /// 0) and every sibling leaf that had a forwarding port accepts it and
    /// refuses a non-zero value with an explanation (`attach`, `results`).
    /// Omitting it here made the oracle's documented invocation
    /// `aiperf kube shutdown --local-port 0` fail with a bare clap
    /// "unexpected argument" instead of that explanation.
    #[option(cli(long = "local-port", order = 6, help = "Local forwarding port; only 0 (automatic) is accepted: native shutdown sends the request over the Kubernetes API and binds no local socket"))]
    local_port: u16;
}

canonical_options! {
    owner = kube_attach;

    /// `--port`: Local forwarding port; only 0 is accepted (native forwarding
    /// needs no socket, so `attach` refuses every non-zero value).
    #[option(cli(long = "port", short = 'p', order = 6, help = "Local forwarding port; only 0 (automatic) is accepted: native attach streams the controller over the Kubernetes API and binds no local socket"))]
    port: u16;

    /// `--variation`: Select one sweep child variation.
    #[option(cli(long = "variation", short = 'v', order = 7, help = "Sweep child variation index (0..199)"))]
    variation: u16;

    /// `--trial`: Select a trial within a variation.
    #[option(cli(long = "trial", short = 't', order = 8, help = "Sweep child trial index (0..9); requires --variation"))]
    trial: u8;

    /// Positional benchmark job ID.
    #[option(cli(long = "job", positional = true, value_name = "JOB_ID", conflicts_with = "job_id", order = 0, help = "Benchmark job ID"))]
    job: String;

    /// `--job-id`: Benchmark job to attach to.
    #[option(
        cli(long = "job-id", order = 1, help = "Benchmark job ID (defaults to the last Kubernetes benchmark)"),
    )]
    job_id: String;

    /// `--namespace`: Namespace of the job.
    #[option(
        cli(long = "namespace", short = 'n', order = 2, help = "Kubernetes namespace of the job"),
    )]
    namespace: String;

    /// `--ignore-not-found`: Succeed when no controller pod exists.
    #[option(
        cli(long = "ignore-not-found", order = 3, shape = switch, help = "Succeed when the job has no controller pod"),
    )]
    ignore_not_found: bool;

    /// `--kubeconfig`: Path to the kubeconfig file.
    #[option(
        cli(
            long = "kubeconfig",
            order = 4,
            help = "Path to the kubeconfig file",
        ),
    )]
    kubeconfig: String;

    /// `--kube-context`: Kubeconfig context to use.
    #[option(
        cli(
            long = "kube-context",
            order = 5,
            help = "Kubeconfig context to use",
        ),
    )]
    kube_context: String;
}

canonical_options! {
    owner = kube_dashboard;

    /// `--operator-namespace`: Namespace of the AIPerf operator.
    #[option(
        cli(
            long = "operator-namespace",
            order = 1,
            help = "Namespace of the AIPerf operator",
        ),
    )]
    operator_namespace: String;

    /// `--port`: Local port for the dashboard port-forward.
    #[option(
        cli(
            long = "port",
            order = 2,
            value_parser = crate::kube::parse_dashboard_port,
            help = "Local port for the dashboard port-forward",
        ),
    )]
    port: u16;

    /// `--no-browser`: Print the URL instead of opening a browser.
    #[option(
        cli(
            long = "no-browser",
            order = 3,
            shape = switch,
            help = "Print the URL instead of opening a browser",
        ),
    )]
    no_browser: bool;

    /// `--kubeconfig`: Path to the kubeconfig file.
    #[option(
        cli(
            long = "kubeconfig",
            order = 4,
            help = "Path to the kubeconfig file",
        ),
    )]
    kubeconfig: String;

    /// `--kube-context`: Kubeconfig context to use.
    #[option(
        cli(
            long = "kube-context",
            order = 5,
            help = "Kubeconfig context to use",
        ),
    )]
    kube_context: String;
}

canonical_options! {
    owner = kube_results;

    /// Positional benchmark job ID or sweep name.
    #[option(cli(long = "job", positional = true, value_name = "JOB_ID", conflicts_with = "job_id", order = 0, help = "Benchmark job ID or sweep name"))]
    job: String;

    /// `--job-id`: Benchmark job ID (defaults to the last Kubernetes benchmark).
    #[option(
        cli(
            long = "job-id",
            order = 1,
            help = "Benchmark job ID (defaults to the last Kubernetes benchmark)",
        ),
    )]
    job_id: String;

    /// `--namespace`: Kubernetes namespace of the job.
    #[option(
        cli(
            long = "namespace",
            order = 2,
            short = 'n',
            help = "Kubernetes namespace of the job",
        ),
    )]
    namespace: String;

    /// `--operator-namespace`: Namespace of the AIPerf operator.
    #[option(
        cli(
            long = "operator-namespace",
            order = 3,
            help = "Namespace of the AIPerf operator",
        ),
    )]
    operator_namespace: String;

    /// `--run`: Result run epoch to download (defaults to the latest).
    #[option(
        cli(
            long = "run",
            order = 4,
            help = "Result run epoch to download (defaults to the latest)",
        ),
    )]
    run: String;

    /// `--output`: Directory to download results into.
    #[option(
        cli(
            long = "output",
            order = 5,
            short = 'o',
            help = "Directory to download results into",
        ),
    )]
    output: String;

    /// `--summary-only`: Download only the summary exports.
    #[option(
        cli(
            long = "summary-only",
            order = 6,
            shape = switch,
            overrides_with = "all",
            help = "Download only the summary exports",
        ),
    )]
    summary_only: bool;

    /// `--all`: Download every result artifact (default).
    #[option(
        cli(
            long = "all",
            order = 7,
            shape = switch,
            short = 'a',
            overrides_with = "summary_only",
            help = "Download every result artifact (default)",
        ),
    )]
    all: bool;

    /// `--from-pods`: Copy results directly from the job's pods instead of the results API.
    #[option(
        cli(
            long = "from-pods",
            order = 8,
            shape = switch,
            negation = "no-from-pods",
            negation_overrides = true,
            help = "Copy results directly from the job's pods instead of the results API",
        ),
    )]
    from_pods: bool;

    /// `--shutdown`: Shut the controller down after a pod-backed download.
    #[option(
        cli(
            long = "shutdown",
            order = 9,
            shape = switch,
            negation = "no-shutdown",
            negation_overrides = true,
            help = "Shut the controller down after a pod-backed download",
        ),
    )]
    shutdown: bool;

    /// `--kubeconfig`: Path to the kubeconfig file.
    #[option(
        cli(
            long = "kubeconfig",
            order = 10,
            help = "Path to the kubeconfig file",
        ),
    )]
    kubeconfig: String;

    /// `--kube-context`: Kubeconfig context to use.
    #[option(
        cli(
            long = "kube-context",
            order = 11,
            help = "Kubeconfig context to use",
        ),
    )]
    kube_context: String;

    /// `--variation`: Select one sweep child variation.
    #[option(cli(long = "variation", short = 'v', order = 12, help = "Sweep child variation index (0..199)"))]
    variation: u16;

    /// `--trial`: Select a trial within the variation.
    #[option(cli(long = "trial", short = 't', order = 13, help = "Sweep child trial index (0..9); requires --variation"))]
    trial: u8;

    /// `--port`: Local forwarding port hint; only 0 is accepted (native
    /// forwarding needs no local socket, so `results` refuses every non-zero
    /// value).
    #[option(cli(long = "port", order = 14, help = "Local forwarding port; only 0 (automatic) is accepted: native results retrieval reads the operator results Service over the Kubernetes API and binds no local socket"))]
    port: u16;
}

canonical_options! {
    owner = kube_results_list_runs;

    /// `--preview`: Annotate runs with the read-only retention decision.
    #[option(cli(long = "preview", shape = switch, order = 7, help = "Show which runs current retention settings would reap (read-only)"))]
    preview: bool;

    /// `--variation`: Select one sweep child variation.
    #[option(cli(long = "variation", short = 'v', order = 8, help = "Sweep child variation index (0..199)"))]
    variation: u16;

    /// `--trial`: Select a trial within a variation.
    #[option(cli(long = "trial", short = 't', order = 9, help = "Sweep child trial index (0..9); requires --variation"))]
    trial: u8;

    /// Positional benchmark job ID or sweep name.
    #[option(cli(long = "job", positional = true, value_name = "JOB_ID", conflicts_with = "job_id", order = 0, help = "Benchmark job ID or sweep name"))]
    job: String;

    /// `--job-id`: Benchmark job ID (defaults to the last Kubernetes benchmark).
    #[option(
        cli(
            long = "job-id",
            order = 1,
            help = "Benchmark job ID (defaults to the last Kubernetes benchmark)",
        ),
    )]
    job_id: String;

    /// `--namespace`: Kubernetes namespace of the job.
    #[option(
        cli(
            long = "namespace",
            order = 2,
            short = 'n',
            help = "Kubernetes namespace of the job",
        ),
    )]
    namespace: String;

    /// `--operator-namespace`: Namespace of the AIPerf operator.
    #[option(
        cli(
            long = "operator-namespace",
            order = 3,
            help = "Namespace of the AIPerf operator",
        ),
    )]
    operator_namespace: String;

    /// `--output`: Output format: text or json.
    #[option(
        cli(
            long = "output",
            order = 4,
            short = 'o',
            help = "Output format: text or json",
        ),
    )]
    output: String;

    /// `--kubeconfig`: Path to the kubeconfig file.
    #[option(
        cli(
            long = "kubeconfig",
            order = 5,
            help = "Path to the kubeconfig file",
        ),
    )]
    kubeconfig: String;

    /// `--kube-context`: Kubeconfig context to use.
    #[option(
        cli(
            long = "kube-context",
            order = 6,
            help = "Kubeconfig context to use",
        ),
    )]
    kube_context: String;
}

canonical_options! {
    owner = kube_logs;

    /// `--job`: Benchmark job ID (alternative to --job-id).
    #[option(
        cli(
            long = "job",
            order = 1,
            positional = true,
            value_name = "JOB_ID",
            conflicts_with = "job_id",
            help = "Benchmark job ID (alternative to --job-id)",
        ),
    )]
    job: String;

    /// `--job-id`: Benchmark job ID (defaults to the last Kubernetes benchmark).
    #[option(
        cli(
            long = "job-id",
            order = 2,
            help = "Benchmark job ID (defaults to the last Kubernetes benchmark)",
        ),
    )]
    job_id: String;

    /// `--namespace`: Kubernetes namespace of the job.
    #[option(
        cli(
            long = "namespace",
            order = 3,
            short = 'n',
            help = "Kubernetes namespace of the job",
        ),
    )]
    namespace: String;

    /// `--pod`: Pod to read logs from.
    #[option(
        cli(
            long = "pod",
            order = 4,
            help = "Pod to read logs from",
        ),
    )]
    pod: String;

    /// `--container`: Container to read logs from.
    #[option(
        cli(
            long = "container",
            order = 5,
            help = "Container to read logs from",
        ),
    )]
    container: String;

    /// `--follow`: Stream logs as they are written; cannot be combined with
    /// `--output`.
    #[option(
        cli(
            long = "follow",
            order = 6,
            shape = switch,
            short = 'f',
            negation = "no-follow",
            negation_overrides = true,
            help = "Stream logs as they are written; cannot be combined with --output",
        ),
    )]
    follow: bool;

    /// `--tail`: Number of trailing lines to show.
    #[option(
        cli(
            long = "tail",
            allow_hyphen_values = true,
            order = 7,
            value_parser = crate::kube::parse_tail_lines,
            help = "Number of trailing lines to show",
        ),
    )]
    tail: i64;

    /// `--previous`: Show logs of the previous container instance.
    #[option(
        cli(
            long = "previous",
            order = 8,
            shape = switch,
            negation = "no-previous",
            negation_overrides = true,
            help = "Show logs of the previous container instance",
        ),
    )]
    previous: bool;

    /// `--timestamps`: Prefix each line with its timestamp.
    #[option(
        cli(
            long = "timestamps",
            order = 9,
            shape = switch,
            negation = "no-timestamps",
            negation_overrides = true,
            help = "Prefix each line with its timestamp",
        ),
    )]
    timestamps: bool;

    /// `--prefix`: Prefix each line with its pod and container.
    #[option(
        cli(
            long = "prefix",
            order = 10,
            shape = switch,
            negation = "no-prefix",
            negation_overrides = true,
            help = "Prefix each line with its pod and container",
        ),
    )]
    prefix: bool;

    /// `--output`: Directory to write per-pod log files into; cannot be
    /// combined with `--follow`.
    #[option(
        cli(
            long = "output",
            order = 11,
            short = 'o',
            help = "Directory to write per-pod log files into; cannot be combined with --follow",
        ),
    )]
    output: std::path::PathBuf;

    /// `--variation`: Sweep child variation to read logs from.
    #[option(
        cli(
            long = "variation",
            order = 12,
            short = 'v',
            help = "Sweep child variation to read logs from",
        ),
    )]
    variation: u16;

    /// `--trial`: Sweep child trial to read logs from; requires `--variation`.
    #[option(
        cli(
            long = "trial",
            order = 13,
            short = 't',
            help = "Sweep child trial to read logs from; requires --variation",
        ),
    )]
    trial: u8;

    /// `--ignore-not-found`: Succeed when the job or sweep child does not exist.
    #[option(
        cli(
            long = "ignore-not-found",
            order = 14,
            shape = switch,
            negation = "no-ignore-not-found",
            negation_overrides = true,
            help = "Succeed when the job or sweep child does not exist",
        ),
    )]
    ignore_not_found: bool;

    /// `--kubeconfig`: Path to the kubeconfig file.
    #[option(
        cli(
            long = "kubeconfig",
            order = 15,
            help = "Path to the kubeconfig file",
        ),
    )]
    kubeconfig: String;

    /// `--kube-context`: Kubeconfig context to use.
    #[option(
        cli(
            long = "kube-context",
            order = 16,
            help = "Kubeconfig context to use",
        ),
    )]
    kube_context: String;
}

canonical_options! {
    owner = kube_debug;

    /// `--namespace`: Kubernetes namespace to inspect.
    #[option(
        cli(
            long = "namespace",
            order = 1,
            short = 'n',
            help = "Kubernetes namespace to inspect",
        ),
    )]
    namespace: String;

    /// `--all-namespaces`: Inspect every namespace.
    #[option(
        cli(
            long = "all-namespaces",
            order = 2,
            shape = switch,
            short = 'A',
            help = "Inspect every namespace",
        ),
    )]
    all_namespaces: bool;

    /// `--job-id`: Restrict to one benchmark job.
    #[option(
        cli(
            long = "job-id",
            order = 3,
            short = 'j',
            help = "Restrict to one benchmark job",
        ),
    )]
    job_id: String;

    /// `--output`: Output format (json).
    #[option(
        cli(
            long = "output",
            order = 4,
            short = 'o',
            value_parser = crate::kube::parse_json_format,
            help = "Output format (json)",
        ),
    )]
    output: String;

    /// `--verbose`: Include status and conditions.
    #[option(
        cli(
            long = "verbose",
            order = 5,
            shape = switch,
            short = 'v',
            help = "Include status and conditions",
        ),
    )]
    verbose: bool;

    /// `--kubeconfig`: Path to the kubeconfig file.
    #[option(
        cli(
            long = "kubeconfig",
            order = 6,
            help = "Path to the kubeconfig file",
        ),
    )]
    kubeconfig: String;

    /// `--kube-context`: Kubeconfig context to use.
    #[option(
        cli(
            long = "kube-context",
            order = 7,
            help = "Kubeconfig context to use",
        ),
    )]
    kube_context: String;

    /// `--variation`: Select one sweep child variation. Long form only: `-v`
    /// is `--verbose` on this leaf, exactly as in the oracle (`debug.py` at
    /// `a56e9873`, whose help says "Note: -v is reserved for --verbose; use
    /// the long form here").
    #[option(cli(long = "variation", order = 8, help = "Sweep child variation index (0..199); requires --job-id"))]
    variation: u16;

    /// `--trial`: Select a trial within the variation.
    #[option(cli(long = "trial", short = 't', order = 9, help = "Sweep child trial index (0..9); requires --variation"))]
    trial: u8;
}

canonical_options! {
    owner = kube_preflight;

    /// `--namespace`: Kubernetes namespace to check.
    #[option(
        cli(
            long = "namespace",
            order = 1,
            short = 'n',
            help = "Kubernetes namespace to check",
        ),
    )]
    namespace: String;

    /// `--output`: Output format: text or json.
    #[option(
        cli(
            long = "output",
            order = 2,
            short = 'o',
            value_parser = crate::kube::parse_text_or_json,
            help = "Output format: text or json",
        ),
    )]
    output: String;

    /// `--config`: Planned Config-v2 or AIPerfJob input to check before submission.
    #[option(cli(long = "config", short = 'f', order = 3,
        help = "Planned Config-v2 or AIPerfJob input (no resources are created)"))]
    config: String;

    /// `--image`: Override the planned workload image.
    #[option(cli(long = "image", short = 'i', order = 4, help = "Image to verify (no config required)"))]
    image: String;

    /// `--image-pull-secret`: Registry pull Secret (repeatable).
    #[option(cli(long = "image-pull-secrets", visible_aliases = ["image-pull-secret"], order = 8, shape = repeated, action = Append, help = "Registry pull Secret to verify (repeatable)"))]
    image_pull_secrets: Vec<String>;

    /// `--secret`: Referenced Secret (repeatable).
    #[option(cli(long = "secrets", visible_aliases = ["secret"], order = 9, shape = repeated, action = Append, help = "Referenced Secret to verify (repeatable)"))]
    secrets: Vec<String>;

    /// `--endpoint-url`: Endpoint URL to test.
    #[option(cli(long = "endpoint-url", short = 'e', order = 10, help = "Endpoint URL to test"))]
    endpoint_url: String;

    /// `--workers`: Planned worker count (default 1).
    #[option(cli(long = "workers", short = 'w', order = 11, help = "Planned worker count (default 1)"))]
    workers: u32;

    /// `--node-selector`: JSON labels or repeated key=value entries.
    #[option(cli(long = "node-selector", order = 12, shape = repeated, num_args = 1.., action = Append, help = "JSON labels or repeated key=value entries"))]
    node_selector: Vec<String>;

    /// `--tolerations`: JSON toleration objects or arrays.
    #[option(cli(long = "tolerations", order = 13, shape = repeated, num_args = 1.., action = Append, help = "JSON toleration objects or arrays"))]
    tolerations: Vec<String>;

    /// `--mode`: Submission permissions to check: operator or direct.
    #[option(cli(long = "mode", order = 5,
        value_parser = crate::kube::parse_preflight_mode,
        help = "Submission mode to check: operator or direct (default: operator)"))]
    mode: String;

    /// `--kubeconfig`: Path to the kubeconfig file.
    #[option(
        cli(
            long = "kubeconfig",
            order = 6,
            help = "Path to the kubeconfig file",
        ),
    )]
    kubeconfig: String;

    /// `--kube-context`: Kubeconfig context to use.
    #[option(
        cli(
            long = "kube-context",
            order = 7,
            help = "Kubeconfig context to use",
        ),
    )]
    kube_context: String;
}

canonical_options! {
    owner = kube_cleanup;

    /// `--namespace`: Kubernetes namespace to clean up.
    #[option(
        cli(
            long = "namespace",
            order = 1,
            short = 'n',
            help = "Kubernetes namespace to clean up",
        ),
    )]
    namespace: String;

    /// `--manifest-dry-run`: Print the cleanup plan without acting.
    #[option(
        cli(
            long = "manifest-dry-run",
            order = 2,
            shape = switch,
            help = "Print the cleanup plan without acting",
        ),
    )]
    manifest_dry_run: bool;

    /// `--dry-run`: Use --manifest-dry-run.
    #[option(
        cli(
            long = "dry-run",
            order = 3,
            shape = switch,
            hidden = true,
            help = "Use --manifest-dry-run",
        ),
    )]
    dry_run: bool;

    /// `--all`: Clean up every workload, not only terminal ones.
    #[option(
        cli(
            long = "all",
            order = 4,
            shape = switch,
            short = 'a',
            negation = "no-all",
            help = "Clean up every workload, not only terminal ones",
        ),
    )]
    all: bool;

    /// `--force`: Skip the confirmation prompt.
    #[option(
        cli(
            long = "force",
            order = 5,
            shape = switch,
            short = 'f',
            negation = "no-force",
            negation_overrides = true,
            help = "Skip the confirmation prompt",
        ),
    )]
    force: bool;

    /// `--kubeconfig`: Path to the kubeconfig file.
    #[option(
        cli(
            long = "kubeconfig",
            order = 6,
            help = "Path to the kubeconfig file",
        ),
    )]
    kubeconfig: String;

    /// `--kube-context`: Kubeconfig context to use.
    #[option(
        cli(
            long = "kube-context",
            order = 7,
            help = "Kubeconfig context to use",
        ),
    )]
    kube_context: String;
}

canonical_options! {
    owner = kube_list;

    /// Positional benchmark job ID.
    #[option(cli(long = "job", positional = true, value_name = "JOB_ID", conflicts_with = "job_id", order = 0, help = "Benchmark job ID"))]
    job: String;

    /// `--job-id`: Show only this benchmark job.
    #[option(
        cli(
            long = "job-id",
            order = 1,
            help = "Show only this benchmark job",
        ),
    )]
    job_id: String;

    /// `--namespace`: Kubernetes namespace to list.
    #[option(
        cli(
            long = "namespace",
            order = 2,
            short = 'n',
            help = "Kubernetes namespace to list",
        ),
    )]
    namespace: String;

    /// `--all-namespaces`: List every namespace (default).
    #[option(
        cli(
            long = "all-namespaces",
            order = 3,
            shape = switch,
            negation = "no-all-namespaces",
            negation_overrides = true,
            short = 'A',
            help = "List every namespace (default)",
        ),
    )]
    all_namespaces: bool;

    /// `--running`: Show only running workloads.
    #[option(
        cli(
            long = "running",
            order = 4,
            shape = switch,
            negation = "no-running",
            negation_overrides = true,
            help = "Show only running workloads",
        ),
    )]
    running: bool;

    /// `--completed`: Show only completed workloads.
    #[option(
        cli(
            long = "completed",
            order = 5,
            shape = switch,
            negation = "no-completed",
            negation_overrides = true,
            help = "Show only completed workloads",
        ),
    )]
    completed: bool;

    /// `--failed`: Show only failed workloads.
    #[option(
        cli(
            long = "failed",
            order = 6,
            shape = switch,
            negation = "no-failed",
            negation_overrides = true,
            help = "Show only failed workloads",
        ),
    )]
    failed: bool;

    /// `--wide`: Show additional columns.
    #[option(
        cli(
            long = "wide",
            order = 7,
            shape = switch,
            negation = "no-wide",
            negation_overrides = true,
            short = 'w',
            help = "Show additional columns",
        ),
    )]
    wide: bool;

    /// `--watch`: Stream changes after listing the existing inventory.
    #[option(
        cli(
            long = "watch",
            order = 8,
            shape = switch,
            negation = "no-watch",
            negation_overrides = true,
            help = "Stream changes after listing the existing inventory",
        ),
    )]
    watch: bool;

    /// `--interval`: Watch polling interval in seconds (default 5).
    #[option(
        cli(
            long = "interval",
            allow_hyphen_values = true,
            value_parser = crate::kube::parse_watch_interval,
            order = 9,
            help = "Watch polling interval in seconds (default 5)",
        ),
    )]
    interval: u64;

    /// `--json`: Emit JSON.
    #[option(
        cli(
            long = "json",
            order = 10,
            shape = switch,
            help = "Emit JSON",
        ),
    )]
    json: bool;

    /// `--output`: Output format (json).
    #[option(
        cli(
            long = "output",
            order = 11,
            short = 'o',
            value_parser = crate::kube::parse_json_format,
            help = "Output format (json)",
        ),
    )]
    output: String;

    /// `--kubeconfig`: Path to the kubeconfig file.
    #[option(
        cli(
            long = "kubeconfig",
            order = 12,
            help = "Path to the kubeconfig file",
        ),
    )]
    kubeconfig: String;

    /// `--kube-context`: Kubeconfig context to use.
    #[option(
        cli(
            long = "kube-context",
            order = 13,
            help = "Kubeconfig context to use",
        ),
    )]
    kube_context: String;
}

canonical_options! {
    owner = kube_cancel;

    /// Positional benchmark job ID or sweep name.
    #[option(cli(long = "job", positional = true, value_name = "JOB_ID", conflicts_with = "job_id", order = 0, help = "Benchmark job ID or sweep name"))]
    job: String;

    /// `--job-id`: Benchmark job ID (defaults to the last Kubernetes benchmark).
    #[option(
        cli(
            long = "job-id",
            order = 1,
            visible_aliases = ["name"],
            help = "Benchmark job ID (defaults to the last Kubernetes benchmark)",
        ),
    )]
    job_id: String;

    /// `--kind`: Resource kind: job or sweep.
    #[option(cli(long = "kind", order = 2,
        value_parser = crate::kube::parse_cancel_kind,
        help = "Resource kind: job or sweep"))]
    kind: String;

    /// `--variation`: Select one sweep child variation.
    #[option(cli(long = "variation", short = 'v', order = 6, help = "Sweep child variation index (0..199)"))]
    variation: u16;

    /// `--trial`: Select a trial within the variation.
    #[option(cli(long = "trial", short = 't', order = 7, help = "Sweep child trial index (0..9); requires --variation"))]
    trial: u8;

    /// `--namespace`: Kubernetes namespace of the job.
    #[option(
        cli(
            long = "namespace",
            order = 3,
            short = 'n',
            help = "Kubernetes namespace of the job",
        ),
    )]
    namespace: String;

    /// `--kubeconfig`: Path to the kubeconfig file.
    #[option(
        cli(
            long = "kubeconfig",
            order = 4,
            help = "Path to the kubeconfig file",
        ),
    )]
    kubeconfig: String;

    /// `--kube-context`: Kubeconfig context to use.
    #[option(
        cli(
            long = "kube-context",
            order = 5,
            help = "Kubeconfig context to use",
        ),
    )]
    kube_context: String;
}

canonical_options! {
    owner = kube_delete;

    /// `--job`: Benchmark job ID (alternative to --job-id).
    #[option(
        cli(
            long = "job",
            order = 1,
            positional = true,
            value_name = "JOB_ID",
            conflicts_with = "job_id",
            help = "Benchmark job ID (alternative to --job-id)",
        ),
    )]
    job: String;

    /// `--job-id`: Benchmark job ID (defaults to the last Kubernetes benchmark).
    #[option(
        cli(
            long = "job-id",
            order = 2,
            help = "Benchmark job ID (defaults to the last Kubernetes benchmark)",
        ),
    )]
    job_id: String;

    /// `--kind`: Resource kind: job, sweep or direct.
    #[option(
        cli(
            long = "kind",
            order = 3,
            value_parser = crate::kube::parse_delete_kind,
            help = "Resource kind: job, sweep or direct",
        ),
    )]
    kind: String;

    /// `--namespace`: Kubernetes namespace of the job.
    #[option(
        cli(
            long = "namespace",
            order = 4,
            short = 'n',
            help = "Kubernetes namespace of the job",
        ),
    )]
    namespace: String;

    /// `--force`: Delete without the confirmation prompt.
    #[option(
        cli(
            long = "force",
            order = 5,
            shape = optional_value,
            short = 'f',
            require_equals = true,
            value_parser = aiperf_workloads::resolve::options::config::values::parse_cyclopts_bool,
            help = "Delete without the confirmation prompt",
        ),
    )]
    force: bool;

    /// `--no-force`: Ask for confirmation before deleting.
    #[option(
        cli(
            long = "no-force",
            order = 6,
            shape = optional_value,
            require_equals = true,
            value_parser = aiperf_workloads::resolve::options::config::values::parse_cyclopts_bool,
            conflicts_with = "force",
            help = "Ask for confirmation before deleting",
        ),
    )]
    no_force: bool;

    /// `--kubeconfig`: Path to the kubeconfig file.
    #[option(
        cli(
            long = "kubeconfig",
            order = 7,
            help = "Path to the kubeconfig file",
        ),
    )]
    kubeconfig: String;

    /// `--kube-context`: Kubeconfig context to use.
    #[option(
        cli(
            long = "kube-context",
            order = 8,
            help = "Kubeconfig context to use",
        ),
    )]
    kube_context: String;
}

canonical_options! {
    owner = kube_sweep;

    /// `--manifest-dry-run`: Print the AIPerfSweep manifest instead of submitting it.
    #[option(
        cli(
            long = "manifest-dry-run",
            order = 1,
            shape = switch,
            help = "Print the AIPerfSweep manifest instead of submitting it",
        ),
    )]
    manifest_dry_run: bool;

    /// `--dry-run`: Use --manifest-dry-run (refused with that guidance).
    #[option(
        cli(
            long = "dry-run",
            order = 2,
            shape = switch,
            hidden = true,
            help = "Use --manifest-dry-run",
        ),
    )]
    dry_run: bool;

    /// `--trials`: Override the number of runs per sweep cell.
    #[option(cli(long = "trials", order = 9, help = "Runs per sweep cell (overrides YAML)"))]
    trials: u32;

    /// `--cooldown`: Cooldown seconds between trials.
    #[option(cli(long = "cooldown", order = 10, help = "Cooldown seconds between trials (overrides YAML)"))]
    cooldown: f64;

    /// `--min-runs`: Minimum runs before checking convergence.
    #[option(cli(long = "min-runs", order = 11, help = "Minimum runs before convergence (default 3)"))]
    min_runs: u32;

    /// `--max-runs`: Hard cap on runs with convergence.
    #[option(cli(long = "max-runs", order = 12, help = "Hard cap on runs with convergence"))]
    max_runs: u32;

    /// `--detach`: Exit after submitting (the current default behavior).
    #[option(cli(long = "detach", short = 'd', order = 13, shape = switch,
        help = "Exit after submitting (currently always enabled)"))]
    detach: bool;

    /// `--convergence-metric`: Metric used to check convergence.
    #[option(cli(long = "convergence-metric", order = 14, help = "Metric used to check convergence"))]
    convergence_metric: String;

    /// `--convergence-threshold`: Relative convergence threshold.
    #[option(cli(long = "convergence-threshold", order = 15, help = "Relative convergence threshold (defaults to the selected mode)"))]
    convergence_threshold: f64;

    // Shared profile-surface sweep flags. `kube sweep` hoists the file's
    // `sweep:`/`multiRun:` blocks before the shared resolver runs, so these
    // either define a sweep (and are refused against a file `sweep:`) or
    // adjust the hoisted blocks after they are merged back. The declarations
    // mirror the canonical owners' spellings and help text
    // (`canonical_options/generator.rs` and `canonical_options/multi_run.rs`);
    // the kernels stay in `crate::kube`.

    /// `--sweep-type`: Topology used when multiple CLI magic-list flags are passed together.
    #[option(
        cli(
            long = "sweep-type",
            order = 31,
            help = "Topology used when multiple CLI magic-list flags (--concurrency, --request-rate, --isl, --osl, ...) are passed together in `aiperf profile`: 'grid' (default) takes the Cartesian product of all lists; 'zip' pairs them element-wise (all lists must have equal length, like the YAML `sweep: {type: zip}` block). `aiperf kube sweep` does not support magic-list topology selection and rejects this defining override; declare the sweep and its topology in the config file's `sweep:` block instead",
        ),
    )]
    sweep_type: String;

    /// `--parameter-sweep-mode`: Execution order for sweep and multi-trial composition.
    #[option(
        cli(
            long = "parameter-sweep-mode",
            order = 32,
            help = "Execution order for sweep and multi-trial composition: repeated (trials outer, default) or independent",
        ),
    )]
    parameter_sweep_mode: String;

    /// `--parameter-sweep-same-seed`: Reuse the same random seed for every sweep variation.
    #[option(
        cli(
            long = "parameter-sweep-same-seed",
            negation = "no-parameter-sweep-same-seed",
            order = 33,
            shape = switch,
            help = "Reuse the same random seed for every sweep variation",
        ),
    )]
    parameter_sweep_same_seed: bool;

    /// `--parameter-sweep-cooldown-seconds`: Cooldown seconds between sweep variations.
    #[option(
        cli(
            long = "parameter-sweep-cooldown-seconds",
            order = 34,
            help = "Cooldown seconds between sweep variations (e.g. between --concurrency 10 and --concurrency 20)",
        ),
    )]
    parameter_sweep_cooldown_seconds: f64;

    /// `--convergence-stat`: Summary statistic the convergence criterion evaluates.
    #[option(
        cli(
            long = "convergence-stat",
            order = 35,
            help = "Summary statistic the convergence criterion evaluates (avg, p50, p90, p95, p99, min, max)",
        ),
    )]
    convergence_stat: String;

    /// `--convergence-mode`: Convergence criterion for adaptive early-stop.
    #[option(
        cli(
            long = "convergence-mode",
            order = 36,
            help = "Convergence criterion for adaptive early-stop: ci_width, cv, or distribution",
        ),
    )]
    convergence_mode: String;

    /// `--search-recipe`: Compose typed static coordinates from a named search recipe.
    #[option(
        cli(
            long = "search-recipe",
            order = 37,
            help = "Compose typed static coordinates from a named search recipe",
        ),
    )]
    search_recipe: String;

    /// `--search-space`: Search dimension as PATH:LO,HI[:KIND]; repeatable.
    #[option(
        cli(
            long = "search-space",
            order = 38,
            value_name = "PATH:LO,HI[:KIND]",
            shape = repeated,
            action = Append,
            help = "Search dimension as PATH:LO,HI[:KIND]; repeatable",
        ),
    )]
    search_space: Vec<String>;

    /// `--variant`: Sweep variation as [NAME:]KEY=VALUE,...; repeatable.
    #[option(
        cli(
            long = "variant",
            order = 39,
            value_name = "[NAME:]KEY=VALUE,...",
            shape = repeated,
            action = Append,
            help = "Sweep variation as [NAME:]KEY=VALUE,...; repeatable",
        ),
    )]
    variant: Vec<String>;

    /// `--sweep-variant`: Additional sweep variation as [NAME:]KEY=VALUE,...; repeatable.
    #[option(
        cli(
            long = "sweep-variant",
            order = 40,
            value_name = "[NAME:]KEY=VALUE,...",
            shape = repeated,
            action = Append,
            help = "Additional sweep variation as [NAME:]KEY=VALUE,...; repeatable",
        ),
    )]
    sweep_variant: Vec<String>;

    /// `--config`: Config-v2 sweep file.
    #[option(
        cli(
            long = "config",
            order = 3,
            short = 'f',
            value_name = "FILE",
            help = "Config-v2 sweep file",
        ),
    )]
    config: String;

    /// `--name`: AIPerfSweep name (DNS label, max 40 chars).
    #[option(
        cli(
            long = "name",
            order = 4,
            help = "AIPerfSweep name (DNS label, max 40 chars)",
        ),
    )]
    name: String;

    /// `--image`: AIPerf container image.
    #[option(
        cli(
            long = "image",
            order = 5,
            short = 'i',
            help = "AIPerf container image",
        ),
    )]
    image: String;

    /// `--model`: Model name override.
    #[option(
        cli(
            long = "model",
            order = 6,
            short = 'm',
            help = "Model name override",
        ),
    )]
    model: String;

    /// `--url`: Endpoint URL override.
    #[option(
        cli(
            long = "url",
            order = 7,
            short = 'u',
            help = "Endpoint URL override",
        ),
    )]
    url: String;

    /// `--namespace`: Kubernetes namespace.
    #[option(
        cli(
            long = "namespace",
            order = 8,
            short = 'n',
            help = "Kubernetes namespace",
        ),
    )]
    namespace: String;

    /// `--kubeconfig`: Path to the kubeconfig file.
    #[option(
        cli(
            long = "kubeconfig",
            order = 16,
            help = "Path to the kubeconfig file",
        ),
    )]
    kubeconfig: String;

    /// `--kube-context`: Kubeconfig context to use.
    #[option(
        cli(
            long = "kube-context",
            order = 17,
            help = "Kubeconfig context to use",
        ),
    )]
    kube_context: String;

    /// `--image-pull-policy`: Image pull policy (Always, IfNotPresent, Never). Use 'Never' for minikube (or local clusters) with locally loaded images.
    #[option(
        cli(
            long = "image-pull-policy",
            order = 18,
            value_parser = crate::kube::deploy::parse_image_pull_policy,
            help = "Image pull policy (Always, IfNotPresent, Never). Use 'Never' for minikube (or local clusters) with locally loaded images",
        ),
    )]
    image_pull_policy: ImagePullPolicy;

    /// `--ttl-seconds`: Seconds to keep pods after completion.
    #[option(
        cli(
            long = "ttl-seconds",
            order = 19,
            help = "Seconds to keep pods after completion",
        ),
    )]
    ttl_seconds: u32;

    /// `--node-selector`: Node selector labels (JSON object or repeated key=value).
    #[option(
        cli(
            long = "node-selector",
            order = 20,
            shape = repeated,
            num_args = 1..,
            action = Append,
            help = "Node selector labels (JSON object or repeated key=value)",
        ),
    )]
    node_selector: Vec<String>;

    /// `--tolerations`: Pod tolerations as JSON object/array or repeated JSON values.
    #[option(
        cli(
            long = "tolerations",
            order = 21,
            shape = repeated,
            num_args = 1..,
            action = Append,
            help = "Pod tolerations as JSON object/array or repeated JSON values",
        ),
    )]
    tolerations: Vec<String>;

    /// `--queue-name`: Kueue LocalQueue name for gang-scheduling.
    #[option(
        cli(
            long = "queue-name",
            order = 22,
            help = "Kueue LocalQueue name for gang-scheduling",
        ),
    )]
    queue_name: String;

    /// `--priority-class`: Kueue WorkloadPriorityClass name for scheduling priority.
    #[option(
        cli(
            long = "priority-class",
            order = 23,
            help = "Kueue WorkloadPriorityClass name for scheduling priority",
        ),
    )]
    priority_class: String;

    /// `--annotations`: Additional pod annotations (KEY=VALUE, JSON object, or --annotations.KEY VALUE).
    #[option(
        cli(
            long = "annotations",
            order = 24,
            shape = repeated,
            num_args = 1..,
            action = Append,
            help = "Additional pod annotations (KEY=VALUE, JSON object, or --annotations.KEY VALUE)",
        ),
    )]
    annotations: Vec<String>;

    /// `--labels`: Additional pod labels (KEY=VALUE, JSON object, or --labels.KEY VALUE).
    #[option(
        cli(
            long = "labels",
            order = 25,
            shape = repeated,
            num_args = 1..,
            action = Append,
            help = "Additional pod labels (KEY=VALUE, JSON object, or --labels.KEY VALUE)",
        ),
    )]
    labels: Vec<String>;

    /// `--image-pull-secrets`: Image pull secret names.
    #[option(
        cli(
            long = "image-pull-secrets",
            order = 26,
            shape = repeated,
            action = Append,
            help = "Image pull secret names",
        ),
    )]
    image_pull_secrets: Vec<String>;

    /// `--env-vars`: Extra environment variables (NAME=value, JSON object, or --env-vars.NAME value).
    #[option(
        cli(
            long = "env-vars",
            order = 27,
            shape = repeated,
            num_args = 1..,
            action = Append,
            help = "Extra environment variables (NAME=value, JSON object, or --env-vars.NAME value)",
        ),
    )]
    env_vars: Vec<String>;

    /// `--env-from-secrets`: Environment variables from secrets (ENV_NAME=secret_name/key, JSON object, or --env-from-secrets.ENV_NAME secret_name/key).
    #[option(
        cli(
            long = "env-from-secrets",
            order = 28,
            shape = repeated,
            num_args = 1..,
            action = Append,
            help = "Environment variables from secrets (ENV_NAME=secret_name/key, JSON object, or --env-from-secrets.ENV_NAME secret_name/key)",
        ),
    )]
    env_from_secrets: Vec<String>;

    /// `--secret-mounts`: Secret volume mounts as JSON object/array or repeated JSON values.
    #[option(
        cli(
            long = "secret-mounts",
            order = 29,
            shape = repeated,
            num_args = 1..,
            action = Append,
            help = "Secret volume mounts as JSON object/array or repeated JSON values",
        ),
    )]
    secret_mounts: Vec<String>;

    /// `--service-account`: Service account name for pods.
    #[option(
        cli(
            long = "service-account",
            order = 30,
            help = "Service account name for pods",
        ),
    )]
    service_account: String;
}

canonical_options! {
    owner = kube_show;

    /// `--path`: AIPerfJob YAML file to decode and print. `show` renders the
    /// authored local file, so credential headers are redacted while benign
    /// headers stay visible.
    #[option(
        cli(
            long = "path",
            order = 1,
            short = 'f',
            value_name = "AIPerfJob.yaml",
            help = "AIPerfJob YAML file to decode and print (credential headers are redacted; benign headers stay visible)",
        ),
    )]
    path: String;
}

canonical_options! {
    owner = kube_init;
    about = "Generate an offline AIPerfJob starter configuration.";

    /// `--list`: List bundled templates.
    #[option(cli(long = "list", short = 'l', shape = switch, order = 5, help = "List all templates grouped by category"))]
    list: bool;

    /// `--search`: Find templates by keyword.
    #[option(cli(long = "search", short = 's', order = 6, help = "Search template names, descriptions, tags and features"))]
    search: String;

    /// `--category`: Filter the template listing.
    #[option(cli(long = "category", short = 'c', order = 7, help = "Filter templates by category substring"))]
    category: String;

    /// `--verbose`: Include template metadata in listings.
    #[option(cli(long = "verbose", short = 'v', shape = switch, order = 8, help = "Show tags, features and difficulty"))]
    verbose: bool;

    /// `--output`: Write the generated manifest to a file.
    #[option(cli(long = "output", short = 'o', order = 9, help = "Output file path (default: stdout)"))]
    output: String;

    /// `--template`: Bundled template name (default: minimal; see --list).
    #[option(
        cli(
            long = "template",
            order = 1,
            short = 't',
            help = "Bundled template name (default: minimal; see --list)",
        ),
    )]
    template: String;

    /// `--job-name`: AIPerfJob name (DNS label, default my-benchmark).
    #[option(
        cli(
            long = "job-name",
            order = 2,
            help = "AIPerfJob name (DNS label, default my-benchmark)",
        ),
    )]
    job_name: String;

    /// `--model`: Model name for the starter configuration.
    #[option(
        cli(
            long = "model",
            order = 3,
            help = "Model name for the starter configuration",
        ),
    )]
    model: String;

    /// `--url`: Endpoint URL for the starter configuration.
    #[option(
        cli(
            long = "url",
            order = 4,
            help = "Endpoint URL for the starter configuration",
        ),
    )]
    url: String;
}

canonical_options! {
    owner = kube_validate;

    /// Positional YAML files to validate.
    #[option(cli(long = "paths", positional = true, shape = repeated, num_args = 1.., value_name = "FILE", conflicts_with = "files", order = 0, help = "AIPerfJob or AIPerfSweep YAML files to validate"))]
    paths: Vec<String>;

    /// `--files`: AIPerfJob YAML files to validate.
    #[option(
        cli(
            long = "files",
            order = 1,
            shape = repeated,
            num_args = 1..,
            value_name = "FILE",
            help = "AIPerfJob YAML files to validate",
        ),
    )]
    files: Vec<String>;

    /// `--strict`: Fail on warnings as well as errors.
    #[option(
        cli(
            long = "strict",
            order = 2,
            shape = switch,
            short = 's',
            negation = "no-strict",
            negation_overrides = true,
            help = "Fail on warnings as well as errors",
        ),
    )]
    strict: bool;

    /// `--output`: Output format: text or json.
    #[option(
        cli(
            long = "output",
            order = 3,
            short = 'o',
            help = "Output format: text or json",
        ),
    )]
    output: String;
}
