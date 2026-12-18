// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native sbatch job-script generation: `aiperf slurm generate`.
//!
//! Emits the batch script that submits a native distributed run under SLURM. The
//! script requests `worker_groups + 1` tasks — one controller (rank 0) plus `worker_groups`
//! load-generating worker group tasks — and invokes the allocation-owned
//! launch step. It mints the private handoff once, then srun starts every task
//! with the identical native role command.
//!
//! Generation is local and offline: it reads no SLURM environment and contacts no
//! controller. The submit host must be able to read a regular Config-v2 file;
//! a file readable only on the compute nodes is refused here. Generation scans the source, refuses null
//! documents, and additionally refuses a document whose Config-v2 *shape* is invalid, but does
//! not substitute compute-node environment references or fully validate the
//! benchmark. It never mints secrets. The allocation-owned launch step mints once
//! immediately before srun, so a regenerated script never reuses credentials.

use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};

use anyhow::Context;
use clap::Parser;

use aiperf_core::config::model::MAX_WORKER_GROUPS;
use aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue;

/// The `slurm generate` subcommand token routed to this module.
pub const GENERATE_SUBCOMMAND: &str = "generate";

#[derive(Debug, Parser)]
#[command(
    name = "aiperf slurm generate",
    about = "Generate an sbatch job script for a native distributed AIPerf benchmark",
    disable_help_subcommand = true
)]
struct GenerateCli {
    /// Path to the AIPerf Config v2 YAML file.
    #[arg(long)]
    config: PathBuf,
    /// Number of load-generating worker groups (controller is an extra task).
    #[arg(long)]
    worker_groups: u32,
    /// SLURM job name.
    #[arg(long, default_value = "aiperf")]
    job_name: String,
    /// SLURM partition.
    #[arg(long)]
    partition: Option<String>,
    /// SLURM account.
    #[arg(long)]
    account: Option<String>,
    /// Job time limit: MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS, or INFINITE/UNLIMITED/-1 (0 means unlimited).
    #[arg(long, default_value = "01:00:00")]
    time: String,
    /// Node count (default: worker groups + 1).
    #[arg(long)]
    nodes: Option<u32>,
    /// Tasks per node.
    #[arg(long, default_value_t = 1)]
    ntasks_per_node: u32,
    /// GPUs per node (optional).
    #[arg(long)]
    gpus_per_node: Option<u32>,
    /// Velo bootstrap port for the controller (AIPERF_CONTROLLER_PORT).
    #[arg(long)]
    controller_port: Option<u16>,
    /// Write the script to this file instead of stdout.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Run directory holding this run's private bootstrap material
    /// (default: `<job-name>-slurm-run` beside the resolved config).
    /// Ancestor symlinks are resolved so a shared filesystem such as
    /// `/scratch` works; a symlink run root itself is still refused.
    #[arg(long)]
    run_dir: Option<PathBuf>,
    /// Compute-node `aiperf` executable the script invokes
    /// (default: `aiperf` from the compute node's PATH).
    #[arg(long)]
    executable: Option<PathBuf>,
}

/// The `slurm generate` clap command, for shell completion and the CLI
/// reference.
pub(crate) fn cli_command() -> clap::Command {
    <GenerateCli as clap::CommandFactory>::command().name("generate")
}

/// Resolved job-script inputs, separated from clap so the builder is testable.
struct ScriptRequest<'a> {
    config: &'a Path,
    worker_groups: u32,
    job_name: &'a str,
    partition: Option<&'a str>,
    account: Option<&'a str>,
    time: &'a str,
    nodes: Option<u32>,
    ntasks_per_node: u32,
    gpus_per_node: Option<u32>,
    controller_port: Option<u16>,
    run_dir: Option<&'a Path>,
    executable: Option<&'a Path>,
}

/// The generated script text plus the run directory its exports name and the
/// generation-time diagnostics the caller must surface on stderr.
#[derive(Debug)]
struct GeneratedScript {
    text: String,
    run_dir: PathBuf,
    warnings: Vec<String>,
}

/// Run `aiperf slurm generate` with the arguments following `generate`.
pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let cli = match GenerateCli::try_parse_from(
        std::iter::once("aiperf slurm generate".to_owned()).chain(args.iter().cloned()),
    ) {
        Ok(cli) => cli,
        Err(error) => return Ok(crate::common::clap_output::clap_outcome(error)),
    };
    let script = build_sbatch_script(&ScriptRequest {
        config: &cli.config,
        worker_groups: cli.worker_groups,
        job_name: &cli.job_name,
        partition: cli.partition.as_deref(),
        account: cli.account.as_deref(),
        time: &cli.time,
        nodes: cli.nodes,
        ntasks_per_node: cli.ntasks_per_node,
        gpus_per_node: cli.gpus_per_node,
        controller_port: cli.controller_port,
        run_dir: cli.run_dir.as_deref(),
        executable: cli.executable.as_deref(),
    })?;

    // Generation-time diagnostics go to stderr so a script written to stdout
    // stays byte-exact. A warning before success never replaces the exit code.
    for warning in &script.warnings {
        let _ =
            aiperf_core::terminal::output::emit_err(&format!("aiperf slurm generate: {warning}\n"));
    }

    tracing::debug!(run_dir = %script.run_dir.display(), "generated offline SLURM launch script");
    match cli.output.as_deref() {
        Some(path) => std::fs::write(path, &script.text)
            .map_err(|error| anyhow::anyhow!("failed to write {}: {error}", path.display()))?,
        None => aiperf_core::terminal::output::emit(&script.text)?,
    }
    Ok(0)
}

/// Build the sbatch job-script text for a native distributed AIPerf run.
///
/// `worker_groups` counts only the load-generating tasks; the controller is an extra
/// task, so `--ntasks` is `worker_groups + 1` and `--nodes` defaults to the same value
/// (one task per node) when not overridden. Config and run-directory paths are
/// absolute and shell-quoted because the allocation's working directory need
/// not match the caller's. No generated line contains private material.
fn build_sbatch_script(request: &ScriptRequest<'_>) -> anyhow::Result<GeneratedScript> {
    // A bad flag value is a usage error, so it exits 2 rather than 1 like a
    // generation failure (exit-code policy).
    if request.worker_groups < 1 {
        return Err(aiperf_core::terminal::output::usage_error(format!(
            "--worker-groups must be >= 1 (got {})",
            request.worker_groups
        )));
    }
    // `MAX_WORKER_GROUPS` is the largest worker-group topology AIPerf supports:
    // the kernel's `worker_group_count_for_run` clamp and the Kubernetes and
    // SLURM replica derivations all honour it. A script requesting more tasks
    // than that spends the allocation on a run whose surplus worker ranks have
    // no controller-side slot, so refuse the count here — before `sbatch`
    // grants the nodes — rather than emit a script for a topology AIPerf does
    // not support.
    if request.worker_groups > MAX_WORKER_GROUPS {
        return Err(aiperf_core::terminal::output::usage_error(format!(
            "--worker-groups must be <= {MAX_WORKER_GROUPS} (got {}); {MAX_WORKER_GROUPS} \
             is the largest worker-group topology AIPerf supports",
            request.worker_groups
        )));
    }
    // sbatch rejects a zero node count and a zero tasks-per-node directive;
    // refuse them here so the generated script is not silently unsubmittable.
    if let Some(nodes) = request.nodes
        && nodes < 1
    {
        return Err(aiperf_core::terminal::output::usage_error(format!(
            "--nodes must be >= 1 (got {nodes})"
        )));
    }
    if request.ntasks_per_node < 1 {
        return Err(aiperf_core::terminal::output::usage_error(format!(
            "--ntasks-per-node must be >= 1 (got {})",
            request.ntasks_per_node
        )));
    }
    // `--controller-port 0` is a bad flag value, not a generation failure: the
    // shared `AIPERF_CONTROLLER_PORT` grammar refuses zero because it would bind
    // an OS-assigned ephemeral port while every worker rank still dials the
    // configured one. Report it through the same usage-error (exit 2) path as the
    // other refused flag values above; a bare `ensure!` would exit 1.
    if let Some(port) = request.controller_port
        && port == 0
    {
        return Err(aiperf_core::terminal::output::usage_error(
            "--controller-port must be a nonzero port in 1..=65535 (got 0)",
        ));
    }
    for (flag, value) in [
        ("--job-name", Some(request.job_name)),
        ("--partition", request.partition),
        ("--account", request.account),
        ("--time", Some(request.time)),
    ] {
        if value.is_some_and(|value| value.contains(['\n', '\r', '\0'])) {
            return Err(aiperf_core::terminal::output::usage_error(format!(
                "{flag} cannot contain a line break or NUL"
            )));
        }
    }
    let mut warnings = Vec::new();
    // Stock Slurm resolves a partition list that names no partition to the
    // cluster default (`partition_mgr.c::get_part_list` +
    // `job_mgr.c::_get_job_parts` at 2a2d1617d6b522ad58e907e9a108cea7fbf8be1a).
    // Represent that explicitly by omitting the directive, also for
    // whitespace-only input, and say so when the caller supplied the value: an
    // unset `--partition "$PART"` would otherwise benchmark the cluster default
    // without a word. Slurm tokenizes the list on commas alone
    // (`get_part_list`), so every token is trimmed as well: `"batch, gpu"` is
    // otherwise submitted as the second token `" gpu"`, which names no
    // partition.
    let partition = request.partition.map(|value| {
        value
            .split(',')
            .map(str::trim)
            .filter(|token| !token.is_empty())
            .collect::<Vec<_>>()
            .join(",")
    });
    let partition = partition.as_deref().filter(|value| !value.is_empty());
    if partition.is_none()
        && let Some(supplied) = request.partition
    {
        warnings.push(format!(
            "--partition {supplied:?} is blank; omitting the #SBATCH --partition directive, \
             so sbatch uses the cluster default partition"
        ));
    }
    // `sbatch` validates `--time` with `time_str2mins` and refuses a value it
    // cannot convert (`src/common/slurm_opt.c:4122-4135` at Slurm revision
    // `2a2d1617d6b522ad58e907e9a108cea7fbf8be1a`). Emitting a rejected value
    // produces a script that fails only at submission; an empty value produces a
    // bare `#SBATCH --time=`. Refuse it here as a bad flag value (exit 2), like
    // the other value checks above, so the failure lands where the user can fix
    // it.
    if !is_slurm_time_limit(request.time) {
        return Err(aiperf_core::terminal::output::usage_error(format!(
            "--time {:?} is not a SLURM time limit: use MM, MM:SS, HH:MM:SS, D-HH, \
             D-HH:MM, D-HH:MM:SS, or INFINITE/UNLIMITED/-1 (0 means unlimited)",
            request.time
        )));
    }
    // Reject argv-only path syntax before inspecting any filesystem state. The
    // authored value is the only input to these checks, so a refusal is a usage
    // error (exit 2). `shell_quote` below runs on the resolved config, run
    // directory and executable, whose bytes can come from the filesystem, so it
    // keeps the runtime-failure class (exit 1).
    validate_raw_script_path("--config", request.config)?;
    if let Some(run_dir) = request.run_dir {
        validate_raw_script_path("--run-dir", run_dir)?;
    }
    if let Some(executable) = request.executable {
        validate_raw_script_path("--executable", executable)?;
    }
    let config = std::fs::canonicalize(request.config)
        .map_err(|_| anyhow::anyhow!("config file does not exist: {}", request.config.display()))?;
    // The launch step reads this path as a Config v2 *source*. A directory, a
    // FIFO or a device canonicalizes successfully but cannot be read as one, so
    // generation would emit a script that fails only after `sbatch` has already
    // allocated the nodes (a FIFO would block the launch instead). Refuse it
    // here, where the user can still fix the path.
    anyhow::ensure!(
        config.is_file(),
        "config path is not a regular file: {}",
        config.display()
    );

    // The launch path applies `guard_config_v2_yaml_source` before environment
    // substitution, template rendering or typed decode. Its source read is not
    // this bounded reader, but the guard imposes the same 64 MiB YAML budget.
    // Refuse scan failures and null documents here, before `sbatch` allocates.
    // This requires submit-host read access, not only a file stat.
    // It is deliberately not full validation: `${VAR}` references and templates
    // are still resolved on the compute node, not during script generation.
    let source = aiperf_workloads::resolve::options::config::values::read_bounded_regular_file(
        &config,
        "Config-v2",
    )?;
    aiperf_workloads::resolve::config::yaml_guard::guard_config_v2_yaml_source(&source).map_err(
        |error| {
            error.context(format!(
                "config {} is not valid Config-v2 YAML",
                config.display()
            ))
        },
    )?;
    // Match the launch decoder's null-document refusal, including comments and
    // a BOM-only stream. A pre-render parse error is not a new refusal: flow
    // templates may become valid YAML only on the compute node after rendering.
    anyhow::ensure!(
        !aiperf_workloads::resolve::config::analysis::parse_config_v2_tree(&source)
            .is_ok_and(|document| document.is_null()),
        "config file is empty: {}",
        config.display()
    );
    // A regular file whose Config v2 *shape* is invalid cannot run either, and
    // the launch step's refusal for it is decided by the document alone — so
    // refuse it here, before `sbatch` grants the nodes, rather than after.
    refuse_structurally_invalid_config(&config)?;
    let run_dir = resolve_run_dir(request, &config)?;
    let executable = resolve_executable(request.executable, &mut warnings)?;

    let ntasks = u64::from(request.worker_groups) + 1;
    let nodes = request.nodes.map_or(ntasks, u64::from);
    // A node count that cannot hold the task count under the requested per-node
    // limit describes no valid allocation: sbatch refuses it ("Requested node
    // configuration is not available"). Refuse it here, naming the arithmetic,
    // for the same reason as the zero-value checks above — the generated script
    // must never be silently unsubmittable. `--nodes 1` with the default
    // `--ntasks-per-node 1` is the common case: it can hold only the controller,
    // so the single-node request needs an explicit per-node task count.
    let capacity = nodes.saturating_mul(u64::from(request.ntasks_per_node));
    if capacity < ntasks {
        return Err(aiperf_core::terminal::output::usage_error(format!(
            "--nodes {nodes} × --ntasks-per-node {} = {capacity} task slot(s) cannot hold \
             {ntasks} task(s) (--worker-groups {} plus the controller); raise --nodes to at \
             least {} or --ntasks-per-node to at least {}",
            request.ntasks_per_node,
            request.worker_groups,
            ntasks.div_ceil(u64::from(request.ntasks_per_node)),
            ntasks.div_ceil(nodes),
        )));
    }

    let mut script = String::new();
    script.push_str("#!/bin/bash\n");
    script.push_str(&format!(
        "#SBATCH --job-name={}\n",
        directive_value(request.job_name)
    ));
    script.push_str(&format!("#SBATCH --nodes={nodes}\n"));
    script.push_str(&format!("#SBATCH --ntasks={ntasks}\n"));
    script.push_str(&format!(
        "#SBATCH --ntasks-per-node={}\n",
        request.ntasks_per_node
    ));
    script.push_str(&format!(
        "#SBATCH --time={}\n",
        directive_value(request.time)
    ));
    if let Some(partition) = partition {
        script.push_str(&format!(
            "#SBATCH --partition={}\n",
            directive_value(partition)
        ));
    }
    if let Some(account) = request.account {
        script.push_str(&format!("#SBATCH --account={}\n", directive_value(account)));
    }
    if let Some(gpus_per_node) = request.gpus_per_node {
        script.push_str(&format!("#SBATCH --gpus-per-node={gpus_per_node}\n"));
    }

    script.push('\n');
    script.push_str("set -euo pipefail\n");
    match request.controller_port {
        Some(port) => {
            script.push_str(&format!("export AIPERF_CONTROLLER_PORT={port}\n"));
        }
        // No fixed bootstrap port by design: the controller binds an
        // ephemeral port and publishes its endpoint file into the run
        // directory, which worker groups poll. The oracle's fixed-9500
        // default collided when two jobs shared a node.
        None => script.push_str(
            "# no --controller-port: the controller binds an ephemeral port and publishes\n\
             # its endpoint to a file in the run directory; worker groups discover it there\n",
        ),
    }
    script.push_str(&format!(
        "exec {} slurm run --launch --config {} --run-dir {}\n",
        executable,
        shell_quote(&config)?,
        shell_quote(&run_dir)?,
    ));
    Ok(GeneratedScript {
        text: script,
        run_dir,
        warnings,
    })
}

/// The canonical phase count keys the Config-v2 decode bounds with
/// `validate_positive_phase_count`. Each multi-word key is also readable
/// under its camelCase alias, which `keyed` consults.
const PHASE_COUNT_KEYS: [&str; 5] = [
    "concurrency",
    "prefill_concurrency",
    "users",
    "requests",
    "sessions",
];

/// Refuse a Config v2 source whose *shape* is invalid no matter what the
/// environment supplies.
///
/// The launch step's own refusal for these cases comes from the typed
/// materializer (`materialize_config_v2_source`), which resolves `${VAR}`
/// references and reads dataset files during plan-time probing. Neither is
/// available at generation time: a config whose values — or whose dataset —
/// exist only on the compute node must still generate, which
/// `environment_and_template_sources_still_generate` and
/// `a_config_with_compute_node_environment_references_still_generates` pin.
///
/// The facts checked here are different. Each is decided by the document's
/// shape alone, so no `${VAR}` is resolved and no file is read:
///
/// - no authored phase item resolves to the profiling role;
/// - `benchmark.phases` is combined with `benchmark.profiling`/`benchmark.warmup`;
/// - a model name is the empty string, or `models` carries no item at all;
/// - neither or both of `benchmark.model` and `benchmark.models` is authored;
/// - a phase count is zero in any of the three phase placements;
/// - `benchmark.datasets` is not a single entry with a non-empty `name`;
/// - a dataset declares zero entries, a zero block size at the dataset,
///   prompt or file level, or empty inline `records`;
/// - a phase is an empty mapping while nothing else can bound it (no
///   `scenario`, no finite replay, at least one dataset authored, and every
///   authored dataset synthetic).
///
/// These mirror the normalization phase-list, source and model requirements,
/// the canonical phase count bounds, model/dataset validation and the phase
/// stop rule. No registered environment overlay supplies these sections or
/// counts. A `${VAR}` reference remains a non-empty literal string in this
/// tree, so it never matches an empty name or numeric zero, and a phase whose
/// `kind` or `name` is such a reference leaves its role undecided rather than
/// refused. Inspect the authoring tree directly: records may contain integers
/// outside the JSON number domain and must not disable unrelated structural
/// checks.
///
/// The empty-mapping refusal needs a bound to be *absent*, not merely
/// unauthored. An empty `{}` item lowers to a `concurrency` phase named after
/// its placement with no stop condition (`lower_phase_item`), which
/// `validate_phase_stops` (`aiperf_core::config::validate`)
/// refuses unless a named `scenario` fills the bound at resolution time, a
/// finite replay drains it, or a recorded-agent corpus bounds it. Both
/// exemptions are read by *value*, so `scenario: null` and `finite_replay:
/// false` supply no bound. The `scenario` test is exactly the owner's
/// (`cfg.scenario.is_some()`); the finite-replay test reads only the
/// `cfg.finite_replay == Some(true)` conjunct the owner requires, not its
/// additional format and agentic-replay conditions, so this side can only
/// *under*-predict a bound and refuse less than the owner would. An empty
/// mapping authors no `agentic_cache_warmup_duration` and no
/// `warmup_requests_per_lane`, the two warmup self-bounds, and a recorded
/// corpus requires a graph dataset, so a warmup placement is no more exempt
/// than a profiling one. Generation cannot rule the remaining sources out in
/// general, so the refusal applies only where none of them can apply: nothing
/// authors a `scenario` or finite replay, at least one dataset is authored,
/// and every authored dataset is synthetic.
///
/// The check is skipped when the source carries template syntax (`{{`, `{%`,
/// `{#`), because a template can emit structure and the authored tree is then
/// not the final shape. Its additional tree parse is fail-open for YAML-guard
/// and decode failures: `build_sbatch_script` has already applied the
/// generation-time YAML and empty-document guards, and this helper does not
/// duplicate those diagnostics. A source that parses but is refused by the
/// 64-bit value domain is refused here too, exactly as the launch step refuses
/// it.
///
/// The source is read with the same `MAX_EXECUTE_REQUEST_BYTES` bound the
/// launch step applies before it parses (`MAX_YAML_BYTES`,
/// `aiperf_workloads::resolve::config::yaml_guard`, applied by
/// `guard_config_v2_yaml_source`), so a source this read refuses as too large
/// is one the launch step refuses too.
fn refuse_structurally_invalid_config(config: &Path) -> anyhow::Result<()> {
    let source = aiperf_workloads::resolve::config::analysis::read_config_v2_bounded(config)?;
    if aiperf_workloads::resolve::config::render::contains_config_v2_template_syntax(&source) {
        return Ok(());
    }
    // The generation-time source guard above already owns YAML scan/policy
    // refusals. Keep this additional tree parse fail-open for guard/decode
    // failures rather than duplicating those diagnostics; only a 64-bit
    // value-domain normalization failure propagates here.
    let document =
        aiperf_workloads::resolve::config::analysis::parse_config_v2_tree_if_yaml(&source)
            .with_context(|| format!("Config-v2 {:?}", config))?;
    let Some(document) = document else {
        return Ok(());
    };
    use aiperf_workloads::resolve::options::config::yaml_value::{ConfigYamlValue, lax_int};

    fn items(value: Option<&ConfigYamlValue>) -> Vec<&ConfigYamlValue> {
        match value {
            Some(ConfigYamlValue::Sequence(values)) => values.iter().collect(),
            Some(value) if value.is_object() => vec![value],
            _ => Vec::new(),
        }
    }

    /// Whether a key is authored with a value the typed decode keeps: an
    /// authored `~` decodes to `None`, so it is not authored.
    fn authored(value: Option<&ConfigYamlValue>) -> bool {
        match value {
            Some(ConfigYamlValue::Json(value)) => !value.is_null(),
            Some(_) => true,
            None => false,
        }
    }

    /// Whether a count is zero after the pydantic-lax integer coercion the
    /// launch decode applies, so the `"0"`, `false` and `0.0` spellings count
    /// as zero there too. Only a scalar converts; a subtree never does.
    fn is_zero(value: Option<&ConfigYamlValue>) -> bool {
        value.and_then(lax_int) == Some(0)
    }

    /// The camelCase counterpart of a Config-v2 key, which every
    /// `yaml(canonical = …)` key also accepts as a serde alias (the authoring
    /// macro's `with_case_counterpart`). A single-word key has none.
    fn camel_case(key: &str) -> Option<String> {
        if !key.contains('_') {
            return None;
        }
        let mut out = String::with_capacity(key.len());
        let mut upper = false;
        for ch in key.chars() {
            if ch == '_' {
                upper = !out.is_empty();
            } else if upper {
                out.extend(ch.to_uppercase());
                upper = false;
            } else {
                out.push(ch);
            }
        }
        (out != key).then_some(out)
    }

    /// The authored value of a key under either accepted spelling: the
    /// canonical one or its camelCase alias. Reading only the canonical
    /// spelling would miss a zero authored as `blockSize`.
    fn keyed<'a>(node: &'a ConfigYamlValue, key: &str) -> Option<&'a ConfigYamlValue> {
        if let Some(value) = node.get(key) {
            return Some(value);
        }
        node.get(&camel_case(key)?)
    }

    /// What the document alone resolves for one authored phase item.
    enum Role {
        Profiling,
        NotProfiling,
        /// An unresolved `${VAR}` in `name`/`kind` may still resolve to
        /// `profiling`, so no refusal may key on it.
        Undecided,
    }

    /// Resolve a phase item's role the way `lower_phase_item` does: an
    /// explicit `kind` wins over the placement, the placement's own role wins
    /// over the reserved `name`, and an item with no `name` takes its
    /// placement's default (`profiling` everywhere except `warmup:`).
    fn phase_role(item: &ConfigYamlValue, placement: Option<&str>) -> Role {
        let unresolved = |text: &str| text.contains("${");
        let name = item.get("name").and_then(ConfigYamlValue::as_str);
        let kind = item.get("kind").and_then(ConfigYamlValue::as_str);
        if name.is_some_and(unresolved) || kind.is_some_and(unresolved) {
            return Role::Undecided;
        }
        match kind.or(placement) {
            Some("profiling") => Role::Profiling,
            // A `warmup:` placement, or an explicit warmup kind.
            Some("warmup") => Role::NotProfiling,
            // A `phases:` item carries no placement role: only a reserved
            // name resolves one, and an unresolvable role is not profiling.
            _ => match name.unwrap_or("profiling") {
                "profiling" => Role::Profiling,
                _ => Role::NotProfiling,
            },
        }
    }

    let invalid =
        |field: &str, reason: &str| anyhow::anyhow!("Config-v2 {:?}: {field}: {reason}", config);
    let benchmark = document.get("benchmark").ok_or_else(|| {
        invalid(
            "benchmark.phases / benchmark.profiling",
            "at least one profiling phase is required",
        )
    })?;
    let field = |key: &str| benchmark.get(key);

    // `validate_profiling_phase_required` refuses a run with no profiling-ROLE
    // phase, resolved from an explicit `kind`, else the placement, else a
    // reserved name — so a `warmup:` item may still be profiling, and a
    // `phases:` item need not be.
    let mut profiling = false;
    let mut undecided = false;
    for (placement, role) in [
        ("phases", None),
        ("warmup", Some("warmup")),
        ("profiling", Some("profiling")),
    ] {
        for item in items(field(placement)) {
            match phase_role(item, role) {
                Role::Profiling => profiling = true,
                Role::Undecided => undecided = true,
                Role::NotProfiling => {}
            }
        }
    }
    if !profiling && !undecided {
        return Err(invalid(
            "benchmark.phases / benchmark.profiling",
            "at least one profiling phase is required",
        ));
    }
    // The three placements are mutually exclusive; the conflict trips even
    // when one side is empty.
    if authored(field("phases")) && (authored(field("profiling")) || authored(field("warmup"))) {
        return Err(invalid(
            "benchmark.phases",
            "benchmark.phases conflicts with benchmark.profiling/benchmark.warmup",
        ));
    }
    // `ModelItem.name` carries `min_length=1`. Cover each authoring union arm
    // without interpreting compute-node environment references.
    for key in ["model", "models"] {
        if field(key).and_then(ConfigYamlValue::as_str) == Some("") {
            return Err(invalid(
                &format!("benchmark.{key}"),
                "model name must not be empty",
            ));
        }
    }
    if let Some(models) = field("models") {
        if let Some(names) = models.as_sequence() {
            if names.is_empty() {
                return Err(invalid(
                    "benchmark.models",
                    "models must contain at least one model entry",
                ));
            }
            for (index, name) in names.iter().enumerate() {
                if name.as_str() == Some("") {
                    return Err(invalid(
                        &format!("benchmark.models[{index}]"),
                        "model name must not be empty",
                    ));
                }
            }
        }
        if models
            .get("items")
            .is_some_and(|value| items(Some(value)).is_empty())
        {
            return Err(invalid(
                "benchmark.models.items",
                "models.items must contain at least one model",
            ));
        }
        for (index, item) in items(models.get("items")).iter().enumerate() {
            if item.get("name").and_then(ConfigYamlValue::as_str) == Some("") {
                return Err(invalid(
                    &format!("benchmark.models.items[{index}].name"),
                    "model name must not be empty",
                ));
            }
        }
    }
    for placement in ["phases", "warmup", "profiling"] {
        for (index, phase) in items(field(placement)).iter().enumerate() {
            for count in PHASE_COUNT_KEYS {
                if is_zero(keyed(phase, count)) {
                    return Err(invalid(
                        &format!("benchmark.{placement}[{index}].{count}"),
                        "phase count must be at least 1",
                    ));
                }
            }
        }
    }
    for placement in ["dataset", "datasets"] {
        for (index, dataset) in items(field(placement)).iter().enumerate() {
            // An inline `records` collection must carry at least one entry.
            match dataset.get("records") {
                Some(ConfigYamlValue::Sequence(records)) if records.is_empty() => {
                    return Err(invalid(
                        &format!("benchmark.{placement}[{index}].records"),
                        "dataset.records must contain at least one record",
                    ));
                }
                Some(ConfigYamlValue::Mapping(pools)) if pools.is_empty() => {
                    return Err(invalid(
                        &format!("benchmark.{placement}[{index}].records"),
                        "dataset.records must contain at least one pool",
                    ));
                }
                _ => {}
            }
            if is_zero(keyed(dataset, "entries")) {
                return Err(invalid(
                    &format!("benchmark.{placement}[{index}].entries"),
                    "dataset count must be at least 1",
                ));
            }
            // Both dataset forms fold the dataset-level `block_size` into the
            // field launch validates: the file form inserts it into
            // `options.block_size` and the synthetic form assigns it to
            // `prompts.block_size` (`lower_dataset_item`).
            if is_zero(keyed(dataset, "block_size")) {
                return Err(invalid(
                    &format!("benchmark.{placement}[{index}].block_size"),
                    "prompt block size must be at least 1",
                ));
            }
            if is_zero(
                dataset
                    .get("prompts")
                    .and_then(|prompts| keyed(prompts, "block_size")),
            ) {
                return Err(invalid(
                    &format!("benchmark.{placement}[{index}].prompts.block_size"),
                    "prompt block size must be at least 1",
                ));
            }
        }
    }
    // Exactly one of the two canonical model sources authors the run's models.
    if authored(field("model")) == authored(field("models")) {
        return Err(invalid(
            "benchmark.model / benchmark.models",
            "exactly one of benchmark.model or benchmark.models is required",
        ));
    }
    // The plural dataset form is a single-entry list whose entry carries a
    // non-empty `name`.
    if let Some(entries) = field("datasets").and_then(ConfigYamlValue::as_sequence) {
        if entries.len() != 1 {
            return Err(invalid(
                "benchmark.datasets",
                "benchmark.datasets must list exactly one dataset",
            ));
        }
        if !entries[0]
            .get("name")
            .and_then(ConfigYamlValue::as_str)
            .is_some_and(|name| !name.is_empty())
        {
            return Err(invalid(
                "benchmark.datasets[0].name",
                "dataset name must not be empty",
            ));
        }
    }
    // An empty phase mapping (`{}`) lowers to a `concurrency` phase named after
    // its placement with no stop condition (`lower_phase_item`), which
    // `validate_phase_stops` refuses unless a `scenario`, a finite replay or a
    // recorded corpus supplies the bound (see the doc comment above).
    // `scenario` is a benchmark-level key only (`CanonicalPhaseYaml` denies
    // unknown phase keys), so that read can only ever fire for the benchmark;
    // `finite_replay` is hoisted from any phase to the run level by the decode,
    // so it is read at both.
    let authors_stop_source = |node: &ConfigYamlValue| {
        node.get("scenario")
            .is_some_and(|scenario| !scenario.is_null())
            || ["finite_replay", "finiteReplay"].into_iter().any(|key| {
                node.get(key).is_some_and(|value| {
                    aiperf_workloads::resolve::options::config::yaml_value::lax_bool(value)
                        == Some(true)
                })
            })
    };
    let mut authored_datasets: Vec<&ConfigYamlValue> = Vec::new();
    for placement in ["dataset", "datasets"] {
        authored_datasets.extend(items(field(placement)));
    }
    let only_synthetic = !authored_datasets.is_empty()
        && authored_datasets
            .iter()
            .all(|dataset| is_synthetic(dataset));
    let stop_may_be_supplied = authors_stop_source(benchmark)
        || ["phases", "warmup", "profiling"]
            .into_iter()
            .flat_map(|placement| items(field(placement)))
            .any(authors_stop_source)
        || !only_synthetic;
    if !stop_may_be_supplied {
        for placement in ["phases", "warmup", "profiling"] {
            for (index, phase) in items(field(placement)).iter().enumerate() {
                if !phase.as_mapping().is_some_and(<[_]>::is_empty) {
                    continue;
                }
                // An empty item authors no `name`; the lowering names it after
                // its placement (`lower_phase_item`).
                let name = if placement == "warmup" {
                    "warmup"
                } else {
                    "profiling"
                };
                return Err(invalid(
                    &format!("benchmark.{placement}[{index}]"),
                    &format!(
                        "Phase '{name}': at least one of 'requests', 'duration', or \
                         'sessions' must be specified"
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Whether `dataset` lowers to the synthetic kind, the one dataset kind that
/// can never be a recorded-agent or graph corpus bounding a phase. The
/// Config-v2 decode selects the variant from the authored `type` alone:
/// `file`, `public` and `agent_tasks` name those variants, while an absent
/// `type` — or `type: synthetic` — lowers to synthetic
/// (`aiperf_workloads::resolve::options::canonical_options::dataset`, the
/// synthetic arm).
fn is_synthetic(dataset: &ConfigYamlValue) -> bool {
    dataset
        .get("type")
        .and_then(ConfigYamlValue::as_str)
        .is_none_or(|kind| kind == "synthetic")
}

/// Whether `value` is a `--time` value `sbatch` accepts.
///
/// Mirrors Slurm's own acceptance rather than a clock grammar. `sbatch` converts
/// the directive with `time_str2mins` (`src/common/slurm_opt.c:4122-4135` at
/// revision `2a2d1617d6b522ad58e907e9a108cea7fbf8be1a`), which refuses `NO_VAL`
/// and maps a zero duration to `INFINITE`. `time_str2secs`
/// (`src/common/parse_time.c:846-895`) accepts the case-insensitive spellings
/// `-1`, `INFINITE` and `UNLIMITED`, and otherwise requires
/// `_is_valid_timespec` (`:113-164`):
///
/// - only digits, `-` and `:` may appear;
/// - at most one `-` and at most two `:`;
/// - a `-` may not follow a `:`;
/// - the number of digit *groups* must reach two for `M:S`, three for `H:M:S`,
///   three for `D-H:M` and four for `D-H:M:S`.
///
/// No component is bounded: Slurm accepts `99:99:99`, so this does too. A value
/// that only *looks* like a clock (`1h`, `1.5`, `1:`) is refused, because
/// `sbatch` refuses it.
fn is_slurm_time_limit(value: &str) -> bool {
    if value.eq_ignore_ascii_case("-1")
        || value.eq_ignore_ascii_case("INFINITE")
        || value.eq_ignore_ascii_case("UNLIMITED")
    {
        return true;
    }
    let (mut digits, mut dashes, mut colons) = (0u32, 0u32, 0u32);
    let mut in_digits = false;
    for character in value.chars() {
        match character {
            '0'..='9' => {
                if !in_digits {
                    digits += 1;
                    in_digits = true;
                }
            }
            '-' => {
                in_digits = false;
                dashes += 1;
                if colons > 0 {
                    return false;
                }
            }
            ':' => {
                in_digits = false;
                colons += 1;
            }
            _ => return false,
        }
    }
    if digits == 0 || dashes > 1 || colons > 2 {
        return false;
    }
    if dashes > 0 {
        !((colons == 1 && digits < 3) || (colons == 2 && digits < 4))
    } else {
        !((colons == 1 && digits < 2) || (colons == 2 && digits < 3))
    }
}

/// Render one `#SBATCH` option value so a directive line survives `sbatch`'s own
/// scanner.
///
/// `sbatch` does not shell-parse a directive: it splits the line with
/// `get_argument` (`src/sbatch/opt.c`), which honours single and double quotes
/// and backslash escapes, and treats an unquoted `#` as the start of a comment.
/// An unquoted value containing whitespace therefore becomes a second option
/// token — `--job-name=my bench` submits as `--job-name=my` plus an invalid
/// `bench` — and an unquoted `#` silently truncates the value. A bare quote or
/// backslash is a scanner error. Such values are double-quoted with `\` and `"`
/// escaped; values needing none of that stay bare, so the common script is
/// unchanged.
fn directive_value(value: &str) -> String {
    if !value.contains(|character: char| {
        character.is_whitespace() || matches!(character, '#' | '"' | '\'' | '\\')
    }) {
        return value.to_owned();
    }
    let mut quoted = String::with_capacity(value.len() + 2);
    quoted.push('"');
    for character in value.chars() {
        if matches!(character, '\\' | '"') {
            quoted.push('\\');
        }
        quoted.push(character);
    }
    quoted.push('"');
    quoted
}

/// Refuse an authored path value that cannot be emitted into the script.
///
/// The value comes from argv alone, so a refusal here is an invalid option
/// value and exits 2 (`docs/rust/reference/cli-exit-codes.md`). The flag is carried
/// into the message because several path options share this check.
fn validate_raw_script_path(flag: &str, path: &Path) -> anyhow::Result<()> {
    let value = path.to_str().ok_or_else(|| {
        aiperf_core::terminal::output::usage_error(format!(
            "{flag}: SLURM script path is not UTF-8"
        ))
    })?;
    if value.contains(['\n', '\r', '\0']) {
        return Err(aiperf_core::terminal::output::usage_error(format!(
            "{flag}: SLURM script path contains a line break or NUL"
        )));
    }
    Ok(())
}

/// Quote a path for the generated script.
///
/// This runs on resolved paths — the canonicalized config, the resolved run
/// directory and the resolved executable — so a value that cannot be emitted
/// here may have acquired its bytes from the filesystem (a symlink target, a
/// relative executable resolved against cwd). That is a runtime failure, not a
/// usage error: the authored argv value already passed
/// [`validate_raw_script_path`].
fn shell_quote(path: &Path) -> anyhow::Result<String> {
    let value = path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("SLURM script path is not UTF-8"))?;
    anyhow::ensure!(
        !value.contains(['\n', '\r', '\0']),
        "SLURM script path contains a line break or NUL"
    );
    Ok(format!("'{}'", value.replace('\'', "'\"'\"'")))
}

/// Resolve the absolute run directory: the explicit `--run-dir`, else
/// `<job-name>-slurm-run` beside the resolved config.
///
/// Both forms are then checked against the launch step's requirements
/// (`launch::prepare_run_directory`) so a root it would refuse is reported
/// here, before the allocation is spent, instead of after `sbatch` grants it.
fn resolve_run_dir(request: &ScriptRequest<'_>, config: &Path) -> anyhow::Result<PathBuf> {
    let run_dir = match request.run_dir {
        Some(path) => resolve_ancestor_symlinks(path).map_err(|error| {
            anyhow::anyhow!("failed to resolve --run-dir {}: {error}", path.display())
        })?,
        None => {
            let parent = config.parent().ok_or_else(|| {
                anyhow::anyhow!(
                    "config path {} has no parent directory for the default --run-dir",
                    config.display()
                )
            })?;
            parent.join(run_directory_name(request.job_name))
        }
    };
    validate_run_dir(&run_dir)?;
    Ok(run_dir)
}

/// Resolve `.`/`..` and every symlink in the ancestors of `path`, leaving the
/// final component unresolved.
///
/// Shared filesystems are routinely reached through a symlink (`/scratch`,
/// macOS's `/var`), and the launch step walks every component without following
/// links, so an unresolved ancestor symlink fails the job after the allocation
/// is granted. Resolving ancestors here keeps that refusal for what it is
/// meant to protect — the private run root — without rejecting a normal shared
/// path.
///
/// The final component is deliberately *not* resolved: the launch step refuses
/// a symlink run root, and [`validate_run_dir`] reports it. Resolution assumes
/// the compute node sees the same ancestor layout as this host; a path that is
/// a symlink only on the compute node is still refused there, not silently
/// followed.
fn resolve_ancestor_symlinks(path: &Path) -> std::io::Result<PathBuf> {
    // `current_dir` is kernel-canonical, so a relative path joins a real base.
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let components: Vec<_> = absolute.components().collect();
    let mut resolved = PathBuf::new();
    for (index, component) in components.iter().enumerate() {
        let is_final = index + 1 == components.len();
        match component {
            Component::Prefix(_) | Component::RootDir => resolved.push(component.as_os_str()),
            Component::CurDir => {}
            // `resolved` is canonical and symlink-free, so lexical `..` is the
            // real parent here even when the input crossed a symlink.
            Component::ParentDir => {
                resolved.pop();
            }
            Component::Normal(name) => {
                if is_final {
                    resolved.push(name);
                    continue;
                }
                let candidate = resolved.join(name);
                match std::fs::symlink_metadata(&candidate) {
                    Ok(metadata) if metadata.file_type().is_symlink() => {
                        let target = std::fs::read_link(&candidate)?;
                        let target = if target.is_absolute() {
                            target
                        } else {
                            resolved.join(target)
                        };
                        // The target may itself contain links and `..`; a
                        // dangling link is an unusable ancestor.
                        resolved = std::fs::canonicalize(&target)?;
                    }
                    Ok(_) => resolved.push(name),
                    // The tail does not exist yet; keep it verbatim so
                    // `validate_run_dir` can report the first missing ancestor.
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                        resolved.push(name);
                    }
                    Err(error) => return Err(error),
                }
            }
        }
    }
    Ok(resolved)
}

/// Whether this process may create a new entry in `directory`.
///
/// The launch step creates the run root with `mkdir` and then its private
/// incarnation with `mkdir` *inside* that root, so each directory it lands in
/// needs write **and** search (`w`+`x`). `access(2)` asks the kernel for that
/// answer instead of re-deriving it from the owner/group/other mode bits, which
/// cannot see everything the VFS does. The group class depends on the caller's
/// supplementary groups (`in_group_p`), not just its primary GID; and a directory
/// with an extended POSIX ACL is decided by its named-user and named-group
/// entries. A mode-bit test would refuse, for example, a `0770` parent directory
/// that grants this user `rwx` through a named-user ACL entry while the caller is
/// neither its owner nor in its owning group: the *other* class is `---`, yet
/// `mkdir` succeeds there.
///
/// `access(2)` checks the **real** UID/GID, and for capabilities the permitted
/// set when the real UID is 0 and an empty set otherwise; `mkdir` uses the
/// filesystem (effective) credentials. The two agree for ordinary execution,
/// where real and effective IDs are equal and no relevant capability is held —
/// the case this pre-submission check targets. Under set-user-ID or otherwise
/// split real/effective credentials they can differ, so this reports the invoking
/// user's authority rather than guaranteeing what the launch process can do. A
/// normal root process is still allowed through: its real UID is 0, so the check
/// uses its permitted capabilities, `CAP_DAC_OVERRIDE` included — matching what
/// `mkdir` can do when real and effective IDs are both 0.
///
/// The kernel's answer is returned whole rather than collapsed to a boolean:
/// `access(2)` fails for reasons other than a missing mode bit, and each names
/// a different fix. `EACCES` is the ordinary "no write or no search bit" case,
/// `EROFS` a read-only mount, and `ENOENT`/`ELOOP` a path that cannot be
/// resolved. Reporting all of them as "not writable" sends the user after
/// permissions they already have.
fn admits_new_entry(directory: &Path) -> std::io::Result<()> {
    use std::os::unix::ffi::OsStrExt;
    // A path component cannot contain NUL, so this only fails for a path that
    // could not exist; report it as an unusable path rather than panicking.
    let path = std::ffi::CString::new(directory.as_os_str().as_bytes()).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "path contains a NUL byte")
    })?;
    // SAFETY: `path` is a valid NUL-terminated string that outlives the call;
    // access(2) has no other preconditions and does not mutate process state.
    if unsafe { libc::access(path.as_ptr(), libc::W_OK | libc::X_OK) } == 0 {
        Ok(())
    } else {
        // Only read on failure: `last_os_error` is meaningful solely for the
        // call that just reported the error.
        Err(std::io::Error::last_os_error())
    }
}

/// Report a run directory the launch step would refuse, before submission.
///
/// Mirrors `launch::prepare_run_directory`: every existing component must be a
/// real directory, an existing final root must be owned by the current user
/// with no group or other *write* bits, and whichever directory the launch step
/// creates in must admit a new entry. The final root may be absent — the launch
/// step creates it private — but an absent intermediate component is refused
/// because the launch step creates only the final root.
fn validate_run_dir(run_dir: &Path) -> anyhow::Result<()> {
    anyhow::ensure!(
        run_dir.is_absolute(),
        "SLURM run directory must be absolute: {}",
        run_dir.display()
    );
    let components: Vec<_> = run_dir.components().collect();
    let mut current = PathBuf::new();
    for (index, component) in components.iter().enumerate() {
        current.push(component.as_os_str());
        let is_final = index + 1 == components.len();
        match std::fs::symlink_metadata(&current) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    anyhow::bail!(
                        "SLURM run directory {} is a symbolic link; the launch step refuses a \
                         symlink run root — pass a real directory",
                        current.display()
                    );
                }
                anyhow::ensure!(
                    metadata.is_dir(),
                    "SLURM run directory component {} is not a directory",
                    current.display()
                );
                if is_final {
                    // SAFETY: geteuid has no preconditions and does not mutate
                    // process state.
                    let euid = unsafe { libc::geteuid() };
                    anyhow::ensure!(
                        metadata.uid() == euid && metadata.mode() & 0o022 == 0,
                        "SLURM run directory {} must be owned by the current user and not \
                         group- or other-writable (mode 0755 or stricter); found mode {:o}",
                        current.display(),
                        metadata.mode() & 0o777,
                    );
                    // The launch step creates its private incarnation inside an
                    // existing run root, so a root this user cannot write to
                    // fails there — after the allocation is granted.
                    if let Err(error) = admits_new_entry(&current) {
                        anyhow::bail!(
                            "SLURM run directory {} does not admit a new entry ({error}); the \
                             launch step creates its private incarnation inside it, so the job \
                             would fail with the same error after the allocation is granted — \
                             pass a writable --run-dir",
                            current.display(),
                        );
                    }
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                anyhow::ensure!(
                    is_final,
                    "SLURM run directory ancestor {} does not exist; the launch step creates only \
                     the final run directory",
                    current.display()
                );
                // The launch step creates the absent final root with `mkdir` in
                // its parent. Report a parent that cannot hold it here, where the
                // user can fix the path, instead of after `sbatch` granted the
                // allocation.
                let parent = current.parent().unwrap_or_else(|| Path::new("/"));
                if let Err(error) = admits_new_entry(parent) {
                    anyhow::bail!(
                        "SLURM run directory {} cannot be created: its parent {} does not admit \
                         a new entry ({error}), so the job would fail with the same error after \
                         the allocation is granted — pass a writable --run-dir",
                        current.display(),
                        parent.display(),
                    );
                }
            }
            Err(error) => {
                return Err(error).with_context(|| {
                    format!("inspecting SLURM run directory {}", current.display())
                });
            }
        }
    }
    Ok(())
}

/// Resolve the executable the generated script invokes.
///
/// The script runs on a compute node, so the default is `aiperf` from that
/// node's `PATH`: this host's binary is not assumed to exist there, and blindly
/// embedding it would trade one silent failure for another. An explicit
/// `--executable` pins the compute-node binary; it is made absolute and, when
/// this host can see it, checked so the job does not fail after the allocation
/// is granted. The launch step propagates the chosen binary to every rank
/// (`launch::run` re-invokes `current_exe`), so this selection covers the whole
/// allocation.
fn resolve_executable(
    explicit: Option<&Path>,
    warnings: &mut Vec<String>,
) -> anyhow::Result<String> {
    let Some(path) = explicit else {
        let current = std::env::current_exe().ok();
        let on_path = executable_on_path("aiperf");
        if let Some(note) = path_executable_note(current.as_deref(), on_path.as_deref()) {
            warnings.push(note);
        }
        return Ok("aiperf".to_owned());
    };
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|error| {
                anyhow::anyhow!("failed to resolve --executable {}: {error}", path.display())
            })?
            .join(path)
    };
    match std::fs::metadata(&absolute) {
        Ok(metadata) => {
            anyhow::ensure!(
                metadata.is_file(),
                "--executable {} is not a regular file",
                absolute.display()
            );
            anyhow::ensure!(
                metadata.mode() & 0o111 != 0,
                "--executable {} is not executable",
                absolute.display()
            );
        }
        // A compute-node path need not exist on this host (per-node installs,
        // a different mount). Report it rather than refuse a valid selection.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            warnings.push(format!(
                "--executable {} does not exist on this host; the compute node must provide it",
                absolute.display()
            ));
        }
        Err(error) => {
            return Err(error)
                .with_context(|| format!("inspecting --executable {}", absolute.display()));
        }
    }
    shell_quote(&absolute)
}

/// The `aiperf` that the inherited `PATH` would run, as seen from this host.
fn executable_on_path(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|directory| directory.join(name))
        .find(|candidate| {
            std::fs::metadata(candidate)
                .map(|metadata| metadata.is_file() && metadata.mode() & 0o111 != 0)
                .unwrap_or(false)
        })
}

/// Generation-time note for the default `PATH` executable.
///
/// The script does not embed this host's binary: the compute node's `PATH`
/// decides what runs. Name the risk whenever that choice cannot be the binary
/// that generated the script, so a non-PATH build is not silently replaced by
/// another installed version.
fn path_executable_note(current: Option<&Path>, on_path: Option<&Path>) -> Option<String> {
    let Some(on_path) = on_path else {
        return Some(
            "`aiperf` is not on PATH; the generated script will fail after the allocation unless \
             the compute node provides it — pass --executable <path> to pin the compute-node binary"
                .to_owned(),
        );
    };
    match current {
        Some(current) if !same_file(current, on_path) => Some(format!(
            "the generated script runs `aiperf` from PATH ({}), but this binary is {}; pass \
             --executable <path> to pin the compute-node binary",
            on_path.display(),
            current.display()
        )),
        _ => None,
    }
}

fn same_file(left: &Path, right: &Path) -> bool {
    let canonical =
        |path: &Path| std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    canonical(left) == canonical(right)
}

/// The default run-directory name derived from a SLURM job name.
///
/// A job name is a label, not a path: `/` is legal in it (`sbatch --job-name`).
/// The default run directory is one component beside the resolved config, so a
/// separator carried through would make it a multi-component path instead. The
/// launch step creates only the final root (`prepare_run_directory`), so a
/// missing intermediate component fails the job on its first line after the
/// allocation is granted. Separators are therefore replaced here; the
/// `#SBATCH --job-name` directive still carries the user's exact name.
fn run_directory_name(job_name: &str) -> String {
    format!("{}-slurm-run", job_name.replace('/', "_"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An authored path value that cannot be emitted is decided from argv
    /// alone, so it is an invalid option value (exit 2) and names its flag.
    #[test]
    fn unrepresentable_raw_script_paths_are_usage_errors() {
        use std::os::unix::ffi::OsStrExt;

        for bytes in [&b"/a\0b"[..], &b"/a\rb"[..], &b"/a\xffb"[..]] {
            let path = Path::new(std::ffi::OsStr::from_bytes(bytes));
            let result = validate_raw_script_path("--run-dir", path);
            let error = result.expect_err("invalid script path");
            assert!(aiperf_core::terminal::output::is_usage_error(&error));
            assert!(
                error.to_string().starts_with("--run-dir: "),
                "the refusal must name its option: {error}"
            );
        }
    }

    /// The emission-time quoter runs on resolved paths, whose bytes can come
    /// from the filesystem, so its refusal stays a runtime failure (exit 1).
    #[test]
    fn unrepresentable_resolved_script_paths_are_runtime_failures() {
        use std::os::unix::ffi::OsStrExt;

        for bytes in [&b"/a\0b"[..], &b"/a\rb"[..], &b"/a\xffb"[..]] {
            let path = Path::new(std::ffi::OsStr::from_bytes(bytes));
            let error = shell_quote(path).expect_err("invalid script path");
            assert!(!aiperf_core::terminal::output::is_usage_error(&error));
        }
    }

    fn request<'a>(config: &'a Path, worker_groups: u32) -> ScriptRequest<'a> {
        ScriptRequest {
            config,
            worker_groups,
            job_name: "aiperf",
            partition: None,
            account: None,
            time: "01:00:00",
            nodes: None,
            ntasks_per_node: 1,
            gpus_per_node: None,
            controller_port: None,
            run_dir: None,
            executable: None,
        }
    }

    /// The smallest Config v2 document the structural preflight accepts: one
    /// model, one finite dataset, one `concurrency` phase. Generation never
    /// materializes it, so it only has to carry a valid *shape*.
    const VALID_CONFIG: &str = "\
schemaVersion: \"2.0\"
benchmark:
  model: mock-model
  endpoint:
    url: http://127.0.0.1:8000/v1/chat/completions
    type: chat
  dataset:
    type: synthetic
    entries: 8
    prompts:
      isl: 50
      osl: 20
  phases:
    type: concurrency
    requests: 4
    concurrency: 2
";

    fn config_fixture(directory: &tempfile::TempDir) -> PathBuf {
        let path = directory.path().join("benchmark.yaml");
        std::fs::write(&path, VALID_CONFIG).expect("write config fixture");
        path
    }

    /// Assert generation refused `value` as a usage error (exit 2) that names
    /// exactly `flag`, not one of its siblings in the shared validation loop.
    fn assert_named_usage_error(result: anyhow::Result<GeneratedScript>, flag: &str, value: &str) {
        let error = result.expect_err("a directive control character is refused");
        assert!(
            aiperf_core::terminal::output::is_usage_error(&error),
            "{flag} {value:?}: a bad flag value is a usage error (exit 2): {error:#}"
        );
        assert!(
            error.to_string().contains(flag),
            "{flag} {value:?}: the message names the offending flag: {error}"
        );
        for other in ["--job-name", "--partition", "--account", "--time"] {
            assert!(
                other == flag || !error.to_string().contains(other),
                "{flag} {value:?}: the message must not name {other}: {error}"
            );
        }
    }

    /// A regular file that is not a Config v2 source cannot launch, so
    /// generation must refuse it before `sbatch` spends the allocation.
    ///
    /// The launch step's first operation on these bytes is
    /// `guard_config_v2_yaml_source` (`aiperf_workloads::resolve::config::yaml_guard`),
    /// so nothing this refuses could have launched. The empty case is the
    /// launch step's own "Configuration file is empty" refusal.
    #[test]
    fn an_unparseable_config_is_refused_at_generation() {
        let directory = tempfile::tempdir().expect("fixture directory");
        for (name, body) in [
            ("truncated-flow.yaml", "this is not: [valid yaml\n"),
            ("empty.yaml", ""),
            ("whitespace-only.yaml", "   \n\t\n"),
            ("comment-only.yaml", "# filled in later\n"),
            ("null.yaml", "null\n"),
            ("tilde.yaml", "~\n"),
            ("document-only.yaml", "---\n"),
            ("bom-only.yaml", "\u{feff}"),
        ] {
            let config = directory.path().join(name);
            std::fs::write(&config, body).expect("write config fixture");
            let error = build_sbatch_script(&request(&config, 2))
                .expect_err("an unparseable config must not generate a script");
            let message = format!("{error:#}");
            assert!(
                message.contains("Config-v2") || message.contains("config file is empty"),
                "{name} must be refused with a config diagnostic, got: {message}"
            );
        }
    }

    /// The guard must not become a config *validator*: a config whose
    /// environment references resolve only on the compute node still
    /// generates, because substitution is not part of the check.
    #[test]
    fn a_config_with_compute_node_environment_references_still_generates() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = directory.path().join("benchmark.yaml");
        std::fs::write(
            &config,
            "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://localhost:8000, api_key: '${COMPUTE_NODE_ONLY_KEY}'}\n  tokenizer: {name: builtin}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
        )
        .expect("write config fixture");
        build_sbatch_script(&request(&config, 2)).expect("a template config must still generate");
    }

    #[test]
    fn default_script_is_exact() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);
        let absolute = std::fs::canonicalize(&config).expect("canonical config");
        let run_dir = absolute
            .parent()
            .expect("config parent")
            .join("aiperf-slurm-run");

        let script = build_sbatch_script(&request(&config, 4)).expect("script");

        assert_eq!(script.run_dir, run_dir);
        assert_eq!(
            script.text,
            format!(
                "#!/bin/bash\n\
                 #SBATCH --job-name=aiperf\n\
                 #SBATCH --nodes=5\n\
                 #SBATCH --ntasks=5\n\
                 #SBATCH --ntasks-per-node=1\n\
                 #SBATCH --time=01:00:00\n\
                 \n\
                 set -euo pipefail\n\
                 # no --controller-port: the controller binds an ephemeral port and publishes\n\
                 # its endpoint to a file in the run directory; worker groups discover it there\n\
                 exec aiperf slurm run --launch --config '{config}' --run-dir '{run}'\n",
                run = run_dir.display(),
                config = absolute.display()
            )
        );
    }

    #[test]
    fn optional_directives_and_node_override_apply() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);
        let script = build_sbatch_script(&ScriptRequest {
            job_name: "myrun",
            partition: Some("batch"),
            account: Some("proj123"),
            time: "02:30:00",
            nodes: Some(2),
            // Two nodes must be allowed to hold the five tasks the four worker
            // groups plus the controller request.
            ntasks_per_node: 3,
            gpus_per_node: Some(8),
            controller_port: Some(9700),
            ..request(&config, 4)
        })
        .expect("script")
        .text;

        assert!(script.contains("#SBATCH --job-name=myrun\n"));
        assert!(script.contains("#SBATCH --partition=batch\n"));
        assert!(script.contains("#SBATCH --account=proj123\n"));
        assert!(script.contains("#SBATCH --gpus-per-node=8\n"));
        assert!(script.contains("#SBATCH --time=02:30:00\n"));
        assert!(script.contains("#SBATCH --ntasks-per-node=3\n"));
        // The node override never changes the task count: the controller is
        // always one task beyond the requested worker groups.
        assert!(script.contains("#SBATCH --nodes=2\n"));
        assert!(script.contains("#SBATCH --ntasks=5\n"));
        assert!(script.contains("export AIPERF_CONTROLLER_PORT=9700\n"));
        // The default run directory is named for the job, beside the config.
        assert!(script.contains("/myrun-slurm-run'\n"), "{script}");
    }

    #[test]
    fn node_and_task_directives_must_describe_a_placeable_allocation() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);

        // Four worker groups plus the controller are five tasks. Two nodes at the
        // default one task per node can hold only two, so sbatch refuses the
        // allocation ("Requested node configuration is not available"). The
        // generator must refuse it rather than emit an unsubmittable script.
        let too_small = build_sbatch_script(&ScriptRequest {
            nodes: Some(2),
            ..request(&config, 4)
        })
        .expect_err("an allocation too small for its task count is refused");
        assert!(
            too_small
                .to_string()
                .contains("--nodes 2 × --ntasks-per-node 1 = 2 task slot(s) cannot hold 5"),
            "{too_small}"
        );
        assert!(
            too_small
                .to_string()
                .contains("raise --nodes to at least 5"),
            "{too_small}"
        );
        assert!(
            too_small
                .to_string()
                .contains("--ntasks-per-node to at least 3"),
            "{too_small}"
        );
        assert!(
            aiperf_core::terminal::output::is_usage_error(&too_small),
            "a bad flag value is a usage error (exit 2): {too_small:#}"
        );

        // The single-node request is the same defect in its most common form:
        // with the default per-node count it can hold only one of the two tasks.
        let single_node = build_sbatch_script(&ScriptRequest {
            nodes: Some(1),
            ..request(&config, 1)
        })
        .expect_err("a single node cannot hold the controller plus a worker group");
        assert!(
            single_node
                .to_string()
                .contains("--ntasks-per-node to at least 2"),
            "{single_node}"
        );

        // The same node count is accepted once the per-node count can hold every
        // task, and the emitted directives then agree.
        let script = build_sbatch_script(&ScriptRequest {
            nodes: Some(2),
            ntasks_per_node: 3,
            ..request(&config, 4)
        })
        .expect("2 nodes × 3 tasks per node holds 5 tasks")
        .text;
        assert!(script.contains("#SBATCH --nodes=2\n"), "{script}");
        assert!(script.contains("#SBATCH --ntasks=5\n"), "{script}");
        assert!(script.contains("#SBATCH --ntasks-per-node=3\n"), "{script}");

        // The default node count (one node per task) can always hold the tasks,
        // so no default invocation is refused.
        for worker_groups in [1_u32, 2, 7] {
            for ntasks_per_node in [1_u32, 4] {
                build_sbatch_script(&ScriptRequest {
                    ntasks_per_node,
                    ..request(&config, worker_groups)
                })
                .expect("the default node count holds every task");
            }
        }
    }

    #[test]
    fn generation_is_offline_and_never_creates_material() {
        let directory = tempfile::tempdir().unwrap();
        let config = config_fixture(&directory);
        let script = build_sbatch_script(&request(&config, 3)).unwrap();
        assert!(!script.run_dir.exists());
        assert!(!script.text.contains("AIPERF_PRIVATE_BOOTSTRAP"));
        assert!(!script.text.contains("BOOTSTRAP_FILE"));
        assert!(!script.text.contains("9500"));
    }

    #[test]
    fn directive_values_that_would_split_or_truncate_are_quoted() {
        let directory = tempfile::tempdir().unwrap();
        let config = config_fixture(&directory);
        let script = |job_name: &str| {
            build_sbatch_script(&ScriptRequest {
                job_name,
                ..request(&config, 2)
            })
            .expect("script")
            .text
        };

        // `sbatch` splits a directive with its own scanner: an unquoted space
        // makes `bench` a second, invalid option token.
        assert!(
            script("my bench").contains("#SBATCH --job-name=\"my bench\"\n"),
            "{}",
            script("my bench")
        );
        // An unquoted `#` starts a comment and silently truncates the name.
        assert!(
            script("run #1").contains("#SBATCH --job-name=\"run #1\"\n"),
            "{}",
            script("run #1")
        );
        // A bare quote or backslash is a scanner error, not a value.
        assert!(
            script("it's").contains("#SBATCH --job-name=\"it's\"\n"),
            "{}",
            script("it's")
        );
        assert!(
            script("a\\b").contains("#SBATCH --job-name=\"a\\\\b\"\n"),
            "{}",
            script("a\\b")
        );
        assert!(
            script("say \"hi\"").contains("#SBATCH --job-name=\"say \\\"hi\\\"\"\n"),
            "{}",
            script("say \"hi\"")
        );
        // A plain name is emitted unchanged.
        assert!(
            script("aiperf").contains("#SBATCH --job-name=aiperf\n"),
            "{}",
            script("aiperf")
        );
    }

    #[test]
    fn shell_paths_are_quoted_and_directive_injection_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        let config = directory.path().join("config 'quoted'.yaml");
        std::fs::write(&config, VALID_CONFIG).unwrap();
        let script = build_sbatch_script(&request(&config, 1)).unwrap();
        assert!(script.text.contains("'\"'\"'"));
        assert!(
            build_sbatch_script(&ScriptRequest {
                job_name: "evil\n#SBATCH --other",
                ..request(&config, 1)
            })
            .is_err()
        );
    }

    /// A directory, FIFO or device canonicalizes successfully but cannot be read
    /// as a Config v2 source. Generating a script for one defers the failure to
    /// after `sbatch` has allocated the nodes.
    #[test]
    fn config_must_be_a_regular_file() {
        let directory = tempfile::tempdir().unwrap();
        let error = build_sbatch_script(&request(directory.path(), 1))
            .expect_err("a directory is not a Config v2 source");
        assert!(error.to_string().contains("not a regular file"), "{error}");
    }

    /// A FIFO canonicalizes and is a directory entry, but it is not a regular
    /// file. Without the check, generation emits a script whose launch step
    /// blocks in `read_to_string` until a writer appears — after `sbatch` has
    /// already allocated the nodes.
    #[cfg(unix)]
    #[test]
    fn config_fifo_is_refused() {
        use std::os::unix::ffi::OsStrExt;
        let directory = tempfile::tempdir().unwrap();
        let fifo = directory.path().join("benchmark.fifo");
        let name = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: `name` is a valid NUL-terminated path and mkfifo has no
        // aliasing preconditions.
        let created = unsafe { libc::mkfifo(name.as_ptr(), 0o600) };
        assert_eq!(created, 0, "mkfifo: {}", std::io::Error::last_os_error());
        assert!(fifo.exists(), "a FIFO is a directory entry");
        assert!(!fifo.is_file(), "a FIFO is not a regular file");

        let error =
            build_sbatch_script(&request(&fifo, 1)).expect_err("a FIFO is not a Config v2 source");
        assert!(error.to_string().contains("not a regular file"), "{error}");
    }

    /// Canonicalization resolves the link before the regular-file check, so a
    /// symlink to a real Config v2 file stays accepted.
    #[cfg(unix)]
    #[test]
    fn config_symlink_to_a_regular_file_is_accepted() {
        use std::os::unix::fs::symlink;
        let directory = tempfile::tempdir().unwrap();
        let target = config_fixture(&directory);
        let link = directory.path().join("benchmark-link.yaml");
        symlink(&target, &link).unwrap();

        let script = build_sbatch_script(&request(&link, 1))
            .expect("a symlink to a regular file is a valid Config v2 source");

        let canonical = std::fs::canonicalize(&target).unwrap();
        assert!(
            script
                .text
                .contains(&format!("--config '{}'", canonical.display())),
            "{}",
            script.text
        );
    }

    /// Slurm's `--time` grammar (`parse_time.c` `_is_valid_timespec`), not a
    /// clock grammar: these are exactly the forms `time_str2secs` accepts.
    #[test]
    fn time_limit_accepts_every_slurm_spelling() {
        for value in [
            "0",        // zero duration: sbatch maps it to INFINITE
            "5",        // MM
            "5:30",     // MM:SS
            "1:00:00",  // HH:MM:SS
            "2-12",     // D-HH
            "1-2:3",    // D-HH:MM
            "1-2:3:4",  // D-HH:MM:SS
            "99:99:99", // Slurm bounds no component
            "INFINITE",
            "infinite",
            "Unlimited",
            "-1",
            // `_is_valid_timespec` accepts a lone dash group: one dash, no
            // colon, at least one digit group.
            "-2",
        ] {
            assert!(
                is_slurm_time_limit(value),
                "{value:?} is a valid SLURM time limit"
            );
        }
    }

    #[test]
    fn time_limit_refuses_what_sbatch_refuses() {
        for value in [
            "",        // time_str2secs returns NO_VAL for an empty string
            " ",       // whitespace is not a digit, dash or colon
            "1h",      // unit suffixes are not accepted by --time
            "1.5",     //
            "1:",      // colon with one digit group
            ":30",     //
            "12:",     // trailing colon with one digit group
            "1:2:3:4", // more than two colons
            "1-2-3",   // more than one dash
            "1:2-3",   // dash after a colon
            "1::2:3",  // three colon-separated groups
            "+5",      //
            "1-2:3:4:5",
        ] {
            assert!(
                !is_slurm_time_limit(value),
                "{value:?} is not a valid SLURM time limit"
            );
        }
    }

    /// An accepted non-default spelling reaches the directive unchanged, and a
    /// refused one is a usage error (exit 2) before any script is emitted.
    #[test]
    fn time_limit_is_emitted_or_refused_before_submission() {
        let directory = tempfile::tempdir().unwrap();
        let config = config_fixture(&directory);

        let script = build_sbatch_script(&ScriptRequest {
            time: "2-12",
            ..request(&config, 1)
        })
        .expect("D-HH is a valid SLURM time limit");
        assert!(
            script.text.contains("#SBATCH --time=2-12\n"),
            "{}",
            script.text
        );

        let error = build_sbatch_script(&ScriptRequest {
            time: "1h",
            ..request(&config, 1)
        })
        .expect_err("`1h` is not a SLURM time limit");
        assert!(
            aiperf_core::terminal::output::is_usage_error(&error),
            "a bad flag value is a usage error (exit 2): {error:#}"
        );
    }

    #[test]
    fn blank_partitions_use_the_cluster_default_and_padded_names_are_trimmed() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);
        let default = build_sbatch_script(&request(&config, 2)).expect("default partition");
        for partition in ["", " ", "\t "] {
            let script = build_sbatch_script(&ScriptRequest {
                partition: Some(partition),
                ..request(&config, 2)
            })
            .expect("blank partition selects the cluster default");
            assert_eq!(script.text, default.text, "{partition:?}");
            assert!(!script.text.contains("#SBATCH --partition="));
            // The default placement is a decision the caller did not ask for, so
            // the changed placement is reported rather than silently swallowed.
            // Only this note is added; the default script's own notes stay.
            assert_eq!(
                script.warnings.len(),
                default.warnings.len() + 1,
                "{partition:?}: {:?}",
                script.warnings
            );
            assert!(
                script.warnings[0].contains("--partition")
                    && script.warnings[0].contains("cluster default"),
                "{partition:?}: {:?}",
                script.warnings
            );
        }
        for partition in ["batch ", " batch", "\tbatch\t"] {
            let script = build_sbatch_script(&ScriptRequest {
                partition: Some(partition),
                ..request(&config, 2)
            })
            .expect("padded name is normalized");
            assert!(script.text.contains("#SBATCH --partition=batch\n"));
            assert_eq!(script.warnings, default.warnings, "{partition:?}");
        }
        // Slurm splits a partition list on commas alone, so every token is
        // trimmed, not just the first and last: `"batch, gpu"` otherwise emits
        // the second token `" gpu"`, which names no partition.
        for partition in ["batch,gpu", "batch, gpu", " batch , gpu ", "batch, ,gpu"] {
            let script = build_sbatch_script(&ScriptRequest {
                partition: Some(partition),
                ..request(&config, 2)
            })
            .expect("a partition list is normalized per token");
            assert!(
                script.text.contains("#SBATCH --partition=batch,gpu\n"),
                "{partition:?}:\n{}",
                script.text
            );
            assert!(
                !script.text.contains("#SBATCH --partition=\""),
                "no token keeps padding worth quoting:\n{}",
                script.text
            );
            assert_eq!(script.warnings, default.warnings, "{partition:?}");
        }
        // A list of only separators names no partition, exactly like a blank
        // value.
        for partition in [",", " , ", ",,"] {
            let script = build_sbatch_script(&ScriptRequest {
                partition: Some(partition),
                ..request(&config, 2)
            })
            .expect("a separator-only list selects the cluster default");
            assert_eq!(script.text, default.text, "{partition:?}");
            assert_eq!(
                script.warnings.len(),
                default.warnings.len() + 1,
                "{partition:?}"
            );
        }

        // A named partition still emits. The empty `--account` and empty
        // `--job-name` values are deliberately still accepted: `sbatch` accepts
        // both, so refusing them would reject an invocation that works.
        let script = build_sbatch_script(&ScriptRequest {
            partition: Some("batch"),
            account: Some(""),
            job_name: "",
            ..request(&config, 2)
        })
        .expect("a named partition and the empty values sbatch accepts still emit")
        .text;
        assert!(script.contains("#SBATCH --partition=batch\n"), "{script}");
        assert!(script.contains("#SBATCH --account=\n"), "{script}");
        assert!(script.contains("#SBATCH --job-name=\n"), "{script}");
    }

    #[test]
    fn partition_control_characters_are_named_usage_errors() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);
        for partition in ["\n", "\r", "\r\n", "batch\n", "\0"] {
            let error = build_sbatch_script(&ScriptRequest {
                partition: Some(partition),
                ..request(&config, 2)
            })
            .expect_err("directive injection is refused");
            assert!(aiperf_core::terminal::output::is_usage_error(&error));
            assert!(error.to_string().contains("--partition"));
        }
    }

    /// One validation loop guards every `#SBATCH` directive against an injected
    /// line break or NUL, so each arm is pinned separately: a per-arm regression
    /// would otherwise change one flag's exit code and message shape unnoticed.
    #[test]
    fn directive_control_characters_name_the_offending_flag() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);
        for value in ["\n", "\r", "\0"] {
            let mut job_name = request(&config, 2);
            job_name.job_name = value;
            assert_named_usage_error(build_sbatch_script(&job_name), "--job-name", value);

            let mut partition = request(&config, 2);
            partition.partition = Some(value);
            assert_named_usage_error(build_sbatch_script(&partition), "--partition", value);

            let mut account = request(&config, 2);
            account.account = Some(value);
            assert_named_usage_error(build_sbatch_script(&account), "--account", value);

            let mut time = request(&config, 2);
            time.time = value;
            assert_named_usage_error(build_sbatch_script(&time), "--time", value);
        }
    }

    #[test]
    fn a_job_name_with_a_separator_still_names_one_run_directory_component() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);
        let absolute = std::fs::canonicalize(&config).expect("canonical config");
        let parent = absolute.parent().expect("config parent").to_owned();

        let script = build_sbatch_script(&ScriptRequest {
            job_name: "team/bench",
            ..request(&config, 2)
        })
        .expect("script");

        // The directive keeps the user's exact name: a `/` is legal there.
        assert!(
            script.text.contains("#SBATCH --job-name=team/bench\n"),
            "{}",
            script.text
        );
        // The derived run directory stays a single component beside the config,
        // which is the only shape the launch step can create.
        assert_eq!(
            script.run_dir.file_name(),
            Some(std::ffi::OsStr::new("team_bench-slurm-run"))
        );
        assert_eq!(script.run_dir.parent(), Some(parent.as_path()));
    }

    #[test]
    fn invalid_inputs_are_refused() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);

        let zero_worker_groups =
            build_sbatch_script(&request(&config, 0)).expect_err("worker groups refused");
        assert!(
            zero_worker_groups
                .to_string()
                .contains("--worker-groups must be >= 1"),
            "{zero_worker_groups}"
        );
        assert!(
            aiperf_core::terminal::output::is_usage_error(&zero_worker_groups),
            "a bad flag value is a usage error (exit 2): {zero_worker_groups:#}"
        );

        let zero_nodes = build_sbatch_script(&ScriptRequest {
            nodes: Some(0),
            ..request(&config, 2)
        })
        .expect_err("zero nodes refused");
        assert!(
            zero_nodes.to_string().contains("--nodes must be >= 1"),
            "{zero_nodes}"
        );
        assert!(
            aiperf_core::terminal::output::is_usage_error(&zero_nodes),
            "a bad flag value is a usage error (exit 2): {zero_nodes:#}"
        );

        let zero_ntasks_per_node = build_sbatch_script(&ScriptRequest {
            ntasks_per_node: 0,
            ..request(&config, 2)
        })
        .expect_err("zero ntasks-per-node refused");
        assert!(
            zero_ntasks_per_node
                .to_string()
                .contains("--ntasks-per-node must be >= 1"),
            "{zero_ntasks_per_node}"
        );
        assert!(
            aiperf_core::terminal::output::is_usage_error(&zero_ntasks_per_node),
            "a bad flag value is a usage error (exit 2): {zero_ntasks_per_node:#}"
        );

        // A zero controller port is a bad flag value like the three above: the
        // shared AIPERF_CONTROLLER_PORT grammar refuses zero, and the refusal must
        // exit 2 (usage) rather than 1 (generation failure).
        let zero_controller_port = build_sbatch_script(&ScriptRequest {
            controller_port: Some(0),
            ..request(&config, 2)
        })
        .expect_err("zero controller port refused");
        assert!(
            zero_controller_port
                .to_string()
                .contains("--controller-port must be a nonzero port"),
            "{zero_controller_port}"
        );
        assert!(
            aiperf_core::terminal::output::is_usage_error(&zero_controller_port),
            "a bad flag value is a usage error (exit 2): {zero_controller_port:#}"
        );
        // The user-visible contract is the process exit code, not just the error
        // class: `dispatch::error_exit_code` is what `main` maps every dispatch
        // error through.
        assert_eq!(
            crate::dispatch::error_exit_code(&zero_controller_port),
            2,
            "a zero --controller-port must exit 2 (usage), not 1 (runtime failure)"
        );
        // A nonzero port still generates the export unchanged.
        let fixed_port = build_sbatch_script(&ScriptRequest {
            controller_port: Some(1),
            ..request(&config, 2)
        })
        .expect("a nonzero controller port is accepted")
        .text;
        assert!(
            fixed_port.contains("export AIPERF_CONTROLLER_PORT=1\n"),
            "{fixed_port}"
        );

        let missing = directory.path().join("nope.yaml");
        let error = build_sbatch_script(&request(&missing, 1)).expect_err("missing config refused");
        assert!(
            error.to_string().contains("config file does not exist"),
            "{error}"
        );
    }

    /// The runtime clamps the controller topology to `MAX_WORKER_GROUPS`
    /// (`worker_group_count_for_run`), so a script that requests more worker
    /// tasks than that spends the allocation on a run whose surplus worker
    /// ranks have no controller-side slot. Generation must refuse the count
    /// before submission rather than emit a script the controller cannot fully
    /// address.
    #[test]
    fn worker_groups_above_the_runtime_bound_are_refused() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);

        let over = build_sbatch_script(&request(&config, MAX_WORKER_GROUPS + 1))
            .expect_err("a count above the runtime bound is refused");
        assert!(
            over.to_string().contains(&format!(
                "--worker-groups must be <= {MAX_WORKER_GROUPS} (got {})",
                MAX_WORKER_GROUPS + 1
            )),
            "{over}"
        );
        assert!(
            aiperf_core::terminal::output::is_usage_error(&over),
            "a bad flag value is a usage error (exit 2): {over:#}"
        );
        assert_eq!(
            crate::dispatch::error_exit_code(&over),
            2,
            "an unaddressable worker-group count must exit 2 (usage), not 1"
        );

        // The bound itself stays addressable: one task per worker group plus
        // the controller.
        let at_bound = build_sbatch_script(&request(&config, MAX_WORKER_GROUPS))
            .expect("the runtime bound is addressable");
        assert!(
            at_bound
                .text
                .contains(&format!("#SBATCH --ntasks={}\n", MAX_WORKER_GROUPS + 1)),
            "{}",
            at_bound.text
        );
    }

    fn executable_fixture(directory: &tempfile::TempDir, name: &str, mode: u32) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = directory.path().join(name);
        std::fs::write(&path, b"#!/bin/sh\n").expect("write executable fixture");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode))
            .expect("set executable fixture mode");
        path
    }

    #[test]
    fn explicit_run_dir_resolves_a_symlinked_ancestor() {
        use std::os::unix::fs::symlink;
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);
        let real = directory.path().join("real");
        std::fs::create_dir(&real).expect("real ancestor");
        let link = directory.path().join("scratch");
        symlink(&real, &link).expect("ancestor symlink");

        let script = build_sbatch_script(&ScriptRequest {
            run_dir: Some(&link.join("run")),
            ..request(&config, 2)
        })
        .expect("a symlinked ancestor is resolved, not refused");

        // The emitted path has no symlinked ancestor, which is the only shape
        // the launch step's no-follow component walk accepts.
        let expected = std::fs::canonicalize(&real)
            .expect("canonical real")
            .join("run");
        assert_eq!(script.run_dir, expected);
        assert!(
            script
                .text
                .contains(&format!("--run-dir '{}'\n", expected.display())),
            "{}",
            script.text
        );
    }

    #[test]
    fn explicit_run_dir_still_refuses_a_symlink_final_root() {
        use std::os::unix::fs::symlink;
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);
        let real = directory.path().join("real");
        std::fs::create_dir(&real).expect("real root");
        let link = directory.path().join("run");
        symlink(&real, &link).expect("final-root symlink");

        let error = build_sbatch_script(&ScriptRequest {
            run_dir: Some(&link),
            ..request(&config, 2)
        })
        .expect_err("a symlink run root is still refused");
        assert!(error.to_string().contains("is a symbolic link"), "{error}");
    }

    #[test]
    fn explicit_run_dir_resolves_parent_dir_components() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);
        let nested = directory.path().join("nested");
        std::fs::create_dir(&nested).expect("nested ancestor");

        let script = build_sbatch_script(&ScriptRequest {
            run_dir: Some(&nested.join("..").join("run")),
            ..request(&config, 2)
        })
        .expect("a `..` component is resolved lexically");

        let expected = std::fs::canonicalize(directory.path())
            .expect("canonical parent")
            .join("run");
        assert_eq!(script.run_dir, expected);
    }

    #[test]
    fn explicit_run_dir_reports_a_missing_ancestor_before_submission() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);

        let error = build_sbatch_script(&ScriptRequest {
            run_dir: Some(&directory.path().join("missing").join("run")),
            ..request(&config, 2)
        })
        .expect_err("a missing intermediate is refused before submission");
        assert!(error.to_string().contains("does not exist"), "{error}");
        assert!(error.to_string().contains("missing"), "{error}");
    }

    #[test]
    fn explicit_run_dir_reports_a_non_private_root_before_submission() {
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);
        let root = directory.path().join("run");
        std::fs::create_dir(&root).expect("run root");
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o775))
            .expect("group-writable root");

        let error = build_sbatch_script(&ScriptRequest {
            run_dir: Some(&root),
            ..request(&config, 2)
        })
        .expect_err("a group-writable root is refused before submission");
        assert!(
            error.to_string().contains("group- or other-writable"),
            "{error}"
        );
    }

    /// A pre-created `--run-dir` under the default umask is 0755. Reading or
    /// traversing the base reveals nothing: the incarnation it holds is created
    /// 0700 and its files 0600, and only a *writable* base lets another user
    /// swap that entry. Generation must accept it, or the repaired workflow is
    /// still refused one layer earlier.
    #[test]
    fn explicit_run_dir_accepts_an_ordinary_0755_root() {
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);
        let root = directory.path().join("run");
        std::fs::create_dir(&root).expect("run root");
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o755))
            .expect("default-umask root");

        let script = build_sbatch_script(&ScriptRequest {
            run_dir: Some(&root),
            ..request(&config, 2)
        })
        .expect("a 0755 run root is usable");
        assert_eq!(script.run_dir, std::fs::canonicalize(&root).unwrap());
    }

    #[test]
    fn explicit_run_dir_refuses_an_other_writable_root() {
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);
        let root = directory.path().join("run");
        std::fs::create_dir(&root).expect("run root");
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o757))
            .expect("other-writable root");

        let error = build_sbatch_script(&ScriptRequest {
            run_dir: Some(&root),
            ..request(&config, 2)
        })
        .expect_err("an other-writable root is refused before submission");
        assert!(
            error.to_string().contains("group- or other-writable"),
            "{error}"
        );
    }

    #[test]
    fn explicit_executable_is_embedded_absolutely() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);
        let executable = executable_fixture(&directory, "aiperf", 0o755);

        let script = build_sbatch_script(&ScriptRequest {
            executable: Some(&executable),
            ..request(&config, 2)
        })
        .expect("an executable file is accepted");

        assert!(
            script.text.contains(&format!(
                "exec '{}' slurm run --launch",
                executable.display()
            )),
            "{}",
            script.text
        );
        assert!(script.warnings.is_empty(), "{:?}", script.warnings);
    }

    #[test]
    fn explicit_executable_must_be_an_executable_file() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);

        let not_executable = executable_fixture(&directory, "aiperf", 0o644);
        let error = build_sbatch_script(&ScriptRequest {
            executable: Some(&not_executable),
            ..request(&config, 2)
        })
        .expect_err("a non-executable file is refused");
        assert!(error.to_string().contains("is not executable"), "{error}");

        let directory_path = directory.path().join("dir");
        std::fs::create_dir(&directory_path).expect("directory fixture");
        let error = build_sbatch_script(&ScriptRequest {
            executable: Some(&directory_path),
            ..request(&config, 2)
        })
        .expect_err("a directory is refused");
        assert!(
            error.to_string().contains("is not a regular file"),
            "{error}"
        );
    }

    #[test]
    fn explicit_executable_absent_from_this_host_is_reported_not_refused() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config = config_fixture(&directory);
        let absent = directory.path().join("compute-only").join("aiperf");

        let script = build_sbatch_script(&ScriptRequest {
            executable: Some(&absent),
            ..request(&config, 2)
        })
        .expect("a compute-node path need not exist on this host");
        assert!(
            script
                .text
                .contains(&format!("exec '{}' slurm run --launch", absent.display())),
            "{}",
            script.text
        );
        assert_eq!(script.warnings.len(), 1, "{:?}", script.warnings);
        assert!(
            script.warnings[0].contains("does not exist on this host"),
            "{:?}",
            script.warnings
        );
    }

    /// A Config v2 document whose *shape* is invalid cannot run, and the
    /// launch step decides that from the document alone. Generation must
    /// refuse it before `sbatch` grants the nodes instead of emitting a
    /// submittable script that fails seconds into the allocation.
    ///
    /// The four cases below are the ones no environment can repair: no
    /// `AIPERF_*` overlay names a phases block, a model name, a phase
    /// concurrency or a dataset entry count, and a `${VAR}` reference is a
    /// non-empty literal in the authored tree.
    #[test]
    fn a_structurally_invalid_config_is_refused_before_submission() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config_with = |name: &str, body: &str| {
            let path = directory.path().join(name);
            std::fs::write(&path, body).expect("write config fixture");
            path
        };
        let valid = VALID_CONFIG;

        // Control: the valid document still generates.
        build_sbatch_script(&request(&config_with("valid.yaml", valid), 2))
            .expect("a valid Config v2 generates");

        for (name, body, expected) in [
            (
                "no_phases.yaml",
                valid.replace(
                    "  phases:\n    type: concurrency\n    requests: 4\n    concurrency: 2\n",
                    "",
                ),
                "at least one profiling phase is required",
            ),
            (
                "empty_model.yaml",
                valid.replace("  model: mock-model\n", "  model: \"\"\n"),
                "model name must not be empty",
            ),
            (
                "concurrency_zero.yaml",
                valid.replace("    concurrency: 2\n", "    concurrency: 0\n"),
                "phase count must be at least 1",
            ),
            (
                "entries_zero.yaml",
                valid.replace("    entries: 8\n", "    entries: 0\n"),
                "dataset count must be at least 1",
            ),
            (
                // The profiling gate follows the resolved role, so a
                // `warmup:`-only document carries none.
                "warmup_only.yaml",
                valid.replace(
                    "  phases:\n    type: concurrency\n    requests: 4\n    concurrency: 2\n",
                    "  warmup:\n    type: concurrency\n    requests: 4\n",
                ),
                "at least one profiling phase is required",
            ),
            (
                // A `phases:` item with an unreserved name and no `kind`
                // resolves no role, so it is not profiling either.
                "kindless_phase.yaml",
                valid.replace(
                    "  phases:\n    type: concurrency\n    requests: 4\n    concurrency: 2\n",
                    "  phases:\n    - name: load\n      type: concurrency\n      requests: 4\n",
                ),
                "at least one profiling phase is required",
            ),
            (
                // The count comparison uses the launch decode's lax integer
                // coercion, so a quoted zero is zero there too.
                "lax_zero.yaml",
                valid.replace("    requests: 4\n", "    requests: \"0\"\n"),
                "phase count must be at least 1",
            ),
            (
                // Every canonical key also decodes its camelCase alias, so a
                // zero authored under that spelling is the same zero.
                "camel_prefill_concurrency.yaml",
                valid.replace(
                    "    concurrency: 2\n",
                    "    concurrency: 2\n    prefillConcurrency: 0\n",
                ),
                "phase count must be at least 1",
            ),
            (
                // The dataset-level `block_size` folds into the field launch
                // validates, so the preflight must read it rather than
                // `prompts.block_size` alone.
                "dataset_block_size_zero.yaml",
                valid.replace(
                    "    prompts:\n      isl: 50\n      osl: 20\n",
                    "    block_size: 0\n    prompts:\n      isl: 50\n      osl: 20\n",
                ),
                "prompt block size must be at least 1",
            ),
            (
                "dataset_block_size_camel_zero.yaml",
                valid.replace(
                    "    prompts:\n      isl: 50\n      osl: 20\n",
                    "    blockSize: 0\n    prompts:\n      isl: 50\n      osl: 20\n",
                ),
                "prompt block size must be at least 1",
            ),
            (
                "prompts_block_size_camel_zero.yaml",
                valid.replace("      osl: 20\n", "      osl: 20\n      blockSize: 0\n"),
                "prompt block size must be at least 1",
            ),
            (
                "no_model.yaml",
                valid.replace("  model: mock-model\n", ""),
                "exactly one of benchmark.model or benchmark.models is required",
            ),
            (
                // A document that parses but carries an integer outside the
                // 64-bit JSON value domain is refused at launch; it must not
                // silently disable every structural check here.
                "wide_integer.yaml",
                valid.replace(
                    "  model: mock-model\n",
                    "  model: mock-model\n  seed: 18446744073709551616\n",
                ),
                "exceeds the 64-bit JSON value domain",
            ),
        ] {
            let path = config_with(name, &body);
            let error = build_sbatch_script(&request(&path, 2))
                .expect_err("a structurally invalid Config v2 must not generate a script");
            // `{:#}` renders the whole context chain: a value-domain refusal is
            // raised by the tree parse and carries the config path as context,
            // while the structural refusals below are single-message.
            assert!(format!("{error:#}").contains(expected), "{name}: {error:#}");
            assert!(
                !format!("{error:#}").contains("#!/bin/bash"),
                "{name}: no script may be emitted: {error:#}"
            );
        }

        // The list spelling of `phases` is refused the same way.
        let listed = valid.replace(
            "  phases:\n    type: concurrency\n    requests: 4\n    concurrency: 2\n",
            "  phases:\n    - name: profiling\n      type: concurrency\n      requests: 4\n      concurrency: 0\n",
        );
        let path = config_with("phases_list.yaml", &listed);
        let error = build_sbatch_script(&request(&path, 2))
            .expect_err("a listed phase with concurrency 0 must not generate");
        let expected = "benchmark.phases[0].concurrency: phase count must be at least 1";
        assert!(error.to_string().contains(expected), "{error}");

        // The same gate must not refuse the opposite spelling: an explicit
        // `kind: profiling` inside `warmup:` resolves a profiling phase, which
        // the launch step accepts.
        let warmup_kind_profiling = valid.replace(
            "  phases:\n    type: concurrency\n    requests: 4\n    concurrency: 2\n",
            "  warmup:\n    - name: p1\n      kind: profiling\n      type: concurrency\n      requests: 4\n",
        );
        build_sbatch_script(&request(
            &config_with("warmup_kind_profiling.yaml", &warmup_kind_profiling),
            2,
        ))
        .expect("a profiling-kind phase inside `warmup:` still generates");

        // The file form folds the dataset-level `block_size` into
        // `options.block_size`, which launch refuses unless it is positive.
        let file_block_size_zero = valid.replace(
            "  dataset:\n    type: synthetic\n    entries: 8\n    prompts:\n      isl: 50\n      osl: 20\n",
            "  dataset:\n    type: file\n    path: /dev/null\n    format: mooncake_trace\n    block_size: 0\n",
        );
        let path = config_with("file_block_size_zero.yaml", &file_block_size_zero);
        let error = build_sbatch_script(&request(&path, 2))
            .expect_err("a zero file dataset block_size must not generate");
        assert!(
            error
                .to_string()
                .contains("benchmark.dataset[0].block_size"),
            "{error}"
        );

        // A positive dataset-level block size is accepted by launch, so the
        // new check must not refuse it.
        let dataset_block_size_one = valid.replace(
            "    prompts:\n      isl: 50\n      osl: 20\n",
            "    block_size: 1\n    prompts:\n      isl: 50\n      osl: 20\n",
        );
        build_sbatch_script(&request(
            &config_with("dataset_block_size_one.yaml", &dataset_block_size_one),
            2,
        ))
        .expect("a positive dataset-level block_size still generates");
    }

    /// The sibling spellings of the structural refusals above. Each is decided
    /// by the authored document alone and each is refused by the launch step
    /// unconditionally, so generation must refuse it too:
    ///
    /// - `phases: []` and `phases: null` author the same empty phase set as an
    ///   absent key, so they are refused with the same message;
    /// - `requests`, `sessions` and `prefill_concurrency` reject zero in the
    ///   Config-v2 decode (`validate_positive_phase_count`,
    ///   `aiperf_workloads::resolve::options::canonical_options::phase`), exactly
    ///   like `concurrency`.
    #[test]
    fn the_sibling_structural_refusals_are_caught_too() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config_with = |name: &str, body: &str| {
            let path = directory.path().join(name);
            std::fs::write(&path, body).expect("write config fixture");
            path
        };
        let valid = VALID_CONFIG;
        let phases_block =
            "  phases:\n    type: concurrency\n    requests: 4\n    concurrency: 2\n";

        for (name, body, expected) in [
            (
                "phases_empty_list.yaml",
                valid.replace(phases_block, "  phases: []\n"),
                "at least one profiling phase is required",
            ),
            (
                "phases_null.yaml",
                valid.replace(phases_block, "  phases: null\n"),
                "at least one profiling phase is required",
            ),
            (
                "requests_zero.yaml",
                valid.replace("    requests: 4\n", "    requests: 0\n"),
                "benchmark.phases[0].requests: phase count must be at least 1",
            ),
            (
                "sessions_zero.yaml",
                valid.replace("    requests: 4\n", "    sessions: 0\n"),
                "benchmark.phases[0].sessions: phase count must be at least 1",
            ),
            (
                "prefill_zero.yaml",
                valid.replace(
                    "    concurrency: 2\n",
                    "    concurrency: 2\n    prefill_concurrency: 0\n",
                ),
                "benchmark.phases[0].prefill_concurrency: phase count must be at least 1",
            ),
            (
                "users_zero.yaml",
                valid.replace("    concurrency: 2\n", "    concurrency: 2\n    users: 0\n"),
                "benchmark.phases[0].users: phase count must be at least 1",
            ),
        ] {
            let path = config_with(name, &body);
            let error = build_sbatch_script(&request(&path, 2))
                .expect_err("a structurally invalid Config v2 must not generate a script");
            assert!(error.to_string().contains(expected), "{name}: {error}");
        }
    }

    /// `benchmark.warmup` and `benchmark.profiling` are the shorthand siblings
    /// of `benchmark.phases`: the Config-v2 decode folds all three into one
    /// phase set (`decode_phase_items`), so a document that authors its phases
    /// there has a phase set and must generate. Every shipped `config init`
    /// template is a document the launch step runs, so none may be refused;
    /// several author only `profiling:` (and `warmup:`) with no template
    /// syntax, which is the shape a `phases`-only read refused.
    #[test]
    fn every_shipped_template_still_generates() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let mut shorthand_only = 0;
        for template in crate::config::templates_data::TEMPLATES {
            let path = directory.path().join(format!("{}.yaml", template.name));
            let content = template.content;
            std::fs::write(&path, content).expect("write fixture");
            if let Err(error) = build_sbatch_script(&request(&path, 2)) {
                panic!(
                    "shipped template {} must generate: {error:#}",
                    template.name
                );
            }
            let templated = ["{{", "{%", "{#"]
                .into_iter()
                .any(|marker| content.contains(marker));
            if !templated && content.contains("\n  profiling:") && !content.contains("\n  phases:")
            {
                shorthand_only += 1;
            }
        }
        assert!(
            shorthand_only > 0,
            "no shipped template exercises the `profiling:` shorthand"
        );
    }

    /// The shorthand placements are checked like `phases`, and a count is a
    /// zero in every spelling the decode coerces to one (`0`, `0.0`, `"0"`,
    /// and the camelCase `prefillConcurrency`). Each refusal names the
    /// canonical Config-v2 path, so an authored camelCase alias is reported
    /// under the canonical key `keyed` reads it through.
    #[test]
    fn the_shorthand_placements_and_lax_zero_spellings_are_refused() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config_with = |name: &str, body: &str| {
            let path = directory.path().join(name);
            std::fs::write(&path, body).expect("write config fixture");
            path
        };
        let valid = VALID_CONFIG;
        let phases_block =
            "  phases:\n    type: concurrency\n    requests: 4\n    concurrency: 2\n";
        let warmup =
            "  warmup:\n    - type: concurrency\n      requests: 2\n      concurrency: 1\n";
        let profiling = phases_block.replace("  phases:", "  profiling:");
        let split = format!("{warmup}{profiling}");

        // Controls: `profiling:` alone, and `warmup:` + `profiling:`, generate.
        for (name, body) in [
            (
                "profiling_only.yaml",
                valid.replace("  phases:\n", "  profiling:\n"),
            ),
            (
                "warmup_and_profiling.yaml",
                valid.replace(phases_block, &split),
            ),
        ] {
            build_sbatch_script(&request(&config_with(name, &body), 2))
                .unwrap_or_else(|error| panic!("{name} must generate: {error:#}"));
        }

        for (name, body, expected) in [
            (
                "profiling_concurrency_zero.yaml",
                valid
                    .replace("  phases:\n", "  profiling:\n")
                    .replace("    concurrency: 2\n", "    concurrency: 0\n"),
                "benchmark.profiling[0].concurrency: phase count must be at least 1",
            ),
            (
                "warmup_requests_zero.yaml",
                valid.replace(
                    phases_block,
                    &split.replace("      requests: 2\n", "      requests: 0\n"),
                ),
                "benchmark.warmup[0].requests: phase count must be at least 1",
            ),
            (
                "concurrency_string_zero.yaml",
                valid.replace("    concurrency: 2\n", "    concurrency: \"0\"\n"),
                "benchmark.phases[0].concurrency: phase count must be at least 1",
            ),
            (
                "requests_float_zero.yaml",
                valid.replace("    requests: 4\n", "    requests: 0.0\n"),
                "benchmark.phases[0].requests: phase count must be at least 1",
            ),
            (
                "prefill_camel_zero.yaml",
                valid.replace(
                    "    concurrency: 2\n",
                    "    concurrency: 2\n    prefillConcurrency: 0\n",
                ),
                "benchmark.phases[0].prefill_concurrency: phase count must be at least 1",
            ),
            (
                "entries_string_zero.yaml",
                valid.replace("    entries: 8\n", "    entries: \"0\"\n"),
                "benchmark.dataset[0].entries: dataset count must be at least 1",
            ),
        ] {
            let path = config_with(name, &body);
            let error = build_sbatch_script(&request(&path, 2))
                .expect_err("a structurally invalid Config v2 must not generate a script");
            assert!(error.to_string().contains(expected), "{name}: {error}");
        }
    }

    /// A records integer outside the 64-bit domain is kept exact by the parse
    /// and cannot convert to a plain JSON value. It must not switch the other
    /// checks off: the zero concurrency beside it is still refused.
    #[test]
    fn a_wide_records_integer_does_not_disable_the_preflight() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let path = directory.path().join("wide_record.yaml");
        let body = VALID_CONFIG
            .replace("    concurrency: 2\n", "    concurrency: 0\n")
            .replace(
                "    entries: 8\n",
                "    entries: 8\n    records:\n      - {hash_ids: [18446744073709551616]}\n",
            );
        std::fs::write(&path, body).expect("write config fixture");
        let error = build_sbatch_script(&request(&path, 2))
            .expect_err("a zero concurrency beside a wide record must not generate");
        let expected = "benchmark.phases[0].concurrency: phase count must be at least 1";
        assert!(error.to_string().contains(expected), "{error}");
    }

    /// `phases: {}` authors one phase with every field absent: a `concurrency`
    /// phase named `profiling` with no stop condition, which the launch step
    /// refuses (`validate_phase_stops`) unless something else supplies the
    /// bound. With no `scenario`, no finite replay and only synthetic datasets
    /// nothing can, so generation refuses it with the owner's text.
    #[test]
    fn an_empty_phase_without_a_stop_source_is_refused() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config_with = |name: &str, body: &str| {
            let path = directory.path().join(name);
            std::fs::write(&path, body).expect("write config fixture");
            path
        };
        let phases_block =
            "  phases:\n    type: concurrency\n    requests: 4\n    concurrency: 2\n";
        let stop = "at least one of 'requests', 'duration', or 'sessions' must be specified";

        for (name, phases, path) in [
            ("empty_phase.yaml", "  phases: {}\n", "benchmark.phases[0]"),
            (
                "empty_listed.yaml",
                "  profiling: [{}]\n",
                "benchmark.profiling[0]",
            ),
        ] {
            let body = VALID_CONFIG.replace(phases_block, phases);
            let message = build_sbatch_script(&request(&config_with(name, &body), 2))
                .expect_err("an empty phase with no stop source must not generate")
                .to_string();
            let prefix = format!("{path}: Phase 'profiling': ");
            assert!(message.contains(&prefix), "{name}: {message}");
            assert!(message.contains(stop), "{name}: {message}");
        }

        // Controls: a named scenario fills the stop condition at resolution
        // time, and a non-synthetic dataset may be a recorded corpus that
        // bounds the phase, so neither is refused here.
        let empty = VALID_CONFIG.replace(phases_block, "  phases: {}\n");
        for (name, body) in [
            (
                "empty_with_scenario.yaml",
                empty.replace(
                    "  model: mock-model\n",
                    "  model: mock-model\n  scenario: agentx\n",
                ),
            ),
            (
                "empty_with_file_dataset.yaml",
                empty.replace("    type: synthetic\n", "    type: file\n"),
            ),
        ] {
            build_sbatch_script(&request(&config_with(name, &body), 2))
                .unwrap_or_else(|error| panic!("{name} must generate: {error:#}"));
        }
    }

    /// The preflight refuses an empty phase in four shapes, each of them a
    /// launch-step refusal (`validate_phase_stops`) that it has to predict:
    ///
    /// - a non-mapping item in a phase list must not end the walk, or a zero
    ///   count in a decodable sibling goes unchecked;
    /// - `scenario` and finite replay must be read by value, as the owner
    ///   reads them (`cfg.scenario.is_some()`,
    ///   `cfg.finite_replay == Some(true)`), not by key presence, or
    ///   `scenario: null` and `finiteReplay: false` claim a bound that does
    ///   not exist;
    /// - a warmup placement is not exempt outright: an empty item authors
    ///   neither warmup self-bound (`agentic_cache_warmup_duration`,
    ///   `warmup_requests_per_lane`), and a recorded corpus requires a graph
    ///   dataset;
    /// - a dataset with no authored `type` lowers to synthetic, the commonest
    ///   authored shape, so an "only synthetic datasets" test must count it.
    #[test]
    fn an_empty_phase_cannot_slip_past_the_preflight() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let config_with = |name: &str, body: &str| {
            let path = directory.path().join(name);
            std::fs::write(&path, body).expect("write config fixture");
            path
        };
        let phases_block =
            "  phases:\n    type: concurrency\n    requests: 4\n    concurrency: 2\n";
        let empty = VALID_CONFIG.replace(phases_block, "  phases: {}\n");
        let stop = "at least one of 'requests', 'duration', or 'sessions' must be specified";

        for (name, body, prefix) in [
            (
                // The decodable item is still checked beside a non-mapping
                // item, which the launch step refuses as a type error of its
                // own.
                "zero_beside_a_scalar_item.yaml",
                VALID_CONFIG.replace(
                    phases_block,
                    "  phases:\n    - {type: concurrency, requests: 4, concurrency: 0}\n    - \"oops\"\n",
                ),
                "benchmark.phases[0].concurrency: phase count must be at least 1",
            ),
            (
                "empty_with_finite_replay_false.yaml",
                empty.replace(
                    "  model: mock-model\n",
                    "  model: mock-model\n  finiteReplay: false\n",
                ),
                "benchmark.phases[0]: Phase 'profiling': ",
            ),
            (
                "empty_with_null_scenario.yaml",
                empty.replace(
                    "  model: mock-model\n",
                    "  model: mock-model\n  scenario: null\n",
                ),
                "benchmark.phases[0]: Phase 'profiling': ",
            ),
            (
                // `profiling:` + `warmup:` is the only placement pair that is
                // not the decode's own conflict, so the empty warmup item is
                // reachable only from there.
                "empty_warmup.yaml",
                VALID_CONFIG.replace(
                    phases_block,
                    &format!(
                        "{}  warmup: [{{}}]\n",
                        phases_block.replace("  phases:", "  profiling:")
                    ),
                ),
                "benchmark.warmup[0]: Phase 'warmup': ",
            ),
            (
                "empty_phase_typeless_dataset.yaml",
                empty.replace("    type: synthetic\n", ""),
                "benchmark.phases[0]: Phase 'profiling': ",
            ),
        ] {
            let message = build_sbatch_script(&request(&config_with(name, &body), 2))
                .expect_err("a launch-refused document must not generate")
                .to_string();
            assert!(message.contains(prefix), "{name}: {message}");
            if prefix.ends_with(": ") {
                assert!(message.contains(stop), "{name}: {message}");
            }
        }

        // Controls for the value-based reading of the two stop sources: only
        // `finiteReplay: true` (at the benchmark, or at any phase, where the
        // decode hoists it to the run level) supplies a bound. Each shape must
        // still generate, so a regression to a key-presence read, or a lost
        // phase-level read, fails here.
        for (name, body) in [
            (
                "empty_with_benchmark_finite_replay.yaml",
                empty.replace(
                    "  model: mock-model\n",
                    "  model: mock-model\n  finiteReplay: true\n",
                ),
            ),
            (
                "empty_with_phase_finite_replay.yaml",
                VALID_CONFIG.replace(
                    phases_block,
                    "  phases:\n    - finiteReplay: true\n    - {}\n",
                ),
            ),
        ] {
            build_sbatch_script(&request(&config_with(name, &body), 2))
                .unwrap_or_else(|error| panic!("{name} must generate: {error:#}"));
        }
    }

    /// The two controls that make the refusal above narrow rather than strict:
    /// a value that resolves only on the compute node, and a template that
    /// emits structure, both still generate. Refusing either would be worse
    /// than the defect the check closes.
    #[test]
    fn environment_and_template_sources_still_generate() {
        let directory = tempfile::tempdir().expect("fixture directory");
        let write = |name: &str, body: &str| {
            let path = directory.path().join(name);
            std::fs::write(&path, body).expect("write config fixture");
            path
        };

        // `${VAR}` that resolves only on the compute node. The authored tree
        // holds the non-empty literal `${COMPUTE_NODE_ONLY_MODEL}`, so no
        // structural check may fire.
        let compute_node_only = "\
schemaVersion: \"2.0\"
benchmark:
  model: ${COMPUTE_NODE_ONLY_MODEL}
  endpoint:
    url: http://127.0.0.1:8000/v1/chat/completions
    type: chat
  dataset:
    type: synthetic
    entries: ${COMPUTE_NODE_ONLY_ENTRIES}
    prompts:
      isl: 50
      osl: 20
  phases:
    type: concurrency
    requests: ${COMPUTE_NODE_ONLY_REQUESTS}
    concurrency: ${COMPUTE_NODE_ONLY_CONCURRENCY}
";
        build_sbatch_script(&request(&write("compute_node.yaml", compute_node_only), 2))
            .expect("a config whose values resolve only on the compute node still generates");

        // A template can emit the whole phases block, so the authored tree is
        // not the final shape and no structural check may fire. The marker sits
        // in a quoted scalar so the fixture stays valid YAML; the gate is a
        // raw-text test, exactly like the renderer's own `plain` predicate.
        let templated = "\
schemaVersion: \"2.0\"
variables:
  phases_source: \"{% include 'phases.yaml' %}\"
benchmark:
  model: mock-model
  endpoint:
    url: http://127.0.0.1:8000/v1/chat/completions
    type: chat
  dataset:
    type: synthetic
    entries: 8
    prompts:
      isl: 50
      osl: 20
";
        build_sbatch_script(&request(&write("templated.yaml", templated), 2))
            .expect("a templated source still generates");

        // Generation applies the YAML guard before structural preflight. These
        // controls distinguish that refusal path from the fail-open environment
        // and template cases above, and pin the helper's own fail-open contract.
        for (name, source) in [
            ("not_yaml.yaml", "this is not: [valid yaml\n"),
            (
                "guard_refused.yaml",
                "base: &b {requests: 1}\nbenchmark: *b\n",
            ),
        ] {
            let path = write(name, source);
            refuse_structurally_invalid_config(&path).unwrap_or_else(|error| {
                panic!("{name} must be skipped by the structural preflight: {error:#}")
            });
            let error = build_sbatch_script(&request(&path, 2))
                .expect_err("generation must refuse invalid YAML before structural preflight");
            let diagnostic = format!("{error:#}");
            assert!(
                diagnostic.contains("not valid Config-v2 YAML"),
                "{name}: {diagnostic}"
            );
        }
    }

    #[test]
    fn path_executable_note_names_the_silent_version_swap() {
        let current = Path::new("/opt/build/aiperf");
        let installed = Path::new("/usr/local/bin/aiperf");
        let note = path_executable_note(Some(current), Some(installed))
            .expect("a non-PATH build is named");
        assert!(note.contains("--executable"), "{note}");
        assert!(note.contains("/opt/build/aiperf"), "{note}");
        assert!(note.contains("/usr/local/bin/aiperf"), "{note}");

        // The common case — the running binary is the PATH one — stays quiet.
        assert!(path_executable_note(Some(installed), Some(installed)).is_none());

        // No `aiperf` on PATH is the failure the script would hit after the
        // allocation is granted.
        let missing = path_executable_note(Some(current), None).expect("missing PATH is named");
        assert!(missing.contains("not on PATH"), "{missing}");
    }
}
