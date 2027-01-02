// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Plan summary, plan-context and tree-export writers for the `generated_agent`
//! graph source.
//!
//! The summary and `trees.jsonl` bytes are an external contract with the
//! oracle (agent-loadgen): the summary is `serde_json::to_writer_pretty` with no
//! trailing newline, and each tree row is compact JSON followed by one LF. Both
//! are serialized straight from the planner's `Serialize` types, whose field
//! order is the oracle's. No `serde_json::Value` reaches either file: this
//! workspace unifies `preserve_order`, so a `Value` map would keep insertion
//! order where the oracle's sorts keys.
//!
//! `generated_agent_plan_context.json` carries AIPerf's own annotations and is
//! a separate file so the summary stays byte-equal to the oracle's.

use std::io::Write;
use std::path::{Path, PathBuf};

use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::config::model::dataset::Dataset;
use aiperf_core::config::model::phase::{PhaseKind, PhaseRole, semantic_phase_role};
#[cfg(not(unix))]
use aiperf_core::fsio::artifact_file::create_new_file;
use aiperf_core::fsio::artifact_file::finish_writer;
#[cfg(unix)]
use aiperf_core::fsio::artifact_file::{
    create_new_file_at, open_directory_no_follow, remove_file_at,
};
use aiperf_core::protocol::runner_v2::RunRequestV2;
use aiperf_workloads::graph::generated_agent::{
    PlanSummary, SaltMode, TreePlanner, WARMUP_TREE_BASE, canonical_execution_nonce,
    parse_execution_nonce,
};
use aiperf_workloads::input::graph_input::load_generated_agent_planner;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

/// The graph-format token this module serves.
pub(crate) const GENERATED_AGENT_FORMAT: &str = "generated_agent";

/// File name of the oracle-equal summary artifact.
pub(crate) const PLAN_SUMMARY_ARTIFACT: &str = "generated_agent_plan_summary.json";

/// File name of AIPerf's plan annotations.
pub(crate) const PLAN_CONTEXT_ARTIFACT: &str = "generated_agent_plan_context.json";

/// What the console calls the summary.
pub(crate) const PLAN_SUMMARY_LABEL: &str = "profile plan, before stop conditions";

/// How the console qualifies the summary's `ideal_prefix_hit_rate`. The label
/// lives only in console text: the summary document stays byte-equal to the
/// oracle's, so it never carries it.
pub(crate) const IDEAL_PREFIX_HIT_RATE_LABEL: &str =
    "an upper bound under unlimited cache and ideal routing";

/// The weaker-condition label for an arrival-rate override: the resolved load
/// differs from the profile's, so no plan byte-equality claim is made.
const ARRIVAL_RATE_SCALE_LABEL: &str = "arrival rate override: this run scales the profile's arrival schedule, so its resolved load differs from the profile's and it makes no plan byte-equality claim";

/// The weaker-condition label for a concurrency override: the resolved load
/// differs from the profile's, so no plan byte-equality claim is made.
const CONCURRENCY_OVERRIDE_LABEL: &str = "concurrency override: this run replaces the profile's concurrent_sessions, so its resolved load differs from the profile's and it makes no plan byte-equality claim";

/// The summary bytes, equal to the oracle's `plan-summary.json`.
pub(crate) fn summary_bytes(planner: &TreePlanner) -> Result<Vec<u8>> {
    let summary = PlanSummary::sample(planner)?;
    serde_json::to_vec_pretty(&summary).context("serializing the plan summary")
}

/// Writes the text-mode `graph explain` rendering of a summary: the console
/// label, the summary document unchanged, and the qualification of its ideal
/// prefix-cache hit rate.
pub(crate) fn write_summary_text(out: &mut impl Write, summary: &[u8]) -> std::io::Result<()> {
    writeln!(out, "Plan summary ({PLAN_SUMMARY_LABEL}):")?;
    out.write_all(summary)?;
    writeln!(out)?;
    writeln!(
        out,
        "ideal_prefix_hit_rate is {IDEAL_PREFIX_HIT_RATE_LABEL}."
    )
}

/// Writes `plan-summary.json` and `trees.jsonl` under `output`.
///
/// Refuses an unbounded plan before touching the filesystem. Returns the tree
/// count.
///
/// `output` is created if it is missing, but the two files are written
/// create-new and no-follow, so an export never overwrites a previous one: a
/// second export into the same directory fails with `creating
/// <output>/plan-summary.json: File exists`. Point `--output` at a fresh
/// directory, or remove the earlier export first. The refusal is deliberate —
/// these artifacts are the evidence a parity comparison reads, so replacing
/// them in place would silently invalidate a comparison that already ran.
///
/// The export is all or nothing: a failure after both names are reserved
/// (a write, flush or sync error) removes both, so a failed export leaves
/// neither a complete summary beside a partial `trees.jsonl` nor a name that
/// would refuse the retry.
pub(crate) fn export_plan(planner: &TreePlanner, output: &Path) -> Result<usize> {
    export_plan_with(planner, output, |_| Ok(()))
}

/// [`export_plan`] with a hook run before each tree row is written: the seam
/// a test uses to fail the export after both outputs are reserved.
fn export_plan_with(
    planner: &TreePlanner,
    output: &Path,
    before_row: impl FnMut(usize) -> Result<()>,
) -> Result<usize> {
    let Some(tree_count) = planner.tree_count() else {
        bail!(
            "cannot export a duration-bounded stream; set load.num_sessions or use an arrival schedule"
        );
    };
    // Plan the whole run first: the eager run-wide bounds
    // (`Limits::eager_nodes` planned nodes and `Limits::eager_stored_tokens`
    // stored unique prompt tokens, both owned by the planner) refuse an
    // over-budget plan before anything is written.
    let plans = planner.plan_all()?;
    let summary = summary_bytes(planner)?;
    // Create the directory only when the path is not a symlink. `create_dir_all`
    // follows a link and fails with `File exists` on a dangling link or a link
    // to a regular file, which reports a path bug when the refusal is really
    // the no-follow policy; handing the link to `ExportDirectory::open` names
    // the policy instead. A trailing separator makes the kernel resolve the
    // leaf, so the check uses the trimmed spelling.
    let target = output.components().as_path();
    let is_symlink = std::fs::symlink_metadata(target)
        .map(|metadata| metadata.file_type().is_symlink())
        .unwrap_or(false);
    if !is_symlink {
        std::fs::create_dir_all(output)
            .with_context(|| format!("creating output directory {}", console_path(output)))?;
    }
    let directory = ExportDirectory::open(output)?;
    // Both outputs are reserved create-new and no-follow before either is
    // written, so an earlier export, or a stale file of either name, is
    // refused with nothing created.
    let summary_file = directory.reserve(EXPORT_SUMMARY_FILE)?;
    let trees_file = match directory.reserve(EXPORT_TREES_FILE) {
        Ok(file) => file,
        Err(error) => {
            drop(summary_file);
            directory.release(EXPORT_SUMMARY_FILE);
            return Err(error);
        }
    };
    // Both files are moved into the writer and closed when it returns, so a
    // failed export releases closed files.
    if let Err(error) = write_export(
        summary_file,
        trees_file,
        &summary,
        &plans,
        output,
        before_row,
    ) {
        directory.release(EXPORT_SUMMARY_FILE);
        directory.release(EXPORT_TREES_FILE);
        return Err(error);
    }
    Ok(tree_count)
}

/// Writes, flushes and syncs both reserved outputs. Their bytes are the
/// oracle's: the summary as given, then one compact JSON row and one LF per
/// tree.
fn write_export(
    summary_file: std::fs::File,
    trees_file: std::fs::File,
    summary: &[u8],
    plans: &[aiperf_workloads::graph::generated_agent::plan::TreePlan],
    output: &Path,
    mut before_row: impl FnMut(usize) -> Result<()>,
) -> Result<()> {
    let summary_path = output.join(EXPORT_SUMMARY_FILE);
    let trees_path = output.join(EXPORT_TREES_FILE);
    let mut writer = std::io::BufWriter::new(summary_file);
    writer
        .write_all(summary)
        .with_context(|| format!("writing {}", console_path(&summary_path)))?;
    finish_writer(writer, &summary_path)?;
    let mut writer = std::io::BufWriter::new(trees_file);
    for (index, plan) in plans.iter().enumerate() {
        before_row(index)?;
        serde_json::to_writer(&mut writer, &plan.tree)
            .with_context(|| format!("writing tree {index} to {}", console_path(&trees_path)))?;
        writer
            .write_all(b"\n")
            .with_context(|| format!("writing tree {index} to {}", console_path(&trees_path)))?;
    }
    finish_writer(writer, &trees_path)
}

/// The oracle-equal summary file `graph export-plan` writes.
const EXPORT_SUMMARY_FILE: &str = "plan-summary.json";

/// The tree rows file `graph export-plan` writes.
const EXPORT_TREES_FILE: &str = "trees.jsonl";

/// Render an authored path for a console-bound diagnostic.
///
/// `--output` is operator-supplied, and on Unix a directory name may carry an
/// ESC, a BEL or a newline. These strings become the `reason:` text of a failed
/// export, so the path rides the same single-line field sanitizer the console
/// error path uses: an authored newline there would forge a line, and an
/// authored escape would drive the reader's terminal. The filesystem keeps the
/// exact authored path; only the diagnostic echo is neutralized. A decoder's
/// own multi-line cause still passes its structural newlines through — this
/// helper only ever touches the path this module interpolates.
fn console_path(path: &Path) -> String {
    aiperf_core::fsio::text::terminal_safe_path(path)
}

/// The export's output directory. On Unix the directory is held open
/// no-follow, so a symlinked output directory is refused and every create and
/// release resolves against the directory that was checked.
struct ExportDirectory<'a> {
    path: &'a Path,
    #[cfg(unix)]
    handle: std::fs::File,
}

impl<'a> ExportDirectory<'a> {
    fn open(path: &'a Path) -> Result<Self> {
        Ok(Self {
            path,
            #[cfg(unix)]
            handle: open_directory_no_follow(path)?,
        })
    }

    /// Creates `name` create-new and no-follow.
    fn reserve(&self, name: &str) -> Result<std::fs::File> {
        #[cfg(unix)]
        {
            create_new_file_at(&self.handle, name).with_context(|| {
                format!(
                    "creating {} (create-new, no-follow)",
                    console_path(&self.path.join(name))
                )
            })
        }
        #[cfg(not(unix))]
        {
            create_new_file(&self.path.join(name))
        }
    }

    /// Removes a file this export reserved but did not complete. The caller
    /// reports the original failure; a removal failure is logged naming the
    /// leftover file, which the next export refuses like any other existing
    /// output until it is removed.
    ///
    /// The named file is `--output`-rooted, and on Unix a directory name may
    /// legitimately carry an ESC, a BEL or a newline. A `tracing` field is one
    /// line of a line-oriented report, so it rides the same single-line field
    /// sanitizer the console error path uses: echoing the path raw would drive
    /// the reader's terminal and could forge a second log line. The filesystem
    /// keeps the exact authored path; only the log echo is neutralized.
    fn release(&self, name: &str) {
        #[cfg(unix)]
        let removed = remove_file_at(&self.handle, name);
        #[cfg(not(unix))]
        let removed = std::fs::remove_file(self.path.join(name)).map_err(anyhow::Error::from);
        if let Err(error) = removed {
            tracing::warn!(
                file = %console_path(&self.path.join(name)),
                error = %format!("{error:#}"),
                "could not remove a partial plan export file; remove it before exporting again"
            );
        }
    }
}

/// The profile path of a run's `generated_agent` dataset, when it has one.
fn generated_agent_dataset(run: &BenchmarkRun) -> Option<(&str, &serde_json::Map<String, Value>)> {
    let datasets = run.cfg.datasets.as_deref()?;
    datasets.iter().find_map(|dataset| match dataset {
        Dataset::File(file) if file.format.as_deref() == Some(GENERATED_AGENT_FORMAT) => {
            Some((file.path.as_deref()?, &file.options))
        }
        _ => None,
    })
}

/// Where a `generated_agent` run's execution nonce came from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum NonceOrigin {
    /// Derived from the resolved benchmark ID. Its authored/generated origin
    /// is not carried by `BenchmarkRun`, so freshness is not established here.
    BenchmarkIdDerived,
    /// The run authored its own nonce, deliberately replaying an earlier run's
    /// identity and giving up the no-KV-reuse guarantee.
    Authored,
}

impl NonceOrigin {
    /// The value the plan-context artifact records in
    /// `execution_nonce_origin`, and the value the parent passes on
    /// [`NONCE_ORIGIN_ENV`]. The established `minted` artifact spelling means
    /// parent-supplied, not independent entropy or proven freshness.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::BenchmarkIdDerived => "minted",
            Self::Authored => "authored",
        }
    }
}

/// A `generated_agent` execution request as it goes out on the wire, with the
/// origin of its execution nonce.
pub(crate) struct OutgoingExecution {
    /// The request to execute: a copy of the caller's carrying the supplied
    /// nonce. Always a full request, even when only the nonce origin is news,
    /// so the caller has one value to send.
    pub(crate) request: RunRequestV2,
    /// Recorded in the plan-context artifact and passed to the child out of
    /// band.
    pub(crate) nonce_origin: NonceOrigin,
}

/// BLAKE3 key-derivation context for [`derived_execution_nonce`]. It differs
/// from the hosted lowering's profile-seed context, so the two derivations
/// never share a value space.
const EXECUTION_NONCE_CONTEXT: &str = "aiperf.generated-agent.execution-nonce.v1";

/// Conditional replay disclosure: the resolved run carries no benchmark-ID origin.
const BENCHMARK_ID_REPLAY_LABEL: &str = "benchmark_id-derived execution_nonce: reusing an authored or pinned benchmark_id replays wire session ids and the default run salt; benchmark_id origin is unavailable, so freshness is not established";

/// The execution nonce the native parent supplies when the run authors none:
/// the UUIDv8 of the first sixteen bytes of a BLAKE3 key derivation over the
/// run's `benchmark_id`.
///
/// Ordinary CLI invocations resolve fresh benchmark IDs. Authored or pinned
/// IDs instead repeat the nonce, harness session IDs and default `run` salt.
/// `BenchmarkRun` does not retain the ID's origin, so derivation alone cannot
/// establish freshness; the plan context discloses this conditional replay.
/// The nonce draws no entropy of its own, and it is reconstructible from the
/// identity the run's artifacts record. A pinned run identity keeps its nonce
/// exactly as it keeps its cache-bust markers: every rematerialization of one
/// Kubernetes private sweep child, whose `benchmark_id` is seeded from its
/// admitted coordinates, and a retried execution of one mounted run, send the
/// same identity.
fn derived_execution_nonce(benchmark_id: &str) -> uuid::Uuid {
    let key = blake3::derive_key(EXECUTION_NONCE_CONTEXT, benchmark_id.as_bytes());
    let mut bytes = [0_u8; 16];
    bytes.copy_from_slice(&key[..16]);
    uuid::Builder::from_custom_bytes(bytes).into_uuid()
}

/// Prepares `request` for the outgoing execution wire.
///
/// Called by the native parent only when it builds the outgoing execution
/// request, after canonical resolution, so resolved-config output, dry runs,
/// digests and fixtures never carry the execution nonce. An authored nonce is
/// kept — that is how a run's identity and salt are replayed — and reported as
/// [`NonceOrigin::Authored`]; otherwise the parent supplies
/// [`derived_execution_nonce`] for the run's `benchmark_id`. `None` means the
/// request is not a `generated_agent` run.
///
/// The origin is decided here rather than inferred by the caller from whether
/// this returned `Some`, so "the request changed" and "a nonce was supplied"
/// stay different questions.
pub(crate) fn prepare_execution(request: &RunRequestV2) -> Option<OutgoingExecution> {
    let (_, options) = generated_agent_dataset(&request.run)?;
    let nonce_origin = if options.contains_key("execution_nonce") {
        NonceOrigin::Authored
    } else {
        NonceOrigin::BenchmarkIdDerived
    };
    let mut prepared = request.clone();
    if nonce_origin == NonceOrigin::BenchmarkIdDerived {
        let nonce = canonical_execution_nonce(derived_execution_nonce(&request.run.benchmark_id));
        // `generated_agent_dataset` above found this dataset by the same
        // predicate, so the loop always reaches the insert.
        for dataset in prepared.run.cfg.datasets.as_deref_mut().unwrap_or_default() {
            if let Dataset::File(file) = dataset
                && file.format.as_deref() == Some(GENERATED_AGENT_FORMAT)
            {
                file.options
                    .insert("execution_nonce".to_owned(), Value::String(nonce));
                break;
            }
        }
    }
    Some(OutgoingExecution {
        request: prepared,
        nonce_origin,
    })
}

/// Environment variable the parent sets on the engine child to say whether the
/// execution nonce was benchmark-ID-derived or authored. Out of band because
/// the adapter rejects unknown dataset options.
pub(crate) const NONCE_ORIGIN_ENV: &str = "AIPERF_GENERATED_AGENT_NONCE_ORIGIN";

/// The `source_paced` concurrency override an authored run carries, if any.
///
/// Lowering leaves the value on the phase for the source to apply, so the
/// resolved run is where both the planner and the plan-context
/// artifact read it from.
fn source_paced_concurrency(run: &BenchmarkRun) -> Option<usize> {
    run.cfg
        .phases
        .as_deref()
        .unwrap_or_default()
        .iter()
        .find_map(|phase| match phase.kind {
            PhaseKind::SourcePaced { concurrency } => concurrency,
            _ => None,
        })
        .map(|value| value as usize)
}

/// Whether the run has a warmup phase, which is what selects the warmup tree
/// set the runtime plans alongside the profiling one.
///
/// The role is resolved the way the runtime resolves it
/// (`semantic_phase_role`: an explicit `kind` wins, then the reserved canonical
/// name, then `exclude_from_results`), so the artifact scans exactly the set
/// the run will hold.
fn has_warmup_phase(run: &BenchmarkRun) -> bool {
    run.cfg
        .phases
        .as_deref()
        .unwrap_or_default()
        .iter()
        .any(|phase| {
            semantic_phase_role(
                &phase.common.name,
                phase.common.kind,
                phase.common.exclude_from_results,
            ) == PhaseRole::Warmup
        })
}

/// Builds the plan-context document for one run.
pub(crate) fn plan_context(
    run: &BenchmarkRun,
    options: &serde_json::Map<String, Value>,
    planner: &TreePlanner,
) -> Result<Value> {
    // Pre-run validation refuses a nonce that does not parse, so an
    // unparseable one here is a broken invariant: fail rather than record
    // `null` beside an "authored" origin.
    let execution_nonce = match options.get("execution_nonce").and_then(Value::as_str) {
        Some(nonce) => Value::String(canonical_execution_nonce(
            parse_execution_nonce(nonce).context("recording the plan context's execution_nonce")?,
        )),
        None => Value::Null,
    };
    let phases: Vec<Value> = run
        .cfg
        .phases
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(|phase| {
            json!({
                "name": phase.common.name,
                "requests": phase.common.requests,
                "sessions": phase.common.sessions,
                "duration_s": phase.common.duration,
                "grace_period_s": phase.common.grace_period,
            })
        })
        .collect();

    // A tree cut short by a per-tree limit is reported. Duration
    // bounded streams have no finite tree set to scan. The warmup trees are
    // part of the run's plan too, and are planned only when a warmup phase
    // selects them, so they are scanned on the same condition the runtime uses
    // (`generated_agent.rs`, `plan_all_with_warmup`).
    let truncated = match planner.tree_count() {
        Some(_) => {
            // The run-wide eager bounds apply here too, so an over-budget
            // plan is refused rather than described. The scan keeps only the
            // truncations, one planned tree at a time; the runtime plans the
            // trees it sends during its own preparation.
            let scanned = planner.scan_truncations_with_warmup(has_warmup_phase(run))?;
            // A warmup tree is planned at `WARMUP_TREE_BASE + index`, and its
            // index is part of its RNG derivation, so it draws a different
            // stream from the profiling tree of the same ordinal and can be
            // cut short while none of them is. Reporting it under its own
            // index keeps the two sets apart.
            let trees: Vec<Value> = scanned
                .profiling
                .iter()
                .map(|&(index, reason)| (index, reason))
                .chain(
                    scanned
                        .warmup
                        .iter()
                        .map(|&(index, reason)| (WARMUP_TREE_BASE + index, reason)),
                )
                .map(|(index, reason)| json!({ "tree": index, "reason": reason.as_str() }))
                .collect();
            json!({ "evaluated": true, "trees": trees })
        }
        None => json!({
            "evaluated": false,
            "artifact": "generated_agent_lazy_truncations.json",
            "note": "duration-bounded stream: trees are planned lazily and are not scanned at startup; \
                     the trees the run actually planned and cut short are reported in the named artifact after the run",
        }),
    };

    let text = |key: &str, default: &str| {
        options
            .get(key)
            .and_then(Value::as_str)
            .map_or_else(|| default.to_owned(), str::to_owned)
    };
    let nonce_origin = std::env::var(NONCE_ORIGIN_ENV).ok();
    let mut weaker: Vec<&str> = Vec::new();
    if nonce_origin.as_deref() == Some("minted") {
        weaker.push(BENCHMARK_ID_REPLAY_LABEL);
    } else if nonce_origin.as_deref() == Some("authored") {
        weaker.push(
            "authored execution_nonce: this run replays an earlier run's identity, so its request ids are not fresh",
        );
    }
    // An arrival-rate override changes the resolved load, so the run makes no
    // plan byte-equality claim against the profile's own plan.
    if options.get("arrival_rate_scale").is_some() {
        weaker.push(ARRIVAL_RATE_SCALE_LABEL);
    }
    // A concurrency override replaces `concurrent_sessions`, which changes how
    // trees map to slots, so the run makes no plan byte-equality claim either,
    // and the override is recorded in the plan-context artifact.
    let concurrency_override = source_paced_concurrency(run);
    if concurrency_override.is_some() {
        weaker.push(CONCURRENCY_OVERRIDE_LABEL);
    }
    Ok(json!({
        "schema_version": "1",
        "summary_artifact": PLAN_SUMMARY_ARTIFACT,
        "summary_label": PLAN_SUMMARY_LABEL,
        "profile_digest_sha256": planner.profile_digest_sha256(),
        "stop_conditions": { "phases": phases },
        "truncated_trees": truncated,
        "harness_dialect": text("harness_headers", "none"),
        "dynamo_session_final": options
            .get("dynamo_session_final")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        "plan_fidelity_gate": options
            .get("plan_fidelity_gate")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        // The endpoint type is the only switch between ordinary chat-shaped
        // prompts and token-exact ones; the endpoint's capabilities decide.
        "endpoint_type": run
            .cfg
            .endpoint
            .as_ref()
            .map_or(Value::Null, |endpoint| json!(endpoint.endpoint_type.0)),
        "salt": text("salt", "run"),
        "effective_salt": effective_salt(options),
        // The `--agent-arrival-rate-scale` override, or `null` when the profile's
        // own schedule is used.
        "arrival_rate_scale": options.get("arrival_rate_scale").cloned().unwrap_or(Value::Null),
        // The `source_paced` concurrency override, or `null` when the profile's
        // own `concurrent_sessions` is used.
        "concurrency": concurrency_override.map_or(Value::Null, |value| json!(value)),
        // The canonical spelling the run's identity derives from, which is the
        // authored text only when it was authored canonically.
        "execution_nonce": execution_nonce,
        // Derivation proves no freshness: BenchmarkRun retains no benchmark-ID
        // origin. Only an authored nonce establishes deliberate replay; all
        // other origins (including absent/unknown) make no replay claim.
        "execution_nonce_origin": nonce_origin.clone().map_or(Value::Null, Value::String),
        "replayed_identity": if nonce_origin.as_deref() == Some("authored") {
            Value::Bool(true)
        } else {
            Value::Null
        },
        "run_seed": {
            "authored": run.random_seed,
            "ignored": true,
            "plan_seed": planner.config().seed,
        },
        "failure_policy": "continue",
        "weaker_conditions": weaker,
    }))
}

/// The numeric salt the run applies: the high 64 bits of the
/// execution nonce for `run`, the recorded value for `fixed:<u64>`, and none
/// for `none`. `Null` when the nonce is absent or malformed (inspection).
fn effective_salt(options: &serde_json::Map<String, Value>) -> Value {
    // The adapter's own grammar, so the artifact reports the salt the run sent.
    let Ok(mode) = SaltMode::parse(options.get("salt").and_then(Value::as_str)) else {
        return Value::Null;
    };
    match mode {
        SaltMode::None => Value::Null,
        SaltMode::Fixed(value) => Value::from(value),
        SaltMode::Run => options
            .get("execution_nonce")
            .and_then(Value::as_str)
            .and_then(|nonce| parse_execution_nonce(nonce).ok())
            .map_or(Value::Null, |nonce| Value::from(mode.salt(nonce))),
    }
}

/// A `generated_agent` run's startup artifacts, built from a validated profile
/// and not yet published.
pub(crate) struct StartupArtifacts {
    /// The results directory the artifacts are published under.
    artifact_dir: PathBuf,
    /// The rendered plan summary.
    summary: Vec<u8>,
    /// The rendered plan context, newline-terminated.
    context: Vec<u8>,
    /// The context's `weaker_conditions`, retained for the tracing event.
    weaker_conditions: Value,
}

/// Loads and validates a `generated_agent` run's profile and builds its startup
/// artifacts without publishing anything. `None` for every other source.
///
/// This is deliberately separate from [`StartupArtifacts::publish`]. The caller
/// runs this *before* any endpoint side effect, so a profile that fails to read,
/// parse or resolve is refused without having reset the endpoint's cache on its
/// way there; everything with a side effect — the results directory and the two
/// artifacts — stays in `publish`, after the reset has succeeded.
///
/// `worker_groups` is the number of worker groups the run is partitioned over
/// (1 for a single-process run). A distributed controller calls this before it
/// launches any worker group, so a partition that would leave a group with no
/// tree is refused here, at admission, rather than admitted with a group that
/// can only fail its own preparation after the others have joined.
pub(crate) fn prepare_startup_artifacts(
    run: &BenchmarkRun,
    worker_groups: u32,
) -> Result<Option<StartupArtifacts>> {
    let Some((path, options)) = generated_agent_dataset(run) else {
        return Ok(None);
    };
    let arrival_rate_scale = options.get("arrival_rate_scale").and_then(Value::as_f64);
    let concurrency_override = source_paced_concurrency(run);
    let planner =
        load_generated_agent_planner(Path::new(path), arrival_rate_scale, concurrency_override)?;
    if let Some(unowned) = planner.first_unowned_worker_group(worker_groups as usize) {
        bail!("generated_agent {unowned}");
    }
    let summary = summary_bytes(&planner)?;
    let context_value = plan_context(run, options, &planner)?;
    let mut context =
        serde_json::to_vec_pretty(&context_value).context("serializing the plan context")?;
    context.push(b'\n');
    Ok(Some(StartupArtifacts {
        artifact_dir: run.artifact_dir.clone(),
        summary,
        context,
        weaker_conditions: context_value["weaker_conditions"].clone(),
    }))
}

impl StartupArtifacts {
    /// Publishes the two startup artifacts, before any request is sent.
    pub(crate) fn publish(self) -> Result<()> {
        let root =
            aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(&self.artifact_dir)
                .context("preparing the results artifact directory")?;
        root.publish_artifact(Path::new(PLAN_SUMMARY_ARTIFACT), &self.summary)?;
        root.publish_artifact(Path::new(PLAN_CONTEXT_ARTIFACT), &self.context)?;
        tracing::info!(
            artifact = PLAN_SUMMARY_ARTIFACT,
            label = PLAN_SUMMARY_LABEL,
            ideal_prefix_hit_rate = IDEAL_PREFIX_HIT_RATE_LABEL,
            "wrote the generated_agent plan summary"
        );
        tracing::info!(
            artifact = PLAN_CONTEXT_ARTIFACT,
            failure_policy = "continue",
            weaker_conditions = %self.weaker_conditions,
            "generated_agent plan context: failure policy continue; run seed ignored"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generated_agent_over_bound_profile as over_bound;
    use aiperf_core::config::model::BenchmarkConfig;
    use aiperf_workloads::graph::generated_agent::{ResolvedLoad, limits};
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    #[test]
    fn release_warning_uses_the_shared_console_path_policy() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(release_warning_uses_the_shared_console_path_policy)
            ),
            &[],
        ) {
            return;
        }
        let temporary = tempfile::tempdir().unwrap();
        let directory = ExportDirectory::open(temporary.path()).unwrap();
        let (_, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            directory.release("missing\nOK: forged\u{1b}");
        });
        assert!(
            logs.contains("could not remove a partial plan export file"),
            "{logs:?}"
        );
        assert!(
            logs.contains("missing\u{FFFD}OK: forged\u{FFFD}"),
            "{logs:?}"
        );
        assert!(!logs.contains('\u{1b}'), "{logs:?}");
        assert!(
            !logs.lines().any(|line| line.starts_with("OK:")),
            "{logs:?}"
        );
    }

    /// The shared profile reader with no overrides.
    fn load_planner(path: &Path) -> Result<TreePlanner> {
        load_generated_agent_planner(path, None, None)
    }

    /// Writes one profile under `directory` and returns its path.
    fn profile(directory: &Path, name: &str, text: &str) -> PathBuf {
        let path = directory.join(name);
        std::fs::write(&path, text).unwrap();
        path
    }

    /// An arrival schedule with two buckets, so a scale is observable.
    const ARRIVALS: &str = "schema_version = 5\n[load.arrivals]\nbucket_minutes = 1.0\n\
                            sessions_per_minute = [60.0, 120.0]\n";

    #[test]
    fn an_arrival_rate_scale_scales_the_planned_schedule() {
        let directory = tempfile::tempdir().unwrap();
        let path = profile(directory.path(), "arrivals.toml", ARRIVALS);
        let planner = load_generated_agent_planner(&path, Some(0.5), None).unwrap();
        let ResolvedLoad::Arrivals { rates, .. } = &planner.config().load else {
            panic!("expected an arrival schedule");
        };
        assert_eq!(rates, &[30.0, 60.0]);
        // Without the override the profile's own schedule is planned.
        let unscaled = load_planner(&path).unwrap();
        let ResolvedLoad::Arrivals { rates, .. } = &unscaled.config().load else {
            panic!("expected an arrival schedule");
        };
        assert_eq!(rates, &[60.0, 120.0]);
    }

    #[test]
    fn an_arrival_rate_scale_is_refused_for_a_streams_profile() {
        let directory = tempfile::tempdir().unwrap();
        let path = profile(
            directory.path(),
            "streams.toml",
            "schema_version = 5\n[load]\nnum_sessions = 4\nconcurrent_sessions = 2\n",
        );
        let error = match load_generated_agent_planner(&path, Some(2.0), None) {
            Ok(_) => panic!("a streams profile must refuse the arrival-rate scale"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("arrival schedule"), "{error}");
    }

    /// A `BenchmarkRun` with no phases and no authored seed: `plan_context`
    /// reads only `cfg.phases` and `random_seed` from it.
    fn bare_run(artifact_dir: PathBuf) -> BenchmarkRun {
        BenchmarkRun {
            benchmark_id: "generated-agent-plan-context".to_owned(),
            artifact_dir,
            cfg: BenchmarkConfig::default(),
            cli_command: None,
            label: "generated_agent plan context".to_owned(),
            random_seed: None,
            planned_replay_traces: BTreeSet::new(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: serde_json::Map::new(),
        }
    }

    #[test]
    fn the_plan_context_records_an_arrival_rate_scale_and_its_weaker_condition() {
        let directory = tempfile::tempdir().unwrap();
        let path = profile(directory.path(), "arrivals.toml", ARRIVALS);
        let planner = load_planner(&path).unwrap();
        let run = bare_run(directory.path().join("artifacts"));

        // An override is recorded, and the run makes no plan byte-equality
        // claim against the profile's own plan.
        let mut options = serde_json::Map::new();
        options.insert("arrival_rate_scale".to_owned(), Value::from(0.5));
        let context = plan_context(&run, &options, &planner).unwrap();
        assert_eq!(context["arrival_rate_scale"], Value::from(0.5));
        let weaker = context["weaker_conditions"].as_array().unwrap();
        assert!(
            weaker.iter().any(|label| label
                .as_str()
                .is_some_and(|label| label.contains("arrival rate override"))),
            "the scale is recorded as a weaker condition: {weaker:?}"
        );

        // Without the override the field is null and no weaker condition is
        // added for it.
        let context = plan_context(&run, &serde_json::Map::new(), &planner).unwrap();
        assert_eq!(context["arrival_rate_scale"], Value::Null);
        assert!(
            !context["weaker_conditions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|label| label
                    .as_str()
                    .is_some_and(|label| label.contains("arrival rate override"))),
            "no scale, no weaker condition"
        );
    }

    /// A streams profile, so a concurrency override has something to replace.
    const STREAMS: &str = "schema_version = 5\n[load]\nnum_sessions = 4\nconcurrent_sessions = 2\n";

    /// A `source_paced` phase carrying an optional stream-count override.
    fn source_paced_phase(concurrency: Option<u32>) -> aiperf_core::config::model::phase::Phase {
        serde_json::from_value(json!({
            "name": "profiling",
            "type": "source_paced",
            "concurrency": concurrency,
            "exclude_from_results": false,
            "seamless": false,
        }))
        .expect("a source_paced phase decodes")
    }

    #[test]
    fn the_plan_context_records_a_concurrency_override_and_its_weaker_condition() {
        let directory = tempfile::tempdir().unwrap();
        let path = profile(directory.path(), "streams.toml", STREAMS);
        let planner = load_planner(&path).unwrap();

        // An override is recorded, and the run makes no plan byte-equality
        // claim against the profile's own plan.
        let mut run = bare_run(directory.path().join("artifacts"));
        run.cfg.phases = Some(vec![source_paced_phase(Some(4))]);
        let context = plan_context(&run, &serde_json::Map::new(), &planner).unwrap();
        assert_eq!(context["concurrency"], Value::from(4));
        let weaker = context["weaker_conditions"].as_array().unwrap();
        assert!(
            weaker.iter().any(|label| label
                .as_str()
                .is_some_and(|label| label.contains("concurrency override"))),
            "the override is recorded as a weaker condition: {weaker:?}"
        );

        // Without the override the field is null and no weaker condition is
        // added for it.
        let mut run = bare_run(directory.path().join("artifacts"));
        run.cfg.phases = Some(vec![source_paced_phase(None)]);
        let context = plan_context(&run, &serde_json::Map::new(), &planner).unwrap();
        assert_eq!(context["concurrency"], Value::Null);
        assert!(
            !context["weaker_conditions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|label| label
                    .as_str()
                    .is_some_and(|label| label.contains("concurrency override"))),
            "no override, no weaker condition"
        );
    }

    /// Every tree is cut short: fifteen turns of one request each against a
    /// two-node per-tree limit, with no tool calls to add nodes.
    const TRUNCATING_PROFILE: &str = r#"schema_version = 5
seed = 7
[load]
num_sessions = 4
concurrent_sessions = 2
[trajectory]
turns = { kind = "fixed", value = 15 }
think_time_ms = { kind = "fixed", value = 0 }
[behavior]
tool_probability = 0.0
parallel_tool_probability = 0.0
subagent_probability = 0.0
swarm_probability = 0.0
completion_probability = 0.0
[compaction]
enabled = false
[limits]
max_nodes = 2
max_sessions = 100
"#;

    /// A `source_paced` phase named `warmup`, which `semantic_phase_role`
    /// resolves to the warmup role the way the runtime resolves it.
    fn warmup_phase() -> aiperf_core::config::model::phase::Phase {
        serde_json::from_value(json!({
            "name": "warmup",
            "type": "source_paced",
            "concurrency": null,
            "exclude_from_results": false,
            "seamless": false,
        }))
        .expect("a source_paced phase decodes")
    }

    /// A truncated tree is reported, and the warmup set is part of the
    /// run's plan. A warmup tree is planned at `WARMUP_TREE_BASE + index`, and
    /// its index is part of its RNG derivation, so it draws a different stream
    /// from the profiling tree of the same ordinal and can be cut short while
    /// none of them is. Scanning only the profiling set would leave that
    /// truncation unrecorded.
    #[test]
    fn the_plan_context_reports_a_truncated_warmup_tree_at_its_own_index() {
        let directory = tempfile::tempdir().unwrap();
        let path = profile(directory.path(), "truncating.toml", TRUNCATING_PROFILE);
        let planner = load_planner(&path).unwrap();
        let indices = |context: &Value| {
            context["truncated_trees"]["trees"]
                .as_array()
                .expect("truncated_trees carries a list")
                .iter()
                .map(|tree| tree["tree"].as_u64().expect("a tree index"))
                .collect::<Vec<_>>()
        };

        // No warmup phase: the warmup set is never planned, so only the
        // profiling trees are scanned.
        let run = bare_run(directory.path().join("artifacts"));
        let context = plan_context(&run, &serde_json::Map::new(), &planner).unwrap();
        assert_eq!(
            context["truncated_trees"]["evaluated"],
            json!(true),
            "a finite plan is scanned"
        );
        assert_eq!(
            indices(&context),
            vec![0, 1, 2, 3],
            "only the profiling trees are reported"
        );

        // With a warmup phase the warmup set is planned too, and its
        // truncations are reported under their own indices.
        let mut run = bare_run(directory.path().join("artifacts"));
        run.cfg.phases = Some(vec![warmup_phase()]);
        let context = plan_context(&run, &serde_json::Map::new(), &planner).unwrap();
        let base = WARMUP_TREE_BASE as u64;
        assert_eq!(
            indices(&context),
            vec![0, 1, 2, 3, base, base + 1, base + 2, base + 3],
            "the warmup trees are reported at their own indices"
        );
        assert!(
            context["truncated_trees"]["trees"]
                .as_array()
                .unwrap()
                .iter()
                .all(|tree| tree["reason"] == "node_limit"),
            "every tree is cut short by the node limit: {}",
            context["truncated_trees"]
        );
    }

    #[test]
    fn export_refuses_a_plan_over_the_run_wide_bound_before_writing() {
        let dir = tempfile::tempdir().unwrap();
        let profile = dir.path().join("profile.toml");
        std::fs::write(&profile, over_bound::over_run_wide_bound_profile()).unwrap();
        let planner = load_planner(&profile).unwrap();
        let output = dir.path().join("plan");
        let message = format!("{:#}", export_plan(&planner, &output).unwrap_err());
        let last_admitted = over_bound::over_run_wide_bound_trees() - 1;
        assert!(
            message.contains("stored unique prompt tokens")
                && message.contains(&limits().unwrap().eager_stored_tokens.to_string())
                && message.contains(&format!("tree {last_admitted}")),
            "unexpected error: {message}"
        );
        assert!(!output.exists(), "nothing is written for a refused plan");
    }

    /// A streams profile bounded by duration only, so it has no finite tree
    /// count.
    const DURATION_BOUNDED: &str =
        "schema_version = 5\n[load]\nconcurrent_sessions = 2\nduration_minutes = 1.0\n";

    #[test]
    fn export_refuses_a_duration_bounded_plan_before_writing() {
        let dir = tempfile::tempdir().unwrap();
        let path = profile(dir.path(), "duration.toml", DURATION_BOUNDED);
        let planner = load_planner(&path).unwrap();
        assert_eq!(planner.tree_count(), None);
        let output = dir.path().join("plan");
        let message = format!("{:#}", export_plan(&planner, &output).unwrap_err());
        assert!(
            message.contains("cannot export a duration-bounded stream"),
            "unexpected error: {message}"
        );
        assert!(!output.exists(), "nothing is written for a refused plan");
    }

    #[test]
    fn export_never_overwrites_an_earlier_export() {
        let dir = tempfile::tempdir().unwrap();
        let path = profile(dir.path(), "streams.toml", STREAMS);
        let planner = load_planner(&path).unwrap();
        let output = dir.path().join("plan");
        assert_eq!(export_plan(&planner, &output).unwrap(), 4);
        let summary = std::fs::read(output.join("plan-summary.json")).unwrap();
        let trees = std::fs::read(output.join("trees.jsonl")).unwrap();
        assert_eq!(summary, summary_bytes(&planner).unwrap());
        assert_eq!(trees.iter().filter(|byte| **byte == b'\n').count(), 4);

        // A second export into the same directory is refused at the first
        // file, and the earlier export survives byte for byte.
        let message = format!("{:#}", export_plan(&planner, &output).unwrap_err());
        assert!(
            message.contains("plan-summary.json"),
            "the refusal names the existing file: {message}"
        );
        assert_eq!(
            std::fs::read(output.join("plan-summary.json")).unwrap(),
            summary
        );
        assert_eq!(std::fs::read(output.join("trees.jsonl")).unwrap(), trees);

        // A stale `trees.jsonl` alone is refused too: it is not replaced, and
        // the export is all or nothing, so no `plan-summary.json` is left.
        let fresh = dir.path().join("fresh");
        std::fs::create_dir(&fresh).unwrap();
        std::fs::write(fresh.join("trees.jsonl"), b"stale").unwrap();
        let message = format!("{:#}", export_plan(&planner, &fresh).unwrap_err());
        assert!(message.contains("trees.jsonl"), "{message}");
        assert_eq!(std::fs::read(fresh.join("trees.jsonl")).unwrap(), b"stale");
        let entries: Vec<_> = std::fs::read_dir(&fresh)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(entries, ["trees.jsonl"], "nothing is created beside it");

        // The export then succeeds once the stale file is gone, with the same
        // bytes as the first export.
        std::fs::remove_file(fresh.join("trees.jsonl")).unwrap();
        export_plan(&planner, &fresh).unwrap();
        assert_eq!(
            std::fs::read(fresh.join("plan-summary.json")).unwrap(),
            summary
        );
        assert_eq!(std::fs::read(fresh.join("trees.jsonl")).unwrap(), trees);
    }

    fn directory_entries(directory: &Path) -> Vec<std::ffi::OsString> {
        let mut entries: Vec<_> = std::fs::read_dir(directory)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        entries.sort();
        entries
    }

    #[test]
    fn a_failure_after_reservation_leaves_no_files_and_the_retry_succeeds() {
        let dir = tempfile::tempdir().unwrap();
        let path = profile(dir.path(), "streams.toml", STREAMS);
        let planner = load_planner(&path).unwrap();
        let output = dir.path().join("plan");
        // The summary is complete and synced, and tree 0 is buffered, when
        // tree 1 fails.
        let error = export_plan_with(&planner, &output, |index| {
            if index == 1 {
                bail!("injected tree write failure");
            }
            Ok(())
        })
        .unwrap_err();
        assert!(
            format!("{error:#}").contains("injected tree write failure"),
            "the original failure is reported: {error:#}"
        );
        assert!(
            directory_entries(&output).is_empty(),
            "a failed export leaves nothing: {:?}",
            directory_entries(&output)
        );

        // Nothing refuses the retry, and it writes the oracle bytes.
        assert_eq!(export_plan(&planner, &output).unwrap(), 4);
        assert_eq!(
            std::fs::read(output.join("plan-summary.json")).unwrap(),
            summary_bytes(&planner).unwrap()
        );
        let trees = std::fs::read(output.join("trees.jsonl")).unwrap();
        assert_eq!(trees.iter().filter(|byte| **byte == b'\n').count(), 4);
    }

    // Unix only: Windows refuses to remove the reserved file while the
    // export holds it open, so the injection cannot stage the failure there.
    #[cfg(unix)]
    #[test]
    fn a_failed_cleanup_is_logged_naming_the_leftover_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = profile(dir.path(), "streams.toml", STREAMS);
        let planner = load_planner(&path).unwrap();
        let output = dir.path().join("plan");
        let trees_path = output.join("trees.jsonl");
        let capture = LogCapture::default();
        // Removing the reserved `trees.jsonl` out from under the export makes
        // its release fail, while the summary's release still succeeds.
        let result = tracing::subscriber::with_default(
            tracing_subscriber::fmt()
                .with_writer(capture.clone())
                .with_ansi(false)
                .finish(),
            || {
                export_plan_with(&planner, &output, |_| {
                    std::fs::remove_file(&trees_path)?;
                    bail!("injected tree write failure")
                })
            },
        );
        assert!(result.is_err());
        let logged = String::from_utf8(capture.0.lock().unwrap().clone()).unwrap();
        let line = logged
            .lines()
            .find(|line| line.contains("could not remove a partial plan export file"))
            .unwrap_or_else(|| panic!("no cleanup-failure event: {logged}"));
        assert!(line.contains("WARN"), "{line}");
        assert!(
            line.contains(&trees_path.display().to_string()),
            "the event names the leftover file: {line}"
        );
        assert!(
            !logged.contains(&output.join("plan-summary.json").display().to_string()),
            "the summary is removed, so it is not reported: {logged}"
        );
        assert!(directory_entries(&output).is_empty());
    }

    /// `--output` is an operator-supplied directory path, and a Unix directory
    /// name may contain an ESC, a BEL or a newline. The cleanup warning is one
    /// line of a line-oriented report, so the named file must not drive the
    /// reader's terminal or forge a second line — including one that reads
    /// like a passing verdict. The authored path is still named, with the
    /// hazard replaced, so the operator can tell which file was left behind.
    #[cfg(unix)]
    #[test]
    fn a_failed_cleanup_neutralizes_an_authored_output_directory() {
        const AUTHORED: &str = "plan\u{1b}[2J\u{1b}]0;pwned\u{7}\nOK: 0 errors, 0 warning(s).";
        let dir = tempfile::tempdir().unwrap();
        let path = profile(dir.path(), "streams.toml", STREAMS);
        let planner = load_planner(&path).unwrap();
        let output = dir.path().join(AUTHORED);
        let trees_path = output.join("trees.jsonl");
        let capture = LogCapture::default();
        let result = tracing::subscriber::with_default(
            tracing_subscriber::fmt()
                .with_writer(capture.clone())
                .with_ansi(false)
                .finish(),
            || {
                export_plan_with(&planner, &output, |_| {
                    std::fs::remove_file(&trees_path)?;
                    bail!("injected tree write failure")
                })
            },
        );
        assert!(result.is_err());
        let logged = String::from_utf8(capture.0.lock().unwrap().clone()).unwrap();
        let line = logged
            .lines()
            .find(|line| line.contains("could not remove a partial plan export file"))
            .unwrap_or_else(|| panic!("no cleanup-failure event: {logged}"));
        assert!(
            !line.contains('\u{1b}'),
            "an authored escape sequence reached the log: {line:?}"
        );
        assert!(
            !line.contains('\u{7}'),
            "an authored BEL reached the log: {line:?}"
        );
        assert!(
            !logged.lines().any(|printed| printed.starts_with("OK:")),
            "an authored newline forged a verdict line: {logged:?}"
        );
        assert!(
            line.contains("plan\u{FFFD}[2J"),
            "the authored directory must still be named with the hazard replaced: {line:?}"
        );
    }

    /// `--output` is operator-supplied, and on Unix a directory name may carry
    /// an ESC, a BEL or a newline. The failure's `reason:` text is one line of
    /// a line-oriented report, so an authored path must not drive the reader's
    /// terminal or forge a line — including one that reads like a passing
    /// verdict. The authored path is still named, with the hazard replaced.
    #[cfg(unix)]
    #[test]
    fn a_create_directory_failure_neutralizes_an_authored_output_directory() {
        const AUTHORED: &str = "plan\u{1b}[2J\u{1b}]0;pwned\u{7}\nOK: 0 errors, 0 warning(s).";
        let dir = tempfile::tempdir().unwrap();
        let path = profile(dir.path(), "streams.toml", STREAMS);
        let planner = load_planner(&path).unwrap();
        // A regular file where a directory component is required makes
        // `create_dir_all` fail, which is the `creating output directory`
        // context under test.
        let blocker = dir.path().join("blocker");
        std::fs::write(&blocker, b"x").unwrap();
        let output = blocker.join(AUTHORED);

        let error = export_plan(&planner, &output).expect_err("the export must fail");
        let text = format!("{error:#}");

        assert!(
            !text.contains('\u{1b}'),
            "an authored escape sequence reached the diagnostic: {text:?}"
        );
        assert!(
            !text.contains('\u{7}'),
            "an authored BEL reached the diagnostic: {text:?}"
        );
        assert!(
            !text.lines().any(|printed| printed.starts_with("OK:")),
            "an authored newline forged a verdict line: {text:?}"
        );
        assert!(
            text.contains("plan\u{FFFD}[2J"),
            "the authored directory must still be named with the hazard replaced: {text:?}"
        );
    }

    /// The same rule covers the create-new refusal that names the reserved
    /// file inside the authored directory.
    #[cfg(unix)]
    #[test]
    fn a_reserve_failure_neutralizes_an_authored_output_directory() {
        const AUTHORED: &str = "plan\u{1b}[2J\u{1b}]0;pwned\u{7}\nOK: 0 errors, 0 warning(s).";
        let dir = tempfile::tempdir().unwrap();
        let path = profile(dir.path(), "streams.toml", STREAMS);
        let planner = load_planner(&path).unwrap();
        let output = dir.path().join(AUTHORED);
        std::fs::create_dir_all(&output).unwrap();
        std::fs::write(output.join("plan-summary.json"), b"stale").unwrap();

        let error = export_plan(&planner, &output)
            .expect_err("a directory holding an export refuses the export");
        let text = format!("{error:#}");

        assert!(
            !text.contains('\u{1b}'),
            "an authored escape sequence reached the diagnostic: {text:?}"
        );
        assert!(
            !text.contains('\u{7}'),
            "an authored BEL reached the diagnostic: {text:?}"
        );
        assert!(
            !text.lines().any(|printed| printed.starts_with("OK:")),
            "an authored newline forged a verdict line: {text:?}"
        );
        assert!(
            text.contains("plan\u{FFFD}[2J"),
            "the authored directory must still be named with the hazard replaced: {text:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn export_refuses_a_symlinked_output_directory() {
        let dir = tempfile::tempdir().unwrap();
        let path = profile(dir.path(), "streams.toml", STREAMS);
        let planner = load_planner(&path).unwrap();
        let target = dir.path().join("target");
        std::fs::create_dir(&target).unwrap();
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(export_plan(&planner, &link).is_err());
        assert_eq!(
            std::fs::read_dir(&target).unwrap().count(),
            0,
            "nothing is written through the symlink"
        );
    }

    /// A dangling link, or a link to a regular file, is refused by the
    /// no-follow policy too. `create_dir_all` would follow the link and fail
    /// with `File exists`, which reads as a path bug rather than a policy
    /// refusal, so the directory is created only when the output is not a
    /// symlink.
    #[cfg(unix)]
    #[test]
    fn export_refuses_a_dangling_or_file_target_output_link_by_policy() {
        let dir = tempfile::tempdir().unwrap();
        let path = profile(dir.path(), "streams.toml", STREAMS);
        let planner = load_planner(&path).unwrap();
        let file = dir.path().join("a-file");
        std::fs::write(&file, b"not a directory").unwrap();
        let dangling = dir.path().join("dangling");
        std::os::unix::fs::symlink(dir.path().join("missing"), &dangling).unwrap();
        let to_file = dir.path().join("to-file");
        std::os::unix::fs::symlink(&file, &to_file).unwrap();

        for link in [&dangling, &to_file] {
            let error = format!("{:#}", export_plan(&planner, link).unwrap_err());
            assert!(
                error.contains("no-follow") && error.contains("symlink"),
                "{}: the refusal names the policy: {error}",
                link.display()
            );
            assert!(
                !error.contains("creating output directory"),
                "{}: the refusal is the no-follow policy, not create_dir_all: {error}",
                link.display()
            );
            assert!(
                std::fs::symlink_metadata(link)
                    .unwrap()
                    .file_type()
                    .is_symlink(),
                "{}: the link is untouched",
                link.display()
            );
        }
        assert_eq!(std::fs::read(&file).unwrap(), b"not a directory");
    }

    #[test]
    fn explain_text_labels_the_summary_and_qualifies_the_hit_rate() {
        let mut out = Vec::new();
        write_summary_text(&mut out, b"{\n  \"k\": 1\n}").unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "Plan summary (profile plan, before stop conditions):\n{\n  \"k\": 1\n}\n\
             ideal_prefix_hit_rate is an upper bound under unlimited cache and ideal routing.\n"
        );
    }

    #[test]
    fn the_summary_document_carries_no_console_label() {
        let dir = tempfile::tempdir().unwrap();
        let path = profile(dir.path(), "streams.toml", STREAMS);
        let summary = summary_bytes(&load_planner(&path).unwrap()).unwrap();
        let text = String::from_utf8(summary).unwrap();
        assert!(text.contains("ideal_prefix_hit_rate"), "{text}");
        assert!(!text.contains(IDEAL_PREFIX_HIT_RATE_LABEL), "{text}");
        assert!(!text.contains(PLAN_SUMMARY_LABEL), "{text}");
    }

    /// In-memory tracing sink for one test, installed per thread with
    /// `tracing::subscriber::with_default` so the parallel harness is unaffected.
    #[derive(Clone, Default)]
    struct LogCapture(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for LogCapture {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for LogCapture {
        type Writer = LogCapture;

        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    #[test]
    fn publishing_logs_the_console_labels() {
        let dir = tempfile::tempdir().unwrap();
        let artifact_dir = dir.path().join("artifacts");
        let artifacts = StartupArtifacts {
            artifact_dir: artifact_dir.clone(),
            summary: b"{}".to_vec(),
            context: b"{}\n".to_vec(),
            weaker_conditions: json!([]),
        };
        let capture = LogCapture::default();
        tracing::subscriber::with_default(
            tracing_subscriber::fmt()
                .with_writer(capture.clone())
                .with_ansi(false)
                .finish(),
            || artifacts.publish(),
        )
        .unwrap();
        let logged = String::from_utf8(capture.0.lock().unwrap().clone()).unwrap();
        let line = logged
            .lines()
            .find(|line| line.contains("wrote the generated_agent plan summary"))
            .unwrap_or_else(|| panic!("no summary event: {logged}"));
        assert!(
            line.contains("profile plan, before stop conditions"),
            "{line}"
        );
        assert!(
            line.contains("an upper bound under unlimited cache and ideal routing"),
            "{line}"
        );
        assert_eq!(
            std::fs::read(artifact_dir.join(PLAN_SUMMARY_ARTIFACT)).unwrap(),
            b"{}"
        );
    }

    /// A `generated_agent` execution request over `options`.
    fn generated_agent_request(options: Value) -> RunRequestV2 {
        let cfg = BenchmarkConfig {
            datasets: Some(vec![
                serde_json::from_value(json!({
                    "type": "file",
                    "format": GENERATED_AGENT_FORMAT,
                    "path": "/tmp/profile.toml",
                    "sampling": "sequential",
                    "options": options,
                }))
                .expect("a generated_agent file dataset decodes"),
            ]),
            ..BenchmarkConfig::default()
        };
        RunRequestV2 {
            protocol_version: aiperf_core::protocol::runner_v2::PROTOCOL_V2,
            run: BenchmarkRun {
                cfg,
                ..bare_run(PathBuf::from("/tmp/artifacts"))
            },
        }
    }

    /// A distributed controller refuses a partition that would leave a worker
    /// group with no tree before it launches any group, naming the first
    /// unowned group; the bound itself is admitted.
    #[test]
    fn startup_preparation_refuses_a_worker_group_that_owns_no_tree() {
        let directory = tempfile::tempdir().unwrap();
        let path = profile(
            directory.path(),
            "streams.toml",
            "schema_version = 5\n[load]\nnum_sessions = 6\nconcurrent_sessions = 3\n",
        );
        let mut run = generated_agent_request(json!({})).run;
        let Some(Dataset::File(file)) = run.cfg.datasets.as_mut().and_then(|d| d.first_mut())
        else {
            panic!("the request carries one file dataset");
        };
        file.path = Some(path.to_string_lossy().into_owned());
        run.artifact_dir = directory.path().join("artifacts");

        let error = match prepare_startup_artifacts(&run, 4) {
            Ok(_) => panic!("four groups over three stream slots must be refused"),
            Err(error) => format!("{error:#}"),
        };
        assert!(
            error.contains("generated_agent worker group index 3 (0-based, of 4) owns no trees"),
            "{error}"
        );
        for groups in 1..=3 {
            assert!(
                prepare_startup_artifacts(&run, groups).unwrap().is_some(),
                "{groups} group(s) over three slots is admitted"
            );
        }
        assert!(
            !run.artifact_dir.exists(),
            "preparation publishes nothing, refused or admitted"
        );
    }

    /// The nonce a run authors to replay an earlier run's identity.
    const AUTHORED_NONCE: &str = "00000000-0000-4000-8000-000000000000";

    /// The nonce the parent supplies to one outgoing request.
    fn supplied_nonce(request: &RunRequestV2) -> String {
        let outgoing = prepare_execution(request).expect("a generated_agent run is prepared");
        assert_eq!(outgoing.nonce_origin, NonceOrigin::BenchmarkIdDerived);
        assert_eq!(outgoing.nonce_origin.as_str(), "minted");
        let (_, options) = generated_agent_dataset(&outgoing.request.run).unwrap();
        options
            .get("execution_nonce")
            .and_then(Value::as_str)
            .expect("the outgoing request carries a nonce")
            .to_owned()
    }

    #[test]
    fn a_generated_agent_run_is_reported_as_benchmark_id_derived() {
        let request = generated_agent_request(json!({}));
        let nonce = supplied_nonce(&request);
        let parsed = uuid::Uuid::parse_str(&nonce).expect("the supplied nonce is a UUID");
        assert_eq!(
            nonce,
            canonical_execution_nonce(parsed),
            "the parent supplies the canonical spelling"
        );
        // The caller's own request is untouched, so resolved-config output,
        // dry runs, digests and fixtures never carry the execution nonce.
        let (_, original) = generated_agent_dataset(&request.run).unwrap();
        assert!(!original.contains_key("execution_nonce"));
    }

    /// The supplied nonce draws no entropy of its own: it is a UUIDv8 derived
    /// from the run's `benchmark_id`, so it is fresh exactly when the run
    /// identity is. The same authored or pinned run identity always supplies
    /// the same nonce, including separate invocations and mounted-run retries.
    #[test]
    fn a_supplied_nonce_is_derived_from_the_run_identity() {
        let request = generated_agent_request(json!({}));
        let nonce = supplied_nonce(&request);
        assert_eq!(
            nonce,
            canonical_execution_nonce(derived_execution_nonce(&request.run.benchmark_id))
        );
        assert_eq!(
            uuid::Uuid::parse_str(&nonce)
                .expect("the supplied nonce is a UUID")
                .get_version_num(),
            8
        );
        assert_eq!(
            supplied_nonce(&request),
            nonce,
            "one run identity supplies one nonce"
        );

        let mut rerun = request.clone();
        rerun.run.benchmark_id = "0123456789ab".to_owned();
        let rerun_nonce = supplied_nonce(&rerun);
        assert_ne!(
            rerun_nonce, nonce,
            "a fresh run identity supplies a fresh nonce"
        );
        let salt = |nonce: &str| {
            SaltMode::Run.salt(uuid::Uuid::parse_str(nonce).expect("the supplied nonce is a UUID"))
        };
        assert_eq!(
            salt(&supplied_nonce(&request.clone())),
            salt(&nonce),
            "a separate invocation with the same pinned ID preserves its default salt"
        );
        assert_ne!(salt(&rerun_nonce), salt(&nonce), "and a fresh default salt");
    }

    /// Preparing an outgoing request does not imply deriving its nonce:
    /// authored nonce replay retains its own explicit provenance.
    #[test]
    fn an_authored_nonce_is_reported_as_authored() {
        let request = generated_agent_request(json!({"execution_nonce": AUTHORED_NONCE}));
        let outgoing = prepare_execution(&request).expect("a generated_agent run is prepared");
        assert_eq!(
            outgoing.nonce_origin,
            NonceOrigin::Authored,
            "an authored nonce is never reported as benchmark-ID-derived"
        );
        // The authored value is kept: replaying the run's identity is the point
        // of authoring one.
        let (_, options) = generated_agent_dataset(&outgoing.request.run).unwrap();
        assert_eq!(
            options.get("execution_nonce").and_then(Value::as_str),
            Some(AUTHORED_NONCE)
        );
    }

    #[test]
    fn a_non_generated_agent_run_is_not_prepared() {
        let cfg = BenchmarkConfig {
            datasets: Some(vec![
                serde_json::from_value(json!({
                    "type": "file",
                    "format": "mooncake_trace",
                    "path": "/tmp/trace.jsonl",
                    "sampling": "sequential",
                    "options": {},
                }))
                .expect("a mooncake_trace file dataset decodes"),
            ]),
            ..BenchmarkConfig::default()
        };
        let request = RunRequestV2 {
            protocol_version: aiperf_core::protocol::runner_v2::PROTOCOL_V2,
            run: BenchmarkRun {
                cfg,
                ..bare_run(PathBuf::from("/tmp/artifacts"))
            },
        };
        assert!(prepare_execution(&request).is_none());
        // A run with no dataset at all is likewise not prepared.
        let bare = RunRequestV2 {
            protocol_version: aiperf_core::protocol::runner_v2::PROTOCOL_V2,
            run: bare_run(PathBuf::from("/tmp/artifacts")),
        };
        assert!(prepare_execution(&bare).is_none());
    }

    /// The endpoint type is the only switch: the parent forwards the endpoint
    /// the run authored untouched, and the plan context records its type. The
    /// token-native dialect owns its own streaming and `max_tokens` fields.
    #[test]
    fn the_endpoint_is_forwarded_untouched_and_the_plan_context_names_its_type() {
        let directory = tempfile::tempdir().unwrap();
        let path = profile(directory.path(), "streams.toml", STREAMS);
        let planner = load_planner(&path).unwrap();
        let mut run = bare_run(directory.path().join("artifacts"));

        let mut request = generated_agent_request(json!({}));
        request.run.cfg.endpoint = Some(
            serde_json::from_value(json!({
                "type": "nvext_token_data", "urls": ["http://127.0.0.1:8000"],
                "url_strategy": "round_robin", "streaming": false,
                "use_legacy_max_tokens": false, "use_server_token_count": false,
                "per_chunk_usage": false, "timeout_seconds": 21600.0,
                "connection_reuse": "pooled", "ssl_verify": true,
                "connection_limit": 2500, "keepalive_timeout": 300.0,
                "download_video_content": false, "polling_interval_seconds": 0.1,
                "proxy_from_env": false, "extra": {}, "headers": {}, "http2": false,
                "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
                "wait_for_model_mode": "inference"
            }))
            .expect("a valid unprepared nvext_token_data endpoint decodes"),
        );
        let outgoing = prepare_execution(&request).expect("a generated_agent run is prepared");
        let endpoint = outgoing
            .request
            .run
            .cfg
            .endpoint
            .as_ref()
            .expect("the prepared request carries an endpoint");
        assert!(!endpoint.use_legacy_max_tokens);
        assert!(!endpoint.streaming);

        run.cfg.endpoint = request.run.cfg.endpoint.clone();
        let context = plan_context(&run, &serde_json::Map::new(), &planner).unwrap();
        assert_eq!(context["endpoint_type"], "nvext_token_data");
        assert!(context.get("content_mode").is_none());
        assert!(context.get("forced_settings").is_none());
    }

    /// The plan context for a four-tree streams profile, read in the current
    /// process. Each caller runs it in a child whose nonce-origin variable is
    /// set (or unset) by `ran_in_child`, so no test mutates this process's
    /// environment: an in-process `set_var` raced every other test that reads
    /// `AIPERF_*` variables while compiling a run.
    fn nonce_origin_plan_context() -> Value {
        let directory = tempfile::tempdir().unwrap();
        let path = profile(
            directory.path(),
            "streams.toml",
            "schema_version = 5\n[load]\nnum_sessions = 4\nconcurrent_sessions = 2\n",
        );
        let planner = load_planner(&path).unwrap();
        let run = bare_run(directory.path().join("artifacts"));
        plan_context(&run, &serde_json::Map::new(), &planner).unwrap()
    }

    /// An authored nonce replays an earlier run's identity, so the requests it
    /// sends are not fresh. The plan context has to say so: `replayed_identity`
    /// and the weaker-condition label are what a reader uses to tell a
    /// deliberate replay from a run of uncertain origin, and the label is the only
    /// place the consequence is stated rather than the fact.
    #[test]
    fn the_plan_context_labels_an_authored_nonce_as_a_weaker_condition() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(the_plan_context_labels_an_authored_nonce_as_a_weaker_condition)
            ),
            &[(NONCE_ORIGIN_ENV, Some("authored"))],
        ) {
            return;
        }
        let authored = nonce_origin_plan_context();
        assert_eq!(authored["execution_nonce_origin"], "authored");
        assert_eq!(authored["replayed_identity"], json!(true));
        let labels = authored["weaker_conditions"]
            .as_array()
            .expect("weaker_conditions is a list")
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>();
        assert!(
            labels
                .iter()
                .any(|label| label.contains("authored execution_nonce")),
            "the replay is labelled: {labels:?}"
        );
        assert!(
            labels.iter().any(|label| label.contains("not fresh")),
            "the label states the consequence, not just the fact: {labels:?}"
        );
        // The label is this condition's alone: nothing else about the run
        // changed, so no other weaker condition may appear.
        assert_eq!(
            labels.len(),
            1,
            "an authored nonce is the only weaker condition here: {labels:?}"
        );
    }

    /// Benchmark-ID derivation cannot establish whether the ID was freshly
    /// generated or pinned by a producer. Report unknown replay and its consequence.
    #[test]
    fn the_plan_context_discloses_benchmark_id_replay_uncertainty() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(the_plan_context_discloses_benchmark_id_replay_uncertainty)
            ),
            &[(NONCE_ORIGIN_ENV, Some("minted"))],
        ) {
            return;
        }
        let derived = nonce_origin_plan_context();
        assert_eq!(derived["execution_nonce_origin"], "minted");
        assert_eq!(derived["replayed_identity"], Value::Null);
        assert_eq!(
            derived["weaker_conditions"],
            json!([BENCHMARK_ID_REPLAY_LABEL])
        );
    }

    #[test]
    fn the_plan_context_makes_no_replay_claim_for_an_unknown_origin() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(the_plan_context_makes_no_replay_claim_for_an_unknown_origin)
            ),
            &[(NONCE_ORIGIN_ENV, Some("unknown"))],
        ) {
            return;
        }
        let context = nonce_origin_plan_context();
        assert_eq!(context["execution_nonce_origin"], "unknown");
        assert_eq!(context["replayed_identity"], Value::Null);
    }

    /// No parent at all: the child was started directly, so the origin is
    /// absent rather than guessed, and the run makes no replay claim either
    /// way: `replayed_identity` is null, not a `false` that would assert a
    /// fresh identity nobody established.
    #[test]
    fn the_plan_context_makes_no_replay_claim_without_a_parent() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(the_plan_context_makes_no_replay_claim_without_a_parent)
            ),
            &[(NONCE_ORIGIN_ENV, None)],
        ) {
            return;
        }
        let standalone = nonce_origin_plan_context();
        assert_eq!(standalone["execution_nonce_origin"], Value::Null);
        assert_eq!(standalone["replayed_identity"], Value::Null);
        assert_eq!(standalone["weaker_conditions"], json!([]));
    }
}
